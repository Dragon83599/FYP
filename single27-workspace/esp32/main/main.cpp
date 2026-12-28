#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <inttypes.h>
#include <limits>

#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "nvs_flash.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#include "resample_taps.h"

extern const uint8_t model_start[] asm("_binary_single27_tflite_start");
extern const int16_t sample_start[] asm("_binary_sample_pcm_start");
extern const int16_t sample_end[] asm("_binary_sample_pcm_end");
extern const char page_start[] asm("_binary_index_html_start");
extern const char page_end[] asm("_binary_index_html_end");

namespace {
constexpr char tag[] = "single27";
constexpr char ssid[] = "FYP-single27";
constexpr char password[] = "single27-pcg";
constexpr uint32_t rate = 8000;
constexpr uint32_t window = 2 * rate;
constexpr uint32_t samples_per_reply = 3200;
constexpr size_t arena_size = 104 * 1024;
constexpr int fir_radius = 80;
constexpr size_t classes = 5;
constexpr uint32_t wire_magic = 0x31474350;  // PCG1 on the wire.
constexpr uint32_t initial_cursor = UINT32_MAX;

struct Result {
    uint32_t end;
    uint32_t sequence;
    uint32_t invoke_us;
    uint32_t preprocess_us;
    uint32_t arena_used;
    uint32_t state;  // 0: waiting, 1: result, 2: failed.
    uint8_t scores[classes];  // Softmax int8 rebiased by 128, scale 1/256.
    uint8_t reserved[3];
};

struct WaveReply {
    uint32_t magic;
    uint32_t boot;
    uint32_t first;
    uint32_t count;
    Result result;
    int16_t pcm[samples_per_reply];
};
static_assert(offsetof(WaveReply, pcm) == 48);

portMUX_TYPE result_lock = portMUX_INITIALIZER_UNLOCKED;
Result latest{};
WaveReply reply{};  // The HTTP server dispatches handlers serially.
size_t clip_length;
int64_t clock_start;
uint32_t boot_id;
int64_t filtered[window / 8];

uint32_t elapsed_samples() {
    return (esp_timer_get_time() - clock_start) * rate / 1000000;
}

uint32_t prepare_input(uint32_t start, TfLiteTensor *input) {
    int64_t lo = std::numeric_limits<int64_t>::max(), hi = std::numeric_limits<int64_t>::min();
    for (size_t i = 0; i < window / 8; ++i) {
        const int64_t first = static_cast<int64_t>(start) + static_cast<int64_t>(i) * 8 - fir_radius;
        size_t clip_index = (first >= 0 ? first : first + static_cast<int64_t>(clip_length)) % clip_length;
        int64_t value = 0;
        for (int tap = 0; tap <= 2 * fir_radius; ++tap) {
            if (first + tap >= 0) {
                value += static_cast<int64_t>(resample_taps[tap]) * sample_start[clip_index];
            }
            if (++clip_index == clip_length) {
                clip_index = 0;
            }
        }
        filtered[i] = value;
        lo = std::min(lo, value);
        hi = std::max(hi, value);
    }

    uint32_t digest = 2166136261u;
    for (size_t i = 0; i < window / 8; ++i) {
        const float normalized = hi > lo ? 2.0 * (filtered[i] - lo) / (hi - lo) - 1.0 : 0;
        const int quantized = std::nearbyint(normalized / input->params.scale) + input->params.zero_point;
        const int8_t code = std::clamp(quantized, -128, 127);
        input->data.int8[i] = code;
        digest = (digest ^ static_cast<uint8_t>(code)) * 16777619u;
    }
    return digest;
}

void publish(const Result &result) {
    portENTER_CRITICAL(&result_lock);
    latest = result;
    portEXIT_CRITICAL(&result_lock);
}

void run_inference(void *) {
    auto *arena = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, arena_size, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    const auto *model = tflite::GetModel(model_start);
    tflite::MicroMutableOpResolver<6> resolver;
    if (!arena || model->version() != TFLITE_SCHEMA_VERSION ||
        resolver.AddConv2D() != kTfLiteOk || resolver.AddReshape() != kTfLiteOk ||
        resolver.AddTanh() != kTfLiteOk || resolver.AddMaxPool2D() != kTfLiteOk ||
        resolver.AddFullyConnected() != kTfLiteOk || resolver.AddSoftmax() != kTfLiteOk) {
        ESP_LOGE(tag, "Model setup failed");
        Result error{};
        error.state = 2;
        publish(error);
        vTaskSuspend(nullptr);
    }
    tflite::MicroInterpreter interpreter(model, resolver, arena, arena_size);
    if (interpreter.AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(tag, "AllocateTensors failed");
        Result error{};
        error.state = 2;
        publish(error);
        vTaskSuspend(nullptr);
    }
    auto *input = interpreter.input(0);
    const auto *output = interpreter.output(0);
    if (input->type != kTfLiteInt8 || input->bytes != window / 8 || input->params.scale <= 0 ||
        output->type != kTfLiteInt8 || output->bytes != classes ||
        output->params.scale != 1.0f / 256 || output->params.zero_point != -128) {
        ESP_LOGE(tag, "Unexpected tensor contract");
        Result error{};
        error.state = 2;
        publish(error);
        vTaskSuspend(nullptr);
    }

    Result result{};
    result.arena_used = interpreter.arena_used_bytes();
    ESP_LOGI(tag, "MODEL_READY arena=%" PRIu32 "/%u internal_free=%u", result.arena_used,
             static_cast<unsigned>(arena_size), static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
    for (uint32_t end = window; ; end += rate) {
        // The symmetric antialias filter needs 80 samples of lookahead.
        while (elapsed_samples() < end + fir_radius) {
            vTaskDelay(pdMS_TO_TICKS(10));
        }
        const int64_t before = esp_timer_get_time();
        const uint32_t input_hash = prepare_input(end - window, input);
        const int64_t prepared = esp_timer_get_time();
        const auto status = interpreter.Invoke();
        const int64_t invoked = esp_timer_get_time();
        result.end = end;
        ++result.sequence;
        result.preprocess_us = prepared - before;
        result.invoke_us = invoked - prepared;
        result.state = status == kTfLiteOk ? 1 : 2;
        for (size_t i = 0; i < classes; ++i) {
            result.scores[i] = result.state == 1 ? output->data.int8[i] + 128 : 0;
        }
        publish(result);
        ESP_LOGI(tag, "RESULT end=%" PRIu32 " seq=%" PRIu32 " input=%08" PRIx32
                      " q=%d,%d,%d,%d,%d pre_us=%" PRIu32 " invoke_us=%" PRIu32 " state=%" PRIu32,
                 result.end, result.sequence, input_hash, result.scores[0] - 128, result.scores[1] - 128,
                 result.scores[2] - 128, result.scores[3] - 128, result.scores[4] - 128,
                 result.preprocess_us, result.invoke_us, result.state);
    }
}

esp_err_t serve_page(httpd_req_t *request) {
    httpd_resp_set_type(request, "text/html; charset=utf-8");
    httpd_resp_set_hdr(request, "Cache-Control", "no-store");
    return httpd_resp_send(request, page_start, page_end - page_start);
}

esp_err_t stream(httpd_req_t *request) {
    if (request->method == HTTP_GET) {
        ESP_LOGI(tag, "PHONE_STREAM connected");
        return ESP_OK;
    }
    uint32_t cursor;
    httpd_ws_frame_t frame{};
    esp_err_t status = httpd_ws_recv_frame(request, &frame, 0);
    if (status != ESP_OK || frame.type != HTTPD_WS_TYPE_BINARY || frame.len != sizeof(cursor)) {
        return status == ESP_OK ? ESP_ERR_INVALID_ARG : status;
    }
    frame.payload = reinterpret_cast<uint8_t *>(&cursor);
    if ((status = httpd_ws_recv_frame(request, &frame, sizeof(cursor))) != ESP_OK) {
        return status;
    }

    const uint32_t end = elapsed_samples();
    const uint32_t earliest = end - std::min(end, samples_per_reply);
    reply.magic = wire_magic;
    reply.boot = boot_id;
    reply.first = cursor == initial_cursor || cursor > end ? earliest : std::max(cursor, earliest);
    reply.count = end - reply.first;
    portENTER_CRITICAL(&result_lock);
    reply.result = latest;
    portEXIT_CRITICAL(&result_lock);
    size_t source = reply.first % clip_length;
    for (uint32_t i = 0; i < reply.count; ++i) {
        reply.pcm[i] = sample_start[source];
        if (++source == clip_length) {
            source = 0;
        }
    }

    frame.type = HTTPD_WS_TYPE_BINARY;
    frame.payload = reinterpret_cast<uint8_t *>(&reply);
    frame.len = offsetof(WaveReply, pcm) + reply.count * sizeof(int16_t);
    return httpd_ws_send_frame(request, &frame);
}

void start_access_point() {
    ESP_ERROR_CHECK(nvs_flash_init());
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_ap();
    wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&init));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    wifi_config_t config{};
    memcpy(config.ap.ssid, ssid, sizeof(ssid));
    memcpy(config.ap.password, password, sizeof(password));
    config.ap.ssid_len = sizeof(ssid) - 1;
    config.ap.authmode = WIFI_AUTH_WPA2_PSK;
    config.ap.channel = 6;
    config.ap.max_connection = 2;
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &config));
    ESP_ERROR_CHECK(esp_wifi_start());
}

void start_server() {
    httpd_config_t config = HTTPD_DEFAULT_CONFIG();
    config.lru_purge_enable = true;
    config.recv_wait_timeout = 2;
    config.send_wait_timeout = 2;
    httpd_handle_t server;
    ESP_ERROR_CHECK(httpd_start(&server, &config));
    httpd_uri_t page{};
    page.uri = "/";
    page.method = HTTP_GET;
    page.handler = serve_page;
    ESP_ERROR_CHECK(httpd_register_uri_handler(server, &page));
    httpd_uri_t ws{};
    ws.uri = "/stream";
    ws.method = HTTP_GET;
    ws.handler = stream;
    ws.is_websocket = true;
    ESP_ERROR_CHECK(httpd_register_uri_handler(server, &ws));
}
}  // namespace

extern "C" void app_main() {
    clip_length = (reinterpret_cast<uintptr_t>(sample_end) - reinterpret_cast<uintptr_t>(sample_start)) / sizeof(int16_t);
    start_access_point();
    boot_id = esp_random();
    clock_start = esp_timer_get_time();
    start_server();
    ESP_LOGI(tag, "PHONE_READY ssid=%s url=http://192.168.4.1/ rate=%" PRIu32 " samples=%u",
             ssid, rate, static_cast<unsigned>(clip_length));
    ESP_ERROR_CHECK(xTaskCreatePinnedToCore(run_inference, "pcg_inference", 7168, nullptr, 4, nullptr, 1)
                    == pdPASS ? ESP_OK : ESP_ERR_NO_MEM);
}
