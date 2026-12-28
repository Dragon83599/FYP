idf_component_register(SRCS "main.cpp"
    PRIV_REQUIRES esp_wifi esp_event esp_netif esp_http_server nvs_flash esp_timer
    EMBED_FILES "sample.pcm" "index.html")

set(SINGLE27_MODEL "${CMAKE_CURRENT_LIST_DIR}/single27.tflite" CACHE FILEPATH "single27 INT8 model")
if(NOT EXISTS "${SINGLE27_MODEL}")
    message(FATAL_ERROR "Missing single27 INT8 model: ${SINGLE27_MODEL}")
endif()
target_add_binary_data(${COMPONENT_LIB} "${SINGLE27_MODEL}" BINARY RENAME_TO single27_tflite)
