# single27 心音五分类工作区

从 Yaseen 原始 RAR 或已解包 WAV 开始，生成模型输入，训练 `single27`，在留出集上验证 INT8 导出，再构建 ESP32-S3 手机演示固件。脚本可从本目录运行，录音、训练产物和编译缓存分别写入 `data/`、`runs/` 和 `esp32/build/`。

## 保留的设置

| 项目 | 设置 |
| --- | --- |
| 数据 | Yaseen 共 1,000 条录音，类别顺序 `AS / MS / MR / MVP / N`，各 200 条 |
| 输入 | 8 kHz 单声道 16-bit PCM，抗混叠降采样到 1 kHz，截取或尾部补零至 2 秒，逐窗 min–max 到 `[-1, 1]`，输入 `2000 × 1` |
| 模型 | 单个 27 点首层卷积，三层卷积、Flatten、Dense48、五类 Softmax，tanh + GlorotUniform，17,561 参数 |
| 训练 | seed 42、fold 0，765 拟合 / 135 监看 / 100 留出。Adam 0.001，batch 32，100 轮，2,400 次更新。拟合随机裁窗并加白噪声 |
| 部署 | 全 INT8，765 个干净拟合窗校准，100 个干净留出窗验收。ESP32-S3 从内嵌样音以 2 秒窗、1 秒步长推理，手机接收波形和五类研究分数 |

[固定划分](reference/split.csv) · [训练来源](../docs/tasks/cnn-multiscale-local-results-2026-12-04.md) · [原始导出和板测](reference/model-verification.json)

## 1. 提取与预处理

本机已用 WSL Ubuntu 24.04、Python 3.12 和 CMake 完成验证。新环境可在本目录运行 `python -m pip install -r requirements.txt`。本机也可复用 `/home/psr/FYP/.venv-gap-bench/bin/python`。

把作者发布的五个 RAR 放在同一目录，文件名为 `AS.rar`、`MS.rar`、`MR.rar`、`MVP.rar`、`N.rar`。提取需要支持 UTF-8 路径的 CMake。已有五类 WAV 目录时，可直接把该目录交给 `preprocess.py`。 [Yaseen 原始数据获取](../docs/pcg-reproduction-guide/01-yaseen.md)

```bash
python extract.py /home/psr/FYP/data/raw/yaseen/src data/wav
python preprocess.py data/wav data/inputs.npz
```

输入包保留录音 ID、标签、合法裁窗范围、原始 1 kHz 波形，以及 clean、随机起点、7 dB 白噪声、随机起点加 7 dB 白噪声、50 Hz 工频五个固定测试条件。

## 2. 建模、训练与导出

```bash
python train.py data/inputs.npz runs/train
python export_tflite.py data/inputs.npz runs/train/single27.keras runs/int8
```

`model.py` 是唯一模型定义。`train.py` 保存 `single27.keras` 和 `metrics.json`，含每轮监看结果、五个留出条件的准确率、Macro F1、逐类召回和混淆矩阵。只检查训练链路时可加 `--smoke`，运行 2 轮。用新的输出目录重跑训练或导出。

`export_tflite.py` 生成 `single27.tflite` 和 `verification.json`。INT8 留出 Macro F1 降幅超过 2 个百分点，或任一类别少判对超过 1 条，导出会失败。报告附带 9 个板载样音窗的输入摘要和五项整数参考分数。复核当前冻结权重时，用 `reference/single27.keras` 作为第二个参数。

## 3. 构建与部署

在 ESP-IDF 5.5.6 环境中，从工作区运行以下命令。默认包内模型是已归档的 25,280 B INT8 文件。

```bash
cd esp32
idf.py build
```

用同一配方新训练的模型构建时，指定导出的文件和单独的构建目录。

```bash
idf.py -B ../runs/esp32-int8 -DSINGLE27_MODEL="$(realpath ../runs/int8/single27.tflite)" build
```

在已确认现有 ESP32-S3 分区布局适合该应用镜像时，用 `idf.py -p "$PORT" app-flash monitor` 更新应用。复测新模型时使用相同的 `-B` 目录。`PORT` 填板卡实际串口。本机 WSL 激活工具链若提示 OpenOCD 缺少 `libusb-1.0.so.0`，激活前可加入现有库目录 `export LD_LIBRARY_PATH=/home/psr/esp/libusb/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}`。

串口出现 `PHONE_READY` 与 `MODEL_READY` 后，手机连接 `FYP-single27`，密码 `single27-pcg`，浏览器打开 `http://192.168.4.1/`。核对波形持续滚动、五类分数约每秒更新，前 9 条 `RESULT` 的 `input` 和 `q` 与对应导出报告一致。默认包内模型使用[历史黄金窗](reference/model-verification.json)。失败时重新使用默认冻结模型构建，或按板卡记录恢复已校验的旧应用。 [历史板卡验收与恢复](../work/single27-esp32-20261207/README.md)

这是板载样音演示。真实探头采集、并发链路及功耗沿用整机验收计划。 [整机验收记录](../docs/tasks/pcg-board-acceptance-2026-12-12.md)

## 本机验证

五个原始 RAR 各提取 200 条录音。新输入包的九个数组和 `765 / 135 / 100` 划分顺序与历史归档逐值一致。WSL CPU 完成 100 轮训练和 2,400 次更新，100 条干净留出录音的 FP32 和 INT8 Macro F1 均为 96.04%，两者的分类逐条一致。冻结权重重新导出的九个黄金窗摘要和整数分数也与历史记录一致。 [工作区决策与验收](../docs/engineering-decision-register.md#adr-109-独立-single27-工作区采用冻结部署配方)

用本次重训模型构建的应用镜像为 973,520 B，通过 ESP-IDF 的 1 MiB 应用分区检查。已核对镜像内的模型、样音和网页字节。新镜像的串口、手机和功耗为待实板验收项。
