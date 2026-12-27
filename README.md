# DINO 检测模型 · Ascend 310B 部署

本仓库是 [IDEA-Research/DINO](https://github.com/IDEA-Research/DINO) 检测模型在 Atlas / Ascend 310B 上的部署案例。

当前优化方法是 **F-MSDA（多尺度可变形注意力融合）**。权重统一使用官方 **36 epoch** checkpoint。导出脚本限定为横图 `832×1344` 和竖图 `1344×832`。

## 关键技术

- 多尺度可变形注意力融合算子方案（F-MSDA）

DINO 的编码器与解码器以 Multi-Scale Deformable Attention（MSDA）为核心。该算子在多尺度特征图上按预测偏移做双线性采样，再按注意力权重加权求和。GPU 训练与推理依赖官方 CUDA 实现；导出到 ONNX 后，每个 MSDA 会被展开为 `GridSample`、坐标变换以及乘加归约等一组标准算子。

在 Ascend 310B 这类端侧推理芯片上，展开图会把一次可变形采样拆成大量不规则访存和中间张量写回。以当前 12 个 MSDA 模块计，基线图中对应 48 个 `GridSample`，并伴随 Gather、Mul、Reduce 等胶水计算。中间注意力图反复进出片上存储，算子调度和搬运开销随之放大，整网时延明显高于融合实现的上限。

本方案面向 310B 编写 Ascend C 自定义算子 `MsDeformAttn310B`，将单个 MSDA 的多尺度采样、双线性插值和加权归约融合为一次核函数调用。核内按 query tile 组织 Unified Buffer，采用坐标向量化、角点 gather 与双线性计算重叠，并以 FP16 完成采样累加。改图脚本把导出图中的每个 MSDA 子图替换为该自定义节点后，再经 ATC 生成融合 OM。算子按 `heads / levels / points` 按需编译：4-scale 保持原有 tile 与快速路径，5-scale 单独生成对应 OPP，从而在固定输入形状下同时覆盖 DINO 的 4 尺度与 5 尺度配置。

## 技术路线

整条部署链路固定为：

```text
epoch36 checkpoint
    -> export_onnx.py                 # PyTorch 导出 ONNX，MSDA 展开为 GridSample
    -> onnxsim                        # 固定形状简化，基线与融合共用
    -> 按 scale 编译 MsDeformAttn310B # 自定义融合算子，按需编译
    -> rewrite_onnx_msda.py           # 把每个 MSDA 替换成 MsDeformAttn310B
    -> ATC                            # ONNX -> OM
    -> 加载自定义算子并推理
```

具体做法：

1. **导出走纯 PyTorch。** MSDA 固定展开成 `GridSample`，不必编译 CUDA 扩展。
2. **两条部署路径并存。** 导出后先做 `onnxsim`。基线把简化后的 ONNX 直接 ATC。融合路径再改图，把每个 MSDA 收成一个 `MsDeformAttn310B` 节点，然后 ATC。
3. **融合算子按需编译。** 4-scale 编 `heads=8 / levels=4 / points=4`，每 query 128 个采样点；5-scale 编 `levels=5`，每 query 160 个采样点。4-scale 继续使用原来的 tile 和快速路径，5-scale 单独安装一份 OPP。
4. **官方评测预处理 + 两份静态 OM。** 预处理在图外：保持长宽比，短边缩放到 800，长边不超过 1333；再按图像方向 pad 到固定画布。横图 / 方图用 `1x3x832x1344`，竖图用 `1x3x1344x832`。RGB，`/255`，ImageNet mean/std。pad 在右下角，并用 `mask` 标出 pad 区域。后处理也在图外：sigmoid + topk，再把相对有效区域的 `cxcywh` 还原到原图坐标。

## 硬件与软件

| 项目 | 当前值 |
| --- | --- |
| 设备 | Atlas 200I DK 12G，`npu-smi` 显示 `310B1` |
| SoC | `Ascend310B1` |
| 内存 | 12 GB |
| CANN | `9.2.3` |

当前流程在 **310B1** 上验证。310B1 / 310B4 同属 310B，流程相通，**310B4 也应支持**，尚未上板实测。

## 已支持模型

官方 36 epoch 权重和本仓库配置的对应关系：

| 模型 | 配置 | 权重 | 当前状态 |
| --- | --- | --- | --- |
| DINO-4scale R50 | `config/DINO/DINO_4scale.py` | `checkpoint0033_4scale.pth` | 按官方短边 800 / 最长边 1333 与两份静态 OM 部署，已测速，已测精度 |
| DINO-4scale Swin-L | `config/DINO/DINO_4scale_swin.py` | `checkpoint0029_4scale_swin.pth` | 按官方短边 800 / 最长边 1333 与两份静态 OM 部署，已测速，已测精度 |
| DINO-5scale R50 | `config/DINO/DINO_5scale.py` | `checkpoint0031_5scale.pth` | 按官方短边 800 / 最长边 1333 与两份静态 OM 部署，已测速 |
| DINO-5scale Swin-L | `config/DINO/DINO_5scale_swin.py` | `checkpoint0027_5scale_swin.pth` | 按官方短边 800 / 最长边 1333 与两份静态 OM 部署，已测速 |

官方下载页：

- [Google Drive](https://drive.google.com/drive/folders/1qD5m1NmK0kjE5hh-G17XUX751WsEG-h_)
- [百度网盘](https://pan.baidu.com/s/1St5rvfgfPwpnPuf_Oe6DpQ)，提取码 `DINO`

## 性能

基线为导出 ONNX 后做 `onnxsim`，再 ATC。`F-MSDA` 是在同一份简化 ONNX 上改图，融合为 `MsDeformAttn310B` 后再 ATC。表中时延为横图 `832x1344` 与竖图 `1344x832` 的平均值。官方 AP 为官方权重在 COCO val2017 上的实测值；AP 为百分制，对应 F-MSDA 融合 OM。官方 keep-ratio：短边 800、长边不超过 1333，横图 / 方图 `832x1344`，竖图 `1344x832`，COCO val2017 全集 5000 张。

| 模型 | 基线 (ms) | F-MSDA (ms) | 加速比 | 官方 AP | AP |
| :---: | :---: | :---: | :---: | :---: | :---: |
| R50 4-scale | 10437.9 | **2839.6** | 3.68 | 50.8 | 50.6 |
| Swin-L 4-scale | 11480.0 | **3858.3** | 2.98 | 58.0 | 57.8 |
| R50 5-scale | 53595.8 | **15824.6** | 3.39 | - | - |
| Swin-L 5-scale | 54526.5 | **16807.5** | 3.24 | - | - |

## 环境

板卡性能有限，导出流程推荐在服务器上进行。

导出环境：

```bash
conda create -n dino python=3.10
conda activate dino
pip install -r requirements.txt
```

ATC 和自定义算子编译使用 CANN 9.2.3：

```bash
source /path/to/your/cann-9.2.3/set_env.sh
```

参数说明：

- `/path/to/your/cann-9.2.3/set_env.sh`：CANN 9.2.3 的环境脚本路径。

基线不需要自定义算子。融合路径在当前机器编译一份与本机 CPU 架构匹配的 OPP，供 ATC 和推理共用。

CANN 9.2.3 的 ATC 输出路径不能包含空格。

## 导出 ONNX

横图 / 方图和竖图各导出一份。下面以横图为例，竖图把 `--height/--width` 换成 `1344` 和 `832`。

```bash
conda activate dino
cd DINO

python scripts/export_onnx.py \
  --config /path/to/your/config \
  --checkpoint /path/to/your/checkpoint \
  --output /path/to/your/model.onnx \
  --height 832 --width 1344 --opset 16 --device cpu
```

参数说明：

- `--config`：模型配置文件。
- `--checkpoint`：模型权重 pth 文件。
- `--output`：输出的 ONNX 模型路径。
- `--height`：固定输入高度。横图 / 方图为 832，竖图为 1344。
- `--width`：固定输入宽度。横图 / 方图为 1344，竖图为 832。
- `--opset`：ONNX opset，需 `>=16` 以支持 `GridSample`。
- `--device`：导出设备，`cpu` 或 `cuda`。

Swin-L 会在导出时自动关闭 `use_checkpoint`。配置和权重按上表替换即可。

约定：

- 输入名 `images`，shape `[1, 3, H, W]`
- 输入名 `mask`，shape `[1, H, W]`，pad 为 1，有效区域为 0
- 输出 `pred_logits`、`pred_boxes`
- 4-scale / 5-scale 的 query 数都是 900

## 简化 ONNX

两条部署路径都先对导出图做 `onnxsim`。下面以横图为例，竖图把 shape 换成 `1344` 和 `832`。

```bash
conda activate dino
python -m onnxsim /path/to/your/model.onnx /path/to/your/model_sim.onnx \
  --overwrite-input-shape "images:1,3,832,1344" "mask:1,832,1344"
```

参数说明：

- 第一个路径：导出的原始 ONNX 模型。
- 第二个路径：简化后的 ONNX 模型。后续基线 ATC 和融合改图都用这份文件。
- `--overwrite-input-shape`：固定 `images` 和 `mask` 的输入 shape。横图为 `images:1,3,832,1344` 与 `mask:1,832,1344`，竖图为 `images:1,3,1344,832` 与 `mask:1,1344,832`。

## 编译融合算子 `MsDeformAttn310B`

源码在 `ascend_ops/MsDeformAttn310B/`。`build.sh` 默认编译 4-scale。5-scale 需要显式指定 level 数，并装到另一份目录。基线跳过本节。

```bash
source /path/to/your/cann-9.2.3/set_env.sh
cd ascend_ops/MsDeformAttn310B
INSTALL_ROOT=/path/to/your/custom_opp bash build.sh
```

参数说明：

- `INSTALL_ROOT`：自定义算子 OPP 的安装目录。
- `MSDA_NUM_LEVELS`：MSDA 的 scale 数，默认 4；5-scale 设为 5。4-scale 和 5-scale 需要分别安装。

5-scale：

```bash
source /path/to/your/cann-9.2.3/set_env.sh
cd ascend_ops/MsDeformAttn310B
MSDA_NUM_LEVELS=5 INSTALL_ROOT=/path/to/your/custom_opp_l5 bash build.sh
```

编译完成后设置：

```bash
export ASCEND_CUSTOM_OPP_PATH=/path/to/your/custom_opp/vendors/customize
export LD_LIBRARY_PATH=${ASCEND_CUSTOM_OPP_PATH}/op_api/lib:${LD_LIBRARY_PATH}
```

参数说明：

- `ASCEND_CUSTOM_OPP_PATH`：已安装 OPP 的 `vendors/customize` 目录。
- `LD_LIBRARY_PATH`：把 OPP 的 `op_api/lib` 加进动态库搜索路径。

## 改图：GridSample MSDA -> MsDeformAttn310B

```bash
python ascend_ops/MsDeformAttn310B/scripts/rewrite_onnx_msda.py \
  --src /path/to/your/model_sim.onnx \
  --dst /path/to/your/model_sim_msda310b.onnx \
  --height 832 --width 1344 --num-levels 4
```

参数说明：

- `--src`：简化后的 ONNX 模型。
- `--dst`：改图后的 ONNX 模型，其中 MSDA 已替换为 `MsDeformAttn310B`。
- `--height`：导出时的固定输入高度。
- `--width`：导出时的固定输入宽度。
- `--num-levels`：MSDA 的 scale 数，4-scale 为 4，5-scale 为 5。

改图成功后，自定义算子节点数应等于原图中的 MSDA 个数，当前四个已部署模型都是 12。对应的 MSDA `GridSample` 应被替换掉。

## ATC 转 OM

转融合模型前必须先设置与该 scale 匹配的 `ASCEND_CUSTOM_OPP_PATH`。横图、竖图各转一份。

```bash
source /path/to/your/cann-9.2.3/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=/path/to/your/custom_opp/vendors/customize
export LD_LIBRARY_PATH=${ASCEND_CUSTOM_OPP_PATH}/op_api/lib:${LD_LIBRARY_PATH}

atc --model=/path/to/your/model_sim_msda310b.onnx \
  --framework=5 \
  --output=/path/to/your/model \
  --soc_version=Ascend310B1 \
  --input_format=ND \
  --input_shape="images:1,3,832,1344;mask:1,832,1344" \
  --precision_mode=force_fp16 \
  --host_env_os=linux \
  --host_env_cpu=aarch64
```

参数说明：

- `--model`：待转换的 ONNX 模型。融合路径用改图后的简化 ONNX，基线用简化后的 ONNX。
- `--framework`：`5` 表示 ONNX 模型。
- `--output`：输出的 OM 模型路径，不要带 `.om` 后缀。
- `--soc_version`：处理器型号，当前为 `Ascend310B1`。
- `--input_format`：输入格式，当前为 `ND`。
- `--input_shape`：输入数据的 shape。横图为 `images:1,3,832,1344;mask:1,832,1344`，竖图为 `images:1,3,1344,832;mask:1,1344,832`。
- `--precision_mode`：精度模式，当前为 `force_fp16`。
- `--host_env_os`：目标运行系统，当前为 `linux`。
- `--host_env_cpu`：目标 CPU 架构，当前为 `aarch64`。

基线展开图时，可以跳过融合算子编译和改图，对简化后的 ONNX 做同样的 ATC。

## 推理

先装同一套 CANN 9.2.3。融合路径还要先编译安装对应 scale 的 OPP，再设置 `ASCEND_CUSTOM_OPP_PATH`。基线不用装自定义算子。

可用 `ais_bench` 做功能和耗时检查。OM 现在有两路输入，`images` 和 `mask`：

```bash
source /path/to/your/cann-9.2.3/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=/path/to/your/custom_opp/vendors/customize
export LD_LIBRARY_PATH=${ASCEND_CUSTOM_OPP_PATH}/op_api/lib:${LD_LIBRARY_PATH}

python3 -m ais_bench \
  --model /path/to/your/model.om \
  --warmup_count 3 --loop 10
```

参数说明：

- `--model`：待测的 OM 模型。
- `--warmup_count`：预热次数，当前为 3。
- `--loop`：正式计时循环次数，当前为 10。

COCO val2017 精度用脚本 `scripts/eval_coco_om.py`。预处理为官方 keep-ratio：短边 800、长边不超过 1333，再按方向 pad 到对应静态画布：

```bash
source /path/to/your/cann-9.2.3/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=/path/to/your/custom_opp/vendors/customize
export LD_LIBRARY_PATH=${ASCEND_CUSTOM_OPP_PATH}/op_api/lib:${LD_LIBRARY_PATH}

python3 scripts/eval_coco_om.py \
  --model_landscape /path/to/your/model_landscape.om \
  --model_portrait /path/to/your/model_portrait.om \
  --coco_path /path/to/your/COCODIR \
  --out_json /path/to/your/detections.json
```

参数说明：

- `--model_landscape`：横图 / 方图 OM，输入 `832x1344`。
- `--model_portrait`：竖图 OM，输入 `1344x832`。
- `--coco_path`：COCO 数据集根目录，需包含 `images/val2017` 和 `annotations/instances_val2017.json`。
- `--out_json`：输出的检测结果 json。

测速前确认当前 shell 只加载了 CANN 9.2.3。若机器上还装了其他 CANN，先清掉旧的 `ASCEND_HOME_PATH`、`LD_LIBRARY_PATH` 和 `ASCEND_CUSTOM_OPP_PATH`，再重新 `source` 9.2.3 的 `set_env.sh`。

## 目录

```text
DINO/
├── config/DINO/                 # 4scale / 5scale / Swin / ConvNeXt 配置
├── models/                      # 检测模型与 PyTorch MSDA
├── scripts/
│   ├── export_onnx.py
│   └── eval_coco_om.py          # OM 的 COCO 精度
├── ascend_ops/MsDeformAttn310B/ # 310B 融合算子，按 levels/heads/points 编译
├── main.py                      # 仅保留 build_model_main
├── requirements.txt
└── LICENSE
```

## 来源与许可

- 检测模型与原始训练代码来自 [IDEA-Research/DINO](https://github.com/IDEA-Research/DINO)
- 论文：[DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection](https://arxiv.org/abs/2203.03605)
- 原项目许可证：Apache License 2.0，见 [LICENSE](LICENSE)
