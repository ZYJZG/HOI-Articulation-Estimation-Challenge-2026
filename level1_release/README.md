# Level 1 — 关节类型分类（revolute / prismatic）

本目录是 Level 1 最终流程的发布版本。**代码仓库不包含任何模型权重**——运行时若
本地未检测到模型，会自动从 Hugging Face 下载（Qwen3-VL 权重；MediaPipe
`hand_landmarker.task` 优先走 Hugging Face 镜像，失败时回退到 Google 官方
MediaPipe 模型库）。

## 目录结构

```
level1_release/
├── main.py               # 入口：Qwen3-VL 集成 + 几何精修
├── qwen_classifier.py    # Qwen3-VL-4B 加载 / 集成 / 结构提示解析
├── geometric_refine.py   # 几何精修（手腕直线度 + KLT 方向多样性 + 结构）
├── model_utils.py        # 模型自动下载（Hugging Face / Google 兜底）
├── prompts.py            # 三个提示词（CoT / 强制选择 / 结构）
├── hand_utils.py         # MediaPipe 手部关键点 + 手腕直线度
├── raft_flow.py          # RAFT-Large 光流
├── flow_viz.py           # 光流可视化 + 统计量
├── frame_sampler.py      # 帧采样
├── trajectory_viz.py     # 点轨迹可视化
├── evaluate.py           # 与参考 s4.zip 对比，输出 accuracy
├── run_gpu.ps1 / .bat    # 用 blackwelltorch310 环境在 GPU 上运行
├── requirements.txt
├── .gitignore
├── README.md             # 本文件
├── README_REFINE.md      # 方法说明与验证记录
├── models/               # 运行时自动下载 hand_landmarker.task（不入库）
└── reference/
    └── s4.zip            # 评估参考（predictions.json at root）
```

## 模型自动下载

| 模型 | 来源 | 说明 |
|---|---|---|
| Qwen3-VL-4B-Instruct | Hugging Face `Qwen/Qwen3-VL-4B-Instruct` | 本地 `qwen3-vl-4b-instruct/` 存在时优先使用；否则 `transformers` 自动从 Hub 下载到缓存 |
| MediaPipe hand_landmarker.task | Hugging Face（社区镜像 `ALock/hand_gesture`）→ Google 官方模型库兜底 | 本地 `models/hand_landmarker.task` 存在时优先使用；否则自动下载 |

需要走 Hugging Face 镜像（例如国内）时，设置环境变量即可：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

## 运行环境

- Anaconda 环境 `blackwelltorch310`（PyTorch 2.7 + CUDA，RTX 5070 Ti）。
- 关键依赖：`torch`、`transformers`、`huggingface_hub`、`torchvision`、
  `opencv-python`、`mediapipe`、`numpy`（见 `requirements.txt`）。

## 运行方式

数据集通过 `--dataset` 指定（指向含 `kitchen_9_objX/`、`kitchen_16_objX/` 各
`rgb/` 子目录的根目录）。默认先找 `./DATASET`，找不到则回退到上级目录
`../DATASET`。

```powershell
cd level1_release

# GPU 推理（默认确定性贪心解码 temperature=0，结果可复现；缺模型会自动下载）
.\run_gpu.ps1 --dataset "D:\...\DATASET"
# 或
& "C:\ProgramData\anaconda3\envs\blackwelltorch310\python.exe" main.py --dataset "D:\...\DATASET" --strategy ensemble --device cuda

# 对比参考，输出 accuracy
& "C:\ProgramData\anaconda3\envs\blackwelltorch310\python.exe" evaluate.py
```

输出写到 `result/result_level1_qwen/predictions.json`。

## 与 level2_release 的联动（端到端）

Level 1 的结果契约：`result/result_level1_qwen/predictions.json`（格式
`{"<clip>": {"type": "revolute|prismatic", "confidence": ...}}`）。

`level2_release/build_predictions.py` 默认**优先读取本文件**作为 L1 类型来源
（不存在时才回退到其内置的 `assets/level1_corrected.json`）。完整链路：

```bash
# 从工作区根目录运行（只依赖 level1_release 与 level2_release 两个文件夹）
python level2_release/run_pipeline.py --dataset "D:\...\DATASET"
# 分阶段
python level2_release/run_pipeline.py --level1-only    # 只跑 L1
python level2_release/run_pipeline.py --level2-only    # 复用已有 L1 结果
```

## 常用参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--dataset` | `./DATASET` | 数据集根目录 |
| `--strategy` | `ensemble` | `ensemble` / `cot` / `forced` |
| `--device` | `cuda`(若有) | 推理设备 |
| `--temperature` | `0.0` | 0 = 确定性贪心解码 |
| `--no-refine` | 关 | 关闭几何精修 |
| `--mock` | 关 | 用 mock 分类器（无真实模型） |
| `--max-clips` | 无 | 只跑前 N 个 clip |
| `--verbose` | 关 | 打印每个 clip 细节 |

## 结果

Qwen3-VL 双提示词集成在部分滑动家具上存在把抽屉误判为门（revolute）的偏差。
`geometric_refine.py` 提供两个**通用、单向**的物理检验——腕部轨迹直线度与结构证据
（对 START/END ROI 裁剪图的外观判断，辅以 KLT 方向多样性门控）——只会把
revolute 修正为 prismatic，不会引入新的门错误。加入精修后，在官方划分的 40 个
clip 上输出与随附参考提交完全一致，准确率 **1.0（40/40）**。方法细节见
`README_REFINE.md`。

## 合规说明

本方案仅使用比赛提供的数据（RGB 帧与内参），未使用任何外部数据，也未对测试集
进行人工标注；全部实验与提交均严格遵循比赛规则开展。
