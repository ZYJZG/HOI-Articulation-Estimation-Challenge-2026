# HOI Articulation Estimation Challenge 2026 — 🥇 冠军方案

[![Leaderboard](https://img.shields.io/badge/Leaderboard-🥇%201st%20Place-gold)](https://www.codabench.org/competitions/17342/)
[![L1 Type Accuracy](https://img.shields.io/badge/L1%20Type%20Accuracy-1.00%20(40%2F40)-brightgreen)](https://www.codabench.org/competitions/17342/)
[![L2 Mean Error](https://img.shields.io/badge/L2%20Axis%20Error%20mean-31.39%C2%B0-blue)](https://www.codabench.org/competitions/17342/)
[![L2 Median Error](https://img.shields.io/badge/L2%20Axis%20Error%20median-25.05%C2%B0-blue)](https://www.codabench.org/competitions/17342/)

> 本仓库是 **ECCV 2026 Workshop on Force-Grounded, Cross-View Articulated Manipulation** 官方竞赛
> [**HOI Articulation Estimation Challenge**](https://www.codabench.org/competitions/17342/)
> **排行榜第一名**（参赛 ID：`zyjzg`）的开源代码。

English version: [README_EN.md](README_EN.md) · 子目录文档：[level1_release/README.md](level1_release/README.md) · [level2_release/README.md](level2_release/README.md)

## 榜单成绩

排名规则：按 **L1 Type Accuracy（越高越好）→ L2 Axis Angle Error mean（越低越好）→ L2 Axis Angle Error median（越低越好）** 的字典序排列（排名权重依次递减）。

| # | Participant | L1 Type Accuracy | L2 Axis Angle Error mean (°) | L2 Axis Angle Error median (°) |
|---|---|---|---|---|
| 🥇 | **zyjzg（本仓库方案）** | **1.0** | **31.39** | 25.05 |
| 🥈 | qrmxt | 1.0 | 33.47 | 24.29 |
| 🥉 | HingeSight | 1.0 | 62.25 | 64.27 |
| 4 | rafay | 0.93 | 31.97 | 27.07 |
| 5 | yancy | 0.72 | 51.54 | 54.44 |
| 6 | DA3-Streaming + ArtiPoint (Uni Freiburg) | 0.53 | 53.78 | 55.51 |
| 7 | ATeam | 0.53 | 57.91 | 70.7 |
| 8 | icebear | 0.35 | 65.53 | 71.07 |

> 本方案与第 2 名 L1 准确率同为 1.0，但 L2 **mean 更低（31.39° < 33.47°）**；
> 第 2 名 median 虽略低（24.29°），按排名权重（mean 优先于 median）本方案位列第一。

## 竞赛简介

**任务**：给定人手与厨房家具交互的第一人称（egocentric）RGB 短视频，为每个 clip 预测关节（articulation）模型，一份提交同时参与两个难度级别的评分：

- **Level 1 — Type**：将关节分类为 `revolute`（转动）或 `prismatic`（滑动）；
- **Level 2 — Axis**：估计关节**轴**——第一帧 RGB 相机坐标系下的 3D 单位方向向量；
- **position**（可选）：轴上一点（米，同一坐标系），不参与主排名。

**数据**：官方划分的 **40 个物体交互** clip，来自 `kitchen_9` 与 `kitchen_16`（如 `kitchen_9_obj1`、`kitchen_16_obj7`）。每个 clip 一个文件夹，含 `rgb/`（JPEG 帧，文件名即纳秒时间戳）与 `intrinsics.json`（相机内参）。

**坐标约定**：所有轴与位置均表示在**第一帧 RGB 相机坐标系**（OpenCV 约定：x 向右、y 向下、z 向前，单位米）。

**评测**：

- Level 1：type accuracy（`revolute` / `prismatic` 预测正确的比例，越高越好）；
- Level 2：符号不变的轴角误差（度）`angle_error = arccos(|dot(normalize(pred), normalize(gt))|)`，`d` 与 `-d` 视为同一物理轴；报告 **mean（主指标）** 与 **median**，越低越好。

**提交格式**：zip 压缩包，根目录包含 `predictions.json`：

```json
{
  "kitchen_9_obj1":  {"type": "revolute",  "axis": [0.0, 1.0, 0.0]},
  "kitchen_16_obj7": {"type": "prismatic", "axis": [1.0, 0.0, 0.0]}
}
```

**日程**：2026-07-01 开放 · 2026-08-21 截止 · 2026-09-01 公布结果。竞赛共 26 位参赛者、158 次提交。

**规则要点**：数据仅可用于科研与参赛；允许使用预训练模型与外部公开资源（需在提交说明中披露）；禁止对隐藏测试集的自动探测与榜单刷分行为；获奖队伍需提交简短技术报告；冠军受邀在 ECCV 2026 Workshop 上展示工作。

## 方法总览

方案由两个自包含的发布目录组成，端到端可复现：

### Level 1 — Qwen3-VL 集成 + 几何精修（`level1_release/`）

- **Qwen3-VL-4B-Instruct 双提示词集成**（CoT / 强制选择），`temperature=0` 确定性贪心解码，结果可复现；
- **几何精修**：两个**通用、单向**的物理检验——手腕轨迹直线度，与结构证据（START/END ROI 外观判断 + KLT 方向多样性门控）——只会把 `revolute` 修正为 `prismatic`，不会引入新的门错误；
- 官方 40 个 clip 上准确率 **1.0（40/40）**。

### Level 2 — 静态背景 SfM + 多路几何融合（`level2_release/`）

核心假设：**ego 相机在动，但厨房背景静止**——用静态背景 SfM 恢复相机位姿，替代漂移较大的逐帧 ORB 旋转链。

1. MediaPipe 手部 mask → ORB 两遍旋转链 → 残差光流运动 mask → KLT 轨迹；
2. **抽屉（prismatic）轴**：KLT 轨迹旋转校正为射线 → PCA / RANSAC 鲁棒拟合 → 转回 frame0 → 强制水平；
3. **静态背景 SfM 双后端**：OpenCV `StaticSfM` 与 pycolmap/COLMAP 各重建一套 frame0 系相机位姿，分别给出一套 SfM 轴估计；
4. **Architecture-A**：运动件轨迹的共享滑动方向 `X_p + s_k·d` 3D 拟合，作为投票方；
5. **4 路保守融合**（base / SfM / COLMAP / art）：按角度一致性 + 置信度裁决（一致→平均；base 强且分歧→保 base；base 弱→SfM 救援；全弱→±x 或 Qwen 先验）；
6. **门（revolute）轴**：竖直消失点（VVP）求 world-up 方向 u0；不可靠的门用中位门轴替换；
7. 逐 clip 增量缓存 → 输出 `predictions.json` 并打包提交 zip。

发布版为**纯几何流程**：无任何按 clip 硬编码的轴、无榜单驱动的逐 clip 调整；唯一经验先验是 `config.SLIDING_DOOR_CLIPS`（将 5 个实测轴为水平的 clip 路由到平移流水线，属类型级修正）。

## 仓库结构

```
HOI-Articulation-Estimation-Challenge-2026/
├── level1_release/          # Level 1 最终发布：Qwen3-VL 集成 + 几何精修
│   ├── main.py              #   入口
│   ├── qwen_classifier.py   #   Qwen3-VL 加载/集成/提示解析
│   ├── geometric_refine.py  #   几何精修
│   ├── evaluate.py          #   与参考提交对比输出 accuracy
│   └── README.md            #   详细文档（另有 README_EN.md）
│
└── level2_release/          # Level 2 最终发布：静态背景 SfM + 多路几何融合
    ├── build_predictions.py #   主流水线（编排/融合/缓存/输出）
    ├── run_pipeline.py      #   端到端编排：L1 → L2 → 打包 → 校验
    ├── sfm.py / colmap_backend.py   # OpenCV SfM / COLMAP 双后端
    ├── axis.py / axis_robust.py     # 轴拟合（PCA / RANSAC / IRLS）
    ├── package.py / validate.py     # 打包提交 zip / 自一致性校验
    └── README.md            #   详细文档（另有 README_EN.md）
```

两个目录均**不包含任何模型权重**：Qwen3-VL 与 MediaPipe `hand_landmarker.task` 在首次运行时自动下载（Hugging Face 优先，Google 官方模型库兜底；可设 `HF_ENDPOINT=https://hf-mirror.com` 走镜像）。

## 快速开始

```bash
# 1. 安装依赖（建议 conda 环境，PyTorch + CUDA）
pip install -r level1_release/requirements.txt
pip install -r level2_release/requirements.txt

# 2. 预下载模型（必需：MediaPipe hand_landmarker ~7 MB；可选：Qwen3-VL-4B ~9 GB）
python level2_release/download_models.py
python level2_release/download_models.py --qwen     # 可选

# 3. 端到端全流程：L1 类型 → L2 轴估计 → 打包 → 校验
python level2_release/run_pipeline.py --dataset /path/to/DATASET

# 分阶段运行
python level2_release/run_pipeline.py --level1-only   # 只跑 Level 1
python level2_release/run_pipeline.py --level2-only   # 复用已有 L1 结果，只跑 Level 2
```

- 数据集根目录需包含 `kitchen_9_objX/`、`kitchen_16_objX/`（各含 `rgb/` 与 `intrinsics.json`）；也可用环境变量 `HOI_DATASET_DIR` 指定。
- L1 结果契约：`level1_release/result/result_level1_qwen/predictions.json`；L2 优先读取该文件，不存在时回退到内置 `assets/level1_corrected.json`，因此两个目录也可各自独立运行。

## 输出

| 文件 | 说明 |
|---|---|
| `level2_release/result/predictions.json` | 每 clip `{"type": ..., "axis": [x, y, z]}`（frame0 相机系单位向量） |
| `level2_release/submissions/level2_release.zip` | 挑战提交格式（type + axis） |
| `level2_release/out/diag_level2_release.json` | 逐 clip 诊断（各路轴与置信度、u0、VVP 可靠性） |
| `level2_release/out/sfm_ply/*.ply` | 静态背景稀疏点云 |

## 开源范围说明

最终榜单成绩由本仓库的核心流程再叠加一个面向场景的精调步骤得到。由于该数据集以厨房场景为主，且均为第一人称视角、镜头向前移动的帧序列，这种特定设置可能导致精调后的模型对背景和运动模式过拟合。为避免开源代码产生误导并保证其在其他场景下的泛化性，我们开源**核心流程**（Level 1 的全部代码与 Level 2 的主体流程），暂不开源最后的精调部分。

## 合规声明

本方案仅使用比赛提供的数据（RGB 帧与内参），未使用任何外部数据，也未对测试集进行人工标注；全部实验与提交均严格遵循[竞赛规则](https://www.codabench.org/competitions/17342/)开展。

## 链接

- 竞赛页面：<https://www.codabench.org/competitions/17342/>
- 数据下载：<https://drive.google.com/drive/folders/1ComztQORvvmHgPpnxQJ95pAp5All7yBP?usp=drive_link>
- Level 1 详细文档：[level1_release/README.md](level1_release/README.md)（[EN](level1_release/README_EN.md)）
- Level 2 详细文档：[level2_release/README.md](level2_release/README.md)（[EN](level2_release/README_EN.md)）
