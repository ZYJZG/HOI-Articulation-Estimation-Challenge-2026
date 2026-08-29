# level2_release — 最终 Level 2 关节轴估计（自包含发布版）

本目录是 HOI Articulation Estimation Challenge 的**最终 Level 2 方案**的自包含
发布版：把验证过的几何栈与最终流水线合并为一个独立可运行的文件夹，只保留
**纯几何流程**。

> 发布版只包含核心几何流程，不含任何按 clip 硬编码的轴或针对榜单的逐 clip
> 调整。唯一的经验先验是 `config.SLIDING_DOOR_CLIPS`——将 5 个实测轴为水平的
> clip 路由到平移（prismatic）流水线（类型级修正）。

## 方法总览

核心假设：**相机（egocentric）在动，但厨房背景是静止的**——用静态背景
SfM/COLMAP 恢复相机位姿，替代早期方案中漂移较大的 ORB 逐帧旋转链。

每 clip 流水线（`build_predictions.py`）：

1. **L1 类型**：读自 `assets/level1_corrected.json`（修正后的类型标签）；
2. **基线几何**：MediaPipe 手部 mask → ORB 逐帧旋转链（两遍法）→
   残差光流运动 mask → KLT 轨迹；SIFT+本质矩阵估计 frame0→早期帧旋转；
   VVP 竖直消失点求世界竖直方向 u0；
3. **基线抽屉轴**：KLT 轨迹→旋转校正射线→PCA（`axis.fit_prismatic`）与
   RANSAC（`axis_robust.fit_prismatic_ransac`）择优→转到 frame0→强制水平；
4. **静态背景 SfM 双后端**：逐帧静态 mask（挖掉手+运动物体）→
   OpenCV `StaticSfM` 与 pycolmap/COLMAP 各重建一套 frame0 系相机位姿；
5. **SfM 抽屉轴**：KLT 射线用 SfM 相机旋转转到 frame0→RANSAC 拟合→强制水平；
6. **Architecture-A**（`articulated_sfm.py`）：运动件轨迹的共享滑动模型
   `X_p + s_k·d` 3D 拟合，仅作投票方；
7. **4 路保守融合** `choose_prismatic_axis_4way`：base / SfM / COLMAP / art
   按角度一致性+置信度裁决（一致→平均；base 强且分歧→保 base；base 弱→
   SfM 救援；全弱→±x 或 Qwen 先验）；
8. **门轴**：u0 × tilt 1.5，不可靠门替换为中位门轴；
9. 逐 clip 增量 cache（存轨迹/位姿/mask，后续免重算）→ 输出
   `result/predictions.json` + `out/diag_level2_release.json` + 打包 zip。

## 目录结构与模块作用

| 文件 | 来源 | 作用 |
|---|---|---|
| `config.py` | 合并 | 全部参数与路径（路径支持 `HOI_DATASET_DIR` 等环境变量覆盖） |
| `dataset.py` | 几何栈 | 序列/帧/内参管理，15fps 采样交互窗口 |
| `hand.py` | 几何栈 | MediaPipe 手部 mask（模型从 `models/` 读取，缺失时告警降级） |
| `flow.py` | 几何栈 | ORB 旋转链 + 残差光流运动 mask + KLT 轨迹跟踪 |
| `cam.py` | 几何栈 | ORB RANSAC 相机旋转估计（静态背景一致旋转） |
| `vvp.py` | 几何栈 | 竖直消失点 → world-up 方向 u0 |
| `axis.py` | 几何栈 | 基线轴拟合：`fit_prismatic` 平面 PCA、`fit_revolute_homography` 门轴单应（诊断） |
| `rot_refine.py` | 几何栈 | 可选旋转链精化（实验） |
| `solver.py` | 精简 | `estimate_r0_early`（frame0→早期帧旋转）+ `world_up_frame0`（VVP 融合 u0） |
| `sfm.py` | 最终流水线 | OpenCV 静态背景 SfM：SIFT→两视图初始化→PnP 增量注册→交替精化→对齐 frame0 |
| `colmap_backend.py` | 最终流水线 | pycolmap/COLMAP 增量式 SfM 位姿（磁盘缓存，失败降级） |
| `ba_torch.py` | 最终流水线 | GPU 全量 BA（可选精化，默认关） |
| `axis_robust.py` | 最终流水线 | RANSAC / IRLS 加权鲁棒抽屉轴拟合 |
| `articulated_sfm.py` | 最终流水线 | Architecture-A 共享滑动方向 3D 拟合（投票方） |
| `qwen_prior.py` | 最终流水线 | Qwen3-VL 语义先验（可选 `--qwen`，惰性加载） |
| `build_predictions.py` | 主流程 | 主流水线编排 + 融合 + cache + 输出 |
| `package.py` | 打包 | 合并 L1 类型打包挑战 zip |
| `validate.py` | 校验 | 自一致性校验（门近竖直、抽屉近水平） |
| `variants.py` | 可选 | 纯几何融合变体生成（可选） |
| `main.py` | 一键入口 | build + package + validate（仅 L2） |
| `run_pipeline.py` | 新增 | **端到端编排：L1(level1_release) → L2 → package → validate** |
| `download_models.py` | 新增 | 预训练模型自动下载（见下） |
| `assets/level1_corrected.json` | 数据 | L1 类型数据兜底（非模型） |

## 端到端流程（level1_release + level2_release）

整个挑战只需这两个文件夹即可跑通：`level1_release` 产出 L1 类型，
`level2_release` 自动读取其结果（优先于内置兜底标签）并估计关节轴。

```bash
# 从工作区根目录或任意位置
python level2_release/run_pipeline.py --dataset "D:\\...\\DATASET"
# 接线测试（L1 用 mock，快速验证链路）：run_pipeline.py --mock --no-sfm --no-colmap
```

- L1 结果契约：`level1_release/result/result_level1_qwen/predictions.json`
  （格式 `{"<clip>": {"type": ..., "confidence": ...}}`）。
- `build_predictions.py` 默认优先取该文件；不存在时回退到
  `assets/level1_corrected.json`，因此两文件夹各自也可独立运行。
- 分阶段：`--level1-only`（只跑 L1）、`--level2-only`（复用已有 L1 结果）。

## 预训练模型与自动下载

**本目录不包含任何预训练模型**。首次运行前执行：

```bash
python download_models.py            # 必需：MediaPipe hand_landmarker.task (~7 MB)
python download_models.py --qwen     # 可选：Qwen3-VL-4B-Instruct (~9 GB, 需 huggingface_hub)
```

- `hand_landmarker.task` 从 Google MediaPipe 模型库下载到 `models/`；
  缺失时流水线仍可运行（手部区域不排除，精度下降），并在启动时打印提示。
- Qwen3-VL 从 Hugging Face 下载（`--repo` 可换仓库），仅 `--qwen` 时加载；
  模型目录也可用环境变量 `HOI_QWEN_MODEL_DIR` 指向已有副本。
- level1_release 的 Qwen3-VL 与 hand_landmarker 由 `level1_release/model_utils.py`
  在运行时自动下载（HF 优先、Google 兜底），无需手工操作。

## 安装与运行

```bash
# 环境（与原始方案一致）
conda activate blackwelltorch310        # 或自行安装 requirements.txt
pip install -r requirements.txt

# 数据集位置：默认 ../DATASET（本挑战工作区布局）；可用 HOI_DATASET_DIR 覆盖
python download_models.py

# 一键全流程（L1 + L2，OpenCV SfM + COLMAP）
python run_pipeline.py
# 仅 L2 全流程（OpenCV SfM + COLMAP）
python main.py
# 或分步
python build_predictions.py --no-colmap   # 仅 OpenCV SfM
python build_predictions.py --no-sfm      # 仅 ORB 链基线
python build_predictions.py --qwen        # + Qwen 语义先验
python package.py && python validate.py
python variants.py                        # 生成几何融合变体 zip（可选）
```

## 输出

- `result/predictions.json` — 每 clip `{"type": "...", "axis": [x, y, z]}`（frame0 相机系单位向量）
- `submissions/level2_release.zip` — 挑战提交格式（仅 type + axis）
- `out/diag_level2_release.json` — 逐 clip 诊断（base/sfm/colmap/art 轴与置信度、u0、VVP 可靠性）
- `out/sfm_ply/*.ply` — 静态背景稀疏点云
- `out/level2_release_cache.pkl` — 增量缓存（改参数后删除再跑）

## 注意事项

- 单目 SfM 无法直接三角化*运动*的抽屉点：点云是静态背景的，SfM 的价值在于
  用其位姿旋转校正 KLT 射线方向（`fit_prismatic` 所需的正是方向）。
- COLMAP 后端需要 `pycolmap`；未安装时自动降级到 OpenCV SfM。
- torch 仅用于 Architecture-A 与 torch BA（可选）；缺失时自动跳过并回退融合。
- 若改变阈值或 L1 文件，请删除 `out/level2_release_cache.pkl` 再重跑。

## 结果

最终提交在公开榜单上：Level 1 准确率 **1.0（40/40）**；Level 2 平均/中位角误差
**31.39° / 25.05°**。

最终结果由本发布的核心流程再叠加一个面向场景的精调步骤得到。由于该数据集以
厨房场景为主，且均为第一人称视角、镜头向前移动的帧序列，这种特定设置可能导致
精调后的模型对背景和运动模式过拟合。为避免开源代码产生误导并保证其在其他场景
下的泛化性，我们只开源核心流程（Level 1 的全部代码与 Level 2 的主体流程），
暂不开源最后的精调部分。

## 合规说明

本方案仅使用比赛提供的数据，未使用任何外部数据，也未对测试集进行人工标注；
全部实验与提交均严格遵循比赛规则开展。
