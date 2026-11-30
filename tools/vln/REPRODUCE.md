# AUV 视觉语言导航（VLN）复现说明

本文档记录从 **Stonefish 仿真采数据** → **转 LeRobot 数据集** → **远程微调 GR00T/U0** →
**评估/部署测试** 的完整流程，包含实际使用的命令、参数、代码改动和已知问题。

> 目标：在浅海沙地场景里，让 GIRONA500 AUV 根据一句语言指令（颜色/型号/相对方位）
> 找到并驶向指定水雷。

---

## 0. 总览

```
Stonefish 仿真 (shallow_sea.scn)
        │  vln_record.py：A* 规划、航点跟踪、10 Hz 录制
        ▼
raw_*        pkl + ego.jpg + fls.png（每集一个目录）
        │  vln_convert_mine.py / regen_target_pose6.py
        ▼
LeRobot v2.1 数据集（parquet + 2 路 mp4 + meta）
        │  上传到远程 GPU
        ▼
u0model (GR00T N1.5 fork) 微调
   ├─ 14 维目标头：12 bin 航向 + 距离 + 可见性
   └─ 6 维目标头：目标航点相对位姿 [dx,dy,dz,roll,pitch,yaw]
        ▼
eval_target_*.py  /  vln_policy_client.py + SSH 隧道（闭环部署）
```

数据、模型、脚本的落盘位置：

| 内容 | 路径 |
| --- | --- |
| 原始采集数据 | `/media/tyx/UBUNTU 22_0/vln_dataset/raw_{100,300,turn}` |
| LeRobot 数据集 | `/media/tyx/UBUNTU 22_0/vln_dataset/lerobot_mine_*`、`lerobot_pose6_*` |
| 远程代码 | `/root/gpufree-data/u0model` |
| 远程数据集 | `/root/gpufree-data/vln_dataset/` |
| 基座模型 | `/root/gpufree-data/models/GR00T-N1.5-3B` |
| 训练输出 | `/root/gpufree-data/models/finetuned_mine_vis`、`finetuned_pose6` |
| 本地脚本 | `tools/vln/`（本目录） |

---

## 1. 环境准备

### 1.1 本地（仿真 + 数据采集）

- Ubuntu 22.04，ROS 2 Humble，Stonefish（源码在仓库 `stonefish_ros2/`）
- 工作区：`/home/tyx/ros2_ws`
- 编译：

```bash
cd /home/tyx/ros2_ws
colcon build --symlink-install
source /opt/ros/humble/setup.bash
source install/setup.bash
```

### 1.2 本地 Python 环境（重要）

系统 Python 的 cv2 依赖 numpy 1.21，而 `~/.local` 里有 numpy 2.x，会冲突。
所有转换/校验脚本都用：

```bash
PYTHONNOUSERSITE=1 PYTHONPATH=/home/tyx/vln_libs /usr/bin/python3 <script>
```

- `PYTHONNOUSERSITE=1`：忽略 `~/.local` 的新版 numpy
- `PYTHONPATH=/home/tyx/vln_libs`：提供 pyarrow / pandas / imageio-ffmpeg

### 1.3 远程 GPU（训练）

- Ubuntu 22.04，RTX 4090 24 GB
- conda 环境：`/opt/conda/envs/gr00t`（torch 2.5.1+cu124、transformers 4.51.3、
  flash-attn 2.8.3）
- 代码：`/root/gpufree-data/u0model`
- 基座模型：`/root/gpufree-data/models/GR00T-N1.5-3B`

SSH 连接（密码请通过环境变量传入，**不要写进任何文件**）：

```bash
export SSH_HOST=183.147.142.40
export SSH_PORT=<端口>
read -s SSH_PASS          # 交互输入，不落盘
sshpass -p "$SSH_PASS" ssh -p "$SSH_PORT" root@"$SSH_HOST"
```

---

## 2. 数据采集

### 2.1 场景

- 场景文件：`sim_data/underwater_test/shallow_sea.scn`
- 包含 `auv_hybrid.scn`：GIRONA500，4 个矢量推进器 + 4 个倾转舵机
- 8 颗水雷：`Mine{Assembled,Sea,New,Sub}{A,B}`，4 种颜色/型号 × 远近两组
- 传感器：D456 彩色 1280×800@30Hz（录制时存 640×400）、FLS 500×256、
  DVL、IMU、压力计、里程计

### 2.2 启动仿真与控制器

```bash
# 终端 1：仿真
source /opt/ros/humble/setup.bash && source install/setup.bash
ros2 launch auv_hybrid_description shallow_sea.launch.py

# 终端 2：推进器控制器（必须 hold_position:=false，否则会和航点控制打架）
source /opt/ros/humble/setup.bash && source install/setup.bash
ros2 launch auv_control auv_control.launch.py hold_position:=false
```

### 2.3 采集脚本

`tools/vln/vln_record.py` 每集流程：

1. 从 8 颗水雷里随机选目标；
2. 在目标周围 4–8 m 随机采样起点（20% 概率目标在身后），深度 3.4–4.0 m；
3. 生成自然语言指令（颜色/型号/南东北西/左右/远近/前后），并校验指令在 8 颗
   水雷中**唯一**指向目标；
4. 调 `/stonefish_ros2/respawn_robot` 复位到起点；
5. 用 A*（0.5 m 网格、绕开水雷 0.9 m 余量）规划路径，按航点跟踪（约 0.4 m/s）；
6. 10 Hz 记录：pkl（状态/动作/里程计/图像路径/时间戳）+ `images/ego/*.jpg`
   + `images/fls/*.png`；
7. 到点判定（位置、深度、朝向），写 `meta.json`（指令、目标、起点、航点、成功与否）。

```bash
source /opt/ros/humble/setup.bash && source install/setup.bash

# 查看场景里解析到的水雷
python3 tools/vln/vln_record.py --list-mines

# 正式采集 300 集（直行样本为主，默认参数）
python3 tools/vln/vln_record.py \
    --out "/media/tyx/UBUNTU 22_0/vln_dataset/raw_300" \
    --episodes 300

# 转弯密集数据集（原始取值未写入 meta，以下为复现建议）
python3 tools/vln/vln_record.py \
    --out "/media/tyx/UBUNTU 22_0/vln_dataset/raw_turn" \
    --episodes 150 \
    --behind-prob 0.5 --yaw-spread 2.2 --behind-spread 1.1

# 不移动、只验证话题与写盘
python3 tools/vln/vln_record.py --out /tmp/vln_dry --dry-run --dry-run-seconds 4
```

关键参数（默认值）：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--sample-rate` | 10.0 | 录制频率 Hz |
| `--min-start / --max-start` | 4.0 / 8.0 | 起点距离范围 m |
| `--behind-prob` | 0.2 | 目标在身后的概率 |
| `--yaw-spread` | 1.2 | 起点朝向随机范围 rad |
| `--behind-spread` | 0.9 | 身后朝向随机范围 rad |
| `--goal-distance / --goal-height` | 2.2 / 0.8 | 目标航点距水雷的距离/高度 |
| `--episode-timeout` | 120 | 单集超时 s |

> 注意：每集是**连续帧**（10 Hz），相邻帧高度冗余；训练/测试按 episode 划分，
> 不能按帧随机划分。

### 2.4 采集结果

| 数据集 | 集数 | 成功 | 帧数 |
| --- | --- | --- | --- |
| `raw_100` | 100 | 96 | 23993 |
| `raw_300` | 300 | 300 | 47557 |
| `raw_turn` | 150 | 149 | 24223 |

---

## 3. 数据转换（LeRobot v2.1）

### 3.1 数据集格式

每个 episode 写成一个 parquet + 两路 H.264 mp4：

- `observation.state`（23 维）：`joint_pos(4)+pwm(4)+joint_v(4)+dvl_v(3)
  +imu_av(3)+imu_la(3)+pressure(1)+dvl_h(1)`
- `action`（8 维）：`joint_pos(4)+pwm(4)`
- `target_pos`（当前主线 3 维）：`[heading_bin, distance, visible]`
- `observation.images.ego`：D456 彩色 320×240
- `observation.images.sonar`：FLS 旋转 + letterbox 到 320×240

### 3.2 目标标签的定义（当前主线）

`tools/vln/vln_convert_mine.py`：

- **heading_bin**：水雷中心投影到 D456 相机后的水平方位角，限制在 ±45°，
  12 个 bin、每 bin 7.5°（bin 6 = 正前方）。相机外参按场景
  `auv_hybrid.scn`：`origin=(0.186,-0.040,-0.015)`，俯仰约 5.2° 向下，
  水平 FOV 90°，640×400 图对应 `fx=320, cx=320, cy=200`。
- **distance**：水雷中心在机体系下的水平距离 `hypot(x_body, y_body)`，米。
- **visible**：水雷中心投影落在 1280×800 画面内为 1（几何判定，不考虑遮挡/亮度）。

注意：转换脚本里相机俯仰用的是 **5.0°**，场景实际是 **5.2°**（`rpy=1.48`），
只影响正好落在 bin 边界上的极少数帧，复现时可按需改成 5.2°。

### 3.3 划分与转换命令

按 episode 划分（raw_300 → 240/30/30；raw_turn → 120/14/15）：

```bash
cd /home/tyx/ros2_ws
export PY="env PYTHONNOUSERSITE=1 PYTHONPATH=/home/tyx/vln_libs /usr/bin/python3"
SCENE=/home/tyx/ros2_ws/sim_data/underwater_test/shallow_sea.scn
ROOT="/media/tyx/UBUNTU 22_0/vln_dataset"

# raw_300 三个划分
$PY tools/vln/vln_convert_mine.py --src "$ROOT/raw_300" \
    --dst "$ROOT/lerobot_mine_train300" --episodes 0-239 \
    --success-only --overwrite --scene-file "$SCENE"
$PY tools/vln/vln_convert_mine.py --src "$ROOT/raw_300" \
    --dst "$ROOT/lerobot_mine_val300" --episodes 240-269 \
    --success-only --overwrite --scene-file "$SCENE"
$PY tools/vln/vln_convert_mine.py --src "$ROOT/raw_300" \
    --dst "$ROOT/lerobot_mine_test300" --episodes 270-299 \
    --success-only --overwrite --scene-file "$SCENE"

# raw_turn 三个划分（134 号失败，已跳过）
$PY tools/vln/vln_convert_mine.py --src "$ROOT/raw_turn" \
    --dst "$ROOT/lerobot_mine_turn_train" --episodes 0-119 \
    --success-only --overwrite --scene-file "$SCENE"
$PY tools/vln/vln_convert_mine.py --src "$ROOT/raw_turn" \
    --dst "$ROOT/lerobot_mine_turn_val" --episodes 120-133 \
    --success-only --overwrite --scene-file "$SCENE"
$PY tools/vln/vln_convert_mine.py --src "$ROOT/raw_turn" \
    --dst "$ROOT/lerobot_mine_turn_test" --episodes 135-149 \
    --success-only --overwrite --scene-file "$SCENE"

# 校验（帧数、维度、视频分辨率）
$PY tools/vln/vln_convert_mine.py --dst "$ROOT/lerobot_mine_test300" --verify
```

### 3.4 类别权重

```bash
$PY tools/vln/dataset_report.py
# 输出 GR00T_BIN_WEIGHTS=...
# 本次：2.304,1.350,1.126,0.955,0.756,0.564,0.517,0.556,0.714,0.923,1.084,1.151
# 同时写入 dataset_manifest.json
```

### 3.5 6 维位姿数据集（对比实验）

不复制视频，只从 raw pkl 重算 `target_pos = [dx,dy,dz,roll,pitch,yaw]`
（目标航点在机体系的相对位姿），生成 parquet + meta 到本地 staging：

```bash
$PY tools/vln/regen_target_pose6.py /tmp/pose6_stage
tar -C /tmp/pose6_stage -czf /tmp/pose6_meta.tgz .
```

远程用硬链接克隆已有 mine 数据集（ext4 支持硬链接，exFAT 不支持），再覆盖
data/meta：

```bash
cd /root/gpufree-data/vln_dataset
for d in train300 val300 test300 turn_train turn_val turn_test; do
  rm -rf lerobot_pose6_$d
  cp -al lerobot_mine_$d lerobot_pose6_$d
  rm -rf lerobot_pose6_$d/data lerobot_pose6_$d/meta
done
tar -xzf /root/pose6_meta.tgz -C /root/gpufree-data/vln_dataset
```

### 3.6 数据集统计

| 数据集 | 集数 | 帧数 | 可见帧比例 | 平均距离 |
| --- | --- | --- | --- | --- |
| `lerobot_mine_train300` | 240 | 38431 | 89.7% | 4.82 m |
| `lerobot_mine_val300` | 30 | 4641 | 90.1% | — |
| `lerobot_mine_test300` | 30 | 4485 | 90.7% | — |
| `lerobot_mine_turn_train` | 120 | 18523 | 76.8% | 4.26 m |
| `lerobot_mine_turn_val` | 14 | 2913 | 68.3% | — |
| `lerobot_mine_turn_test` | 15 | 2399 | 76.1% | — |

---

## 4. 上传数据到远程

数据集含视频，推荐 rsync 断点续传（密码交互输入）：

```bash
rsync -avP -e "ssh -p $SSH_PORT" \
  "/media/tyx/UBUNTU 22_0/vln_dataset/lerobot_mine_train300" \
  "/media/tyx/UBUNTU 22_0/vln_dataset/lerobot_mine_val300" \
  "/media/tyx/UBUNTU 22_0/vln_dataset/lerobot_mine_test300" \
  "/media/tyx/UBUNTU 22_0/vln_dataset/lerobot_mine_turn_train" \
  "/media/tyx/UBUNTU 22_0/vln_dataset/lerobot_mine_turn_val" \
  "/media/tyx/UBUNTU 22_0/vln_dataset/lerobot_mine_turn_test" \
  root@$SSH_HOST:/root/gpufree-data/vln_dataset/
```

校验：

```bash
ssh -p $SSH_PORT root@$SSH_HOST \
  "ls /root/gpufree-data/vln_dataset/lerobot_mine_*"
```

---

## 5. 远程代码改动（u0model）

基座是 GR00T N1.5（U0/usim 分支）。为使 AUV 数据可用，改了三处：

### 5.1 `gr00t/experiment/data_config.py`

新增 `AuvBotDataConfig`，并在 `DATA_CONFIG_MAP` 注册 `"auv_bot"`：

- 视频：`video.ego` + `video.sonar`，历史帧 `[-6, -3, 0]`（0.6 s @10 Hz）
- 状态/语言/目标：`delta_indices=[0]`
- 目标不做 min-max 归一化（分类 + 距离直接用原值）
- `GR00TTransform(..., max_target_pos_dim=3)`

6 维对比实验另加 `AuvBotPose6DataConfig`（`max_target_pos_dim=6`，注册名
`"auv_bot_pose6"`）。完整 diff 参考本地 `vln_dataset/u0model_auv_bot/`。

### 5.2 `gr00t/model/action_head/flow_matching_action_head.py`

target-only 分支（`action_loss_weight <= 0` 时跳过动作/DiT）：

- 14 维输出：`[12 个航向 logits, distance, visibility logit]`
  - 损失：`BCE(vis) + target_loss_weight × [加权 CE(bin, 可见帧) + MSE(dist, 可见帧)]`
  - 类别权重来自环境变量 `GR00T_BIN_WEIGHTS`
  - 注意：不要用布尔索引取可见帧（会触发 4090 上的异步非法访存），
    改为全帧计算后按 mask 加权
- 6 维输出：`GR00T_TARGET_KIND=pose6` 时，`MSE(pred_6d, gt_6d)`
- 推理：14 维解码为 `[heading(rad), distance, visibility_prob]`；
  6 维直接返回 `[dx,dy,dz,roll,pitch,yaw]`

相关环境变量：

| 变量 | 作用 |
| --- | --- |
| `GR00T_ACTION_LOSS_WEIGHT=0` | 启用 target-only 分支 |
| `GR00T_TARGET_HEAD_DIM` | 重建目标头时的输出维度（14 / 6） |
| `GR00T_TARGET_KIND=pose6` | 6 维位姿模式 |
| `GR00T_BIN_WEIGHTS` | 12 类航向权重 |
| `CUDA_LAUNCH_BLOCKING=1` | 规避异步 CUDA 非法访存（见第 8 节） |

### 5.3 `scripts/gr00t_finetune.py`

`--action-loss-weight 0` 时重建目标头：

- 默认：`Conv1DAttentionProcessor(output_dim=14)`，`max_target_pos_dim=3`
- `GR00T_TARGET_KIND=pose6`：`output_dim=6`，`max_target_pos_dim=6`

---

## 6. 训练

### 6.1 14 维模型（bin + 距离 + 可见性）

```bash
cd /root/gpufree-data/u0model
export GR00T_BIN_WEIGHTS='2.304,1.350,1.126,0.955,0.756,0.564,0.517,0.556,0.714,0.923,1.084,1.151'
export GR00T_ACTION_LOSS_WEIGHT=0
export CUDA_LAUNCH_BLOCKING=1
export TOKENIZERS_PARALLELISM=false

nohup /opt/conda/envs/gr00t/bin/python scripts/gr00t_finetune.py \
  --dataset-path /root/gpufree-data/vln_dataset/lerobot_mine_train300 \
                 /root/gpufree-data/vln_dataset/lerobot_mine_turn_train \
  --output-dir /root/gpufree-data/models/finetuned_mine_vis \
  --base-model-path /root/gpufree-data/models/GR00T-N1.5-3B \
  --data-config auv_bot --embodiment-tag new_embodiment \
  --num-gpus 1 --batch-size 2 --max-steps 40000 --save-steps 4000 \
  --lora-rank 64 --lora-alpha 128 \
  --no-tune-diffusion-model --no-tune-projector \
  --action-loss-weight 0 --target-loss-weight 1.0 \
  --no-balance-dataset-weights \
  --report-to tensorboard --dataloader-num-workers 4 \
  > /root/gpufree-data/train_mine_vis.log 2>&1 &
```

- 约 4.9 it/s，40000 步约 2 小时（blocking 模式）
- checkpoint 在 `finetuned_mine_vis/checkpoint-*`
- 断点续训加 `--resume`（会从输出目录最新 checkpoint 继续）

### 6.2 6 维位姿模型（对比）

```bash
cd /root/gpufree-data/u0model
export GR00T_TARGET_KIND=pose6
export GR00T_ACTION_LOSS_WEIGHT=0
export CUDA_LAUNCH_BLOCKING=1

nohup /opt/conda/envs/gr00t/bin/python scripts/gr00t_finetune.py \
  --dataset-path /root/gpufree-data/vln_dataset/lerobot_pose6_train300 \
                 /root/gpufree-data/vln_dataset/lerobot_pose6_turn_train \
  --output-dir /root/gpufree-data/models/finetuned_pose6 \
  --base-model-path /root/gpufree-data/models/GR00T-N1.5-3B \
  --data-config auv_bot_pose6 --embodiment-tag new_embodiment \
  --num-gpus 1 --batch-size 2 --max-steps 40000 --save-steps 4000 \
  --lora-rank 64 --lora-alpha 128 \
  --no-tune-diffusion-model --no-tune-projector \
  --action-loss-weight 0 --target-loss-weight 1.0 \
  --no-balance-dataset-weights \
  --report-to tensorboard --dataloader-num-workers 4 \
  > /root/gpufree-data/train_pose6.log 2>&1 &
```

### 6.3 监控

```bash
tr '\r' '\n' < /root/gpufree-data/train_mine_vis.log | grep -E '^ *[0-9]+%' | tail -1
tr '\r' '\n' < /root/gpufree-data/train_mine_vis.log | grep -E '^\{' | tail -3
grep -c Traceback /root/gpufree-data/train_mine_vis.log
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
```

---

## 7. 评估

### 7.1 14 维模型

`eval_target_mine.py`（远程 `/root/gpufree-data/eval_target_mine.py`）逐帧算：

- 可见帧上的 bin 准确率 / 多数类基线、航向 MAE/RMSE（vs bin 中心）
- 距离偏差 / RMSE
- 可见性准确率/精确率/召回率、混淆矩阵
- 每个 bin 的召回率

```bash
cd /root/gpufree-data/u0model
export GR00T_TARGET_HEAD_DIM=14
export GR00T_ACTION_LOSS_WEIGHT=0
/opt/conda/envs/gr00t/bin/python /root/gpufree-data/eval_target_mine.py \
  --model-path /root/gpufree-data/models/finetuned_mine_vis/checkpoint-40000 \
  --dataset /root/gpufree-data/vln_dataset/lerobot_mine_test300 --stride 10
```

### 7.2 6 维模型

`eval_target_pose6.py` 把预测的 6 维航点位姿换算成水雷中心
（`mine = goal + 2.2 × R_rel[:,0]`），再用同一相机模型算 bin/距离，保证与 14 维
模型可比：

```bash
export GR00T_TARGET_KIND=pose6 GR00T_TARGET_HEAD_DIM=6 GR00T_ACTION_LOSS_WEIGHT=0
/opt/conda/envs/gr00t/bin/python /root/gpufree-data/eval_target_pose6.py \
  --model-path /root/gpufree-data/models/finetuned_pose6/checkpoint-40000 \
  --dataset /root/gpufree-data/vln_dataset/lerobot_pose6_test300 --stride 10
```

### 7.3 标签核验（可选）

`tools/vln/verify_heading.py` 把水雷中心投影画到原始 640×400 图上，并对比
parquet 里的标签：

```bash
$PY tools/vln/verify_heading.py --episodes 0-40 --step 15 --frames 8
# 输出 /tmp/heading_verify/montage.png
```

本次核验结果：parquet 与重算值一致（距离误差 0.0 m，bin 仅边界帧差 1）；
近距离帧投影水平误差中位数约 8 px（1.5°）。

### 7.4 小 CNN 探针

验证“图像里有没有方位信号”：只用 ego 图（160×120）、不用 VLM/指令/状态，
训一个小 CNN 预测 12 个 bin：

```bash
/opt/conda/envs/gr00t/bin/python /root/gpufree-data/probe_cnn.py \
  --build --train --epochs 30
```

---

## 8. 已知问题与规避

### 8.1 CUDA illegal memory access（训练崩溃）

- 现象：训练几千步后报 `CUDA error: an illegal memory access`，栈指向不同的
  Python 同步点（`vis_mask.any()`、`torch.tensor` 等）。
- 原因：异步 kernel 竞态（非坏数据）。
- 处理：`export CUDA_LAUNCH_BLOCKING=1`；同时把 target loss 里对可见帧的
  布尔索引改成“全帧计算 + mask 加权”。加阻塞后 40000 步零报错（约 4.9 it/s）。

### 8.2 exFAT 外接盘不支持硬链接

- `cp -al` 会报 `Operation not permitted`。
- 处理：6 维数据集只在本地生成 parquet + meta（`/tmp/pose6_stage`），
  上传后在远程 ext4 上用 `cp -al` 克隆视频。

### 8.3 Python 包冲突

见 1.2：必须 `PYTHONNOUSERSITE=1`，否则系统 cv2 因 numpy 2.x 崩溃。

### 8.4 数据集版本差异

- 训练用 14 维模型时，数据集 target 是 `[bin, distance, visible]`（3 维）。
- 6 维实验的数据集是 `[dx,dy,dz,roll,pitch,yaw]`（6 维），视频/状态相同。
- 不要混用：`--data-config` 必须与数据集 target 维度匹配
  （`auv_bot` ↔ 3 维，`auv_bot_pose6` ↔ 6 维）。

### 8.5 图像分辨率/宽高比

当前视频是 640×400 被**非等比**缩到 320×240，训练时再缩到 224×224。
远距离水雷只有几个像素。若复现时想改进，可保持 4:3 的 letterbox 或提高分辨率。

---

## 9. 本次实验结果

### 9.1 14 维模型（checkpoint-40000，stride 10）

| 测试集 | bin 准确率 / 多数类 | 航向 MAE | 距离偏差 / RMSE | 可见性 acc/P/R |
| --- | --- | --- | --- | --- |
| test300 | 0.227 / 0.266 | 14.6° | +0.32 / 0.90 m | 0.887 / 0.939 / 0.934 |
| turn_test | 0.169 / 0.208 | 17.3° | +0.61 / 1.06 m | 0.792 / 0.814 / 0.934 |

### 9.2 6 维位姿模型

| checkpoint | 测试集 | bin acc / 多数类 | 航向 MAE | 距离偏差 / RMSE | 位置 RMSE | yaw MAE |
| --- | --- | --- | --- | --- | --- | --- |
| 40000 | test300 | 0.228 / 0.263 | 12.6° | −0.34 / 0.97 m | 1.77 m | 18.8° |
| 20000 | test300 | 0.256 / 0.263 | 11.6° | −0.38 / 0.97 m | 1.67 m | 17.7° |
| 40000 | turn_test | 0.170 / 0.199 | 16.4° | +0.01 / 0.78 m | 2.31 m | 28.8° |
| 20000 | turn_test | 0.148 / 0.199 | 15.3° | +0.01 / 0.73 m | 1.75 m | 29.8° |

### 9.3 小 CNN 探针（仅 ego 图像）

| 测试集 | bin 准确率 | 多数类 | 航向 MAE |
| --- | --- | --- | --- |
| test300 | 0.313 | 0.253 | 11.6° |
| turn_test | 0.330 | 0.182 | 10.9° |

### 9.4 结论

1. 两种目标表示（12 bin+距离+可见性 vs 6 维位姿）都没学会航向：bin 准确率在
   多数类基线附近，模型塌向中间 bin。
2. 6 维位姿多出的朝向三维修不出来（yaw 19–30°），不建议继续。
3. 只用图像的小 CNN 明显超过基线，**说明图像里有方位信号**；瓶颈在 VLM 的
   目标头（全局池化 + 硬分类），不在数据/标签。
4. 后续方向：给目标头加空间分支（CNN/热力图）、用 YOLO 自动标注检测框、
   恢复动作头做端到端闭环，以及改用闭环成功率作为评估指标。

---

## 10. 部署测试（简介）

详见 `tools/vln/DEPLOY.md`。要点：

- 本地 8 GB 显卡跑不动 3B 模型，采用 **本地仿真 + 远程 4090 推理**：
  - `tools/vln/ssh_tunnel.py` 把远程 8000 端口映射到本地 18000
  - 远程起推理服务，本地 `tools/vln/vln_policy_client.py` 订阅 D456/FLS/状态，
    通过 HTTP `/act` 请求动作
- 动作下发前经过 `auv_control/policy_command_guard.py`：速率限制、低通、超时保持/归零，
  解决“推理抖动导致机器人摇晃”的问题
- 坐标系：控制器 Twist 是 REP-103（y 左/z 上/yaw 逆时针），Stonefish 是 NED
  （y 右/z 下/yaw 顺时针），下发前要翻转 `linear.y`、`linear.z`、`angular.z`

---

## 11. 从零复现清单

1. 编译工作区，启动 `shallow_sea.launch.py` 和 `auv_control.launch.py hold_position:=false`
2. `vln_record.py` 采 `raw_300`、`raw_turn`
3. `vln_convert_mine.py` 转 6 个 `lerobot_mine_*` 数据集并 `--verify`
4. `dataset_report.py` 生成类别权重
5. 上传数据集到远程 `/root/gpufree-data/vln_dataset`
6. 应用 `data_config.py` / `flow_matching_action_head.py` / `gr00t_finetune.py` 改动
7. 用 6.1 的命令训 40000 步（记得 `CUDA_LAUNCH_BLOCKING=1`）
8. 用 7.1 的命令评 checkpoint-20000/40000
9. （可选）`regen_target_pose6.py` 生成 6 维数据集，按 6.2/7.2 训练评估
10. （可选）`probe_cnn.py` 跑图像探针，确认图像信号
11. （可选）按 `DEPLOY.md` 做闭环部署测试
```
