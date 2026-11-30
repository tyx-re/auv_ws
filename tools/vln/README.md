# VLN 数据采集（USIM 适配版）

在本地 Stonefish 浅海场景里采集“按语言描述导航到某颗水雷”的示范数据，并转换成
GR00T / U0 可读的 LeRobot v2.1 数据集。本轮只负责**采集 + 转换**，不改 `u0model`。

> 从采集、转换到远程训练与评估的完整复现流程见 [REPRODUCE.md](REPRODUCE.md)。

## 与 USIM / U0 的对应关系

| USIM（BlueROV2 + 机械臂） | 本项目（GIRONA500 AUV） |
| --- | --- |
| `joint_pos` 5（机械臂） | 4（导管倾转舵角） |
| `pwm` 8（推进器） | 4（推进器给定） |
| `joint_v` 5 | 4（舵机角速度） |
| `dvl_v` 3 / `dvl_h` 1 | 同（DVL 速度 / 离底高度） |
| `imu_av` 3 / `imu_la` 3 / `pressure` 1 | 同 |
| 状态 29 维 / 动作 13 维 | 状态 23 维 / 动作 8 维 |
| `target_pos` 6 维（目标位姿，机体系） | 同（目标水雷位姿） |
| 视频 `ego` + `wrist` | `ego`（D456 RGB）+ `sonar`（FLS 强度图） |
| 10 Hz pkl + jpg | 同（FLS 存无损 png） |

任务只保留**目标导航**：场景 `shallow_sea.scn` 里 8 颗水雷（4 种颜色/型号 × 远近两组），
每集随机起点、A* 绕障、自然语言指令由颜色/型号/相对方位/远近生成，并校验指令在全部
8 颗水雷中**唯一**指向目标。

## 运行前提

```bash
# 终端 1：仿真（窗口会打开）
source /opt/ros/humble/setup.bash && source install/setup.bash
ros2 launch auv_hybrid_description shallow_sea.launch.py

# 终端 2：推进器控制器，必须 hold_position:=false
source /opt/ros/humble/setup.bash && source install/setup.bash
ros2 launch auv_control auv_control.launch.py hold_position:=false
```

## 采集

```bash
source /opt/ros/humble/setup.bash && source install/setup.bash

# 先看场景里识别到哪些水雷
python3 tools/vln/vln_record.py --list-mines

# 正式采集 20 集到 vln_dataset/raw
python3 tools/vln/vln_record.py --out /home/tyx/ros2_ws/vln_dataset/raw --episodes 20

# 单目标调试、短超时
python3 tools/vln/vln_record.py --out /tmp/vln_dbg --episodes 1 \
    --target MineSeaA --episode-timeout 60

# 不移动、只验证话题和写盘（4 秒）
python3 tools/vln/vln_record.py --out /tmp/vln_dry --dry-run --dry-run-seconds 4
```

每集流程：随机目标与起点 → `/stonefish_ros2/respawn_robot` 重置 → 生成指令 →
A* 路径 → 10 Hz 记录 → 到点判定（位置 + 深度 + 朝向）。

常用参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--episodes` | 20 | 采集集数 |
| `--sample-rate` | 10 | 记录频率（图像原生约 8–10 Hz） |
| `--min-start/--max-start` | 4 / 8 | 起点到目标距离 [m] |
| `--goal-distance` | 2.2 | 终点到目标水平距离 [m] |
| `--goal-height` | 0.8 | 终点高于水雷底面 [m] |
| `--episode-timeout` | 120 | 单集超时 [s] |
| `--max-surge/--max-yaw` | 0.8 / 0.6 | 速度/角速度上限（控制器内部按 1.0 归一化） |
| `--seed` | 0 | 起点与指令随机种子 |

原始数据布局：

```
vln_dataset/raw/
├── summary.jsonl
└── episode_0000/
    ├── 000000.pkl ...            # 每帧：state / action / goal / instruction
    ├── images/ego/000000.jpg     # 640x400 RGB
    ├── images/fls/000000.png     # 500x256 mono8 原始强度
    └── meta.json                 # 起点、终点、路径、成功与否
```

## 转换

转换依赖 `pyarrow` 和 ffmpeg。本机已把依赖装在隔离目录 `/home/tyx/vln_libs`
（不污染系统 Python / mmdet_env）：

```bash
PYTHONPATH=/home/tyx/vln_libs /usr/bin/python3 tools/vln/vln_convert.py \
    --src /home/tyx/ros2_ws/vln_dataset/raw \
    --dst /home/tyx/ros2_ws/vln_dataset/lerobot --overwrite

# 校验 parquet 维度、任务索引和视频帧数
PYTHONPATH=/home/tyx/vln_libs /usr/bin/python3 tools/vln/vln_convert.py \
    --dst /home/tyx/ros2_ws/vln_dataset/lerobot --verify
```

可选：`--success-only` 只保留成功集，`--min-frames 20` 丢弃过短集。

输出是标准 LeRobot v2.1（视频 H.264 yuv420p、10 fps、320×240）：

```
meta/{info,modality,stats}.json, meta/{episodes,tasks}.jsonl, meta/vln_episodes.jsonl
data/chunk-000/episode_XXXXXX.parquet
videos/chunk-000/observation.images.{ego,sonar}/episode_XXXXXX.mp4
```

`meta/modality.json` 已按 GR00T 的键名拆好：

- `state`: `joint_pos` 0–4, `pwm` 4–8, `joint_v` 8–12, `dvl_v` 12–15,
  `imu_av` 15–18, `imu_la` 18–21, `pressure` 21–22, `dvl_h` 22–23
- `action`: `joint_pos` 0–4, `pwm` 4–8
- `target_pos`: 0–6（目标位姿，机体系 `[x,y,z,roll,pitch,yaw]`）
- `video`: `ego` → `observation.images.ego`, `sonar` → `observation.images.sonar`

后续在远程 GPU 上训练时，需要在 `u0model/gr00t/experiment/data_config.py` 里加一个
`auv_bot` 配置：`video_keys=["video.ego","video.sonar"]`，`state/action/target_pos`
的维度分别改成 23/8/6，其余 transform 与 `U0botDataConfig` 相同。本轮未改模型仓库。

## 实现要点 / 坑

- **坐标系**：所有路径、位姿都在 Stonefish NED（x 北、y 东、z 向下，偏航顺时针）。
  `auv_control` 的 `Twist` 按 REP-103 解释（y 向左、z 向上、偏航逆时针），所以
  `vln_record.py` 发布时对 `linear.y`、`linear.z`、`angular.z` 取反。改控制逻辑时别丢。
- **动作记录的是控制器给定值**（`/thrusters`、`/servos`），状态记录的是仿真测量值
  （`/thruster_states`、`/servo_states`）。`/servos` 没有 velocity 字段，解析时不能
  用 `zip(name, position, velocity)`。
- **FLS** 原始图像是 500(距离)×256(方位) 的 mono8；转换时旋转 90° 后 letterbox 到
  320×240。声呐 `gain=6` 已写在 `auv_hybrid.scn`，换场景要先查 `/fls/image` 直方图。
- **图像 QoS 必须 RELIABLE**（Stonefish 发布端是 RELIABLE），否则大图会大量丢帧。
- **采样频率**：7 路视觉传感器同时渲染时每路约 8–10 Hz；写盘已放后台线程，
  `--control-rate 50` 时实测约 9.7 Hz。视频固定 10 fps，属于轻微时间压缩。
- **姿态舵角**：4 个导管倾转后才有垂向推力，垂向权限弱、响应慢；深度环增益/限幅
  不要调得太激进。机器人正浮力，静止时会缓慢上浮。
