# nav — 基础水下导航

混合驱动 AUV（`auv_hybrid.scn`）的三维航点导航节点。仅做航向/深度/前进速度闭环，
不使用声呐或相机，适合作为 VLN 实验的 baseline 或数据采集控制器。

本节点只输出机体速度指令 `cmd_vel`，推进器分配与底层 ESC 映射由
[`auv_control`](../auv_control/README.md) 完成。

## 坐标系

里程计 `world_ned`：x 北、y 东、**z 向下（深度）**。目标点的 z 即深度（米，正值在水面以下）。

`cmd_vel` 是 REP-103 机体坐标系：x 前、y 左、z 上，绕 z 逆时针为正。
本节点内部用 NED 习惯（yaw 正 = 右转、heave 正 = 上浮），发布时翻转 y / yaw 符号。

## 话题

| 方向 | 话题 | 类型 |
|---|---|---|
| 订阅 | `/stonefish_ros2/GIRONA500/odometry` | `nav_msgs/Odometry` |
| 订阅 | `/stonefish_ros2/GIRONA500/goal_pose` | `geometry_msgs/PoseStamped`（追加到队列） |
| 订阅 | `/stonefish_ros2/GIRONA500/goal_path` | `nav_msgs/Path`（替换整个任务） |
| 发布 | `cmd_vel` | `geometry_msgs/Twist` |

`cmd_vel` 各分量单位：`linear.x/y` m/s，`linear.z` m/s（向上），`angular.z` rad/s。

## 运行

```bash
source /opt/ros/humble/setup.bash
source /root/gpufree-data/ros2_ws/install/setup.bash

# 仿真器 + 推进器控制 + 导航（默认任务：先去 (3,0) 深度 2 m，再去 (6,2) 深度 2 m）
ros2 launch nav nav_demo.launch.py

# 仿真器已在别处运行时，只启动推进器控制 + 导航
ros2 launch auv_control auv_control.launch.py
ros2 launch nav nav.launch.py

# 启动时不带任务
ros2 launch nav nav.launch.py waypoints:="[]"

# 运行中下发单个目标（RViz 的 2D Goal Pose 默认发到 /goal_pose，注意 z 为深度）
ros2 topic pub --once /stonefish_ros2/GIRONA500/goal_pose \
  geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: world_ned}, pose: {position: {x: 4.0, y: 1.0, z: 2.5}, orientation: {w: 1.0}}}"
```

`ros2 launch nav nav.launch.py waypoints:="[x1, y1, d1, x2, y2, d2, ...]"` 可传任意任务。

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `waypoints` | `[]` | 启动任务，扁平 `[x, y, depth, ...]` |
| `control_rate` | 20.0 | 控制频率 Hz |
| `max_surge` / `max_yaw` / `max_heave` | 0.7 / 0.8 / 1.0 | 命令限幅 [m/s, rad/s, m/s] |
| `kp_dist` | 0.5 | 前进速度增益（1/m） |
| `kd_speed` | 1.0 | 前进速度阻尼（用 odom body x 速度），用于到点前刹车 |
| `kp_yaw` / `kd_yaw` | 0.3 / 0.5 | 航向 P / D（D 用 odom 角速度）；四角倾转舵的偏航增益很大，增益再高会持续摇摆 |
| `kp_hold` / `kd_hold` / `max_hold_speed` | 0.6 / 1.0 / 0.3 | 到点后水平位置保持（body x/y 误差 + 速度阻尼） |
| `kp_depth` / `ki_depth` / `kd_depth` | 1.0 / 0.15 / 2.0 | 深度 PID（D 用 body z 速度） |
| `heave_bias` | −0.14 | 浮力前馈（机体约 0.35 N 正浮力；推力随转速平方变化，约需 14 % 的垂直指令向下） |
| `goal_tolerance_xy` / `goal_tolerance_z` | 0.5 / 0.3 | 到达阈值 [m] |
| `min_depth` / `max_depth` | 0.5 / 8.0 | 目标深度安全限幅 |
| `odom_timeout` | 1.0 | 里程计超时后命令归零 [s] |

## 已知限制

* 不控制横滚/俯仰，也不做海流补偿（海流会在航向/位置上形成稳态偏差）。
* 不避障；需要避障时可接入 FLS/SSS/MSIS 话题另做一层。
* 到达航点后按 body x/y 位置误差做水平保持，深度也用四角倾转舵维持；没有海流补偿，海流下会有稳态偏差。
* 深度和水平保持用的是四角螺旋桨的倾转，舵机约 0.4 s 到位，因此深度环带宽不高（±0.1 m 量级）。
* `heave_bias` 是按当前 `auv_hybrid` 模型标定的浮力前馈；模型质量或排水量变化后需要重调。
