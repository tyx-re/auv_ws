# sensor_noise_sim

给 Stonefish 仿真叠加真实的传感器采集噪声，使仿真数据更接近真实水下采集：

* **声呐图像**：乘性散斑噪声（Gamma / 指数分布）+ 加性瑞利分布混响杂波。
* **D456 彩色/红外图像**：高斯读出噪声 + 信号相关散粒噪声，可选浑浊模糊和悬浮颗粒。
* **D456 深度图**：随距离增大的噪声、随机丢点/多路径离群值。
* **D456 IMU**：白噪声、零偏随机游走、可选推进器振动。

节点只读原始干净话题、另发 `*_noisy` 话题，不改动仿真器输出，方便与干净数据对比。

## 信号模型

Stonefish 的声呐输出是 8 位**线性声强**（着色器把累积强度截断到 [0, 1] 再量化为
`mono8`），因此下面全部在归一化强度 `I = pixel / 255` 上计算。

### 散斑（speckle）

一个分辨单元内有大量独立散射体时，回波**幅度**服从瑞利分布，**强度**服从指数分布。
对 `L` 个独立视（look）做非相干平均后：

```
S ~ Gamma(shape = L, scale = 1/L)     E[S] = 1,  std[S] = 1/sqrt(L)
I_noisy = I * S
```

* `L = 1`：完全发展的单视散斑（指数分布），颗粒感最强，也最真实。
* `L` 越大，散斑越平滑；视觉上可取 3~8。

`speckle_correlation_px > 0` 时，先对复高斯场做空间相关再取模平方，使散斑颗粒具有
有限尺寸（真实声呐的散斑不是逐像素白噪声），同时保持每视的指数强度分布。

### 瑞利混响（Rayleigh clutter）

体积混响/环境噪声与目标回波一起被接收，包络幅度服从瑞利分布，因此作为非负加性项：

```
R ~ Rayleigh(sigma)                   E[R] = sigma * sqrt(pi/2) ≈ 1.253 * sigma
I_noisy = I * S + R
```

`rayleigh_sigma` 使用归一化强度（0~1）；`0.03` 约等于平均 9.6 个 8 位灰度级。

### 高斯噪声（光学）

```
I_noisy = I + N(0, sigma^2) [+ N(0, (k * sqrt(I))^2)]
```

`gaussian_sigma` 的单位是 8 位灰度级。第二项默认关闭，开启后噪声随信号增强，
更接近真实相机的散粒噪声特性。另外可选：

* `turbidity_blur_sigma`：浑浊水体造成的额外高斯 PSF 模糊（像素）。Stonefish 的
  Jerlov 水体已经渲染了部分散射，默认 0，避免重复叠加。
* `marine_snow_count`：每帧悬浮颗粒数量，以随机位置的高斯小亮斑叠加，默认 0。

### 深度（D456）

真实水下红外/双目深度随距离恶化。模型在有效像素（`depth > 0` 且有限）上：

```
sigma(d)  = base_sigma_m + relative_sigma * d
p_drop(d) = dropout_probability + range_dropout_probability * (d / range_m)^2
outlier   ~ d * U(1 + scale/2, 1 + scale)         以 outlier_probability 概率出现
```

无效像素保持无效（`0` 和非有限值都视为无效；输出时非有限值统一写成 `0`）。
节点支持 `16UC1`（毫米，realsense-ros 约定）和 `32FC1`（米，Stonefish 原始话题）
两种编码，并原样输出对应编码。

### IMU（D456）

```
accel_noisy = accel + N(0, accel_sigma^2) + bias_accel + vibration
gyro_noisy  = gyro  + N(0, gyro_sigma^2)  + bias_gyro
bias += N(0, rw^2 * dt)                              （零偏随机游走）
```

`vibration_accel` 为三轴正弦振动幅值（默认 0），频率 `vibration_frequency_hz`（默认 40 Hz），
用于模拟推进器引起的振动。姿态（orientation）不做扰动，符合真实 IMU 内部融合的行为；
输出的加速度/角速度协方差会同步更新为噪声方差。

## 话题

| 输入（干净） | 输出（带噪） |
| --- | --- |
| `/stonefish_ros2/GIRONA500/fls/image` | `/stonefish_ros2/GIRONA500/fls/image_noisy` |
| `/stonefish_ros2/GIRONA500/sss/image` | `/stonefish_ros2/GIRONA500/sss/image_noisy` |
| `/stonefish_ros2/GIRONA500/msis/image` | `/stonefish_ros2/GIRONA500/msis/image_noisy` |
| 声呐显示（自动生成） | `/stonefish_ros2/GIRONA500/<sonar>/display_noisy`（rgb8，greenblue） |
| `/stonefish_ros2/GIRONA500/d456/color/image_color` | `/stonefish_ros2/GIRONA500/d456/color/image_color_noisy` |
| `/stonefish_ros2/GIRONA500/d456/infra1/image_color` | `/stonefish_ros2/GIRONA500/d456/infra1/image_color_noisy` |
| `/stonefish_ros2/GIRONA500/d456/infra2/image_color` | `/stonefish_ros2/GIRONA500/d456/infra2/image_color_noisy` |
| `/stonefish_ros2/GIRONA500/d456/depth/image_depth` | `/stonefish_ros2/GIRONA500/d456/depth/image_depth_noisy` |
| `/stonefish_ros2/GIRONA500/d456/imu` | `/stonefish_ros2/GIRONA500/d456/imu_noisy` |

默认处理的是 Stonefish 直接发布的原始话题（`image_color` 为 `rgb8`，深度为
`32FC1` 米，IMU 为 `sensor_msgs/Imu`）。`d456_sim_bridge` 生成的 `/camera/...`
话题是另一套派生数据，本包默认不再订阅；如需处理它们，用 `image_topics` /
`depth_topics` / `imu_topics` 显式覆盖即可（见下文示例）。

消息头（含 `frame_id`、时间戳）、尺寸、编码均原样复制，下游 TF/视觉代码只需换话题。
`camera_info` 描述的是内参，与噪声无关，继续使用干净版本
`/stonefish_ros2/GIRONA500/d456/<camera>/camera_info`。

## 编译与运行

```bash
cd /home/tyx/ros2_ws
colcon build --packages-select sensor_noise_sim --symlink-install
source install/setup.bash

# 与仿真同时运行（先启动仿真）
ros2 launch sensor_noise_sim sensor_noise.launch.py

# 查看效果
ros2 run rqt_image_view rqt_image_view \
  /stonefish_ros2/GIRONA500/sss/display_noisy
```

带参数运行：

```bash
ros2 launch sensor_noise_sim sensor_noise.launch.py \
  speckle_looks:=1.0 \
  speckle_amount:=0.7 \
  speckle_correlation_px:=1.5 \
  rayleigh_sigma:=0.04 \
  gaussian_sigma:=8.0 \
  signal_dependent_sigma:=0.5 \
  turbidity_blur_sigma:=0.6 \
  marine_snow_count:=80 \
  depth_relative_sigma:=0.015 \
  imu_vibration_accel:=0.05
```

只处理部分数据流（逗号分隔）：

```bash
# 只要声呐
ros2 launch sensor_noise_sim sensor_noise.launch.py sonars:=sss,fls
# 或完全自定义声呐话题
ros2 launch sensor_noise_sim sensor_noise.launch.py \
  sonar_input_topics:=/stonefish_ros2/GIRONA500/sss/image
# 只要 D456（把声呐输入改成不存在的名字即可跳过；lazy_publish 下开销可忽略）
ros2 launch sensor_noise_sim sensor_noise.launch.py \
  image_topics:=/stonefish_ros2/GIRONA500/d456/color/image_color
# 自定义 D456 数据流
ros2 launch sensor_noise_sim sensor_noise.launch.py \
  image_topics:=/stonefish_ros2/GIRONA500/d456/color/image_color,/stonefish_ros2/GIRONA500/d456/infra1/image_color \
  depth_topics:=/stonefish_ros2/GIRONA500/d456/depth/image_depth \
  imu_topics:=/stonefish_ros2/GIRONA500/d456/imu
# 如果仍想处理 bridge 的 /camera/... 数据，显式覆盖即可
ros2 launch sensor_noise_sim sensor_noise.launch.py \
  image_topics:=/camera/color/image_raw \
  depth_topics:=/camera/depth/image_rect_raw \
  imu_topics:=/camera/imu
```

也可以单独运行某个节点：

```bash
ros2 run sensor_noise_sim image_noise_node --ros-args \
  -p input_topics:=/stonefish_ros2/GIRONA500/d456/color/image_color,/stonefish_ros2/GIRONA500/d456/infra1/image_color \
  -p gaussian_sigma:=7.0 -p marine_snow_count:=60
ros2 run sensor_noise_sim depth_noise_node --ros-args \
  -p dropout_probability:=0.02 -p relative_sigma:=0.015
ros2 run sensor_noise_sim imu_noise_node --ros-args \
  -p accel_sigma:=0.03 -p vibration_accel:=0.05
```

## 让 YOLO 使用带噪图像

在 YOLO 的 `cam0.rgb_topic` 中把话题改成带噪版本，例如：

```yaml
cam0:
  rgb_topic: /stonefish_ros2/GIRONA500/d456/color/image_color_noisy
```

或者用 remap 保持配置不变：

```bash
ros2 run yolo_ros yolo_node --ros-args \
  -r /stonefish_ros2/GIRONA500/d456/color/image_color:=/stonefish_ros2/GIRONA500/d456/color/image_color_noisy
```

## 主要参数

### `sonar_noise_node`

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `stonefish_namespace` | `/stonefish_ros2` | 仿真器命名空间 |
| `robot_name` | `GIRONA500` | 场景中的机器人名 |
| `sonars` | `fls,sss,msis` | 逗号分隔的声呐名 |
| `input_topics` | 空 | 逗号分隔的完整输入话题，非空时覆盖前两项 |
| `output_suffix` | `_noisy` | 输出话题后缀 |
| `speckle_looks` | `4.0` | 视数 `L`，标准差 `1/sqrt(L)` |
| `speckle_amount` | `1.0` | 散斑混合系数 [0, 1] |
| `speckle_correlation_px` | `0.0` | 散斑颗粒相关尺寸（像素），0 为白噪声 |
| `rayleigh_sigma` | `0.03` | 瑞利杂波尺度（归一化强度） |
| `rayleigh_amount` | `1.0` | 瑞利杂波混合系数 [0, 1] |
| `publish_display` | `true` | 是否发布 greenblue 彩色显示图 |
| `lazy_publish` | `true` | 无订阅者时跳过计算 |
| `seed` | `0` | 随机种子，0 表示每次运行随机 |
| `threads` | `2` | 回调线程数 |
| `qos_depth` | `5` | 发布/订阅队列深度（RELIABLE） |

### `image_noise_node`

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `input_topics` | `/stonefish_ros2/GIRONA500/d456/color/image_color` | 逗号分隔，支持 mono8/rgb8/bgr8/rgba8/bgra8 |
| `output_topics` | 空 | 显式输出话题，缺省为输入 + `output_suffix` |
| `output_suffix` | `_noisy` | 输出话题后缀 |
| `gaussian_sigma` | `6.0` | 高斯噪声标准差（8 位灰度级） |
| `signal_dependent_sigma` | `0.0` | 散粒噪声系数，0 关闭 |
| `turbidity_blur_sigma` | `0.0` | 浑浊模糊的高斯 PSF sigma（像素） |
| `marine_snow_count` | `0` | 每帧悬浮颗粒数，0 关闭 |
| `marine_snow_radius_px` | `1.2` | 悬浮颗粒半径（像素） |
| `marine_snow_brightness` | `70.0` | 悬浮颗粒峰值亮度（8 位） |
| `lazy_publish` | `true` | 无订阅者时跳过计算 |
| `seed` | `0` | 随机种子 |
| `threads` | `2` | 回调线程数 |
| `qos_depth` | `5` | 队列深度（RELIABLE） |

### `depth_noise_node`

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `input_topics` | `/stonefish_ros2/GIRONA500/d456/depth/image_depth` | 逗号分隔，支持 16UC1/32FC1 |
| `millimetres_per_unit` | `1000.0` | 16UC1 的每米单位数（RealSense 为 1000） |
| `base_sigma_m` | `0.01` | 与距离无关的噪声标准差 [m] |
| `relative_sigma` | `0.01` | 随距离增长的相对噪声（比例） |
| `dropout_probability` | `0.01` | 每像素丢点概率 |
| `range_dropout_probability` | `0.10` | 在 `range_m` 处额外丢点概率（按距离平方增长） |
| `outlier_probability` | `0.005` | 多路径离群值概率 |
| `outlier_scale` | `2.0` | 离群值放大范围的上限 |
| `range_m` | `6.0` | 丢点概率标定距离 [m] |
| 其余 | | 与图像节点相同的 `output_suffix`/`lazy_publish`/`seed`/`threads` |

### `imu_noise_node`

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `input_topics` | `/stonefish_ros2/GIRONA500/d456/imu` | 逗号分隔 |
| `accel_sigma` | `0.02` | 加速度白噪声标准差 [m/s²] |
| `gyro_sigma` | `0.002` | 角速度白噪声标准差 [rad/s] |
| `accel_bias_rw` | `0.001` | 加速度零偏随机游走系数 |
| `gyro_bias_rw` | `0.0001` | 陀螺零偏随机游走系数 |
| `vibration_accel` | `0.0` | 三轴正弦振动幅值 [m/s²]，0 关闭 |
| `vibration_frequency_hz` | `40.0` | 振动频率 [Hz] |
| `fallback_dt` | `0.005` | 时间戳不可用时的积分步长 [s] |
| 其余 | | `output_suffix`/`lazy_publish`/`seed`/`threads`/`qos_depth` |

## 文件

* `sensor_noise_sim/noise_models.py` — 与 ROS 无关的纯 NumPy 噪声模型（可单测）。
* `sensor_noise_sim/sonar_noise_node.py` — 声呐散斑 + 瑞利杂波节点。
* `sensor_noise_sim/image_noise_node.py` — 彩色/红外图像高斯/散粒噪声、浑浊模糊、悬浮颗粒。
* `sensor_noise_sim/depth_noise_node.py` — 深度距离相关噪声、丢点和离群值。
* `sensor_noise_sim/imu_noise_node.py` — IMU 白噪声、零偏游走和振动。
* `sensor_noise_sim/image_utils.py` — `sensor_msgs/Image` 与 NumPy 互转。
* `launch/sensor_noise.launch.py` — 同时启动全部四个节点。
* `test/test_noise_models.py` — 模型统计特性与边界测试。

## 关于 Stonefish 自带效果与重复叠加

* 场景文件里的 `<noise multiplicative="..." additive="..."/>` 是声呐渲染管线内部的
  乘性/加性**高斯**噪声（`sonarOutput.comp`）。本包作用在最终 8 位图像上，叠加的是
  Gamma 散斑和瑞利混响，二者可以同时存在；如果希望只由本包控制噪声，可把场景里的
  `<noise>` 去掉或设为 0。
* 场景的 `<water jerlov="0.2"/>` **已经在相机渲染管线里**按像素计算了光吸收和散射，
  因此本包默认**不**再叠加第二套水体模型（否则会重复衰减）。具体包括：
  * Beer–Lambert 衰减 `exp(-cWater * d)`（`oceanOptics.frag`），`d` 是光在水中的传播距离；
  * 太阳/点光源/聚光灯的入散射 `InScatteringSun/PointLight/SpotLight`；
  * `oceanBlur.frag` 的散射模糊和环境光晕。
  结果是物体颜色随距离衰减、图像整体偏青蓝、远景对比度下降——这些都是渲染出来的，
  不是本包加的。`jerlov=0.2` 对应清澈蓝水，由 `jerlov.dat` 插值出的衰减系数约为
  R 0.492 /m、G 0.100 /m、B 0.074 /m（散射部分约 R 0.031、G 0.038、B 0.050 /m），
  5 m 处红光只剩 `exp(-2.46) ≈ 8.5%`。
* 如果想要更浑浊的近岸水色，直接改场景的 `jerlov` 值（例如 `0.25~0.3`，需重启仿真），
  而不是在图像上再加一层吸收模型。`turbidity_blur_sigma` 只在已有散射之外增加额外
  的高斯模糊（当前 launch 用 0.8 px），属于可选的“更浑浊”观感调节。
* Stonefish 默认开启水下悬浮颗粒（白点），所以 `marine_snow_count` 默认 0；只有在
  关掉 Stonefish 粒子或确实想要更多/更大的颗粒时才需要开启，避免重复叠加。
* D456 深度相机在场景中的量程为 `depth_min=0.5 m, depth_max=6.0 m`，默认参数
  （`range_m=6.0`）与之一致。
* 彩色相机分辨率 1280×800，深度/红外为 1280×720，因此各话题独立处理，不做跨流
  逐像素配准。
