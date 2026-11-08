# d456_sim_bridge

Emulates the ROS interface of an Intel RealSense **D456** on top of the
Stonefish scenario `sim_data/underwater_test/auv_hybrid.scn`.

The real vehicle carries a D456; the simulator renders the same sensor suite
(colour, depth, two infrared imagers, IMU). This package republishes those
Stonefish streams with the topic names, message encodings and TF tree that
`realsense2_camera` (the ROS 2 wrapper around the RealSense SDK) produces, so
the perception stack can run unchanged in simulation and on the robot.

> **SDK note:** librealsense/realsense-ros only attaches to USB devices or to
> rosbag playback. It cannot be fed live renders from another process, so the
> SDK itself is not involved in simulation. This bridge reproduces the SDK's
> ROS interface instead. If you need to exercise code that calls the SDK,
> record these topics to a rosbag and play it back with
> `ros2 launch realsense2_camera rs_launch_from_rosbag.py rosbag_filename:=...`.

## Run

This bridge is **optional**: the default workflow consumes Stonefish's raw
`/stonefish_ros2/GIRONA500/d456/...` topics directly, and
`d456_sim.launch.py` no longer starts the bridge. Start the simulator with:

```bash
source /opt/ros/humble/setup.bash
source /home/tyx/ros2_ws/install/setup.bash
ros2 launch d456_sim_bridge d456_sim.launch.py   # Stonefish only
```

If a realsense-ros `/camera/...` interface is needed, start the bridge
explicitly alongside the running simulator:

```bash
ros2 launch d456_sim_bridge d456_sim_bridge.launch.py
```

## Topics

| realsense-ros topic | encoding | source |
| --- | --- | --- |
| `/camera/color/image_raw` | `rgb8` 1280x800, 30 Hz sim time | `GIRONA500/d456/color` |
| `/camera/color/camera_info` | | |
| `/camera/depth/image_rect_raw` | `16UC1` [mm] 1280x720, 30 Hz sim time | `GIRONA500/d456/depth` |
| `/camera/depth/camera_info` | | |
| `/camera/infra1/image_rect_raw` | `mono8` 1280x720, 30 Hz sim time | `GIRONA500/d456/infra1` |
| `/camera/infra1/camera_info` | | |
| `/camera/infra2/image_rect_raw` | `mono8` 1280x720, 30 Hz sim time | `GIRONA500/d456/infra2` |
| `/camera/infra2/camera_info` | | |
| `/camera/imu` | `sensor_msgs/Imu` 200 Hz sim time | `GIRONA500/d456/imu` |

The sensor rates are the rates in simulation time. Stonefish renders the four
cameras in software, so the simulation runs at a real-time factor of roughly
0.25-0.35 on the current host: the images arrive at about 7-10 Hz on the wall
clock while the IMU is delivered at its full 200 Hz. The bridge keeps up with
every stream (measured rates match the raw Stonefish topics even with all nine
outputs subscribed).

The Stonefish depth image is `32FC1` in metres and is converted to the
RealSense `Z16` format (millimetres, `0` = no return). The infrared streams
are rendered as colour cameras at the stereo baseline and converted to
`mono8`; they do not contain an active-IR projector pattern.

## TF

`<parent_frame>` (default `GIRONA500/Vehicle`) -> `camera_link` ->
`camera_{color,depth,infra1,infra2}_frame` -> `camera_*_optical_frame`, plus
`camera_link` -> `camera_imu_optical_frame`, matching realsense-ros.

The mounting pose in the scene is `xyz = (0.186, -0.040, -0.015)`,
`rpy = (1.48, 0, 1.5708)` (forward, 5 deg down). The two imagers sit at
`y = -0.0875` (left/IR1/depth reference) and `y = +0.0075` (right/IR2),
i.e. a 95 mm baseline around the colour sensor.

## Parameters

| parameter | default | meaning |
| --- | --- | --- |
| `robot_name` | `GIRONA500` | Stonefish robot name, used in input topics |
| `stonefish_namespace` | `/stonefish_ros2` | namespace of the simulator node |
| `camera_name` | `camera` | output topic and TF prefix |
| `parent_frame` | `` (auto) | parent of `camera_link`; auto = `<robot_name>/Vehicle` |
| `publish_static_tf` | `true` | publish the camera TF tree |
| `module_xyz` | `[0.186, -0.040, -0.015]` | module centre in the body frame |
| `module_rpy` | `[1.48, 0, 1.5708]` | optical frame orientation in the body frame |
| `stereo_baseline` | `0.095` | D456 stereo baseline [m] |
| `lazy_publish` | `true` | skip conversion and publishing for streams without subscribers |
| `threads` | `4` | executor threads; the image callbacks run concurrently |
| `stats_period` | `0.0` | log rx/tx rates and callback durations every N s (0 = off) |

## Known differences from the hardware

* Vertical FOV is derived by Stonefish from the square-pixel aspect ratio:
  colour 64.0 deg (datasheet 65), depth/IR 56.2 deg (datasheet 58).
* Camera intrinsics are ideal pinhole values from the horizontal FOV (zero
  distortion). Substitute the real D456 calibration in `camera_info` if the
  stack depends on it.
* No point-cloud (`/camera/depth/color/points`) or aligned-depth output; add
  a deprojection/alignment node if required.
* IR images are mono renders, not active-IR images.
