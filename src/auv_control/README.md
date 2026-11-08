# auv_control

Low-level thruster motion control for the hybrid AUV in the Stonefish
simulator, following the AUV-v5 board firmware
([walker_632/auv-v5-board](https://gitee.com/walker_632/auv-v5-board),
`remote_version/User`).

```
cmd_vel ──► station_keeping ──► cmd_vel_hold ──► thruster_controller
                ▲                                     │
                │                                     ├─► /stonefish_ros2/GIRONA500/thrusters
        odometry (30 Hz, NED)                         │   (Float64MultiArray, 4 setpoints)
                                                      ├─► /stonefish_ros2/GIRONA500/servos
                                                      │   (JointState, 4 duct angles)
                                                      ├─► esc_pulse_us
                                                      │   (Float64MultiArray, 4 pulse widths)
                                                      └─► servo_pulse_us
                                                          (Float64MultiArray, 4 pulse widths)
```

`station_keeping` is optional: with `hold_position:=false` the launch file wires
`cmd_vel` straight to the controller, as the arrows above show.

## Interface

| Topic | Type | Direction |
| --- | --- | --- |
| `cmd_vel` | `geometry_msgs/Twist` | in (`station_keeping`) |
| `/stonefish_ros2/GIRONA500/odometry` | `nav_msgs/Odometry` | in (`station_keeping`) |
| `cmd_vel_hold` | `geometry_msgs/Twist` | internal |
| `/stonefish_ros2/GIRONA500/thrusters` | `std_msgs/Float64MultiArray` (4) | out |
| `/stonefish_ros2/GIRONA500/servos` | `sensor_msgs/JointState` (4) | out |
| `esc_pulse_us` | `std_msgs/Float64MultiArray` (4) | out |
| `servo_pulse_us` | `std_msgs/Float64MultiArray` (4) | out |

`cmd_vel` is a REP-103 body command: `linear.x` surge, `linear.y` sway left,
`linear.z` heave up, `angular.z` yaw counter-clockwise. Each channel is scaled
by the speed at which the thrusters saturate (`max_surge`, `max_sway`,
`max_heave`, `max_yaw`; 1.0 m/s, 0.5 m/s, 1.0 m/s and 1.0 rad/s by default),
clamped to +-1 and allocated to the four ducts. If no command arrives for
`cmd_vel_timeout` (0.5 s) the thrusters are commanded to zero.

The duct angles go to the four `TiltBowPort`, `TiltBowStarboard`,
`TiltSternStarboard` and `TiltSternPort` servos, published with the
`GIRONA500/` prefix the scenario parser adds to joint names. The simulator
streams the achieved angles back on
`/stonefish_ros2/GIRONA500/servo_states`.

## Station keeping

`auv_control.launch.py` starts `station_keeping` by default
(`hold_position:=true`). It forwards `cmd_vel` to the thrusters unchanged while
commands keep arriving; once none has arrived for `manual_timeout` (0.5 s), it
holds the pose the vehicle had at that moment with a PID on the Stonefish
odometry. Manual control therefore takes over immediately, and releasing it
leaves the AUV parked where it stopped (`retarget_on_manual:=true`). Set
`retarget_on_manual:=false` to return to the start-up/adjusted pose instead.

Relative to the odometry frame (`world_ned`: x north, y east, z down, yaw
about the down axis) the controller computes the position error, turns it into
a world velocity with `kp_pos` (0.8), `kd_pos` (0.4) and `ki_pos` (0.15),
rotates that into the body frame with the measured attitude, and clips it to
the same saturation speeds as the thruster controller. The integral removes
the steady offset left by the vehicle's small positive buoyancy. Heading is
held by a PD on the wrapped yaw error (`kp_yaw` 0.2, `kd_yaw` 0.3): the yaw
thrusters turn the vehicle at several rad/s, so a larger gain saturates the
command and turns the heading into a limit cycle. Position errors below
`position_deadband` (3 cm) and heading errors below `yaw_deadband` (0.03 rad)
are ignored so the ducts do not dither. The command is also first-order
smoothed with `command_filter` (0.2 s), because the duct servos need about
0.5 s to swing and react badly to per-period sign changes. Roll and pitch are
not controlled: the four ducts cannot produce a restoring roll/pitch moment.

The hold point defaults to the pose at the first odometry message. Set
`hold_x`, `hold_y`, `hold_z` and/or `hold_yaw` at launch to pin it explicitly
(the other components still come from the first measurement).

The controller only has the four thrusters: in the default scenario
(`underwater_vln.scn`) the 1 m/s uniform current and the 5 m/s jet centred on
the spawn point can exceed them. The vehicle then holds at a saturated offset,
or cannot get back to the jet centre at all; hold quality improves away from
the jet, with `currents` disabled, or with tuned gains. Note that
`underwater_vln.launch.py` enables the currents 15 s after launch by default, so
for a meaningful hold test start it with `currents_enable_delay:=300.0`.

With the currents off, the hold was measured in the simulator over 60 s: the
position error stayed below 0.17 m (mean about 0.1 m) and the heading within
about +-25 deg for most of the run. Roll and pitch are underdamped (up to
+-40 deg) because the four ducts provide no roll/pitch authority; the
position loop compensates for the attitude rather than damping it.

## Firmware mapping

`auv_control/firmware.py` is a direct port of the board calibration:

| Quantity | Firmware | Value |
| --- | --- | --- |
| PWM frame | `PWM_NUM`, prescaler 239 | 20000 x 1 us = 20 ms (50 Hz) |
| Propeller command | `PROPELLER_MIN` .. `PROPELLER_MAX` | -1.74 .. +3.48 (`speed_calc`) |
| Propeller neutral | `PROPELLER_MIDDLE` | 0.0 -> 1500 us |
| Propeller full scale | `PROPELLER_MIN/MAX_PWM` | 1300 us forward, 1700 us reverse |
| Channel inversion | `PROPELLER_PWM_ERR` | duty = 0.15 - pwm |
| Servo command | `SERVO_MIN` .. `SERVO_MAX` | 0 .. pi rad |
| Servo neutral | `SERVO_MIDDLE` + deadband | pi/2 +- 0.017 rad -> 1500 us |
| Servo full scale | `SERVO_MIN/MAX_PWM` | 900 .. 2100 us |

The normalized setpoint of duct *i* is converted to `speed_calc` with the full
range of its side (3.48 forward, 1.74 reverse) and then to an ESC duty and
pulse width, which is what `esc_pulse_us` reports. The simulator itself still
receives the normalized command, because the Stonefish thruster model takes a
normalized setpoint and applies its own thrust curve. The joint angle is the
deviation from the CAD pose, so `servo_pulse_us` reports `pi/2 + angle`.

## Thrust allocation

The four real propellers sit at the corners of the hull, each on a duct that
turns about the outward horizontal arm, so they are the only actuators: there
are no separate vertical thrusters. `auv_control/allocation.py` inverts the
CAD geometry. At joint angle 0 the four ducts point along the hull tangent,
all forward, so the horizontal mixer is

```
h1 = surge + sway_s + yaw_s      h3 = surge + sway_s - yaw_s
h2 = surge - sway_s - yaw_s      h4 = surge - sway_s + yaw_s
```

with sway_s and yaw_s the starboard-positive copies of the REP-103 channels.
Tilting all four units by the same angle leaves the surge alone, cancels the
lateral pair and adds a vertical component, which is how heave is produced:

```
magnitude_i = hypot(h_i, v)      angle_i = TILT_SIGN_i * atan2(v * dir_i, |h_i|)
```

The ESC carries the sign of the horizontal part (a reverse-thrust unit gets a
negative command, which also flips its vertical contribution, hence
`dir_i`). Positive joint angle tilts the bow-port and stern-port ducts down and
the two starboard ducts up, hence `TILT_SIGN`. Units saturate together, so
saturation never rotates the commanded wrench.

`(angle, command)` and `(angle +- pi, -command)` are the same thrust: the
allocator can swing a duct half a turn and reverse its propeller instead of
crossing zero. At station keeping the lateral command is a few thousandths and
changes sign every cycle, so the controller keeps the representation nearest
to the current pose (`make_continuous`); without it the ducts swing 180 deg on
every control period and never settle.

The firmware's `thrust_lib.c` contains a similar vector allocation for four
servo-steered ducts, but it is never called and its coefficient matrices are
placeholders, so the geometric inversion above is used.

## Run

```
ros2 launch auv_control auv_control.launch.py
ros2 launch nav nav_demo.launch.py      # simulator + auv_control + navigator
```

## Keyboard teleoperation

`keyboard_teleop` publishes `cmd_vel` from single key presses, which is handy
for steering the AUV while collecting camera data:

```
ros2 launch auv_control auv_control.launch.py        # terminal 1
ros2 launch auv_control keyboard_teleop.launch.py    # terminal 2
```

| Key | Command |
| --- | --- |
| `w` / `s` | surge forward / reverse |
| `a` / `d` | sway left / right |
| `r` / `f` | heave up / down |
| `q` / `e` | yaw left / right |
| `space` | all stop |
| `+` / `-` | increase / decrease the speed scale (0.1x .. 2x) |
| `Ctrl-C` | quit and command zero thrust |

The command is latched and republished at 20 Hz until changed, so one key
press moves the vehicle continuously. Initial speeds (`surge_speed`,
`sway_speed`, `heave_speed`, `yaw_speed`) are launch arguments; the `+`/`-`
scale multiplies them at runtime. The node reads stdin when it is a terminal
and otherwise falls back to `/dev/tty`, so it also works under `ros2 launch`;
it needs a controlling terminal to read keys from.

## Tests

```
colcon test --packages-select auv_control
```

`test/test_allocation.py` rotates the CAD thrust axes with the joint angles
and checks the resulting wrench: pure surge/sway/yaw produce no vertical
force, pure heave cancels laterally, saturation keeps the direction, and the
continuity rule keeps the thrust vector while holding the ducts still.
