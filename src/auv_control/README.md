# auv_control

Low-level thruster motion control for the hybrid AUV in the Stonefish
simulator, following the AUV-v5 board firmware
([walker_632/auv-v5-board](https://gitee.com/walker_632/auv-v5-board),
`remote_version/User`).

```
cmd_vel ──► station_keeping ──► cmd_vel_hold ──► velocity_loop ──► cmd_vel_tracked
                ▲                                     ▲                  │
                │                                     │                  ▼
        odometry (30 Hz, NED) ────────────────────────┘        thruster_controller
                                                                          │
                                                    thruster_setpoints    │ (4 setpoints)
                                                    + servos, servo_pulse_us
                                                                          ▼
                     thruster_states ─────────────────────────► thruster_speed_loop
                                                                          │
                                                                          ├─► /thrusters
                                                                          └─► esc_pulse_us
```

`station_keeping` is the pose outer loop, `velocity_loop` the body-velocity
inner loop and `thruster_speed_loop` the per-duct rotor-speed loop. The
velocity and speed loops can be bypassed with
`velocity_loop_enabled:=false` / `thruster_speed_loop_enabled:=false`;
`hold_position:=false` turns `station_keeping` into a pure relay (it stays in
the path so the topic layout does not change).

## Interface

| Topic | Type | Direction |
| --- | --- | --- |
| `cmd_vel` | `geometry_msgs/Twist` | in (`station_keeping`) |
| `/stonefish_ros2/GIRONA500/odometry` | `nav_msgs/Odometry` | in (`station_keeping`, `velocity_loop`) |
| `cmd_vel_hold` | `geometry_msgs/Twist` | internal (pose loop output) |
| `cmd_vel_tracked` | `geometry_msgs/Twist` | internal (velocity loop output) |
| `thruster_setpoints` | `std_msgs/Float64MultiArray` (4) | internal (allocated, normalised) |
| `/stonefish_ros2/GIRONA500/thruster_states` | `stonefish_ros2/ThrusterState` | in (`thruster_speed_loop`) |
| `/stonefish_ros2/GIRONA500/thrusters` | `std_msgs/Float64MultiArray` (4) | out (`thruster_speed_loop`) |
| `/stonefish_ros2/GIRONA500/servos` | `sensor_msgs/JointState` (4) | out (`thruster_controller`) |
| `esc_pulse_us` | `std_msgs/Float64MultiArray` (4) | out (`thruster_speed_loop`) |
| `servo_pulse_us` | `std_msgs/Float64MultiArray` (4) | out (`thruster_controller`) |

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
(`hold_position:=true`). It forwards `cmd_vel` to the velocity loop unchanged
while commands keep arriving; once none has arrived for `manual_timeout` (0.5 s), it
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
0.5 s to swing and react badly to per-period sign changes. Roll and pitch have
no attitude loop; they are only rate-damped by the velocity loop's roll/pitch
channels, which the allocator turns into a differential duct tilt.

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
+-40 deg) because the four ducts provide little roll/pitch authority; the
+position loop compensates for the attitude rather than damping it. The
+roll/pitch damping channels described below were added to reduce that
+oscillation.

## Velocity and rotor-speed inner loops

Without them the chain is open loop at the actuator level: a velocity command
is scaled by `max_surge`/`max_sway`/`max_heave`/`max_yaw` and allocated, and
what the vehicle actually does is decided by the thrust curve, drag, buoyancy
and the current. The two inner loops turn the chain into a cascade.

### `velocity_loop` (body-velocity inner loop)

It compares the command from `station_keeping` (or the navigator) with the
body velocity in the odometry and adds a PI correction to the feedforward
command. The reference is passed through as feedforward, so with the loop
disabled or without feedback the vehicle gets exactly the old command. Gains
are `kp_linear`/`ki_linear` (surge/sway/heave) and `kp_angular`/`ki_angular`
(yaw rate); the output is clipped to the same saturation speeds as the
thruster controller, and the integral uses conditional integration so it does
not wind up while the command is saturated. `velocity_integral_limit` caps the
integral contribution.

`velocity_command_filter` is an optional first-order low pass on the published
command (0 disables it, the default). It was tested at 0.15 s against a
0.8 Hz roll oscillation: in the turn-and-release test it reduced roll
peak-to-peak during turns (e.g. 50 -> 36 deg), but in the full maneuver
sequence it did not reduce the oscillation (roll-rate rms 0.53 -> 0.83 rad/s,
servo slew p95 342 -> 364 deg/s) because 0.15 s only attenuates a 0.8 Hz mode
by about 20 % and adds phase lag to the loop. It is therefore off by default;
the command-timeout path always bypasses it so a dead upstream cuts thrust
immediately.

The heave channel is the depth-rate inner loop: depth itself is still the
outer loop (`hold_z` in `station_keeping`, or the navigator's waypoint).
Because the velocity loop removes the steady velocity offset, `ki_pos` can
usually be set to 0 in cascade mode; both integrators at once is a type-2
loop and needs more damping.

The same applies to the navigator's `heave_bias` (-0.14 by default): in the
open-loop chain it was a thrust feedforward cancelling buoyancy, but in the
cascade it is a real downward velocity reference that the inner integral has
to cancel again. Set `heave_bias:=0.0` when the velocity loop is enabled.

The roll and pitch rate channels are rate dampers, not attitude regulators:
their reference is zero (no node commands a roll/pitch rate), so the loop
outputs a correction proportional to the measured rate. `kp_roll` and
`kp_pitch` (1.0) set how much of the measured rate is fed back, `max_roll` and
`max_pitch` (2 rad/s) normalise it, and `roll_pitch_gain` (0.5) in the
thruster controller sets how much differential duct tilt that buys. The
integrals default to zero because integrating a rate is an angle demand,
which an attitude-free damper does not want. The damping only works while
`velocity_loop` is enabled: with it bypassed the Twist angular x/y stay zero.

The gains were swept in the simulator (turn-and-release plus 1 m/s current)
with everything else fixed: at 0/0.5/1.0 the roll-rate rms fell
0.56/0.45/0.31 rad/s and the peak roll 47/47/31 deg, with yaw tracking
unchanged (rms error 0.25/0.27/0.26 rad/s). At 1.5 the vehicle oscillated
badly under the current (roll 78 deg, pitch 86 deg), so 1.0 is the default.

The odometry twist is body frame NED in Stonefish (x forward, y starboard,
z down), while `cmd_vel` is REP-103 (x forward, y port, z up). The node
converts between them. Set `odom_twist_frame:=body_rep103` when the feedback
driver already publishes REP-103 body velocities.

With no fresh command the output is zero; with no fresh odometry it is the
feedforward command, i.e. the loop degrades to the open-loop behaviour rather
than stopping the vehicle while the outer loop is still running.

### `thruster_speed_loop` (rotor-speed inner loop)

`thruster_controller` publishes the allocated normalised setpoints on
`thruster_setpoints`; this node turns each one into a target rotor speed
(`setpoint * max_rpm`, 4000 rpm in `auv_hybrid.scn`) and closes a PI loop on
the `rpm` field of `thruster_states`. The output is the normalised setpoint
sent to Stonefish and the ESC pulse-width stream (`esc_pulse_us`). Since the
loop owns the final command, `thruster_controller` is started with
`publish_esc:=false` so the two do not both write `esc_pulse_us`.

The simulator's rotor model is already a first-order lag
(`rotor_dynamics type="first_order"`, 0.15 s), so in simulation the visible
difference is modest and the loop mainly rejects the thrust changes caused by
inflow velocity and model mismatch. On the vehicle the ESC has no tachometer
loop, so this is where the closed loop actually matters. RPM is used rather
than thrust because a tachometer is a direct measurement; the telemetry also
carries `thrust` and `torque` if a current/thrust-based loop is preferred.
If telemetry is missing or stale the node forwards the setpoint unchanged
(feedforward); if the setpoint itself times out it commands zero.

### Real water

Everything is parameterised by topics: point `odom_topic` at the DVL/INS
driver and set `odom_twist_frame` to its convention. A DVL gives body
velocity, not pose, so the pose outer loop (`station_keeping`) additionally
needs dead reckoning or an INS plus a depth/pressure sensor; without a pose
source run with `hold_position:=false` and use `velocity_loop` as the
autopilot. The `max_*` values remain the saturation references and must be
set to the vehicle's real envelope.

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
pulse width, which is what `esc_pulse_us` reports. In the cascade this
conversion happens on the output of `thruster_speed_loop`, i.e. the pulse
width follows the loop-corrected command; `thruster_controller` keeps doing it
only when run standalone (`publish_esc:=true`, the default). The simulator
itself still receives the normalized command, because the Stonefish thruster
model takes a normalized setpoint and applies its own thrust curve. The joint
angle is the deviation from the CAD pose, so `servo_pulse_us` reports
`pi/2 + angle`.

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

### Roll and pitch damping

The ducts sit at the hull corners, so their vertical thrust also produces roll
and pitch moments. A normalized roll and pitch demand adds a differential to
the vertical component of each duct:

```
v_i = heave + roll_pitch_gain * (pitch * x_sign_i - roll * y_sign_i)
```

with `(x_sign, y_sign)` = (+,-), (+,+), (-,+), (-,-) for bow-port,
bow-starboard, stern-starboard and stern-port. Positive roll pushes the
starboard pair down and the port pair up; positive pitch raises the bow pair
and lowers the stern pair. The differential sums to zero, so heave and the
horizontal mix are unchanged, and the ducts saturate together because the
peak normalization already covers the largest total. Signs are in the
Stonefish body frame (positive roll = starboard down, positive pitch = nose
up), which is why the thruster controller negates the REP-103 pitch rate on
the way in.

This gives rate damping only, not attitude hold: the wing of authority is a
few tenths of a newton-metre per normalized unit, enough to take the edge off
the ~0.8 Hz roll mode but not to roll the vehicle to a set angle.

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
`test/test_station_keeping.py` pins the NED/REP-103 sign conventions.

`test/test_velocity_loop.py` checks the same conventions for the velocity
inner loop, that the reference is passed through as feedforward, the
correction direction, saturation and the anti-windup of the integrator.
`test/test_thruster_speed_loop.py` runs the rpm loop against a first-order
rotor with the simulator's 0.15 s time constant and checks tracking, clamping
and anti-windup.
