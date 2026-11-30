#!/usr/bin/env python3
"""Collect language-conditioned navigation episodes in the shallow-sea scene.

The node owns the whole episode loop:

  1. sample a target mine and a collision-free start pose,
  2. respawn the AUV there through ``/stonefish_ros2/respawn_robot``,
  3. generate an English instruction that uniquely identifies the mine,
  4. follow an A* path at ~0.4 m/s while recording RGB + FLS + state/action
     at 10 Hz into the USIM-style ``pkl + images`` layout.

Typical use (simulation and controller already running)::

    # terminal 1
    ros2 launch auv_hybrid_description shallow_sea.launch.py
    # terminal 2
    ros2 launch auv_control auv_control.launch.py hold_position:=false
    # terminal 3
    source /opt/ros/humble/setup.bash
    source install/setup.bash
    python3 tools/vln/vln_record.py --out /home/tyx/ros2_ws/vln_dataset/raw

The controller publishes ``<robot>/thrusters`` and ``<robot>/servos``; those
commands (not the lagging simulator states) are what the dataset stores as the
imitation action, while ``servo_states`` / ``thruster_states`` provide the
measured state.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import queue
import shutil
import sys
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import FluidPressure, Image, Imu, JointState, Range
from std_msgs.msg import Float64MultiArray
from stonefish_ros2.msg import DVL, ThrusterState
from stonefish_ros2.srv import Respawn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vln_common as vc  # noqa: E402

JOINT_NAMES = ('TiltBowPort', 'TiltBowStarboard',
               'TiltSternStarboard', 'TiltSternPort')


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _float_list(values):
    return [float(v) for v in values]


def ordered_joints(msg: JointState, names=JOINT_NAMES):
    """Return (position, velocity) in the fixed Tilt* order.

    ``/servos`` (the controller command topic) carries positions but no
    velocity/effort, so the message arrays cannot be zipped against each
    other; index them explicitly and fall back to zero for missing fields.
    """
    pos = [0.0] * len(names)
    vel = [0.0] * len(names)
    n = min(len(msg.name), len(msg.position))
    for k in range(n):
        short = msg.name[k].split('/')[-1]
        if short in names:
            i = names.index(short)
            pos[i] = float(msg.position[k])
            if k < len(msg.velocity):
                vel[i] = float(msg.velocity[k])
    return pos, vel


def encode_image(msg: Image, want_three_channels=True):
    """ROS Image -> numpy array (native channel order, no conversion)."""
    if msg.encoding in ('rgb8', 'bgr8'):
        return np.frombuffer(msg.data, np.uint8).reshape(
            msg.height, msg.width, 3)
    if msg.encoding in ('mono8', '8UC1'):
        arr = np.frombuffer(msg.data, np.uint8).reshape(
            msg.height, msg.width)
        if want_three_channels:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        return arr
    raise ValueError(f'unsupported image encoding {msg.encoding}')


def make_reliable_qos(depth=5):
    return QoSProfile(depth=depth,
                      reliability=ReliabilityPolicy.RELIABLE,
                      history=HistoryPolicy.KEEP_LAST)


@dataclass
class Episode:
    index: int
    task_code: str
    instruction: str
    target: vc.Mine
    start: tuple
    goal: tuple
    path: list
    waypoints: list
    out_dir: str
    frames: int = 0
    started: float = 0.0
    success: bool = False
    reason: str = ''


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class VLNRecorder(Node):

    def __init__(self, args):
        super().__init__('vln_recorder')
        self.args = args
        self.robot = args.robot_name
        self.ns = f'/stonefish_ros2/{self.robot}'

        self.mines = vc.load_mines(args.scene_file)
        if not self.mines:
            raise RuntimeError(f'no mines found in {args.scene_file}')
        self.rng = np.random.default_rng(args.seed)
        self.task_pool = list(self.mines)
        self.rng.shuffle(self.task_pool)

        # --- sensor caches -------------------------------------------------
        self.ego = None
        self.ego_stamp = None
        self.fls = None
        self.fls_stamp = None
        self.odom = None
        self.odom_stamp = None
        self.dvl = None
        self.altitude = None
        self.imu = None
        self.pressure = None
        self.servo_state = None
        self.thruster_state = None
        self.thruster_rpm = None
        self.thruster_cmd = None
        self.servo_cmd = None

        img_qos = make_reliable_qos()
        self.create_subscription(
            Image, f'{self.ns}/d456/color/image_color', self.on_ego, img_qos)
        self.create_subscription(
            Image, f'{self.ns}/fls/image', self.on_fls, img_qos)
        self.create_subscription(
            Odometry, f'{self.ns}/odometry', self.on_odom, 10)
        self.create_subscription(DVL, f'{self.ns}/dvl', self.on_dvl, 10)
        self.create_subscription(
            Range, f'{self.ns}/dvl/altitude', self.on_altitude, 10)
        self.create_subscription(Imu, f'{self.ns}/imu', self.on_imu, 10)
        self.create_subscription(
            FluidPressure, f'{self.ns}/pressure', self.on_pressure, 10)
        self.create_subscription(
            JointState, f'{self.ns}/servo_states', self.on_servo_state, 10)
        self.create_subscription(
            ThrusterState, f'{self.ns}/thruster_states',
            self.on_thruster_state, 10)
        self.create_subscription(
            Float64MultiArray, f'{self.ns}/thrusters', self.on_thruster_cmd, 10)
        self.create_subscription(
            JointState, f'{self.ns}/servos', self.on_servo_cmd, 10)

        self.cmd_pub = self.create_publisher(Twist, args.cmd_vel_topic, 10)
        self.respawn = self.create_client(Respawn, '/stonefish_ros2/respawn_robot')
        if not self.respawn.wait_for_service(timeout_sec=10.0):
            raise RuntimeError('respawn_robot service not available')

        self.state = 'wait'
        self.episode = None
        self.episode_counter = 0
        self.next_episode_time = 0.0
        self.last_sample_time = 0.0
        self.last_tick = 0.0
        self.settle_until = 0.0
        self.waypoint_index = 0
        self.waypoint_started = 0.0
        self.dry_run_deadline = None

        os.makedirs(args.out, exist_ok=True)
        self.summary_path = os.path.join(args.out, 'summary.jsonl')
        self.get_logger().info(
            f'{len(self.mines)} mines loaded from {args.scene_file}; '
            f'writing to {args.out}')

        # Disk I/O runs on its own thread; at 10 Hz the JPEG/PNG encodes were
        # otherwise stretching the sample period to ~8 Hz.
        self.write_queue = queue.Queue(maxsize=64)
        self.writer_error = None
        self.writer = threading.Thread(target=self._writer_loop, daemon=True)
        self.writer.start()

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def on_ego(self, msg):
        try:
            self.ego = encode_image(msg)          # RGB, converted at save time
            self.ego_encoding = msg.encoding
            self.ego_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        except Exception as exc:  # pragma: no cover - defensive
            self.get_logger().warn(f'ego decode failed: {exc}')

    def on_fls(self, msg):
        try:
            self.fls = encode_image(msg, want_three_channels=False)
            self.fls_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        except Exception as exc:  # pragma: no cover
            self.get_logger().warn(f'fls decode failed: {exc}')

    def on_odom(self, msg):
        p = msg.pose.pose
        self.odom = {
            'position': [p.position.x, p.position.y, p.position.z],
            'orientation': [p.orientation.x, p.orientation.y,
                            p.orientation.z, p.orientation.w],
            'velocity': [msg.twist.twist.linear.x, msg.twist.twist.linear.y,
                         msg.twist.twist.linear.z],
            'angular_velocity': [msg.twist.twist.angular.x,
                                 msg.twist.twist.angular.y,
                                 msg.twist.twist.angular.z],
        }
        self.odom_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def on_dvl(self, msg):
        self.dvl = {
            'velocity': [msg.velocity.x, msg.velocity.y, msg.velocity.z],
            'altitude': float(msg.altitude),
        }

    def on_altitude(self, msg):
        self.altitude = float(msg.range)

    def on_imu(self, msg):
        a = msg.angular_velocity
        l = msg.linear_acceleration
        self.imu = {
            'angular_velocity': [a.x, a.y, a.z],
            'linear_acceleration': [l.x, l.y, l.z],
        }

    def on_pressure(self, msg):
        self.pressure = float(msg.fluid_pressure)

    def on_servo_state(self, msg):
        pos, vel = ordered_joints(msg)
        self.servo_state = (pos, vel)

    def on_thruster_state(self, msg):
        # The simulator reports the setpoint in rad/s (command * 418.879 for
        # these T200s); keep it only for diagnostics.  The U0-style ``pwm``
        # state/action uses the normalised controller command instead.
        self.thruster_state = _float_list(msg.setpoint)
        self.thruster_rpm = _float_list(msg.rpm)

    def on_thruster_cmd(self, msg):
        self.thruster_cmd = _float_list(msg.data)

    def on_servo_cmd(self, msg):
        pos, _ = ordered_joints(msg)
        self.servo_cmd = pos

    # ------------------------------------------------------------------
    # Episode setup
    # ------------------------------------------------------------------
    def data_ready(self):
        return (self.ego is not None and self.fls is not None
                and self.odom is not None and self.dvl is not None
                and self.imu is not None and self.pressure is not None
                and self.servo_state is not None
                and self.servo_cmd is not None
                and self.thruster_cmd is not None)

    def respawn_robot(self, pose):
        request = Respawn.Request()
        request.name = self.robot
        request.origin.position.x = float(pose[0])
        request.origin.position.y = float(pose[1])
        request.origin.position.z = float(pose[2])
        q = vc.quat_from_yaw(pose[3])
        request.origin.orientation.x = q[0]
        request.origin.orientation.y = q[1]
        request.origin.orientation.z = q[2]
        request.origin.orientation.w = q[3]
        future = self.respawn.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        if not future.done() or future.result() is None:
            raise RuntimeError('respawn service call failed')
        if not future.result().success:
            raise RuntimeError(future.result().message)
        self.get_logger().info(
            f'respawned at ({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f}, '
            f'yaw {pose[3]:.2f})')

    def build_waypoints(self, path, start, goal):
        """Attach a linearly interpolated depth and yaw to each A* waypoint."""
        points = list(path)
        if not points:
            points = [(start[0], start[1]), (goal[0], goal[1])]
        # Make sure the final waypoint is exactly the goal.
        if math.hypot(points[-1][0] - goal[0], points[-1][1] - goal[1]) > 1e-3:
            points.append((goal[0], goal[1]))
        n = len(points)
        waypoints = []
        for i, (x, y) in enumerate(points):
            t = i / max(1, n - 1)
            z = start[2] + (goal[2] - start[2]) * t
            if i < n - 1:
                nx, ny = points[i + 1]
                yaw = math.atan2(ny - y, nx - x)
            else:
                yaw = goal[3]
            waypoints.append((float(x), float(y), float(z), float(yaw)))
        return waypoints

    def pick_episode(self):
        target = self.task_pool[self.episode_counter % len(self.task_pool)]
        if self.args.target:
            target = next((m for m in self.mines
                           if m.name == self.args.target), target)
        start = None
        for _ in range(20):
            start = vc.sample_start(
                target, self.mines, self.rng,
                min_dist=self.args.min_start, max_dist=self.args.max_start,
                behind_prob=self.args.behind_prob,
                yaw_spread=self.args.yaw_spread,
                behind_spread=self.args.behind_spread)
            if start is not None:
                break
        if start is None:
            raise RuntimeError(f'could not sample a start pose near {target.name}')

        goal = vc.make_goal(target, start[:2],
                            approach=self.args.goal_distance,
                            height=self.args.goal_height)
        path = vc.plan_path(start[:2], goal[:2], self.mines,
                            bounds=self.args.bounds,
                            clearance=self.args.clearance, ignore=target)
        waypoints = self.build_waypoints(path, start, goal)
        instruction, task_code = vc.generate_instruction(
            target, start[:2], start[3], self.mines, self.rng)

        index = self.episode_counter
        ep_dir = os.path.join(self.args.out, f'episode_{index:04d}')
        return Episode(
            index=index,
            task_code=task_code,
            instruction=instruction,
            target=target,
            start=start,
            goal=goal,
            path=path,
            waypoints=waypoints,
            out_dir=ep_dir,
        )

    def start_episode(self, episode: Episode):
        if os.path.isdir(episode.out_dir):
            shutil.rmtree(episode.out_dir)
        os.makedirs(os.path.join(episode.out_dir, 'images', 'ego'),
                    exist_ok=True)
        os.makedirs(os.path.join(episode.out_dir, 'images', 'fls'),
                    exist_ok=True)

        self.respawn_robot(episode.start)
        self.episode = episode
        self.state = 'settle'
        self.settle_until = time.monotonic() + self.args.settle_time
        self.publish_zero()
        self.get_logger().info(
            f'episode {episode.index}: target={episode.target.name} '
            f'({episode.target.color}/{episode.target.model}), '
            f'waypoints={len(episode.waypoints)}\n'
            f'  instruction: "{episode.instruction}"\n'
            f'  start={tuple(round(v, 2) for v in episode.start)} '
            f'goal={tuple(round(v, 2) for v in episode.goal)}')

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------
    def publish_zero(self):
        self.cmd_pub.publish(Twist())

    def current_pose(self):
        p = self.odom['position']
        q = self.odom['orientation']
        return p[0], p[1], p[2], vc.yaw_from_quat(q)

    def control(self, episode: Episode, now: float):
        x, y, z, yaw = self.current_pose()
        if self.waypoint_index >= len(episode.waypoints):
            return True

        wp = episode.waypoints[self.waypoint_index]
        final = self.waypoint_index == len(episode.waypoints) - 1
        dx, dy = wp[0] - x, wp[1] - y
        dist_xy = math.hypot(dx, dy)

        # Advance through the path once the current point is reached.
        if dist_xy < self.args.waypoint_tolerance and not final:
            self.waypoint_index += 1
            self.waypoint_started = now
            wp = episode.waypoints[self.waypoint_index]
            final = self.waypoint_index == len(episode.waypoints) - 1
            dx, dy = wp[0] - x, wp[1] - y
            dist_xy = math.hypot(dx, dy)

        yaw_des = wp[3] if final else math.atan2(dy, dx)
        yaw_err = vc.wrap(yaw_des - yaw)
        bx, by = vc.body_error(dx, dy, yaw)

        if abs(yaw_err) > 1.0:
            vx, vy = 0.0, 0.0
        else:
            vx = float(np.clip(0.9 * bx, -self.args.max_surge,
                               self.args.max_surge))
            vy = float(np.clip(0.9 * by, -self.args.max_sway,
                               self.args.max_sway))

        yaw_rate = float(np.clip(1.2 * yaw_err, -self.args.max_yaw,
                                 self.args.max_yaw))
        vz = float(np.clip(0.8 * (wp[2] - z), -self.args.max_heave,
                           self.args.max_heave))

        # A vertical sonar reading below 0.3 m means the hull is scraping the
        # sand; override the depth loop and climb.
        if self.dvl is not None and self.dvl['altitude'] < 0.3:
            vz = -self.args.max_heave
        if z < 0.8 or z > 6.0:
            self.finish_episode(False, 'left depth envelope')
            return True

        # Mild action noise: diversifies trajectories without hurting them.
        vx *= 1.0 + float(self.rng.normal(0.0, 0.04))
        yaw_rate += float(self.rng.normal(0.0, 0.015))
        vx = float(np.clip(vx, -self.args.max_surge, self.args.max_surge))
        yaw_rate = float(np.clip(yaw_rate, -self.args.max_yaw,
                                 self.args.max_yaw))

        # thruster_controller documents its Twist as REP-103 (x forward,
        # y left, z up, yaw CCW), while all our geometry is in the Stonefish
        # NED body frame (y starboard, z down, yaw clockwise).  Flip the
        # three axes that differ; verified against odometry in the sim.
        twist = Twist()
        twist.linear.x = vx
        twist.linear.y = -vy
        twist.linear.z = -vz
        twist.angular.z = -yaw_rate
        self.cmd_pub.publish(twist)

        if final:
            if (dist_xy < self.args.goal_tolerance
                    and abs(wp[2] - z) < self.args.goal_z_tolerance
                    and abs(yaw_err) < self.args.goal_yaw_tolerance):
                self.finish_episode(True, 'goal reached')
                return True
        elif now - self.waypoint_started > self.args.waypoint_timeout:
            self.finish_episode(False, 'waypoint timeout')
            return True

        if now - episode.started > self.args.episode_timeout:
            self.finish_episode(False, 'episode timeout')
            return True
        return False

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------
    def save_sample(self, episode: Episode, done: int, now: float):
        if not self.data_ready():
            return
        n = episode.frames
        ego_rel = os.path.join('images', 'ego', f'{n:06d}.jpg')
        fls_rel = os.path.join('images', 'fls', f'{n:06d}.png')

        joint_pos, joint_v = self.servo_state
        # U0's state.pwm is the normalised thruster command, not the internal
        # rad/s setpoint, so state and action use the same value.
        pwm_cmd = (self.thruster_cmd
                   if self.thruster_cmd is not None
                   else self.thruster_state)
        pwm_state = pwm_cmd
        servo_cmd = (self.servo_cmd
                     if self.servo_cmd is not None else joint_pos)

        sample = {
            'timestamp': float(now - episode.started),
            'instruction': episode.instruction,
            'task_code': episode.task_code,
            'target_name': episode.target.name,
            'observation': {
                'image': {
                    'ego': ego_rel,
                    'fls': fls_rel,
                    'ego_stamp': self.ego_stamp,
                    'fls_stamp': self.fls_stamp,
                },
                'state': {
                    'odom': self.odom,
                    'joint_pos': joint_pos,
                    'joint_v': joint_v,
                    'pwm': _float_list(pwm_state),
                    'thruster_setpoint_sim': _float_list(self.thruster_state)
                    if self.thruster_state is not None else [],
                    'thruster_rpm': _float_list(getattr(self, 'thruster_rpm', [])),
                    'dvl_v': list(self.dvl['velocity']),
                    'dvl_h': float(self.dvl['altitude']),
                    'imu_av': list(self.imu['angular_velocity']),
                    'imu_la': list(self.imu['linear_acceleration']),
                    'pressure': float(self.pressure),
                },
            },
            'action': {
                'joint_pos': _float_list(servo_cmd),
                'pwm': _float_list(pwm_cmd),
            },
            'goal': {
                'position': [float(v) for v in episode.goal[:3]],
                'orientation': list(vc.quat_from_yaw(episode.goal[3])),
            },
            'done': int(done),
            'success': bool(done),
        }
        task = (episode.out_dir, n, self.ego.copy(), self.fls.copy(),
                getattr(self, 'ego_encoding', ''), sample)
        self.write_queue.put(task)
        episode.frames += 1

    def _writer_loop(self):
        while True:
            task = self.write_queue.get()
            try:
                if task is None:
                    return
                out_dir, n, ego, fls, encoding, sample = task
                ego_rel = sample['observation']['image']['ego']
                fls_rel = sample['observation']['image']['fls']
                # 640x400 is far above the 224x224 model input but keeps the
                # JPEG encode cheap.
                if ego.shape[1] > 640:
                    ego = cv2.resize(ego, (640, 400),
                                     interpolation=cv2.INTER_AREA)
                if encoding == 'rgb8':
                    ego = cv2.cvtColor(ego, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(out_dir, ego_rel), ego,
                            [cv2.IMWRITE_JPEG_QUALITY, self.args.jpeg_quality])
                cv2.imwrite(os.path.join(out_dir, fls_rel), fls,
                            [cv2.IMWRITE_PNG_COMPRESSION, 1])
                with open(os.path.join(out_dir, f'{n:06d}.pkl'), 'wb') as fh:
                    pickle.dump(sample, fh, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception as exc:  # pragma: no cover - defensive
                self.writer_error = exc
                self.get_logger().error(f'writer failed: {exc}')
            finally:
                self.write_queue.task_done()
                if task is None:
                    return

    def finish_episode(self, success: bool, reason: str):
        episode = self.episode
        if episode is None:
            return
        now = time.monotonic()
        # Avoid appending a near-duplicate frame when the periodic sample just
        # fired; the pkl's ``done`` flag is informational only.
        if now - self.last_sample_time > 0.5 / max(self.args.sample_rate, 1.0):
            self.save_sample(episode, 1 if success else 0, now)
        self.write_queue.join()      # flush before writing meta.json
        self.publish_zero()
        episode.success = success
        episode.reason = reason
        duration = max(0.0, now - episode.started)
        meta = {
            'episode_index': episode.index,
            'instruction': episode.instruction,
            'task_code': episode.task_code,
            'target': episode.target.name,
            'target_color': episode.target.color,
            'target_model': episode.target.model,
            'target_xyz': [episode.target.x, episode.target.y, episode.target.z],
            'start': list(episode.start),
            'goal': list(episode.goal),
            'waypoints': [list(w) for w in episode.waypoints],
            'frames': episode.frames,
            'duration': duration,
            'success': success,
            'reason': reason,
        }
        with open(os.path.join(episode.out_dir, 'meta.json'), 'w') as fh:
            json.dump(meta, fh, indent=2)
        with open(self.summary_path, 'a') as fh:
            fh.write(json.dumps(meta) + '\n')
        self.get_logger().info(
            f'episode {episode.index} finished ({reason}), '
            f'{episode.frames} frames, {duration:.1f} s, '
            f'success={success}')
        self.episode = None
        self.episode_counter += 1
        self.state = 'wait'
        self.next_episode_time = time.monotonic() + self.args.episode_gap

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def tick(self):
        now = time.monotonic()
        if self.state == 'wait':
            if now < self.next_episode_time:
                return
            if not self.data_ready():
                if int(now) % 5 == 0:
                    missing = [k for k, v in (
                        ('ego', self.ego), ('fls', self.fls),
                        ('odom', self.odom), ('dvl', self.dvl),
                        ('imu', self.imu), ('pressure', self.pressure),
                        ('servo_state', self.servo_state),
                        ('servo_cmd', self.servo_cmd),
                        ('thruster_cmd', self.thruster_cmd)) if v is None]
                    self.get_logger().info(
                        f'waiting for data: {", ".join(missing)}',
                        throttle_duration_sec=5.0)
                return
            if self.args.dry_run:
                self.start_dry_run()
                return
            if self.episode_counter >= self.args.episodes:
                self.state = 'done'
                self.get_logger().info(
                    f'collected {self.episode_counter} episodes')
                return
            episode = self.pick_episode()
            self.start_episode(episode)

        elif self.state == 'settle':
            self.publish_zero()
            if now >= self.settle_until:
                self.episode.started = now
                self.last_sample_time = now - 10.0
                self.waypoint_index = 0
                self.waypoint_started = now
                self.state = 'run'
                self.get_logger().info(
                    f'episode {self.episode.index}: recording started')

        elif self.state == 'run':
            if self.args.dry_run:
                if now - self.last_sample_time >= 1.0 / self.args.sample_rate:
                    self.save_sample(self.episode, 0, now)
                    self.last_sample_time = now
                if now >= self.dry_run_deadline:
                    self.finish_episode(True, 'dry run complete')
                    self.state = 'done'
                return
            finished = self.control(self.episode, now)
            if not finished and now - self.last_sample_time >= \
                    1.0 / self.args.sample_rate:
                self.save_sample(self.episode, 0, now)
                self.last_sample_time = now

    def start_dry_run(self):
        episode = self.pick_episode()
        # Keep the current pose; only exercise the recording path.
        self.episode = episode
        os.makedirs(os.path.join(episode.out_dir, 'images', 'ego'),
                    exist_ok=True)
        os.makedirs(os.path.join(episode.out_dir, 'images', 'fls'),
                    exist_ok=True)
        self.episode.started = time.monotonic()
        self.last_sample_time = 0.0
        self.dry_run_deadline = time.monotonic() + self.args.dry_run_seconds
        self.state = 'run'
        self.get_logger().info(
            f'dry run: recording {self.args.dry_run_seconds:.1f} s')

    def run(self):
        period = 1.0 / max(self.args.control_rate, 1.0)
        while rclpy.ok() and self.state != 'done':
            rclpy.spin_once(self, timeout_sec=max(0.0, period / 2))
            now = time.monotonic()
            if now - self.last_tick >= period:
                self.last_tick = now
                self.tick()
        return 0

    def close_writer(self):
        if self.writer.is_alive():
            self.write_queue.put(None)
            self.writer.join(timeout=30.0)
        if self.writer_error is not None:
            self.get_logger().error(f'writer error: {self.writer_error}')


def parse_args(argv):
    here = os.path.dirname(os.path.abspath(__file__))
    default_scene = os.path.join(
        '/home/tyx/ros2_ws/sim_data/underwater_test/shallow_sea.scn')
    parser = argparse.ArgumentParser(
        description='Collect language-conditioned navigation episodes.')
    parser.add_argument('--out', default='/home/tyx/ros2_ws/vln_dataset/raw')
    parser.add_argument('--scene-file', default=default_scene)
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--target', default=None,
                        help='force one mine name, e.g. MineSeaA')
    parser.add_argument('--robot-name', default='GIRONA500')
    parser.add_argument('--cmd-vel-topic', default='cmd_vel')
    parser.add_argument('--sample-rate', type=float, default=10.0)
    parser.add_argument('--control-rate', type=float, default=50.0)
    parser.add_argument('--episode-timeout', type=float, default=120.0)
    parser.add_argument('--waypoint-timeout', type=float, default=40.0)
    parser.add_argument('--episode-gap', type=float, default=1.0)
    parser.add_argument('--settle-time', type=float, default=3.0)
    parser.add_argument('--min-start', type=float, default=4.0)
    parser.add_argument('--behind-prob', type=float, default=0.2)
    parser.add_argument('--yaw-spread', type=float, default=1.2)
    parser.add_argument('--behind-spread', type=float, default=0.9)
    parser.add_argument('--max-start', type=float, default=8.0)
    parser.add_argument('--goal-distance', type=float, default=2.2)
    parser.add_argument('--goal-height', type=float, default=0.8)
    parser.add_argument('--bounds', type=float, default=22.0)
    parser.add_argument('--clearance', type=float, default=0.9)
    parser.add_argument('--waypoint-tolerance', type=float, default=0.5)
    parser.add_argument('--goal-tolerance', type=float, default=0.45)
    parser.add_argument('--goal-z-tolerance', type=float, default=0.30)
    parser.add_argument('--goal-yaw-tolerance', type=float, default=0.30)
    parser.add_argument('--max-surge', type=float, default=0.8)
    parser.add_argument('--max-sway', type=float, default=0.4)
    parser.add_argument('--max-heave', type=float, default=0.45)
    parser.add_argument('--max-yaw', type=float, default=0.6)
    parser.add_argument('--jpeg-quality', type=int, default=92)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dry-run', action='store_true',
                        help='record the current pose, no respawn or motion')
    parser.add_argument('--dry-run-seconds', type=float, default=5.0)
    parser.add_argument('--list-mines', action='store_true')
    return parser.parse_known_args(argv)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args, ros_args = parse_args(argv)
    if args.list_mines:
        for m in vc.load_mines(args.scene_file):
            print(f'{m.name:16s} {m.color:6s} {m.model:9s} '
                  f'({m.x:6.2f}, {m.y:6.2f}) base_z={m.z:.3f}')
        return 0
    rclpy.init(args=ros_args)
    node = None
    try:
        node = VLNRecorder(args)
        return node.run()
    except KeyboardInterrupt:
        return 0
    finally:
        if node is not None:
            node.close_writer()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    sys.exit(main())
