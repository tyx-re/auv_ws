#!/usr/bin/env python3
"""Convert raw VLN episodes into a LeRobot v2.1 dataset.

The output is the exact layout read by GR00T / U0 (``gr00t.data.dataset``):
parquet state/action/target_pos, two H.264 video streams and the ``meta/``
JSON files.  No ``lerobot`` package is required; only pyarrow, numpy, opencv
and an ffmpeg binary (``imageio-ffmpeg`` is enough).

    python3 tools/vln/vln_convert.py \
        --src /home/tyx/ros2_ws/vln_dataset/raw \
        --dst /home/tyx/ros2_ws/vln_dataset/lerobot

Feature layout (identical names to the U0 config except the dimensions):

    observation.state : joint_pos(4) pwm(4) joint_v(4) dvl_v(3)
                        imu_av(3) imu_la(3) pressure(1) dvl_h(1)   = 23
    action            : joint_pos(4) pwm(4)                        =  8
    target_pos        : goal pose in the body frame                =  6
    observation.images.ego   : D456 colour, 320x240
    observation.images.sonar : FLS intensity, 320x240 (letterboxed)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        'pyarrow is required for conversion; install it in a venv, e.g.\n'
        '  python3 -m venv --system-site-packages ~/vln_env\n'
        '  ~/vln_env/bin/pip install pyarrow==14.0.1 imageio-ffmpeg') from exc

IMAGE_HEIGHT = 240
IMAGE_WIDTH = 320
DEFAULT_FPS = 10

STATE_NAMES = [
    'joint_pos_0', 'joint_pos_1', 'joint_pos_2', 'joint_pos_3',
    'pwm_0', 'pwm_1', 'pwm_2', 'pwm_3',
    'joint_v_0', 'joint_v_1', 'joint_v_2', 'joint_v_3',
    'dvl_vx', 'dvl_vy', 'dvl_vz',
    'imu_avx', 'imu_avy', 'imu_avz',
    'imu_lax', 'imu_lay', 'imu_laz',
    'pressure', 'altitude',
]
ACTION_NAMES = [
    'joint_pos_0', 'joint_pos_1', 'joint_pos_2', 'joint_pos_3',
    'pwm_0', 'pwm_1', 'pwm_2', 'pwm_3',
]
TARGET_NAMES = ['heading_bin', 'distance']

STATE_DIM = len(STATE_NAMES)
ACTION_DIM = len(ACTION_NAMES)
TARGET_DIM = len(TARGET_NAMES)


# ---------------------------------------------------------------------------
# Low-level frame extraction
# ---------------------------------------------------------------------------

def _quat_matrix(q):
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _matrix_euler_xyz(r):
    sy = math.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
    if sy > 1e-6:
        roll = math.atan2(r[2, 1], r[2, 2])
        pitch = math.atan2(-r[2, 0], sy)
        yaw = math.atan2(r[1, 0], r[0, 0])
    else:
        roll = math.atan2(-r[1, 2], r[1, 1])
        pitch = math.atan2(-r[2, 0], sy)
        yaw = 0.0
    return roll, pitch, yaw


def target_in_body(goal, odom):
    """Goal pose (world NED) expressed in the robot body frame."""
    r_body = _quat_matrix(odom['orientation'])
    goal_pos = np.array(goal['position'], dtype=np.float64)
    body_pos = np.array(odom['position'], dtype=np.float64)
    delta = r_body.T @ (goal_pos - body_pos)
    r_goal = _quat_matrix(goal['orientation'])
    r_rel = r_body.T @ r_goal
    roll, pitch, yaw = _matrix_euler_xyz(r_rel)
    return np.array([*delta, roll, pitch, yaw], dtype=np.float32)


def local_waypoint(pkl, frames, index, lookahead=1.5):
    """A point ``lookahead`` metres ahead along the recorded expert path.

    The label is expressed in the body frame at ``index`` as
    ``[heading_bin, distance]``: the bearing to the local target is
    quantised into 12 bins over [-pi, pi) (0 = straight ahead, positive =
    starboard) and distance is the horizontal range.  It stays observable
    because it lies on the path the expert actually followed.
    """
    odom = pkl['observation']['state']['odom']
    p0 = np.array(odom['position'], dtype=np.float64)
    r_body = _quat_matrix(odom['orientation'])
    positions = [np.array(f['observation']['state']['odom']['position'],
                          dtype=np.float64) for f in frames]
    target = positions[-1]
    accum = 0.0
    for j in range(index + 1, len(positions)):
        seg = float(np.linalg.norm(positions[j] - positions[j - 1]))
        if accum + seg >= lookahead and seg > 1e-9:
            t = (lookahead - accum) / seg
            target = positions[j - 1] + t * (positions[j] - positions[j - 1])
            break
        accum += seg
        target = positions[j]
    delta = r_body.T @ (target - p0)
    heading = math.atan2(float(delta[1]), float(delta[0]))
    distance = float(math.hypot(delta[0], delta[1]))
    n_bins = 12
    bin_idx = int(math.floor((heading + math.pi) / (2.0 * math.pi) * n_bins))
    bin_idx = max(0, min(n_bins - 1, bin_idx))
    return np.array([float(bin_idx), distance], dtype=np.float32)


def extract_frame(ep_dir: Path, pkl: dict, target: np.ndarray):
    st = pkl['observation']['state']
    act = pkl['action']
    # Stonefish reports altitude = -1 when the DVL loses bottom lock (a few
    # frames right after respawn); clamp those to 0 instead of poisoning the
    # altitude statistics.
    altitude = max(float(st['dvl_h']), 0.0)
    state = np.array(
        list(st['joint_pos']) + list(st['pwm']) + list(st['joint_v'])
        + list(st['dvl_v']) + list(st['imu_av']) + list(st['imu_la'])
        + [st['pressure'], altitude], dtype=np.float32)
    action = np.array(list(act['joint_pos']) + list(act['pwm']),
                      dtype=np.float32)
    ego_path = ep_dir / pkl['observation']['image']['ego']
    fls_path = ep_dir / pkl['observation']['image']['fls']
    return state, action, target, ego_path, fls_path


def _letterbox_sonar(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    # FLS raw image is range (500 rows) x azimuth (256 columns).  Rotate it so
    # range runs along the wide axis, then letterbox to 320x240.
    img = np.rot90(img, 1)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    scale = min(IMAGE_WIDTH / w, IMAGE_HEIGHT / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
    x0 = (IMAGE_WIDTH - nw) // 2
    y0 = (IMAGE_HEIGHT - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def _ego_frame(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.resize(img, (IMAGE_WIDTH, IMAGE_HEIGHT),
                      interpolation=cv2.INTER_AREA)


def _ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    raise RuntimeError(
        'no ffmpeg found; install imageio-ffmpeg in the conversion venv')


def encode_video(frames, out_path: Path, fps: int):
    """Encode an iterable of BGR uint8 240x320 frames to H.264 mp4."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = _ffmpeg_exe()
    cmd = [
        ffmpeg, '-y', '-loglevel', 'error',
        '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{IMAGE_WIDTH}x{IMAGE_HEIGHT}', '-pix_fmt', 'bgr24',
        '-r', str(fps), '-i', '-',
        '-an', '-vcodec', 'libx264', '-pix_fmt', 'yuv420p',
        '-crf', '20', '-movflags', '+faststart',
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE)
    count = 0
    try:
        for frame in frames:
            proc.stdin.write(frame.tobytes())
            count += 1
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode(errors='replace')
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f'ffmpeg failed ({code}) for {out_path}: {err}')
    return count


# ---------------------------------------------------------------------------
# Episode processing
# ---------------------------------------------------------------------------

def load_episode(ep_dir: Path, success_only: bool, min_frames: int,
                 lookahead: float = 1.5):
    pkls = sorted(ep_dir.glob('*.pkl'), key=lambda p: int(p.stem))
    if not pkls:
        return None
    meta_path = ep_dir / 'meta.json'
    meta = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    if success_only and not meta.get('success', False):
        return None
    if len(pkls) < min_frames:
        return None

    import pickle
    datas = []
    for pkl_path in pkls:
        with open(pkl_path, 'rb') as fh:
            datas.append(pickle.load(fh))
    frames = []
    for i, data in enumerate(datas):
        target = local_waypoint(data, datas, i, lookahead)
        frames.append((data, *extract_frame(ep_dir, data, target)))
    return meta, frames


def write_parquet(path: Path, columns: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, values in columns.items():
        arr = np.asarray(values)
        if arr.ndim == 2:
            arrays[name] = pa.FixedSizeListArray.from_arrays(
                pa.array(arr.reshape(-1), type=pa.float32()), arr.shape[1])
        elif np.issubdtype(arr.dtype, np.floating):
            arrays[name] = pa.array(arr, type=pa.float32())
        else:
            arrays[name] = pa.array(arr, type=pa.int64())
    pq.write_table(pa.table(arrays), path)


def compute_stats(name_to_array):
    stats = {}
    for name, arr in name_to_array.items():
        a = np.asarray(arr, dtype=np.float64)
        stats[name] = {
            'max': np.max(a, axis=0).tolist(),
            'min': np.min(a, axis=0).tolist(),
            'mean': np.mean(a, axis=0).tolist(),
            'std': np.std(a, axis=0).tolist(),
            'q01': np.quantile(a, 0.01, axis=0).tolist(),
            'q99': np.quantile(a, 0.99, axis=0).tolist(),
        }
    return stats


def video_feature(fps):
    return {
        'dtype': 'video',
        'shape': [IMAGE_HEIGHT, IMAGE_WIDTH, 3],
        'names': ['height', 'width', 'channel'],
        'video_info': {
            'video.fps': fps,
            'video.codec': 'h264',
            'video.pix_fmt': 'yuv420p',
            'video.is_depth_map': False,
            'has_audio': False,
        },
    }


def build_modality():
    return {
        'state': {
            'joint_pos': {'start': 0, 'end': 4},
            'pwm': {'start': 4, 'end': 8},
            'joint_v': {'start': 8, 'end': 12},
            'dvl_v': {'start': 12, 'end': 15},
            'imu_av': {'start': 15, 'end': 18},
            'imu_la': {'start': 18, 'end': 21},
            'pressure': {'start': 21, 'end': 22},
            'dvl_h': {'start': 22, 'end': 23},
        },
        'action': {
            'joint_pos': {'start': 0, 'end': 4},
            'pwm': {'start': 4, 'end': 8},
        },
        'target_pos': {
            'target_pos': {'start': 0, 'end': 2},
        },
        'video': {
            'ego': {'original_key': 'observation.images.ego'},
            'sonar': {'original_key': 'observation.images.sonar'},
        },
        'annotation': {
            'human.action.task_description': {'original_key': 'task_index'},
        },
    }


def build_info(total_episodes, total_frames, total_tasks, fps):
    return {
        'codebase_version': 'v2.1',
        'robot_type': 'GIRONA500',
        'total_episodes': total_episodes,
        'total_frames': total_frames,
        'total_tasks': total_tasks,
        'total_videos': total_episodes * 2,
        'total_chunks': 1,
        'chunks_size': 1000,
        'fps': fps,
        'splits': {'train': f'0:{total_episodes}'},
        'data_path': 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
        'video_path': 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4',
        'features': {
            'observation.images.ego': video_feature(fps),
            'observation.images.sonar': video_feature(fps),
            'observation.state': {
                'dtype': 'float32', 'shape': [STATE_DIM], 'names': STATE_NAMES,
            },
            'action': {
                'dtype': 'float32', 'shape': [ACTION_DIM], 'names': ACTION_NAMES,
            },
            'target_pos': {
                'dtype': 'float32', 'shape': [TARGET_DIM], 'names': TARGET_NAMES,
            },
            'timestamp': {'dtype': 'float32', 'shape': [1]},
            'frame_index': {'dtype': 'int64', 'shape': [1]},
            'episode_index': {'dtype': 'int64', 'shape': [1]},
            'index': {'dtype': 'int64', 'shape': [1]},
            'task_index': {'dtype': 'int64', 'shape': [1]},
        },
    }


def parse_episode_spec(spec):
    if not spec:
        return None
    out = set()
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def convert(src: Path, dst: Path, fps: int, success_only: bool,
            min_frames: int, overwrite: bool, episodes_spec: str = None,
            lookahead: float = 1.5):
    episodes = sorted(p for p in src.iterdir()
                      if p.is_dir() and p.name.startswith('episode_'))
    if not episodes:
        raise SystemExit(f'no episode_* directories under {src}')
    selected = parse_episode_spec(episodes_spec)
    if selected is not None:
        episodes = [p for p in episodes
                    if int(p.name.rsplit('_', 1)[-1]) in selected]
        if not episodes:
            raise SystemExit(f'no episodes selected by {episodes_spec}')

    staged = []
    for ep_dir in episodes:
        loaded = load_episode(ep_dir, success_only, min_frames, lookahead)
        if loaded is None:
            print(f'[skip] {ep_dir.name}')
            continue
        meta, frames = loaded
        staged.append((ep_dir, meta, frames))
        print(f'[load] {ep_dir.name}: {len(frames)} frames '
              f'({meta.get("instruction", "")})')
    if not staged:
        raise SystemExit('no usable episodes')

    if dst.exists():
        if not overwrite:
            raise SystemExit(f'{dst} already exists; pass --overwrite')
        shutil.rmtree(dst)
    for sub in ('data/chunk-000', 'meta'):
        (dst / sub).mkdir(parents=True, exist_ok=True)
    for key in ('observation.images.ego', 'observation.images.sonar'):
        (dst / 'videos' / 'chunk-000' / key).mkdir(parents=True, exist_ok=True)

    instructions = []
    for _, meta, _ in staged:
        ins = meta.get('instruction') or 'Navigate to the mine.'
        if ins not in instructions:
            instructions.append(ins)
    task_index = {ins: i for i, ins in enumerate(instructions)}

    all_state, all_action, all_target = [], [], []
    episodes_jsonl, vln_meta_jsonl = [], []
    global_index = 0

    for out_idx, (ep_dir, meta, frames) in enumerate(staged):
        ins = meta.get('instruction') or 'Navigate to the mine.'
        states, actions, targets = [], [], []
        ego_paths, fls_paths = [], []
        for data, state, action, target, ego_path, fls_path in frames:
            states.append(state)
            actions.append(action)
            targets.append(target)
            ego_paths.append(ego_path)
            fls_paths.append(fls_path)
        states = np.stack(states)
        actions = np.stack(actions)
        targets = np.stack(targets)

        chunk = out_idx // 1000
        parquet_path = (dst / f'data/chunk-{chunk:03d}/'
                        f'episode_{out_idx:06d}.parquet')
        timestamp = (np.arange(len(states), dtype=np.float64) / fps)
        write_parquet(parquet_path, {
            'observation.state': states,
            'action': actions,
            'target_pos': targets,
            'timestamp': timestamp,
            'frame_index': np.arange(len(states), dtype=np.int64),
            'episode_index': np.full(len(states), out_idx, dtype=np.int64),
            'index': np.arange(global_index, global_index + len(states),
                               dtype=np.int64),
            'task_index': np.full(len(states), task_index[ins],
                                  dtype=np.int64),
        })

        ego_out = (dst / f'videos/chunk-{chunk:03d}/observation.images.ego/'
                   f'episode_{out_idx:06d}.mp4')
        sonar_out = (dst / f'videos/chunk-{chunk:03d}/'
                     f'observation.images.sonar/episode_{out_idx:06d}.mp4')
        encode_video((_ego_frame(p) for p in ego_paths), ego_out, fps)
        encode_video((_letterbox_sonar(p) for p in fls_paths), sonar_out, fps)

        all_state.append(states)
        all_action.append(actions)
        all_target.append(targets)
        episodes_jsonl.append({
            'episode_index': out_idx,
            'tasks': [ins],
            'length': int(len(states)),
        })
        meta_row = dict(meta)
        meta_row['episode_index'] = out_idx
        meta_row['source'] = ep_dir.name
        vln_meta_jsonl.append(meta_row)
        global_index += len(states)
        print(f'[write] episode {out_idx}: {len(states)} frames -> '
              f'{parquet_path.name}')

    total_frames = sum(len(a) for a in all_state)

    with open(dst / 'meta/tasks.jsonl', 'w') as fh:
        for ins, idx in task_index.items():
            fh.write(json.dumps({'task_index': idx, 'task': ins}) + '\n')
    with open(dst / 'meta/episodes.jsonl', 'w') as fh:
        for row in episodes_jsonl:
            fh.write(json.dumps(row) + '\n')
    with open(dst / 'meta/modality.json', 'w') as fh:
        json.dump(build_modality(), fh, indent=4)
    with open(dst / 'meta/info.json', 'w') as fh:
        json.dump(build_info(len(staged), total_frames, len(instructions), fps),
                  fh, indent=4)
    with open(dst / 'meta/stats.json', 'w') as fh:
        json.dump(compute_stats({
            'observation.state': np.concatenate(all_state),
            'action': np.concatenate(all_action),
            'target_pos': np.concatenate(all_target),
        }), fh, indent=4)
    with open(dst / 'meta/vln_episodes.jsonl', 'w') as fh:
        for row in vln_meta_jsonl:
            fh.write(json.dumps(row) + '\n')

    print(f'\n[done] {len(staged)} episodes, {total_frames} frames, '
          f'{len(instructions)} instructions -> {dst}')
    return 0


# ---------------------------------------------------------------------------
# Optional verification against the GR00T reader's assumptions
# ---------------------------------------------------------------------------

def verify(dst: Path):
    info = json.loads((dst / 'meta/info.json').read_text())
    modality = json.loads((dst / 'meta/modality.json').read_text())
    tasks = [json.loads(line) for line in
             (dst / 'meta/tasks.jsonl').read_text().splitlines() if line]
    episodes = [json.loads(line) for line in
                (dst / 'meta/episodes.jsonl').read_text().splitlines() if line]
    stats = json.loads((dst / 'meta/stats.json').read_text())

    assert info['features']['observation.state']['shape'] == [STATE_DIM]
    assert info['features']['action']['shape'] == [ACTION_DIM]
    assert info['features']['target_pos']['shape'] == [TARGET_DIM]
    assert len(stats['observation.state']['mean']) == STATE_DIM
    assert len(stats['action']['mean']) == ACTION_DIM
    for ep in episodes:
        path = dst / info['data_path'].format(
            episode_chunk=ep['episode_index'] // info['chunks_size'],
            episode_index=ep['episode_index'])
        table = pq.read_table(path)
        n = table.num_rows
        assert n == ep['length'], (n, ep)
        arrays = {c: table[c].to_pylist() for c in table.column_names}
        assert len(arrays['observation.state'][0]) == STATE_DIM
        assert len(arrays['action'][0]) == ACTION_DIM
        assert len(arrays['target_pos'][0]) == TARGET_DIM
        assert all(t < len(tasks) for t in arrays['task_index'])
        for key in ('observation.images.ego', 'observation.images.sonar'):
            vpath = dst / info['video_path'].format(
                episode_chunk=ep['episode_index'] // info['chunks_size'],
                episode_index=ep['episode_index'], video_key=key)
            cap = cv2.VideoCapture(str(vpath))
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            assert (w, h) == (IMAGE_WIDTH, IMAGE_HEIGHT), (key, w, h)
            assert abs(frames - n) <= 1, (key, frames, n)
    assert modality['video']['sonar']['original_key'] == \
        'observation.images.sonar'
    print(f'[verify] OK: {len(episodes)} episodes, {len(tasks)} tasks, '
          f'state/action/target dims {STATE_DIM}/{ACTION_DIM}/{TARGET_DIM}')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Convert raw VLN episodes to LeRobot v2.1.')
    parser.add_argument('--src', default='/home/tyx/ros2_ws/vln_dataset/raw')
    parser.add_argument('--dst', default='/home/tyx/ros2_ws/vln_dataset/lerobot')
    parser.add_argument('--fps', type=int, default=DEFAULT_FPS)
    parser.add_argument('--success-only', action='store_true')
    parser.add_argument('--min-frames', type=int, default=20)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--episodes', default=None,
                        help='e.g. 0-15 or 0,1,2; default all')
    parser.add_argument('--lookahead', type=float, default=1.5,
                        help='metres ahead on the expert path for target_pos')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args(argv)

    dst = Path(args.dst)
    if args.verify:
        return verify(dst)
    return convert(Path(args.src), dst, args.fps, args.success_only,
                   args.min_frames, args.overwrite, args.episodes,
                   args.lookahead)


if __name__ == '__main__':
    sys.exit(main())
