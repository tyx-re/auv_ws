#!/usr/bin/env python3
"""Shared helpers for the VLN data-collection pipeline.

The scene is parsed from the Stonefish scenario file, so the mine registry and
the instruction vocabulary always match the simulation.  Nothing here imports
rclpy; the same module is used by the recorder and by the converter.
"""
from __future__ import annotations

import heapq
import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Scene model
# ---------------------------------------------------------------------------

COLOR_PHRASE = {
    'rust': 'rust-colored',
    'olive': 'olive-colored',
    'gray': 'gray',
    'dark': 'dark',
}

MODEL_PHRASE = {
    'assembled': 'assembled',
    'sea': 'sea',
    'new': 'new',
    'sub': 'sub',
}

QUADRANTS = ('north-east', 'south-east', 'south-west', 'north-west')


@dataclass
class Mine:
    name: str
    color: str
    model: str
    x: float
    y: float
    z: float          # base height (world NED, down positive)
    radius: float     # horizontal footprint used for path planning

    @property
    def xy(self):
        return (self.x, self.y)

    @property
    def color_phrase(self):
        return COLOR_PHRASE.get(self.color, self.color)

    @property
    def model_phrase(self):
        return MODEL_PHRASE.get(self.model, self.model)


def _floats(text):
    return [float(v) for v in re.split(r'[\s,]+', text.strip()) if v]


def load_mines(scene_file: str) -> list[Mine]:
    """Parse every ``Mine*`` static model from a Stonefish scenario."""
    root = ET.parse(scene_file).getroot()
    mines = []
    for static in root.findall('static'):
        name = static.get('name') or ''
        if not name.startswith('Mine'):
            continue
        look = static.find('look')
        color = 'gray'
        if look is not None:
            look_name = look.get('name') or ''
            color = look_name.replace('mine_', '') or 'gray'
        mesh = static.find('physical/mesh')
        if mesh is None:
            mesh = static.find('visual/mesh')
        filename = os.path.basename(mesh.get('filename', '')) if mesh is not None else ''
        model = {
            'assembled_mine.obj': 'assembled',
            'sea_mine.obj': 'sea',
            'new_mine.obj': 'new',
            'submine.obj': 'sub',
        }.get(filename, os.path.splitext(filename)[0])
        wt = static.find('world_transform')
        xyz = _floats(wt.get('xyz', '0 0 0')) if wt is not None else [0.0, 0.0, 0.0]
        scale = 1.0
        if mesh is not None:
            scale = float(mesh.get('scale', '1.0'))
        # The meshes are ~0.35 m across; keep enough clearance for the hull and
        # a margin so the A* path does not graze a mine.
        radius = 0.45 + 0.20 * scale
        mines.append(Mine(name=name, color=color, model=model,
                          x=xyz[0], y=xyz[1], z=xyz[2], radius=radius))
    return mines


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quat(q) -> float:
    x, y, z, w = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_from_yaw(yaw: float):
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def body_error(world_dx, world_dy, yaw):
    """World-frame delta -> body-frame (forward, starboard) delta."""
    c, s = math.cos(yaw), math.sin(yaw)
    return (world_dx * c + world_dy * s,
            -world_dx * s + world_dy * c)


def body_delta_to_world(dx, dy, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return (dx * c - dy * s, dx * s + dy * c)


def compass_quadrant(x, y):
    ns = 'north' if x >= 0.0 else 'south'
    ew = 'east' if y >= 0.0 else 'west'
    return f'{ns}-{ew}'


def relative_side(mine, start_xy, start_yaw):
    """Return one of left/right/ahead/behind, or None when ambiguous."""
    dx = mine.x - start_xy[0]
    dy = mine.y - start_xy[1]
    bx, by = body_error(dx, dy, start_yaw)
    if abs(bx) >= abs(by):
        return 'ahead' if bx >= 0.0 else 'behind'
    return 'right' if by >= 0.0 else 'left'


SIDE_PHRASE = {
    'left': 'on your left',
    'right': 'on your right',
    'ahead': 'ahead of you',
    'behind': 'behind you',
}


def distance_category(mine: Mine, start_xy, mines: list[Mine]):
    """nearer/farther than the other mine of the same color, if unambiguous."""
    d = math.hypot(mine.x - start_xy[0], mine.y - start_xy[1])
    same = [m for m in mines if m is not mine and m.color == mine.color]
    if not same:
        return None
    other = min(same, key=lambda m: math.hypot(m.x - start_xy[0],
                                               m.y - start_xy[1]))
    d_other = math.hypot(other.x - start_xy[0], other.y - start_xy[1])
    if abs(d - d_other) < 1.0:
        return None
    return 'nearer' if d < d_other else 'farther'


# ---------------------------------------------------------------------------
# Instruction generation
# ---------------------------------------------------------------------------

def _count_matches(pred, mines):
    return sum(1 for m in mines if pred(m))


def generate_instruction(target: Mine, start_xy, start_yaw,
                         mines: list[Mine], rng):
    """Return (instruction, task_code).

    Every template is verified against all mines with the same geometric
    predicate used to build the phrase, so a generated sentence uniquely
    identifies the target.
    """
    side = relative_side(target, start_xy, start_yaw)
    dist_cat = distance_category(target, start_xy, mines)
    quadrant = compass_quadrant(target.x, target.y)

    candidates = []  # (predicate, instruction, task_code)

    # Colour + relative distance ranks the two same-colour mines.
    if dist_cat is not None:
        def pred_dist(m, c=target.color, cat=dist_cat):
            return (m.color == c
                    and distance_category(m, start_xy, mines) == cat)

        to_you = ('closer to you' if dist_cat == 'nearer'
                  else 'farther from you')
        from_here = 'closer' if dist_cat == 'nearer' else 'farther'
        candidates.append((
            pred_dist,
            f'Navigate to the {target.color_phrase} mine that is {to_you}.',
            f'nav_{target.color}_{dist_cat}'))
        candidates.append((
            pred_dist,
            f'Head for the {target.color_phrase} mine, the '
            f'{from_here} one from here.',
            f'nav_{target.color}_{dist_cat}'))

    # Colour + bearing sector (only when it singles the target out).
    if side is not None:
        def pred_side(m, c=target.color, s=side):
            return m.color == c and relative_side(m, start_xy, start_yaw) == s

        if _count_matches(pred_side, mines) == 1:
            candidates.append((
                pred_side,
                f'Swim toward the {target.color_phrase} mine '
                f'{SIDE_PHRASE[side]}.',
                f'nav_{target.color}_{side}'))
            candidates.append((
                pred_side,
                f'Find the {target.color_phrase} mine on the seabed '
                f'{SIDE_PHRASE[side]}.',
                f'nav_{target.color}_{side}'))

    # Colour + world compass sector.
    def pred_quad(m, c=target.color, q=quadrant):
        return m.color == c and compass_quadrant(m.x, m.y) == q

    if _count_matches(pred_quad, mines) == 1:
        candidates.append((
            pred_quad,
            f'Go to the {target.color_phrase} mine in the {quadrant}.',
            f'nav_{target.color}_{quadrant}'))
        candidates.append((
            pred_quad,
            f'Navigate to the {target.color_phrase} mine lying in the '
            f'{quadrant}.',
            f'nav_{target.color}_{quadrant}'))

    valid = [(p, ins, code) for p, ins, code in candidates
             if _count_matches(p, mines) == 1 and p(target)]
    if not valid:
        # Last-resort template: the target's compass sector is always unique
        # among the four near mines, but keep a deterministic fallback.
        return (f'Navigate to the {target.color_phrase} mine.', 'nav_fallback')

    _, instruction, code = valid[int(rng.integers(len(valid)))]
    return instruction, code


# ---------------------------------------------------------------------------
# Start / goal sampling
# ---------------------------------------------------------------------------

def sample_start(target: Mine, mines: list[Mine], rng,
                 min_dist=4.0, max_dist=8.0,
                 bounds=22.0, depth_range=(3.4, 4.0),
                 behind_prob=0.2, yaw_spread=1.2, behind_spread=0.9):
    """Sample a collision-free start pose around ``target``."""
    # 60 % of episodes start within 4-6 m; the rest up to 8 m.
    if rng.random() < 0.6:
        dist = rng.uniform(min_dist, min(max_dist, 6.0))
    else:
        dist = rng.uniform(6.0, max_dist)

    for _ in range(200):
        bearing = rng.uniform(-math.pi, math.pi)
        sx = target.x + dist * math.cos(bearing)
        sy = target.y + dist * math.sin(bearing)
        if abs(sx) > bounds or abs(sy) > bounds:
            continue
        if not is_free(sx, sy, mines, margin=1.4, ignore=target):
            continue
        # Heading toward the target, with a random offset.  In 20 % of the
        # episodes the target starts behind the robot.
        bearing_to_target = math.atan2(target.y - sy, target.x - sx)
        if rng.random() < behind_prob:
            yaw = (bearing_to_target + math.pi
                   + rng.uniform(-behind_spread, behind_spread))
        else:
            yaw = bearing_to_target + rng.uniform(-yaw_spread, yaw_spread)
        yaw = wrap(yaw)
        z = rng.uniform(*depth_range)
        return (sx, sy, z, yaw)
    return None


def is_free(x, y, mines, margin=0.0, ignore=None):
    for m in mines:
        if m is ignore:
            continue
        if math.hypot(x - m.x, y - m.y) < m.radius + margin:
            return False
    return True


def make_goal(target: Mine, start_xy, approach=2.2, height=0.8):
    """Goal pose 2.2 m from the mine, facing it, 0.8 m above its base.

    At 2.2 m and 0.8 m above the base the mine sits ~16 deg below the camera
    axis, comfortably inside the D456 vertical FOV; closer approaches push it
    off the bottom of the image.
    """
    dx = start_xy[0] - target.x
    dy = start_xy[1] - target.y
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        dx, dy, norm = 1.0, 0.0, 1.0
    gx = target.x + approach * dx / norm
    gy = target.y + approach * dy / norm
    gz = min(max(target.z - height, 3.4), 4.2)
    yaw = math.atan2(target.y - gy, target.x - gx)
    return (gx, gy, gz, yaw)


# ---------------------------------------------------------------------------
# A* path planning on a 2-D grid
# ---------------------------------------------------------------------------

def plan_path(start_xy, goal_xy, mines, bounds=22.0, grid=0.5,
              clearance=0.9, ignore=None):
    """8-connected A* avoiding the mines; returns a simplified (x, y) path."""
    n = int(2 * bounds / grid) + 1

    def to_cell(x, y):
        return (int(round((x + bounds) / grid)),
                int(round((y + bounds) / grid)))

    def to_world(cx, cy):
        return (-bounds + cx * grid, -bounds + cy * grid)

    blocked = np.zeros((n, n), dtype=bool)
    for m in mines:
        if m is ignore:
            continue
        r = m.radius + clearance
        cx, cy = to_cell(m.x, m.y)
        span = int(math.ceil(r / grid))
        for ix in range(max(0, cx - span), min(n, cx + span + 1)):
            for iy in range(max(0, cy - span), min(n, cy + span + 1)):
                wx, wy = to_world(ix, iy)
                if math.hypot(wx - m.x, wy - m.y) < r:
                    blocked[ix, iy] = True

    s = to_cell(*start_xy)
    g = to_cell(*goal_xy)
    blocked[s] = False
    blocked[g] = False

    def heuristic(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    open_heap = [(heuristic(s, g), 0.0, s)]
    came = {}
    gscore = {s: 0.0}
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)),
             (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]
    found = False
    while open_heap:
        _, cost, cur = heapq.heappop(open_heap)
        if cur == g:
            found = True
            break
        if cost > gscore.get(cur, float('inf')):
            continue
        for dx, dy, step in moves:
            nxt = (cur[0] + dx, cur[1] + dy)
            if not (0 <= nxt[0] < n and 0 <= nxt[1] < n):
                continue
            if blocked[nxt]:
                continue
            # Do not cut diagonally through a blocked corner.
            if dx and dy and (blocked[cur[0] + dx, cur[1]]
                              or blocked[cur[0], cur[1] + dy]):
                continue
            tentative = cost + step
            if tentative < gscore.get(nxt, float('inf')):
                gscore[nxt] = tentative
                came[nxt] = cur
                heapq.heappush(
                    open_heap, (tentative + heuristic(nxt, g), tentative, nxt))

    if not found:
        return list([start_xy, goal_xy])

    cells = [g]
    while cells[-1] != s:
        cells.append(came[cells[-1]])
    cells.reverse()
    path = [to_world(*c) for c in cells]
    return simplify_path(path, mines, ignore=ignore)


def _segment_clear(p, q, mines, clearance, ignore=None):
    px, py = p
    qx, qy = q
    length = math.hypot(qx - px, qy - py)
    steps = max(2, int(length / 0.1))
    for i in range(steps + 1):
        t = i / steps
        x = px + (qx - px) * t
        y = py + (qy - py) * t
        for m in mines:
            if m is ignore:
                continue
            if math.hypot(x - m.x, y - m.y) < m.radius + clearance:
                return False
    return True


def simplify_path(path, mines, clearance=0.9, ignore=None):
    if len(path) <= 2:
        return list(path)
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1:
            if _segment_clear(path[i], path[j], mines, clearance, ignore):
                break
            j -= 1
        out.append(path[j])
        i = j
    return out
