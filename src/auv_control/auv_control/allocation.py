import math

UNITS = ('bow-port', 'bow-starboard', 'stern-starboard', 'stern-port')

JOINT_NAMES = ('TiltBowPort', 'TiltBowStarboard',
               'TiltSternStarboard', 'TiltSternPort')

# +q 使 T1/T4 向下倾、T2/T3 向上倾。
TILT_SIGN = (-1.0, 1.0, 1.0, -1.0)

# Duct corner signs in the Stonefish body frame (x forward, y starboard,
# z down), in the same order as UNITS/JOINT_NAMES.
CORNER_SIGNS = (
    (1.0, -1.0),    # bow-port
    (1.0, 1.0),     # bow-starboard
    (-1.0, 1.0),    # stern-starboard
    (-1.0, -1.0),   # stern-port
)


def allocate(surge, sway, heave, yaw, roll=0.0, pitch=0.0,
             roll_pitch_gain=0.5):
    """将归一化机体指令分配到四个导管。

    ``roll`` and ``pitch`` are normalized moment demands in the body frame
    (x forward, y starboard, z down).  Positive roll pushes the starboard
    side down, positive pitch raises the bow - the same signs as the body
    angular rates in that frame.

    The four ducts have no dedicated roll/pitch actuator, but their vertical
    thrust acts at the hull corners, so a differential vertical component
    produces the moment directly: the starboard pair is pushed down for a
    positive roll, the bow pair up for a positive pitch.  The differential
    sums to zero over the four ducts, so it leaves the heave force (and the
    horizontal mix) unchanged; ``roll_pitch_gain`` scales the authority.
    """
    t = -sway
    y = -yaw

    h = [surge + t + y,
         surge - t - y,
         surge + t - y,
         surge - t + y]
    v = [heave + roll_pitch_gain * (pitch * xs - roll * ys)
         for xs, ys in CORNER_SIGNS]

    peak = max(1.0, max(math.hypot(hi, vi) for hi, vi in zip(h, v)))
    h = [hi / peak for hi in h]
    v = [vi / peak for vi in v]

    commands = []
    angles = []
    for hi, vi, sign in zip(h, v, TILT_SIGN):
        magnitude = math.hypot(hi, vi)
        direction = -1.0 if hi < 0.0 else 1.0
        commands.append(direction * magnitude)
        angles.append(sign * math.atan2(vi * direction, abs(hi)))
    return commands, angles


def make_continuous(commands, angles, previous):
    """返回最接近上一关节角的等效解。"""
    limit = math.pi / 2.0
    tolerance = 0.6
    out_commands = []
    out_angles = []
    for command, angle, prev in zip(commands, angles, previous):
        best = None
        for k in (-1, 0, 1):
            candidate = angle + k * math.pi
            if abs(candidate) > limit + tolerance:
                continue
            candidate = max(-limit, min(limit, candidate))
            flipped = -command if k % 2 else command
            distance = abs(candidate - prev)
            if best is None or distance < best[0]:
                best = (distance, flipped, candidate)
        _, flipped, candidate = best
        out_commands.append(flipped)
        out_angles.append(candidate)
    return out_commands, out_angles
