import math

UNITS = ('bow-port', 'bow-starboard', 'stern-starboard', 'stern-port')

JOINT_NAMES = ('TiltBowPort', 'TiltBowStarboard',
               'TiltSternStarboard', 'TiltSternPort')

# +q 使 T1/T4 向下倾、T2/T3 向上倾。
TILT_SIGN = (-1.0, 1.0, 1.0, -1.0)


def allocate(surge, sway, heave, yaw):
    """将归一化机体指令分配到四个导管"""
    t = -sway
    y = -yaw

    h = [surge + t + y,
         surge - t - y,
         surge + t - y,
         surge - t + y]
    v = heave

    peak = max(1.0, max(math.hypot(hi, v) for hi in h))
    h = [hi / peak for hi in h]
    v /= peak

    commands = []
    angles = []
    for hi, sign in zip(h, TILT_SIGN):
        magnitude = math.hypot(hi, v)
        direction = -1.0 if hi < 0.0 else 1.0
        commands.append(direction * magnitude)
        angles.append(sign * math.atan2(v * direction, abs(hi)))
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