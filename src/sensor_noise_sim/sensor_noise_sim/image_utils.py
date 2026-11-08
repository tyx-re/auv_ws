"""Small helpers shared by the noise-injection nodes."""

import array

import numpy as np
from sensor_msgs.msg import Image


# Number of interleaved channels for the encodings the nodes understand.
CHANNELS = {
    'mono8': 1,
    'rgb8': 3,
    'bgr8': 3,
    'rgba8': 4,
    'bgra8': 4,
}


def split_csv(value):
    """Split a comma-separated parameter string into a clean list."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value).split(',') if item.strip()]


def image_to_numpy(msg):
    """Return the payload as an ``(H, W)`` or ``(H, W, C)`` uint8 array."""
    channels = CHANNELS.get(msg.encoding)
    if channels is None:
        raise ValueError(
            f'unsupported encoding {msg.encoding!r}; expected one of '
            f'{", ".join(CHANNELS)}')
    expected = msg.width * msg.height * channels
    buffer = np.frombuffer(memoryview(msg.data), dtype=np.uint8)
    if buffer.size != expected:
        raise ValueError(
            f'image buffer has {buffer.size} bytes, expected {expected} '
            f'for {msg.width}x{msg.height} {msg.encoding}')
    if channels == 1:
        return buffer.reshape(msg.height, msg.width)
    return buffer.reshape(msg.height, msg.width, channels)


def numpy_to_image(msg, pixels):
    """Build an ``Image`` with ``msg``'s header/format and a new payload.

    ``pixels`` must already have the same shape as the input image.
    Assigning an ``array.array`` to ``Image.data`` keeps rclpy from
    converting the payload element by element, which matters for 1280x720
    optical frames.
    """
    out = Image()
    out.header = msg.header
    out.height = msg.height
    out.width = msg.width
    out.encoding = msg.encoding
    out.is_bigendian = 0
    out.step = msg.step
    payload = np.ascontiguousarray(pixels, dtype=np.uint8)
    out.data = array.array('B', payload.tobytes())
    return out
