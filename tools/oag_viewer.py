#!/usr/bin/env python3
"""Live window: OAG detections on the RGB frame next to the sonar input.

    /home/tyx/mmdet_env/bin/python tools/oag_viewer.py

Left:  ``/oag/image_result`` (RGB with boxes drawn by oag_ros_node).
Right: ``/oag/sonar_input`` -- exactly the sonar image the model received
(polar or fan, depending on ``--sonar-mode``), colourised.
Press q or Esc in the window to quit.
"""
import argparse
import threading

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

WINDOW = 'OAG detections (RGB | sonar)'


def to_array(msg):
    if msg.encoding in ('rgb8', 'bgr8'):
        arr = np.frombuffer(msg.data, np.uint8).reshape(
            msg.height, msg.width, 3).copy()
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else arr
    if msg.encoding in ('mono8', '8UC1'):
        return np.frombuffer(msg.data, np.uint8).reshape(
            msg.height, msg.width).copy()
    raise ValueError(f'unsupported encoding {msg.encoding}')


class Viewer(Node):
    def __init__(self, args):
        super().__init__('oag_viewer')
        self.rgb = None
        self.sonar = None
        self.count = 0
        qos = QoSProfile(depth=5,
                         reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(Image, args.result_topic, self.on_rgb, qos)
        self.create_subscription(Image, args.sonar_topic, self.on_sonar, qos)

    def on_rgb(self, msg):
        self.rgb = to_array(msg)
        self.count += 1

    def on_sonar(self, msg):
        self.sonar = to_array(msg)


def compose(rgb, sonar):
    if sonar is not None:
        h = rgb.shape[0]
        w = max(1, int(sonar.shape[1] * h / sonar.shape[0]))
        max_w = int(rgb.shape[1] * 0.6)
        if w > max_w:
            # The fan image is much wider than it is tall; keep the panel
            # inside 60% of the RGB width and pad the rest with black.
            ph = max(1, int(h * max_w / w))
            panel = cv2.resize(sonar, (max_w, ph),
                               interpolation=cv2.INTER_NEAREST)
            panel = np.vstack(
                [panel, np.zeros((h - ph, max_w), np.uint8)])
        else:
            panel = cv2.resize(sonar, (w, h), interpolation=cv2.INTER_NEAREST)
        panel = cv2.applyColorMap(panel, cv2.COLORMAP_TURBO)
        cv2.putText(panel, 'FLS', (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2)
        rgb = np.hstack([rgb, panel])
    return rgb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result-topic', default='/oag/image_result')
    parser.add_argument('--sonar-topic', default='/oag/sonar_input')
    parser.add_argument('--scale', type=float, default=0.75,
                        help='display scale factor')
    parser.add_argument('--no-sonar', action='store_true')
    args = parser.parse_args()

    rclpy.init()
    node = Viewer(args)
    node.get_logger().info('waiting for /oag/image_result ...')

    thread = threading.Thread(target=rclpy.spin, args=(node, ), daemon=True)
    thread.start()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    # Keep the window above the editor so the stream stays visible.
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
    last_count = -1
    try:
        while rclpy.ok():
            frame = node.rgb
            if frame is not None:
                if node.count != last_count:
                    last_count = node.count
                    view = frame if args.no_sonar else compose(frame, node.sonar)
                    if args.scale != 1.0:
                        view = cv2.resize(
                            view,
                            (int(view.shape[1] * args.scale),
                             int(view.shape[0] * args.scale)),
                            interpolation=cv2.INTER_AREA)
                    cv2.imshow(WINDOW, view)
                key = cv2.waitKey(30) & 0xFF
            else:
                key = cv2.waitKey(100) & 0xFF
            if key in (27, ord('q')):
                break
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
