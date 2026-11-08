import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import os
from datetime import datetime

class VideoRecorder(Node):
    def __init__(self):
        super().__init__('video_recorder')

        # ---- 可配置参数 ----
        self.declare_parameter('image_topic', '/stonefish_ros2/GIRONA500/camera/image_color')
        self.declare_parameter('output_dir', os.path.expanduser('~/videos'))
        self.declare_parameter('fps', 10.0)
        self.declare_parameter('fourcc', 'mp4v')  # 常用: mp4v, XVID, MJPG

        self.image_topic = self.get_parameter('image_topic').value
        self.output_dir = self.get_parameter('output_dir').value
        self.fps = self.get_parameter('fps').value
        self.fourcc = self.get_parameter('fourcc').value

        os.makedirs(self.output_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.output_path = os.path.join(self.output_dir, f'camera_{timestamp}.mp4')

        self.bridge = CvBridge()
        self.writer = None
        self.frame_size = None

        # 订阅图像话题，队列长度 10
        self.subscription = self.create_subscription(
            Image, self.image_topic, self.image_callback, 10)

        self.get_logger().info(f'订阅话题: {self.image_topic}')
        self.get_logger().info(f'输出文件: {self.output_path}')

    def image_callback(self, msg):
        try:
            # stonefish 的 image_color 通常是 bgr8 或 rgb8，先按 bgr8 转
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'图像转换失败: {e}')
            return

        # 第一帧时初始化 VideoWriter（需要知道分辨率）
        if self.writer is None:
            self.frame_size = (frame.shape[1], frame.shape[0])  # (width, height)
            fourcc = cv2.VideoWriter_fourcc(*self.fourcc)
            self.writer = cv2.VideoWriter(
                self.output_path, fourcc, self.fps, self.frame_size)
            if not self.writer.isOpened():
                self.get_logger().error('VideoWriter 打开失败，检查编码器或路径权限')
                self.writer = None
                return
            self.get_logger().info(
                f'开始录制，分辨率: {self.frame_size[0]}x{self.frame_size[1]}, fps: {self.fps}')

        # 分辨率变化时（相机切换模式）重新初始化 writer
        if (frame.shape[1], frame.shape[0]) != self.frame_size:
            self.get_logger().warn('分辨率变化，重新初始化 VideoWriter')
            self.writer.release()
            self.frame_size = (frame.shape[1], frame.shape[0])
            fourcc = cv2.VideoWriter_fourcc(*self.fourcc)
            self.writer = cv2.VideoWriter(
                self.output_path, fourcc, self.fps, self.frame_size)

        self.writer.write(frame)

    def destroy_node(self):
        if self.writer is not None:
            self.writer.release()
            self.get_logger().info(f'视频已保存: {self.output_path}')
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = VideoRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()