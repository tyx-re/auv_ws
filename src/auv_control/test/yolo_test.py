"""Live YOLO detector for the Stonefish camera.

ultralytics lives in /home/tyx/yolo_env (not system python), so run after
sourcing ROS:

    source /opt/ros/humble/setup.bash
    source ~/ros2_ws/install/setup.bash
    /home/tyx/yolo_env/bin/python yolo_test.py
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from cv_bridge import CvBridge
from ultralytics import YOLO
import queue
import threading
import cv2  # 新增导入

class YoloDetectorNode(Node):
    def __init__(self):
        super().__init__('yolo_detector_node')

        # ---------- 参数 ----------
        self.declare_parameter('model_path', '/home/tyx/下载/best.pt')
        self.declare_parameter('image_topic', '/stonefish_ros2/GIRONA500/d456/color/image_color')
        self.declare_parameter('conf_threshold', 0.5)
        self.declare_parameter('device', '0')  # 'cpu' 或 '0'

        model_path = self.get_parameter('model_path').value
        image_topic = self.get_parameter('image_topic').value
        self.conf_threshold = self.get_parameter('conf_threshold').value
        device = self.get_parameter('device').value

        # ---------- YOLO 模型 ----------
        self.model = YOLO(model_path)
        self.model.to(f'cuda:{device}' if device != 'cpu' else 'cpu')

        self.bridge = CvBridge()

        # ---------- 帧队列（限制长度，防止积压） ----------
        self.frame_queue = queue.Queue(maxsize=5)

        # ---------- 订阅图像 ----------
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        self.subscription = self.create_subscription(
            Image,
            image_topic,
            self.image_callback,
            sensor_qos
        )

        # ---------- 发布者 ----------
        # 1. 发布结构化检测数据
        self.detection_pub = self.create_publisher(
            Detection2DArray,
            '/yolo/detections',
            10
        )
        # 2. 【新增】发布可视化图像
        self.debug_image_pub = self.create_publisher(
            Image,
            '/yolo/debug_image',
            10
        )

        # ---------- 启动推理线程 ----------
        self.inference_thread = threading.Thread(target=self.inference_loop, daemon=True)
        self.inference_thread.start()

        self.get_logger().info(f'YOLO 节点已启动 | 话题: {image_topic} | 模型: {model_path}')
        self.get_logger().info(f'可视化图像发布至: /yolo/debug_image')

    def image_callback(self, msg):
        """回调只做入队，不阻塞订阅线程。"""
        if not self.frame_queue.full():
            self.frame_queue.put(msg)
        else:
            self.get_logger().warn('推理跟不上，丢弃一帧', throttle_duration_sec=2.0)

    def inference_loop(self):
        """独立线程：取图，推理，画框，发布结果。"""
        while rclpy.ok():
            try:
                msg = self.frame_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                # ROS Image -> OpenCV BGR
                cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            except Exception as e:
                self.get_logger().error(f'图像转换失败: {e}')
                continue

            # 推理
            results = self.model(cv_image, conf=self.conf_threshold, verbose=False)[0]

            # 构造 Detection2DArray
            det_array = Detection2DArray()
            det_array.header = msg.header

            boxes = results.boxes
            if boxes is not None:
                for i in range(len(boxes)):
                    xywh = boxes.xywh[i].cpu().numpy()
                    conf = float(boxes.conf[i].cpu().numpy())
                    cls_id = int(boxes.cls[i].cpu().numpy())

                    det = Detection2D()
                    det.header = msg.header
                    det.bbox.center.position.x = float(xywh[0])
                    det.bbox.center.position.y = float(xywh[1])
                    det.bbox.size_x = float(xywh[2])
                    det.bbox.size_y = float(xywh[3])

                    hyp = ObjectHypothesisWithPose()
                    hyp.hypothesis.class_id = str(cls_id)
                    hyp.hypothesis.score = conf
                    det.results.append(hyp)

                    det_array.detections.append(det)

            # 发布结构化数据
            self.detection_pub.publish(det_array)

            # ---------- 【新增】画框并发布图像 ----------
            # Ultralytics 的 results.plot() 自动画框、标签、置信度
            annotated_image = results.plot()

            try:
                # OpenCV BGR -> ROS Image
                debug_msg = self.bridge.cv2_to_imgmsg(annotated_image, encoding='bgr8')
                debug_msg.header = msg.header # 保持时间戳一致
                self.debug_image_pub.publish(debug_msg)
            except Exception as e:
                self.get_logger().error(f'可视化图像转换失败: {e}')

            # 打印日志
            if len(det_array.detections) > 0:
                self.get_logger().info(
                    f'发布 {len(det_array.detections)} 个检测',
                    throttle_duration_sec=1.0
                )


def main(args=None):
    rclpy.init(args=args)
    node = YoloDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()