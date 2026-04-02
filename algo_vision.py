import cv2
import numpy as np
import mediapipe as mp

# ==========================================
# 1. 初始化 MediaPipe Pose 模型 (替代原有的 Kinect)
# ==========================================
mp_pose = mp.solutions.pose
# 开启平滑处理，保持追踪稳定性
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils


# ==========================================
# 2. 核心算法：实时事件状态机 (已适配 MediaPipe 坐标系)
# ==========================================
class RealTimeSitToStandAnalyzer:
    def __init__(self, fps=30):
        self.fps = fps
        self.state = "SITTING"

        self.smoothed_y = None
        self.y_history = []

        self.rep_frames = []
        self.support_frames_count = 0
        self.sway_frames = []

        self.latest_report = None

        # 阈值设定 (MediaPipe 是归一化坐标 0.0~1.0，所以阈值相较于 Kinect 的米(m)进行了调整)
        self.threshold_slow_seconds = 2.5
        self.threshold_sway_var = 0.005

    def update(self, pelvis_xyz, wrist_left_y, wrist_right_y):
        px, py, pz = pelvis_xyz

        if self.smoothed_y is None:
            self.smoothed_y = py
        else:
            self.smoothed_y = 0.2 * py + 0.8 * self.smoothed_y

        self.y_history.append(self.smoothed_y)
        if len(self.y_history) > 10:
            self.y_history.pop(0)

        if len(self.y_history) < 5:
            return

        current_y = sum(self.y_history[-3:]) / 3.0
        prev_y = sum(self.y_history[-6:-3]) / 3.0
        velocity_y = current_y - prev_y  # 由于后续对Y轴做了反转(向上为正)，这里的逻辑与Kinect保持一致

        # ====================================
        # 状态机流转逻辑
        # ====================================
        if self.state == "SITTING":
            # 这里的阈值调整为适配归一化坐标 (例如 0.015 代表屏幕高度的 1.5%)
            if velocity_y > 0.015:
                self.state = "RISING"
                self.rep_frames = []
                self.support_frames_count = 0

        elif self.state == "RISING":
            self.rep_frames.append(pelvis_xyz)
            start_pelvis_y = self.rep_frames[0][1]

            # 判定手部是否低于骨盆(即可能撑着椅子借力)
            if wrist_left_y < start_pelvis_y + 0.1 or wrist_right_y < start_pelvis_y + 0.1:
                self.support_frames_count += 1

            height_gained = py - start_pelvis_y

            # 上升了约屏幕高度的10% 且 速度变慢，视为站起完成
            if height_gained > 0.10 and velocity_y < 0.005 and len(self.rep_frames) > 15:
                self.state = "MEASURING"
                self.sway_frames = []

            elif velocity_y < -0.015 and height_gained < 0.05:
                self.state = "SITTING"

        elif self.state == "MEASURING":
            self.sway_frames.append(pelvis_xyz)

            # 站立测量 1.5 秒的晃动
            if len(self.sway_frames) >= int(self.fps * 1.5):
                self.generate_report()
                self.state = "REPORT_READY"

            elif velocity_y < -0.008:
                self.state = "SITTING"

        elif self.state == "REPORT_READY":
            # 坐下后重置状态
            if velocity_y < -0.008:
                self.state = "SITTING"

    def generate_report(self):
        duration_seconds = len(self.rep_frames) / self.fps
        is_slow = duration_seconds > self.threshold_slow_seconds

        support_needed = (self.support_frames_count / max(1, len(self.rep_frames))) > 0.1

        pelvis_x = [p[0] for p in self.sway_frames]
        pelvis_z = [p[2] for p in self.sway_frames]
        sway_score = np.var(pelvis_x) + np.var(pelvis_z)

        # ✅ 修复点：强制转换为 Python 原生 bool 类型，避免 JSON 序列化崩溃
        imbalance_risk = bool(sway_score > self.threshold_sway_var)

        self.latest_report = {
            "duration": round(duration_seconds, 2),
            "is_slow": is_slow,
            "support_needed": support_needed,
            "sway_score": round(float(sway_score), 5),
            "imbalance_risk": imbalance_risk
        }


# ==========================================
# 3. 接口封装：供前端/app.py调用的入口函数
# ==========================================
# 全局实例化状态机，确保一连串的视频帧输入时，状态能得以保留
analyzer = RealTimeSitToStandAnalyzer(fps=30)
global_score = 100
global_alert = False


def stand_up_logic(frame):
    """
    输入: frame (OpenCV 原始图像 BGR格式)
    返回: (处理后的图像, 状态文字, 评分0-100, 是否触发报警)
    """
    global global_score, global_alert

    # 拷贝图像用于绘制
    processed_frame = frame.copy()
    label = "等待用户入镜..."

    # 转换颜色空间以供 Mediapipe 处理
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    if results.pose_landmarks:
        # 在画面上画出骨架连接线
        mp_drawing.draw_landmarks(
            processed_frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(127, 255, 212), thickness=2, circle_radius=2),  # 关节点颜色
            mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=2, circle_radius=2)  # 骨骼颜色
        )

        # 提取关键点 (Mediapipe的Y轴是向下为正。为了匹配你原有逻辑中“上升高度增加”的设定，我们进行反转操作 1.0 - y)
        landmarks = results.pose_landmarks.landmark

        # 提取左右髋关节以计算骨盆中点 (Kinect的 SpineBase 平替)
        left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
        right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
        pelvis_x = (left_hip.x + right_hip.x) / 2.0
        pelvis_y = 1.0 - ((left_hip.y + right_hip.y) / 2.0)  # 反转Y轴
        pelvis_z = (left_hip.z + right_hip.z) / 2.0  # 深度伪粗略值

        # 提取手腕高度 (用于判断是否手撑凳子借力)
        wrist_left_y = 1.0 - landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y
        wrist_right_y = 1.0 - landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y

        # 送入状态机计算
        analyzer.update((pelvis_x, pelvis_y, pelvis_z), wrist_left_y, wrist_right_y)

        # ---- UI 文案与评分映射 ----
        state_labels = {
            "SITTING": "▶ 坐姿就绪，请起立",
            "RISING": "▲ 正在发力起身...",
            "MEASURING": "● 站稳别动！(测平衡)",
            "REPORT_READY": "★ 测试完成"
        }
        label = state_labels.get(analyzer.state, "解析中...")

        # 依据测试报告生成 0-100 的评分体系与警报
        if analyzer.state == "REPORT_READY" and analyzer.latest_report:
            rep = analyzer.latest_report
            score = 100

            # 简单的扣分逻辑 (可根据临床需要自行调整)
            if rep['is_slow']: score -= 15
            if rep['support_needed']: score -= 20
            if rep['imbalance_risk']: score -= 30

            global_score = max(0, score)  # 防止扣成负数
            global_alert = rep['imbalance_risk']  # 如果晃动剧烈判定为失衡，触发紧急警报 (全屏爆红)

            # 丰富测试完成后的文本状态
            support_txt = "有" if rep['support_needed'] else "无"
            label = f"测试完成 | 耗时:{rep['duration']}s | 借力:{support_txt}"

        elif analyzer.state in ["SITTING", "RISING"]:
            # 当用户重新坐下准备下一轮时，重置分数和报警状态
            global_score = 100
            global_alert = False

    return processed_frame, label, global_score, global_alert