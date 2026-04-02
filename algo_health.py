# coding: utf-8
import cv2
import numpy as np
import time
import os
from collections import deque, Counter
import mediapipe as mp

# ==========================================
# 【配置区】
# ==========================================
EMOTION_LABELS = ['Neutral', 'Happy', 'Surprise', 'Sad', 'Anger', 'Disgust', 'Fear', 'Contempt']

# MediaPipe 左右眼及嘴部内侧高精度轮廓索引
RIGHT_EYE_INDEXES = [33, 160, 158, 133, 153, 144]
LEFT_EYE_INDEXES = [362, 385, 387, 263, 373, 380]
MOUTH_INDEXES = [78, 308, 13, 14]

EAR_THRESH = 0.20  # 闭眼阈值
MAR_THRESH = 0.50  # 张嘴(打哈欠)阈值
EYE_CLOSED_TIME_LIMIT = 5.0  # 闭眼持续 5 秒报警
YAWN_TIME_LIMIT = 3.0  # 张嘴持续 3 秒报警

# 全局状态变量 (用于跨帧记录时间与平滑情绪)
eye_closed_start_time = None
yawn_start_time = None
emotion_history = deque(maxlen=7)

# ==========================================
# 【模型初始化】 (确保只在模块加载时初始化一次)
# ==========================================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# 智能寻找 ONNX 模型路径 (兼容放在根目录或 Emotion 文件夹下)
possible_model_paths = ['Emotion/emotion-ferplus-8.onnx', 'emotion-ferplus-8.onnx']
emotion_net = None

for path in possible_model_paths:
    if os.path.exists(path):
        emotion_net = cv2.dnn.readNetFromONNX(path)
        print(f"✅ algo_health: 成功加载情绪模型 {path}")
        break

if emotion_net is None:
    print(f"❌ algo_health: [警告] 未找到 emotion-ferplus-8.onnx，情绪识别将被跳过。")


# ==========================================
# 【核心算法】
# ==========================================
def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def get_mediapipe_ear(landmarks, eye_indices, img_w, img_h):
    pts = np.array([[landmarks.landmark[i].x * img_w, landmarks.landmark[i].y * img_h] for i in eye_indices])
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    return (A + B) / (2.0 * C) if C != 0 else 0.0


def get_mediapipe_mar(landmarks, img_w, img_h):
    pt_left = np.array([landmarks.landmark[78].x * img_w, landmarks.landmark[78].y * img_h])
    pt_right = np.array([landmarks.landmark[308].x * img_w, landmarks.landmark[308].y * img_h])
    pt_top = np.array([landmarks.landmark[13].x * img_w, landmarks.landmark[13].y * img_h])
    pt_bottom = np.array([landmarks.landmark[14].x * img_w, landmarks.landmark[14].y * img_h])
    mouth_width = np.linalg.norm(pt_left - pt_right)
    mouth_height = np.linalg.norm(pt_top - pt_bottom)
    return mouth_height / mouth_width if mouth_width != 0 else 0.0


# ==========================================
# 【给 app.py 调用的核心接口】
# ==========================================
def health_monitor_logic(frame):
    """
    接收每一帧图像，返回: 渲染后的图像(proc_img), 疲劳值(f_val), 占位符(p_val), 状态文本(status_msg)
    """
    global eye_closed_start_time, yawn_start_time, emotion_history

    display_frame = frame.copy()
    img_h, img_w = display_frame.shape[:2]
    rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb_frame)

    # 初始化返回值
    f_val = 0  # 疲劳值：决定前端的 score (100 - f_val) 和报警红框
    p_val = 0  # 原版遗留参数，这里占位用
    status_msg = "状态检测中..."

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0]

        # 计算 EAR 和 MAR
        ear_left = get_mediapipe_ear(landmarks, LEFT_EYE_INDEXES, img_w, img_h)
        ear_right = get_mediapipe_ear(landmarks, RIGHT_EYE_INDEXES, img_w, img_h)
        ear_avg = (ear_left + ear_right) / 2.0
        mar = get_mediapipe_mar(landmarks, img_w, img_h)

        cv2.putText(display_frame, f"EAR (Eye): {ear_avg:.2f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255),
                    2)
        cv2.putText(display_frame, f"MAR (Yawn): {mar:.2f}", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        current_time = time.time()
        is_fatigued = False

        # ==========================================
        # 疲劳规则检测
        # ==========================================
        # 1. 闭眼 > 5秒
        if ear_avg < EAR_THRESH:
            if eye_closed_start_time is None: eye_closed_start_time = current_time
            if (current_time - eye_closed_start_time) >= EYE_CLOSED_TIME_LIMIT:
                status_msg = "🚨 严重疲劳: 持续闭眼 > 5s!"
                is_fatigued = True
                f_val = 100
        else:
            eye_closed_start_time = None

        # 2. 打哈欠 > 3秒
        if mar > MAR_THRESH:
            if yawn_start_time is None: yawn_start_time = current_time
            if (current_time - yawn_start_time) >= YAWN_TIME_LIMIT:
                status_msg = "🚨 疲劳警告: 连续打哈欠!"
                is_fatigued = True
                f_val = 100  # f_val大过50前端就会判定报警
        else:
            yawn_start_time = None

        # 在画面上打上严重警告
        if is_fatigued:
            cv2.putText(display_frame, status_msg, (15, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

        # ==========================================
        # 情绪识别
        # ==========================================
        if emotion_net is not None:
            x_coords = [lm.x * img_w for lm in landmarks.landmark]
            y_coords = [lm.y * img_h for lm in landmarks.landmark]
            x_min, x_max = int(min(x_coords)), int(max(x_coords))
            y_min, y_max = int(min(y_coords)), int(max(y_coords))

            w_face, h_face = x_max - x_min, y_max - y_min
            x1 = max(0, int(x_min - w_face * 0.1))
            y1 = max(0, int(y_min - h_face * 0.1))
            x2 = min(img_w, int(x_max + w_face * 0.1))
            y2 = min(img_h, int(y_max + h_face * 0.1))

            face_roi = display_frame[y1:y2, x1:x2]

            if face_roi.size > 0 and (x2 - x1) > 20 and (y2 - y1) > 20:
                try:
                    gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                    blob = cv2.dnn.blobFromImage(gray_face, 1.0, (64, 64), (0,), swapRB=False)
                    emotion_net.setInput(blob)
                    probs = softmax(emotion_net.forward()[0])

                    max_idx = np.argmax(probs)
                    raw_emotion = EMOTION_LABELS[max_idx]

                    emotion_history.append(raw_emotion)
                    stable_emotion = Counter(emotion_history).most_common(1)[0][0]
                    confidence = probs[EMOTION_LABELS.index(stable_emotion)]

                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 105, 180), 2)

                    color = (0, 255, 0) if stable_emotion in ['Happy', 'Neutral'] else (0, 0, 255)
                    emo_text = f"Emotion: {stable_emotion} ({confidence * 100:.1f}%)"
                    cv2.putText(display_frame, emo_text, (15, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                    # 如果没有疲劳报警，把情绪显示在控制台/前端日志中
                    if not is_fatigued:
                        status_msg = f"当前情绪: {stable_emotion}"
                        # 如果有负面情绪，稍微扣一点健康分
                        if stable_emotion in ['Sad', 'Anger', 'Fear', 'Disgust']:
                            f_val = max(30, f_val)
                except Exception as e:
                    pass
    else:
        status_msg = "👀 未检测到面部"

    return display_frame, f_val, p_val, status_msg