import cv2
import numpy as np
import time
import threading
import os
import uuid
from collections import deque
from flask import Flask, jsonify, request, Response, send_file
from flask_cors import CORS
from flask_socketio import SocketIO
from ultralytics import YOLO
import mediapipe as mp

# === 配置区 ===
AUDIO_CACHE = "audio_cache"
if not os.path.exists(AUDIO_CACHE):
    os.makedirs(AUDIO_CACHE)

# ==========================================
# 核心排错区
# ==========================================
algo_vision = algo_voice = algo_health = algo_kinect = None

try:
    import algo_vision
    print("✅ algo_vision 加载成功")
except Exception as e:
    print(f"❌ algo_vision 加载失败: {e}")

try:
    import algo_voice
    print("✅ algo_voice 加载成功")
except Exception as e:
    print(f"❌ algo_voice 加载失败: {e}")

try:
    import algo_health
    print("✅ algo_health 加载成功")
except Exception as e:
    print(f"❌ algo_health 加载失败: {e}")

try:
    import algo_kinect
    print("✅ algo_kinect 加载成功")
except Exception as e:
    print(f"➖ algo_kinect 未加载或不存在: {e}")

# ==========================================
app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# --- 模型初始化 ---
yolo_pose = YOLO("yolov8s-pose.pt")
yolo_objects = YOLO("yolov8s.pt")
mp_hands = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.8)
mp_drawing = mp.solutions.drawing_utils

# --- 本地摄像头初始化 ---
# 如果在 Windows 下索引 0 打不开，可以尝试改为 cv2.VideoCapture(0, cv2.CAP_DSHOW) 或 cv2.VideoCapture(1)
cap = cv2.VideoCapture(0)

# ✅ 增加初始化检查：判断摄像头是否真的打开了
if not cap.isOpened():
    print("❌ 致命错误：无法打开本机摄像头！请检查：1.摄像头是否正确连接 2.是否被其他程序占用 3.设备索引是否正确")

base_w, base_h = 640, 360
cap.set(cv2.CAP_PROP_FRAME_WIDTH, base_w)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, base_h)

system_state = {
    "module": "fall",
    "camera": "local",
    "is_syncope": False,
    "is_danger": False,
    "is_fatigue": False,
    "label": "SYSTEM_READY",
    "score": 100
}
state_lock = threading.Lock()
gesture_buffer = deque(maxlen=5)


def generate_frames():
    global system_state, cap
    while True:
        with state_lock:
            active_module = system_state.get("module", "fall")
            active_camera = system_state.get("camera", "local")

        curr_syncope, curr_danger, curr_fatigue = False, False, False
        curr_label = "RUNNING"
        curr_score = 100

        # ============================================
        # 1. 统一数据源：获取当前使用的镜头画面
        # ============================================
        depth_frame = None
        if active_camera == 'kinect':
            if algo_kinect:
                # 把 Kinect 当作超清主摄使用，获取彩色和深度图
                frame, depth_frame = algo_kinect.get_frames(base_w, base_h)
            else:
                frame = np.zeros((base_h, base_w, 3), dtype=np.uint8)
                cv2.putText(frame, "KINECT OFFLINE", (150, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            success, frame = cap.read()
            # ✅ 增加读取失败的日志警告与延迟，避免静默死循环
            if not success:
                print("⚠️ 警告：无法从摄像头读取画面！(可能是多标签页抢占、设备断开或权限不足)")
                time.sleep(0.5)  # 稍微延长睡眠时间，避免疯狂刷屏导致 CPU 100%
                continue
            frame = cv2.resize(frame, (base_w, base_h))

        display_frame = frame.copy()

        # ============================================
        # 2. 统一 AI 处理：所有功能对 frame 生效
        # ============================================
        try:
            if active_module == 'fall':
                results = yolo_pose(frame, verbose=False)
                # 绘制默认骨架
                display_frame = results[0].plot()
                curr_label = "跌倒安全监护中"

                # ✅ 升级：基于 17 个物理关键点的纯骨架跌倒判定逻辑
                if results[0].keypoints is not None and len(results[0].keypoints) > 0:
                    # 提取画面中所有人的骨架点阵 [N, 17, 2]
                    kpts_batch = results[0].keypoints.xy.cpu().numpy()

                    for kpts in kpts_batch:
                        # YOLOv8 Pose COCO 关键点索引: 0:鼻子, 5:左肩, 6:右肩, 11:左髋(胯), 12:右髋(胯)
                        nose = kpts[0]
                        l_sh, r_sh = kpts[5], kpts[6]
                        l_hip, r_hip = kpts[11], kpts[12]

                        # 确保关键点都在画面内（过滤掉坐标为0的噪点）
                        if l_sh[0] > 0 and r_sh[0] > 0 and l_hip[0] > 0 and r_hip[0] > 0:
                            # 1. 计算双肩中心点 和 双胯中心点
                            sh_cx, sh_cy = (l_sh[0] + r_sh[0]) / 2, (l_sh[1] + r_sh[1]) / 2
                            hip_cx, hip_cy = (l_hip[0] + r_hip[0]) / 2, (l_hip[1] + r_hip[1]) / 2

                            # 2. 计算躯干在 X轴（横向）和 Y轴（纵向）的跨度
                            dx = abs(hip_cx - sh_cx)
                            dy = abs(hip_cy - sh_cy)

                            is_fallen = False

                            # 【判定 A】：躯干水平。如果横向跨度大于纵向跨度的 1.2 倍，说明人横躺着
                            if dy > 0 and (dx / dy) > 1.2:
                                is_fallen = True

                            # 【判定 B】：头部坠地。图像坐标系 Y 轴向下为正，如果鼻子 Y 坐标大于胯部 Y 坐标，绝对是倒了
                            if nose[0] > 0 and nose[1] > hip_cy:
                                is_fallen = True

                            # 一旦判定摔倒，拉响系统警报
                            if is_fallen:
                                curr_syncope = True
                                curr_label = "🚨 紧急警报：骨架判定跌倒！"
                                # 在骨架上方打上醒目的文字警告
                                cv2.putText(display_frame, "SKELETON FALL DETECTED",
                                            (int(sh_cx) - 100, max(30, int(sh_cy) - 30)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                                break  # 只要画面中有一人摔倒就报警

                # Kinect 专属双屏拼接：右侧附加强化版深度图
                if active_camera == 'kinect' and depth_frame is not None:
                    half_w = int(base_w / 2)
                    left_view = cv2.resize(display_frame, (half_w, base_h))
                    right_view = cv2.resize(depth_frame, (half_w, base_h))
                    cv2.putText(right_view, "KINECT DEPTH", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                    if curr_syncope:
                        cv2.rectangle(right_view, (0, 0), (half_w - 2, base_h - 2), (0, 0, 255), 6)

                    display_frame = cv2.hconcat([left_view, right_view])

            elif active_module == 'fatigue' and algo_health:
                proc_img, f_val, p_val, status_msg = algo_health.health_monitor_logic(frame)
                display_frame = proc_img
                curr_label = status_msg
                curr_score = 100 - f_val
                curr_fatigue = f_val > 50

            elif active_module == 'hand':
                res = mp_hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                is_pinched = False
                if res.multi_hand_landmarks:
                    for lms in res.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(display_frame, lms, mp.solutions.hands.HAND_CONNECTIONS)
                        dist = np.sqrt(
                            (lms.landmark[4].x - lms.landmark[8].x) ** 2 + (lms.landmark[4].y - lms.landmark[8].y) ** 2)
                        if dist < 0.07: is_pinched = True
                gesture_buffer.append(is_pinched)
                if sum(gesture_buffer) >= 3:
                    curr_syncope = True
                    curr_label = "🚨 紧急呼救检测！"

            elif active_module == 'danger_obj':
                results = yolo_objects.predict(frame, conf=0.5, classes=[39, 43, 76], verbose=False)
                display_frame = results[0].plot()
                curr_danger = len(results[0].boxes) > 0
                if curr_danger:
                    objs = [yolo_objects.names[int(b.cls)] for b in results[0].boxes]
                    curr_label = f"⚠️ 危险品: {list(set(objs))}"

            elif active_module == 'stand_up' and algo_vision:
                display_frame, curr_label, curr_score, curr_syncope = algo_vision.stand_up_logic(frame)

        except Exception as e:
            print(f"算法执行错误: {e}")

        # ============================================
        # 3. 状态同步与最终拼接
        # ============================================
        with state_lock:
            system_state.update({
                "is_syncope": curr_syncope,
                "is_danger": curr_danger,
                "is_fatigue": curr_fatigue,
                "label": curr_label,
                "score": curr_score
            })

        try:
            socketio.emit('status_update', system_state)
        except Exception as e:
            pass

        # 最终推流：永远是 上面原图(frame)，下面功能图(display_frame)
        if display_frame.shape[1] != base_w or display_frame.shape[0] != base_h:
            display_frame = cv2.resize(display_frame, (base_w, base_h))
        if frame.shape[1] != base_w or frame.shape[0] != base_h:
            frame = cv2.resize(frame, (base_w, base_h))

        combined = cv2.vconcat([frame, display_frame])

        _, buffer = cv2.imencode('.jpg', combined, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


# ==========================================
# 语音处理接口
# ==========================================
@app.route('/api/voice_process', methods=['POST'])
def voice_process():
    if 'file' not in request.files:
        return jsonify({"error": "no file"}), 400
    file = request.files['file']
    raw_path = os.path.abspath(os.path.join(AUDIO_CACHE, f"raw_{uuid.uuid4()}.webm"))
    file.save(raw_path)

    if algo_voice:
        result = algo_voice.process_audio_pipeline(raw_path, AUDIO_CACHE)
        if result.get("success"):
            return jsonify({
                "user_text": result["user_text"],
                "reply": result["reply"],
                "audio_url": f"/api/audio/{result['audio_filename']}"
            })
        else:
            return jsonify({"error": result.get("error")}), 500
    else:
        if os.path.exists(raw_path):
            os.remove(raw_path)
        return jsonify({"error": "algo_voice 未加载"}), 500


@app.route('/api/audio/<filename>')
def serve_audio(filename):
    return send_file(os.path.join(AUDIO_CACHE, filename))


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/status')
def get_status():
    with state_lock: return jsonify(system_state)


@app.route('/api/set_config', methods=['POST'])
def set_config():
    data = request.json
    with state_lock:
        if 'module' in data:
            system_state['module'] = data.get('module', 'fall')
        if 'camera' in data:
            system_state['camera'] = data.get('camera', 'local')
            print(f"🔄 正在调用硬件: {system_state['camera'].upper()}")

    return jsonify({"status": "ok"})


if __name__ == '__main__':
    print("🚀 正在启动全息健康监护后台服务...")
    socketio.run(app, host='0.0.0.0', port=5000, allow_unsafe_werkzeug=True)