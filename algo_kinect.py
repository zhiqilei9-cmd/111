import cv2
import numpy as np

try:
    from pykinect2 import PyKinectV2
    from pykinect2.PyKinectRuntime import PyKinectRuntime
    KINECT_AVAILABLE = True
except ImportError:
    KINECT_AVAILABLE = False
    print("❌ 警告: 无法导入 pykinect2")

# 初始化 Kinect 硬件 (只开启 彩色 和 深度 流即可)
if KINECT_AVAILABLE:
    try:
        kinect_sensor = PyKinectRuntime(
            PyKinectV2.FrameSourceTypes_Depth |
            PyKinectV2.FrameSourceTypes_Color
        )
        print("✅ Kinect 硬件连接并初始化成功！")
    except Exception as e:
        kinect_sensor = None
        print(f"❌ Kinect 硬件连接失败: {e}")
else:
    kinect_sensor = None

# 缓存上一帧，防止传感器掉帧导致黑屏
last_color_bgr = np.zeros((360, 640, 3), dtype=np.uint8)
last_depth_bgr = np.zeros((360, 640, 3), dtype=np.uint8)

def get_frames(base_w=640, base_h=360):
    """
    返回: (彩色BGR图像, 伪彩色深度图像)
    """
    global last_color_bgr, last_depth_bgr

    if not KINECT_AVAILABLE or kinect_sensor is None:
        cv2.putText(last_color_bgr, "KINECT OFFLINE", (200, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return last_color_bgr.copy(), None

    # --- 获取彩色原景象 ---
    if kinect_sensor.has_new_color_frame():
        color_frame = kinect_sensor.get_last_color_frame()
        # PyKinect 返回的是 1D 数组，重塑为 BGRA 图像
        color_img = color_frame.reshape(((1080, 1920, 4))).astype(np.uint8)
        color_img_resized = cv2.resize(color_img, (base_w, base_h))
        # 抛弃 Alpha 通道，转为 BGR
        last_color_bgr = cv2.cvtColor(color_img_resized, cv2.COLOR_BGRA2BGR)

    # --- 获取深度热力图 ---
    if kinect_sensor.has_new_depth_frame():
        depth_frame = kinect_sensor.get_last_depth_frame()
        depth_img = depth_frame.reshape(((424, 512))).astype(np.uint16)
        # 转为伪彩色
        depth_8bit = cv2.convertScaleAbs(depth_img, alpha=255.0 / 4500.0)
        depth_colormap = cv2.applyColorMap(depth_8bit, cv2.COLORMAP_JET)
        last_depth_bgr = cv2.resize(depth_colormap, (base_w, base_h))

    return last_color_bgr.copy(), last_depth_bgr.copy()