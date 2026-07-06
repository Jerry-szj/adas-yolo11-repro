"""
智能前向碰撞预警系统 - 动态车道宽度追踪增强版本 v6.0

【核心改进】
✅ 动态车道宽度追踪 - 记录历史车道宽度
✅ 加权平均计算 - 最近的帧权重更高
✅ 智能车道预测 - 基于历史宽度而非固定比例
✅ 置信度计算 - 显示预测的可靠性
✅ 可视化标记 - 区分检测和预测的车道线
✅ 参数可调 - 所有参数都可配置

【工作原理】
1. 当两条车道都检测到时，记录车道宽度
2. 使用加权平均计算历史宽度（最近的帧权重更高）
3. 当缺失车道时，使用历史宽度进行预测
4. 计算预测置信度
5. 用不同颜色标记检测和预测的车道线
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for local_ultralytics in (
    PROJECT_ROOT / "third_party" / "ultralytics-main",
    PROJECT_ROOT.parent / "ultralytics-main",
):
    if local_ultralytics.exists():
        sys.path.insert(0, str(local_ultralytics))
        break

import cv2
import numpy as np
from collections import deque
from ultralytics import YOLO
import json
import threading
import time

# ============================================================
# 【v2.0 改进：卡尔曼滤波和初始化车道线】
# ============================================================

class KalmanFilterND:
    """N维卡尔曼滤波器"""
    def __init__(self, dim=1, process_noise=0.01, measurement_noise=1.0, dt=1.0):
        self.dim = dim
        self.dt = dt
        self.x = np.zeros(dim * 2)
        self.P = np.eye(dim * 2) * 1000
        self.F = np.eye(dim * 2)
        for i in range(dim):
            self.F[i, dim + i] = dt
        self.H = np.zeros((dim, dim * 2))
        self.H[:dim, :dim] = np.eye(dim)
        self.Q = np.eye(dim * 2) * process_noise
        self.R = np.eye(dim) * measurement_noise
        self.initialized = False

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:self.dim].copy()

    def update(self, measurement):
        if measurement is None:
            return self.predict()
        if not self.initialized:
            self.x[:self.dim] = np.array(measurement, dtype=float)
            self.x[self.dim:] = 0
            self.initialized = True
            return self.x[:self.dim].copy()
        self.predict()
        measurement = np.array(measurement, dtype=float).reshape(self.dim, 1)
        y = measurement - (self.H @ self.x.reshape(-1, 1))
        S = self.H @ self.P @ self.H.T + self.R
        try:
            K = self.P @ self.H.T @ np.linalg.inv(S)
        except:
            K = self.P @ self.H.T @ np.linalg.pinv(S)
        self.x = self.x.reshape(-1, 1) + K @ y
        self.x = self.x.flatten()
        I = np.eye(self.dim * 2)
        self.P = (I - K @ self.H) @ self.P
        return self.x[:self.dim].copy()

    def reset(self):
        self.x = np.zeros(self.dim * 2)
        self.P = np.eye(self.dim * 2) * 1000
        self.initialized = False


class ImprovedHeightSmoother:
    """改进的高度平滑器 - 支持缺失数据预测和卡尔曼滤波"""
    def __init__(self, window_size=5, max_missing_frames=15, fps=30.0):
        self.window_size = window_size
        self.max_missing_frames = max_missing_frames
        self.fps = fps
        self.height_history = deque(maxlen=window_size)
        self.kalman = KalmanFilterND(dim=1, process_noise=0.01, measurement_noise=5.0)
        self.missing_frames = 0
        self.is_predicting = False
        self.last_height = None

    def smooth_height(self, box):
        if box is None:
            return self._predict_height()
        x1, y1, x2, y2 = box
        height = y2 - y1
        self.height_history.append(height)
        self.last_height = height
        self.missing_frames = 0
        self.is_predicting = False
        smoothed = self.kalman.update([height])
        return float(smoothed[0])

    def _predict_height(self):
        if self.missing_frames >= self.max_missing_frames:
            self.is_predicting = False
            return self.last_height
        self.missing_frames += 1
        self.is_predicting = True
        predicted = self.kalman.predict()
        return float(predicted[0])

    def get_smooth_height(self, box):
        return self.smooth_height(box)

    def reset(self):
        self.height_history.clear()
        self.kalman.reset()
        self.missing_frames = 0
        self.is_predicting = False
        self.last_height = None

    def set_max_missing_time(self, seconds):
        self.max_missing_frames = int(seconds * self.fps)


class LaneInitializer:
    """车道线初始化器 - 延迟初始化，等0.5秒有实际数据后再使用"""
    def __init__(self, image_width, image_height, bottom_ratio=0.35, top_ratio=0.07, init_delay_frames=15):
        self.image_width = image_width
        self.image_height = image_height
        self.init_bottom_width = int(image_width * bottom_ratio)
        self.init_top_width = int(image_width * top_ratio)
        self.init_delay_frames = init_delay_frames

        # 计算初始化的车道线坐标
        self.init_bottom_left = int(image_width / 2 - self.init_bottom_width / 2)
        self.init_bottom_right = int(image_width / 2 + self.init_bottom_width / 2)
        self.init_top_left = int(image_width / 2 - self.init_top_width / 2)
        self.init_top_right = int(image_width / 2 + self.init_top_width / 2)

        self.frames_since_init = 0
        self.has_real_data = False

    def get_init_lane_lines(self):
        """获取初始化的车道线坐标（用于绘制）"""
        left_line = np.array([
            self.init_bottom_left,
            self.image_height,
            self.init_top_left,
            int(self.image_height * 0.6)
        ], dtype=int)
        right_line = np.array([
            self.init_bottom_right,
            self.image_height,
            self.init_top_right,
            int(self.image_height * 0.6)
        ], dtype=int)
        return left_line, right_line

    def update(self, has_real_data=False):
        """更新初始化状态"""
        self.frames_since_init += 1
        if has_real_data:
            self.has_real_data = True
        return self.frames_since_init >= self.init_delay_frames and self.has_real_data

    def should_use_init_fallback(self):
        """是否应该使用初始化值作为回退"""
        return self.frames_since_init >= self.init_delay_frames


# 兼容旧版本的 HeightSmoother
HeightSmoother = ImprovedHeightSmoother


# ============================================================
# 【车道宽度追踪器】
# ============================================================

class LaneWidthTracker:
    """动态车道宽度追踪器"""

    def __init__(self, history_size=30, weight_decay=0.95):
        """
        初始化车道宽度追踪器

        Args:
            history_size: 历史帧数（默认30帧）
            weight_decay: 权重衰减因子（0-1），值越小最近的帧权重越高
        """
        self.history_size = history_size
        self.weight_decay = weight_decay

        # 存储历史宽度数据
        self.width_history = deque(maxlen=history_size)

        # 当前加权平均宽度
        self.weighted_avg_width = None
        self.confidence = 0.0

        # 统计信息
        self.min_width = None
        self.max_width = None
        self.std_width = None

    def add_width(self, bottom_width, top_width):
        """
        添加一个新的车道宽度测量

        Args:
            bottom_width: 底部车道宽度（像素）
            top_width: 顶部车道宽度（像素）
        """
        # 存储为元组 (bottom_width, top_width, frame_index)
        frame_index = len(self.width_history)
        self.width_history.append((bottom_width, top_width, frame_index))

        # 更新加权平均宽度
        self._update_weighted_average()

    def _update_weighted_average(self):
        """计算加权平均宽度"""
        if len(self.width_history) == 0:
            self.weighted_avg_width = None
            self.confidence = 0.0
            return

        # 计算权重（最近的帧权重最高）
        n = len(self.width_history)
        weights = np.array([self.weight_decay ** (n - 1 - i) for i in range(n)])
        weights = weights / np.sum(weights)  # 归一化

        # 提取宽度数据
        bottom_widths = np.array([w[0] for w in self.width_history])
        top_widths = np.array([w[1] for w in self.width_history])

        # 计算加权平均
        self.weighted_avg_width = {
            'bottom': np.average(bottom_widths, weights=weights),
            'top': np.average(top_widths, weights=weights)
        }

        # 计算统计信息
        self.min_width = {'bottom': np.min(bottom_widths), 'top': np.min(top_widths)}
        self.max_width = {'bottom': np.max(bottom_widths), 'top': np.max(top_widths)}
        self.std_width = {'bottom': np.std(bottom_widths), 'top': np.std(top_widths)}

        # 计算置信度（基于稳定性）
        # 宽度变化越小，置信度越高
        bottom_cv = self.std_width['bottom'] / (self.weighted_avg_width['bottom'] + 1e-6)
        top_cv = self.std_width['top'] / (self.weighted_avg_width['top'] + 1e-6)

        # 变异系数越小，置信度越高
        avg_cv = (bottom_cv + top_cv) / 2
        self.confidence = max(0.0, 1.0 - avg_cv)  # 置信度范围 [0, 1]

        # 基于历史数据量调整置信度
        history_ratio = len(self.width_history) / self.history_size
        self.confidence = self.confidence * history_ratio

    def get_weighted_width(self):
        """获取加权平均宽度"""
        return self.weighted_avg_width

    def get_confidence(self):
        """获取置信度 (0-1)"""
        return self.confidence

    def get_confidence_percentage(self):
        """获取置信度百分比 (0-100)"""
        return int(self.confidence * 100)

    def is_ready(self):
        """检查是否有足够的历史数据"""
        return len(self.width_history) >= 5  # 至少5帧数据

    def reset(self):
        """重置追踪器"""
        self.width_history.clear()
        self.weighted_avg_width = None
        self.confidence = 0.0

    def get_info(self):
        """获取追踪器信息"""
        if self.weighted_avg_width is None:
            return "No data"

        return {
            'history_frames': len(self.width_history),
            'weighted_bottom_width': self.weighted_avg_width['bottom'],
            'weighted_top_width': self.weighted_avg_width['top'],
            'confidence': self.confidence,
            'confidence_percentage': self.get_confidence_percentage()
        }


# ============================================================
# 【增强型卡尔曼滤波器】
# ============================================================

class EnhancedLaneKalmanFilter:
    """增强型卡尔曼滤波器，支持缺失数据预测"""

    def __init__(self, process_noise=0.01, measurement_noise=5.0, dt=1.0):
        self.n = 8
        self.dt = dt
        self.x = np.zeros(self.n)
        self.P = np.eye(self.n) * 1000

        self.F = np.array([
            [1, 0, 0, 0, dt, 0, 0, 0],
            [0, 1, 0, 0, 0, dt, 0, 0],
            [0, 0, 1, 0, 0, 0, dt, 0],
            [0, 0, 0, 1, 0, 0, 0, dt],
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 1],
        ], dtype=float)

        self.Q = np.diag([
            process_noise, process_noise, process_noise, process_noise,
            process_noise * 0.1, process_noise * 0.1, process_noise * 0.1, process_noise * 0.1,
        ])

        self.H = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0],
        ], dtype=float)

        self.R = np.eye(4) * measurement_noise
        self.initialized = False

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, measurement):
        if measurement is None:
            # 当没有测量时，仅进行预测
            self.predict()
            return self.x[:4].copy()

        if not self.initialized:
            measurement = np.array(measurement, dtype=float)
            self.x[:4] = measurement
            self.x[4:] = 0
            self.initialized = True
            return self.x[:4].copy()

        self.predict()
        measurement = np.array(measurement, dtype=float)

        S = self.H @ self.P @ self.H.T + self.R
        try:
            K = self.P @ self.H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            K = self.P @ self.H.T @ np.linalg.pinv(S)

        y = measurement - self.H @ self.x
        self.x = self.x + K @ y

        I = np.eye(self.n)
        self.P = (I - K @ self.H) @ self.P

        return self.x[:4].copy()

    def get_position(self):
        return self.x[:4].copy()

    def get_velocity(self):
        return self.x[4:].copy()

    def reset(self):
        self.x = np.zeros(self.n)
        self.P = np.eye(self.n) * 1000
        self.initialized = False




# ============================================================
# 【异常值检测器】- 用于过滤箭头造成的突变
# ============================================================

class AnomalyDetector:
    """异常值检测器 - 检测和过滤车道线的突变（如箭头）"""

    def __init__(self, history_size=5, threshold_ratio=0.3):
        """
        初始化异常值检测器

        Args:
            history_size: 保存的历史数据帧数
            threshold_ratio: 变化率阈值（相对于历史平均值的百分比）
        """
        self.history_size = history_size
        self.threshold_ratio = threshold_ratio
        self.left_history = []
        self.right_history = []

    def _calculate_line_distance(self, line1, line2):
        """计算两条线的距离（欧几里得距离）"""
        if line1 is None or line2 is None:
            return float('inf')

        try:
            x1_1, y1_1, x2_1, y2_1 = line1
            x1_2, y1_2, x2_2, y2_2 = line2

            # 计算两条线的4个端点之间的距离
            dist = ((x1_1 - x1_2)**2 + (y1_1 - y1_2)**2 +
                   (x2_1 - x2_2)**2 + (y2_1 - y2_2)**2) ** 0.5
            return dist
        except:
            return float('inf')

    def _get_average_line(self, history):
        """计算历史数据的平均线"""
        if not history or len(history) == 0:
            return None

        valid_lines = [line for line in history if line is not None]
        if not valid_lines:
            return None

        try:
            avg_line = np.mean(np.array(valid_lines), axis=0)
            return avg_line.astype(int)
        except:
            return None

    def _is_anomaly(self, current_line, history):
        """检测当前线是否是异常值"""
        if current_line is None or len(history) < 2:
            return False

        # 获取历史平均线
        avg_line = self._get_average_line(history)
        if avg_line is None:
            return False

        # 计算当前线与历史平均线的距离
        dist = self._calculate_line_distance(current_line, avg_line)

        # 计算历史线之间的平均距离（用于确定阈值）
        if len(history) >= 2:
            dists = []
            for i in range(len(history) - 1):
                d = self._calculate_line_distance(history[i], history[i+1])
                if d != float('inf'):
                    dists.append(d)

            if dists:
                avg_dist = np.mean(dists)
                # 如果当前线与历史平均线的距离超过历史变化的阈值倍数，认为是异常
                threshold = avg_dist * (1 + self.threshold_ratio)

                if dist > threshold:
                    return True

        return False

    def detect(self, left_line, right_line):
        """
        检测异常值

        Args:
            left_line: 当前帧的左车道线
            right_line: 当前帧的右车道线

        Returns:
            (filtered_left, filtered_right): 过滤后的车道线（异常值返回None）
        """
        # 检测左线是否异常
        if self._is_anomaly(left_line, self.left_history):
            filtered_left = None
        else:
            filtered_left = left_line

        # 检测右线是否异常
        if self._is_anomaly(right_line, self.right_history):
            filtered_right = None
        else:
            filtered_right = right_line

        # 更新历史数据
        self.left_history.append(filtered_left)
        self.right_history.append(filtered_right)

        # 保持历史大小
        if len(self.left_history) > self.history_size:
            self.left_history.pop(0)
        if len(self.right_history) > self.history_size:
            self.right_history.pop(0)

        return filtered_left, filtered_right

class HybridLaneFilter:
    """混合车道线滤波器"""

    def __init__(self, process_noise=0.01, measurement_noise=5.0,
                 max_missing_frames=5, fallback_estimate_fn=None):
        self.kalman_filter = EnhancedLaneKalmanFilter(
            process_noise=process_noise,
            measurement_noise=measurement_noise
        )
        self.max_missing_frames = max_missing_frames
        self.fallback_estimate_fn = fallback_estimate_fn

        self.missing_frames = 0
        self.last_detected_line = None
        self.is_predicting = False

    def update(self, measurement):
        if measurement is not None:
            result = self.kalman_filter.update(measurement)
            self.last_detected_line = np.array(measurement, dtype=float)
            self.missing_frames = 0
            self.is_predicting = False
            return result
        else:
            if self.missing_frames < self.max_missing_frames:
                result = self.kalman_filter.update(None)
                self.missing_frames += 1
                self.is_predicting = True
                if self.last_detected_line is None:
                    self.last_detected_line = result.copy()
                return result
            else:
                if self.fallback_estimate_fn is not None and self.last_detected_line is not None:
                    result = self.fallback_estimate_fn(
                        self.last_detected_line,
                        self.missing_frames
                    )
                    self.missing_frames += 1
                    self.is_predicting = True
                    return result
                else:
                    result = self.kalman_filter.update(None)
                    self.missing_frames += 1
                    self.is_predicting = True
                    return result

    def reset(self):
        self.kalman_filter.reset()
        self.missing_frames = 0
        self.last_detected_line = None
        self.is_predicting = False


# ============================================================
# 【配置类】
# ============================================================

class Config:
    """所有可调参数集中在这个类中"""

    VIDEO_PATH = str(PROJECT_ROOT / "data" / "test4.mp4")
    MODEL_PATH = str(PROJECT_ROOT / "models" / "best2.pt")
    AUDIO_PATH = str(PROJECT_ROOT / "assets" / "xiaoyi2.MP3")

    CONF_THRESHOLD = 0.5
    MIN_BOX_HEIGHT = 13
    YOLO_CLASSES = None

    TTC_THRESHOLD = 4.0
    HISTORY_LEN = 15
    MIN_POINTS_FOR_FIT = 5
    H_CHANGE_RATE_THRESHOLD = 0.5

    BOTTOM_LANE_WIDTH_RATIO = 0.35
    TOP_LANE_WIDTH_RATIO = 0.07
    LANE_AREA_ALPHA = 0.25

    HOUGH_THRESHOLD = 25
    HOUGH_MIN_LINE_LENGTH = 15
    HOUGH_MAX_LINE_GAP = 200

    CANNY_LOW_THRESHOLD = 20
    CANNY_HIGH_THRESHOLD = 80

    USE_MORPHOLOGY = True
    MORPHOLOGY_KERNEL_SIZE = (3, 3)
    MORPHOLOGY_ITERATIONS = 1

    USE_DIRECTION_FILTER = True
    SLOPE_THRESHOLD = 0.3

    ENABLE_HORIZONTAL_FILTER = True
    HORIZONTAL_KERNEL_WIDTH = 50
    HORIZONTAL_KERNEL_HEIGHT = 3

    GAUSSIAN_BLUR_KERNEL = (5, 5)
    FILTERED_GRAY_GAMMA = 1.2

    ROI_LEFT_RATIO = 0.18
    ROI_RIGHT_RATIO = 0.68
    ROI_TOP_RATIO = 0.8
    ROI_BOTTOM_RATIO = 1.0
    ROI_CENTER_LEFT_RATIO = 0.28
    ROI_CENTER_RIGHT_RATIO = 0.48

    KALMAN_PROCESS_NOISE = 0.002
    KALMAN_MEASUREMENT_NOISE = 35.0
    KALMAN_MAX_MISSING_FRAMES = 5

    FILTER_VEHICLE_EDGES = True
    VEHICLE_EDGE_DILATION = 5

    SHOW_FILTER_VISUALIZATION = True

    SHOW_CAR_HEAD_INDICATOR = True
    CAR_HEAD_X_RATIO = 0.43
    CAR_HEAD_Y_RATIO = 0.95
    CAR_HEAD_WIDTH_RATIO = 0.15
    CAR_HEAD_HEIGHT_RATIO = 0.08
    CAR_HEAD_COLOR = (0, 255, 255)
    CAR_HEAD_THICKNESS = 2

    SHOW_DEBUG_INFO = True
    SHOW_VELOCITY = True
    ENABLE_LOGGING = True

    # 车道宽度追踪参数
    LANE_WIDTH_HISTORY_SIZE = 30  # 历史帧数
    LANE_WIDTH_WEIGHT_DECAY = 0.95  # 权重衰减因子（最近的帧权重更高）

    # ========== 车道线预测优化参数（新增） ==========
    LANE_WIDTH_MIN_RATIO = 0.2      # 最小宽度比例（相对于图像宽度）
    LANE_WIDTH_MAX_RATIO = 0.6      # 最大宽度比例（相对于图像宽度）
    LANE_PREDICTION_CONFIDENCE_THRESHOLD = 0.3  # 预测置信度阈值
    LANE_PREDICTION_MAX_MISSING_FRAMES = 10     # 超过这个帧数就停止预测

    # ========== 多车检测优化参数（新增） ==========
    ONLY_TRACK_LARGEST_VEHICLE = True  # 只跟踪车道内最大的车

    MIN_CONFIDENCE_FOR_PREDICTION = 0.3  # 预测置信度阈值


# ============================================================
# 【辅助函数】
# ============================================================

def remove_horizontal_lines_from_gray(gray_image, kernel_width=50, kernel_height=3, gamma=1.0):
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, kernel_height))
    horizontal_lines = cv2.morphologyEx(gray_image, cv2.MORPH_CLOSE, horizontal_kernel, iterations=1)
    horizontal_lines = cv2.morphologyEx(horizontal_lines, cv2.MORPH_OPEN,
                                       cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width // 2, 1)), iterations=1)
    filtered_image = cv2.subtract(gray_image, horizontal_lines)

    if gamma != 1.0:
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype(np.uint8)
        filtered_image = cv2.LUT(filtered_image, table)

    return filtered_image


def draw_car_head_indicator(image, config):
    if not config.SHOW_CAR_HEAD_INDICATOR:
        return image

    height, width = image.shape[:2]
    car_head_x = int(width * config.CAR_HEAD_X_RATIO)
    car_head_y = int(height * config.CAR_HEAD_Y_RATIO)
    car_head_width = int(width * config.CAR_HEAD_WIDTH_RATIO)
    car_head_height = int(height * config.CAR_HEAD_HEIGHT_RATIO)

    x1 = car_head_x - car_head_width // 2
    y1 = car_head_y - car_head_height // 2
    x2 = car_head_x + car_head_width // 2
    y2 = car_head_y + car_head_height // 2

    cv2.rectangle(image, (x1, y1), (x2, y2), config.CAR_HEAD_COLOR, config.CAR_HEAD_THICKNESS)
    cv2.circle(image, (car_head_x, car_head_y), 3, config.CAR_HEAD_COLOR, -1)
    cv2.putText(image, "Car Head", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, config.CAR_HEAD_COLOR, 1)

    return image


def make_coordinates(image, line_parameters, roi_top_y_ratio=0.8):
    try:
        slope, intercept = line_parameters
        height = image.shape[0]
        y1 = height
        y2 = int(height * roi_top_y_ratio)
        x1 = int((y1 - intercept) / slope)
        x2 = int((y2 - intercept) / slope)
        return np.array([x1, y1, x2, y2])
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def filter_lines_by_direction(lines, slope_threshold=0.3):
    if lines is None or len(lines) == 0:
        return None, None

    filtered_lines = []
    removed_lines = []

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        if x2 - x1 == 0:
            filtered_lines.append(line)
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) > slope_threshold:
            filtered_lines.append(line)
        else:
            removed_lines.append(line)

    return (np.array(filtered_lines) if filtered_lines else None,
            np.array(removed_lines) if removed_lines else None)


def filter_lines_by_vehicle_detection(lines, frame, config, model):
    if lines is None or len(lines) == 0:
        return None, None

    results = model.predict(frame, verbose=False)
    if len(results) == 0 or results[0].boxes is None:
        return lines, None

    boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
    vehicle_mask = np.zeros(frame.shape[:2], dtype=np.uint8)

    for box in boxes:
        x1, y1, x2, y2 = box
        x1 = max(0, x1 - config.VEHICLE_EDGE_DILATION)
        y1 = max(0, y1 - config.VEHICLE_EDGE_DILATION)
        x2 = min(frame.shape[1], x2 + config.VEHICLE_EDGE_DILATION)
        y2 = min(frame.shape[0], y2 + config.VEHICLE_EDGE_DILATION)
        cv2.rectangle(vehicle_mask, (x1, y1), (x2, y2), 255, -1)

    filtered_lines = []
    vehicle_removed_lines = []

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        mid_x = (x1 + x2) // 2
        mid_y = (y1 + y2) // 2

        if vehicle_mask[mid_y, mid_x] == 0:
            filtered_lines.append(line)
        else:
            vehicle_removed_lines.append(line)

    return (np.array(filtered_lines) if filtered_lines else None,
            np.array(vehicle_removed_lines) if vehicle_removed_lines else None)


def average_slope_intercept(frame, lines):
    left_fit = []
    right_fit = []

    if lines is None:
        return [None, None]

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        if x2 - x1 == 0:
            continue
        parameters = np.polyfit((x1, x2), (y1, y2), 1)
        slope = parameters[0]
        intercept = parameters[1]

        if slope < 0:
            left_fit.append((slope, intercept))
        else:
            right_fit.append((slope, intercept))

    left_fit_average = np.average(left_fit, axis=0) if left_fit else None
    right_fit_average = np.average(right_fit, axis=0) if right_fit else None

    left_line = make_coordinates(frame, left_fit_average) if left_fit_average is not None else None
    right_line = make_coordinates(frame, right_fit_average) if right_fit_average is not None else None

    return [left_line, right_line]


def estimate_missing_lane_with_width_tracker(detected_line, is_left_lane, image,
                                            lane_width_tracker, is_left_detected):
    """
    基于历史车道宽度预测缺失的车道线

    Args:
        detected_line: 检测到的车道线 [x1, y1, x2, y2]
        is_left_lane: 是否预测左车道线
        image: 图像
        lane_width_tracker: 车道宽度追踪器
        is_left_detected: 左车道是否被检测到

    Returns:
        (estimated_line, confidence): 预测的车道线和置信度
    """
    if detected_line is None:
        return None, 0.0

    if not lane_width_tracker.is_ready():
        # 如果没有足够的历史数据，返回None
        return None, 0.0

    height, width = image.shape[:2]
    x1, y1, x2, y2 = detected_line

    # 获取加权平均宽度
    weighted_width = lane_width_tracker.get_weighted_width()
    if weighted_width is None:
        return None, 0.0

    bottom_width = int(weighted_width['bottom'])
    top_width = int(weighted_width['top'])

    # 预测缺失的车道线
    if is_left_lane:
        # 预测左车道：右车道 - 宽度
        estimated_x1 = x1 - bottom_width
        estimated_x2 = x2 - top_width
    else:
        # 预测右车道：左车道 + 宽度
        estimated_x1 = x1 + bottom_width
        estimated_x2 = x2 + top_width

    # 边界检查
    estimated_x1 = int(np.clip(estimated_x1, 0, width - 1))
    estimated_x2 = int(np.clip(estimated_x2, 0, width - 1))

    estimated_line = np.array([estimated_x1, y1, estimated_x2, y2])

    # 获取置信度
    confidence = lane_width_tracker.get_confidence()

    return estimated_line, confidence


def draw_lane_area_with_boundary(image, left_line, right_line, color=(0, 255, 0), alpha=0.25, min_top_width_ratio=0.1):
    if left_line is None or right_line is None:
        return image

    overlay = image.copy()

    left_x1, left_y1, left_x2, left_y2 = left_line
    right_x1, right_y1, right_x2, right_y2 = right_line

    height, width = image.shape[:2]
    min_top_width_ratio = 0.07
    min_top_width = int(width * min_top_width_ratio)

    if (right_x2 - left_x2) < min_top_width:
        center_x = (left_x2 + right_x2) // 2
        bottom_width = right_x1 - left_x1

        if bottom_width > min_top_width:
            ratio = (bottom_width - min_top_width) / (bottom_width - (right_x2 - left_x2)) if (bottom_width - (right_x2 - left_x2)) != 0 else 1.0
            cutoff_y = int(left_y1 - (left_y1 - left_y2) * ratio)
            cutoff_left_x = center_x - min_top_width // 2
            cutoff_right_x = center_x + min_top_width // 2
        else:
            cutoff_y = left_y2
            cutoff_left_x = center_x - min_top_width // 2
            cutoff_right_x = center_x + min_top_width // 2

        trapezoid_pts = np.array([
            [left_x1, left_y1],
            [cutoff_left_x, cutoff_y],
            [cutoff_right_x, cutoff_y],
            [right_x1, right_y1]
        ], dtype=np.int32)

        rect_top_y = 0
        rectangle_pts = np.array([
            [cutoff_left_x, cutoff_y],
            [cutoff_left_x, rect_top_y],
            [cutoff_right_x, rect_top_y],
            [cutoff_right_x, cutoff_y]
        ], dtype=np.int32)

        cv2.fillPoly(overlay, [trapezoid_pts], color)
        cv2.fillPoly(overlay, [rectangle_pts], color)
    else:
        pts = np.array([
            [left_x1, left_y1],
            [left_x2, left_y2],
            [right_x2, right_y2],
            [right_x1, right_y1]
        ], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], color)

    result = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)

    cv2.line(result, (left_line[0], left_line[1]), (left_line[2], left_line[3]),
             (0, 255, 0), 8)
    cv2.line(result, (right_line[0], right_line[1]), (right_line[2], right_line[3]),
             (0, 255, 0), 8)

    return result


def clamp_line_coords(line, height, width):
    """确保车道线坐标在图像范围内"""
    if line is None:
        return None

    x1, y1, x2, y2 = line[0], line[1], line[2], line[3]

    # 限制坐标在有效范围内
    x1 = max(0, min(int(x1), width - 1))
    y1 = max(0, min(int(y1), height - 1))
    x2 = max(0, min(int(x2), width - 1))
    y2 = max(0, min(int(y2), height - 1))

    return np.array([x1, y1, x2, y2], dtype=int)


def draw_lane_lines_with_status(image, left_line, right_line, left_filter, right_filter,
                                left_confidence, right_confidence, config,
                                init_left_line=None, init_right_line=None):
    """
    绘制车道线，用不同颜色区分检测和预测，并显示置信度

    Args:
        left_confidence: 左车道置信度 (0-1)
        right_confidence: 右车道置信度 (0-1)
        init_left_line: 初始化的左车道线（用浅蓝色显示）
        init_right_line: 初始化的右车道线（用浅蓝色显示）
    """
    # ========== v2.0 改进：显示初始化车道线 ==========
    height, width = image.shape[:2]
    print(f"[DRAW_FUNC] 图像尺寸: {width}x{height}")
    print(f"[DRAW_FUNC] init_left_line: {init_left_line}, init_right_line: {init_right_line}")

    if init_left_line is not None:
        print(f"[DRAW_FUNC] 处理左初始化线前: {init_left_line}")
        init_left_line = clamp_line_coords(init_left_line, height, width)
        print(f"[DRAW_FUNC] 处理左初始化线后: {init_left_line}")
        if init_left_line is not None:
            init_color = (255, 0, 255)  # 紫色（更显眼）
            print(f"[DRAW] 绘制左初始化线: {init_left_line}")
            # 绘制虚线效果
            cv2.line(image, (init_left_line[0], init_left_line[1]), (init_left_line[2], init_left_line[3]),
                     init_color, 3)  # 增加到3像素
            cv2.putText(image, "L: INIT", (init_left_line[0], max(0, init_left_line[1] - 25)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, init_color, 2)

    if init_right_line is not None:
        print(f"[DRAW_FUNC] 处理右初始化线前: {init_right_line}")
        init_right_line = clamp_line_coords(init_right_line, height, width)
        print(f"[DRAW_FUNC] 处理右初始化线后: {init_right_line}")
        if init_right_line is not None:
            init_color = (255, 0, 255)  # 紫色（更显眼）
            print(f"[DRAW] 绘制右初始化线: {init_right_line}")
            cv2.line(image, (init_right_line[0], init_right_line[1]), (init_right_line[2], init_right_line[3]),
                     init_color, 3)  # 增加到3像素
            cv2.putText(image, "R: INIT", (init_right_line[0], max(0, init_right_line[1] - 25)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, init_color, 2)

    if left_line is not None:
        left_line = clamp_line_coords(left_line, height, width)
        if left_line is not None:
            # 根据检测/预测状态和置信度选择颜色
            if not left_filter.is_predicting:
                # 检测到的车道线 - 绿色
                color = (0, 255, 0)
                thickness = 3
                status_text = "DETECTED"
            else:
                # 预测的车道线 - 根据置信度选择颜色
                if left_confidence >= config.MIN_CONFIDENCE_FOR_PREDICTION:
                    # 高置信度 - 黄色
                    color = (0, 255, 255)
                    thickness = 2
                    status_text = f"PRED ({int(left_confidence*100)}%)"
                else:
                    # 低置信度 - 红色
                    color = (0, 0, 255)
                    thickness = 2
                    status_text = f"LOW ({int(left_confidence*100)}%)"

            cv2.line(image, (left_line[0], left_line[1]), (left_line[2], left_line[3]),
                     color, thickness)
            cv2.putText(image, f"L: {status_text}", (left_line[0], max(0, left_line[1] - 10)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    if right_line is not None:
        right_line = clamp_line_coords(right_line, height, width)
        if right_line is not None:
            # 根据检测/预测状态和置信度选择颜色
            if not right_filter.is_predicting:
                # 检测到的车道线 - 绿色
                color = (0, 255, 0)
                thickness = 3
                status_text = "DETECTED"
            else:
                # 预测的车道线 - 根据置信度选择颜色
                if right_confidence >= config.MIN_CONFIDENCE_FOR_PREDICTION:
                    # 高置信度 - 黄色
                    color = (0, 255, 255)
                    thickness = 2
                    status_text = f"PRED ({int(right_confidence*100)}%)"
                else:
                    # 低置信度 - 红色
                    color = (0, 0, 255)
                    thickness = 2
                    status_text = f"LOW ({int(right_confidence*100)}%)"

            cv2.line(image, (right_line[0], right_line[1]), (right_line[2], right_line[3]),
                     color, thickness)
            cv2.putText(image, f"R: {status_text}", (right_line[0], max(0, right_line[1] - 10)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    return image


def region_of_interest(image, config):
    height = image.shape[0]
    width = image.shape[1]

    polygons = np.array([[
        (int(width * config.ROI_LEFT_RATIO), int(height * config.ROI_BOTTOM_RATIO)),
        (int(width * config.ROI_RIGHT_RATIO), int(height * config.ROI_BOTTOM_RATIO)),
        (int(width * config.ROI_CENTER_RIGHT_RATIO), int(height * config.ROI_TOP_RATIO)),
        (int(width * config.ROI_CENTER_LEFT_RATIO), int(height * config.ROI_TOP_RATIO))
    ]])

    mask = np.zeros_like(image)
    cv2.fillPoly(mask, polygons, 255)
    masked_image = cv2.bitwise_and(image, mask)
    return masked_image


def apply_morphology_closing(image, kernel_size=(3, 3), iterations=1):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    closing = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    return closing


def visualize_line_filtering(roi_image, kept_lines, removed_lines):
    vis_image = cv2.cvtColor(roi_image, cv2.COLOR_GRAY2BGR)

    if removed_lines is not None:
        for line in removed_lines:
            x1, y1, x2, y2 = line.reshape(4)
            cv2.line(vis_image, (x1, y1), (x2, y2), (0, 0, 255), 2)

    if kept_lines is not None:
        for line in kept_lines:
            x1, y1, x2, y2 = line.reshape(4)
            cv2.line(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.putText(vis_image, "Green: Kept", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(vis_image, "Red: Removed", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    kept_count = len(kept_lines) if kept_lines is not None else 0
    removed_count = len(removed_lines) if removed_lines is not None else 0
    total_count = kept_count + removed_count

    stats_text = f"Total: {total_count} | Kept: {kept_count} | Removed: {removed_count}"
    cv2.putText(vis_image, stats_text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    return vis_image



# ============================================================
# 【鼠标缩放管理器】
# ============================================================


# ============================================================
# 【碰撞预警增强模块】
# ============================================================

import threading
import time
from pathlib import Path

class CollisionAlertManager:
    """管理碰撞预警的类，支持警示保留和音效播放"""

    def __init__(self, alert_duration=1.0, audio_file=None):
        """
        初始化碰撞预警管理器

        Args:
            alert_duration: 警示保留时长（秒）
            audio_file: 警报音效文件路径（MP3格式）
        """
        self.alert_duration = alert_duration
        self.audio_file = audio_file
        self.last_alert_time = 0
        self.is_alerting = False
        self.audio_player = None

        # 尝试导入音频库
        self.audio_available = False
        try:
            import pygame
            pygame.mixer.init()
            self.audio_available = True
            self.audio_lib = 'pygame'
        except:
            try:
                from pydub import AudioSegment
                from pydub.playback import play
                self.audio_available = True
                self.audio_lib = 'pydub'
            except:
                print("⚠️ 警告：未安装音频库，碰撞警报将不会播放声音")
                print("   可以通过以下命令安装：")
                print("   pip install pygame  或  pip install pydub")
                self.audio_available = False

    def set_audio_file(self, audio_file):
        """设置警报音效文件"""
        self.audio_file = audio_file

    def should_alert(self):
        """检查是否应该显示警示"""
        current_time = time.time()

        # 如果距离上次警示不到alert_duration秒，继续显示
        if current_time - self.last_alert_time < self.alert_duration:
            return True

        return False

    def trigger_alert(self):
        """触发一次碰撞警示"""
        current_time = time.time()

        # 只有当上次警示已过期时，才能触发新的警示
        if current_time - self.last_alert_time >= self.alert_duration:
            self.last_alert_time = current_time
            self.is_alerting = True

            # 在后台线程播放音效
            if self.audio_available and self.audio_file:
                thread = threading.Thread(target=self._play_audio)
                thread.daemon = True
                thread.start()

            return True

        return False

    def _play_audio(self):
        """在后台线程播放音效"""
        try:
            if self.audio_lib == 'pygame':
                import pygame
                sound = pygame.mixer.Sound(self.audio_file)
                sound.play()
            elif self.audio_lib == 'pydub':
                from pydub import AudioSegment
                from pydub.playback import play
                audio = AudioSegment.from_mp3(self.audio_file)
                play(audio)
        except Exception as e:
            print(f"⚠️ 播放音效失败: {e}")

    def reset(self):
        """重置警示状态"""
        self.last_alert_time = 0
        self.is_alerting = False


def draw_centered_collision_alert(image, alert_manager, text="!!! COLLISION ALERT !!!"):
    """
    在图像中央绘制居中的碰撞预警文字

    Args:
        image: 输入图像
        alert_manager: CollisionAlertManager 实例
        text: 警告文字

    Returns:
        修改后的图像
    """
    if not alert_manager.should_alert():
        return image

    h, w = image.shape[:2]

    # 获取文字大小
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 2.0
    font_thickness = 4
    color = (0, 0, 255)  # 红色

    # 计算文字大小
    text_size = cv2.getTextSize(text, font, font_scale, font_thickness)[0]
    text_width = text_size[0]
    text_height = text_size[1]

    # 计算居中位置
    x = (w - text_width) // 2
    y = (h // 2) + (text_height // 2)

    # 绘制半透明背景（可选）
    overlay = image.copy()
    cv2.rectangle(overlay,
                 (x - 20, y - text_height - 20),
                 (x + text_width + 20, y + 20),
                 (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.3, image, 0.7, 0, image)

    # 绘制文字
    cv2.putText(image, text, (x, y), font, font_scale, color, font_thickness)

    # 添加闪烁效果（可选）
    if int(time.time() * 2) % 2 == 0:  # 每0.5秒闪烁一次
        cv2.rectangle(image,
                     (x - 20, y - text_height - 20),
                     (x + text_width + 20, y + 20),
                     color, 3)

    return image


def draw_collision_alert_with_sound(combo_image, ttc, ttc_threshold, alert_manager):
    """
    绘制碰撞预警并触发音效

    Args:
        combo_image: 要绘制的图像
        ttc: 当前的 TTC 值
        ttc_threshold: TTC 阈值
        alert_manager: CollisionAlertManager 实例

    Returns:
        修改后的图像
    """
    if ttc < ttc_threshold:
        # 触发警示
        alert_manager.trigger_alert()
        # 绘制居中的警告文字
        combo_image = draw_centered_collision_alert(combo_image, alert_manager)

    return combo_image


class ZoomManager:
    """管理窗口缩放的类"""
    def __init__(self, initial_scale=1.0, min_scale=0.3, max_scale=3.0):
        """
        初始化缩放管理器

        Args:
            initial_scale: 初始缩放比例（1.0 = 100%）
            min_scale: 最小缩放比例
            max_scale: 最大缩放比例
        """
        self.scale = initial_scale
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.scale_step = 0.1  # 每次缩放的步长

    def zoom_in(self):
        """放大"""
        self.scale = min(self.scale + self.scale_step, self.max_scale)
        return self.scale

    def zoom_out(self):
        """缩小"""
        self.scale = max(self.scale - self.scale_step, self.min_scale)
        return self.scale

    def reset(self):
        """重置为初始缩放"""
        self.scale = 1.0

    def get_scale(self):
        """获取当前缩放比例"""
        return self.scale

    def get_scale_percentage(self):
        """获取缩放百分比"""
        return int(self.scale * 100)


def mouse_callback(event, x, y, flags, param):
    """
    鼠标事件回调函数

    Args:
        event: 鼠标事件类型
        x, y: 鼠标坐标
        flags: 鼠标标志
        param: 用户参数（包含ZoomManager实例）
    """
    zoom_manager = param

    if event == cv2.EVENT_MOUSEWHEEL:
        # 鼠标滚轮向上（放大）
        if flags > 0:
            zoom_manager.zoom_in()
        # 鼠标滚轮向下（缩小）
        else:
            zoom_manager.zoom_out()


# ========== 可调参数：小窗口尺寸配置 ==========
# 修改这些参数来调整小窗口的大小
SMALL_WINDOW_WIDTH_RATIO = 0.15   # 小窗口宽度占主窗口的比例 (默认 0.15 = 15%，可修改为 0.1, 0.2, 0.25 等)
SMALL_WINDOW_HEIGHT_RATIO = 0.30  # 小窗口高度占主窗口的比例 (默认 0.30 = 30%，可修改为 0.25, 0.35, 0.4 等)
SMALL_WINDOW_MARGIN = 5           # 小窗口与窗口边缘的距离 (像素)

def letterbox_resize(image, target_size, fill_color=(0, 0, 0)):
    """
    使用 letterbox 方式调整图像大小，保持原始宽高比

    Args:
        image: 输入图像
        target_size: 目标大小 (height, width)
        fill_color: 填充颜色

    Returns:
        调整后的图像，保持原始比例
    """
    h_target, w_target = target_size
    h_src, w_src = image.shape[:2]

    # 计算缩放比例
    scale = min(w_target / w_src, h_target / h_src)

    # 计算新的尺寸
    h_new = int(h_src * scale)
    w_new = int(w_src * scale)

    # 缩放图像
    resized = cv2.resize(image, (w_new, h_new))

    # 创建填充后的图像
    if len(image.shape) == 2:  # 灰度图
        result = np.full((h_target, w_target), fill_color[0], dtype=np.uint8)
    else:  # 彩色图
        result = np.full((h_target, w_target, 3), fill_color, dtype=np.uint8)

    # 计算填充位置（居中）
    y_offset = (h_target - h_new) // 2
    x_offset = (w_target - w_new) // 2

    # 放置缩放后的图像
    result[y_offset:y_offset+h_new, x_offset:x_offset+w_new] = resized

    return result


def create_integrated_display_window(combo_image, original_canny, filtered_blur, vis_image=None,
                                     frame_num=0, lane_status="", processed_canny=None):
    """
    创建整合显示窗口，将多个关键图像合并到一个窗口中，保持原始比例

    布局设计（优化版）：
    - 主窗口（大部分区域）：Final Result（主结果）- 保持原始比例
    - 右上角（水平排列）：Original Canny、Filtered Gray、Line Filtering（三个小窗口）

    Args:
        combo_image: 最终结果图像（主窗口）
        original_canny: 原始Canny边缘检测结果
        filtered_blur: 灰度过滤图像
        vis_image: 线条过滤可视化图像（可选）
        frame_num: 当前帧号
        lane_status: 车道状态文本
        processed_canny: 处理后的Canny（可选，用于调试）

    Returns:
        integrated_image: 整合后的图像
    """
    h_main, w_main = combo_image.shape[:2]

    # 计算小窗口的尺寸（使用全局可调参数）
    small_window_width = int(w_main * SMALL_WINDOW_WIDTH_RATIO)
    small_window_height = int(h_main * SMALL_WINDOW_HEIGHT_RATIO)
    
    # 三个小窗口的总宽度
    small_windows_total_width = small_window_width * 3

    # ========== 创建主窗口（占据大部分区域） ==========
    main_display = letterbox_resize(combo_image, (h_main, w_main), fill_color=(0, 0, 0))

    # ========== 创建三个小窗口 ==========
    # Original Canny
    if len(original_canny.shape) == 2:
        original_canny_bgr = cv2.cvtColor(original_canny, cv2.COLOR_GRAY2BGR)
    else:
        original_canny_bgr = original_canny

    small_window_1 = letterbox_resize(original_canny_bgr, (small_window_height, small_window_width), fill_color=(0, 0, 0))
    cv2.putText(small_window_1, "Original", (2, 15),
               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

    # Filtered Gray
    if len(filtered_blur.shape) == 2:
        filtered_blur_bgr = cv2.cvtColor(filtered_blur, cv2.COLOR_GRAY2BGR)
    else:
        filtered_blur_bgr = filtered_blur

    small_window_2 = letterbox_resize(filtered_blur_bgr, (small_window_height, small_window_width), fill_color=(0, 0, 0))
    cv2.putText(small_window_2, "Filtered Gray", (2, 15),
               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

    # Line Filtering
    if vis_image is not None:
        small_window_3 = letterbox_resize(vis_image, (small_window_height, small_window_width), fill_color=(0, 0, 0))
    else:
        small_window_3 = np.zeros((small_window_height, small_window_width, 3), dtype=np.uint8)
        small_window_3[:, :] = (30, 30, 30)

    cv2.putText(small_window_3, "Line Filtering", (2, 15),
               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

    # ========== 水平拼接三个小窗口 ==========
    small_windows_row = np.hstack([small_window_1, small_window_2, small_window_3])

    # ========== 将小窗口放置在主窗口的右上角 ==========
    # 计算放置位置（右上角，留一点边距）
    margin = SMALL_WINDOW_MARGIN
    y_pos = margin
    x_pos = w_main - small_windows_total_width - margin

    # 确保不超出边界
    x_pos = max(margin, x_pos)
    
    # 计算实际可以放置的区域
    y_end = min(y_pos + small_window_height, h_main)
    x_end = min(x_pos + small_windows_total_width, w_main)
    
    # 计算实际的高度和宽度
    actual_height = y_end - y_pos
    actual_width = x_end - x_pos
    
    if actual_height > 0 and actual_width > 0:
        # 如果小窗口超出边界，需要裁剪
        if actual_width < small_windows_total_width or actual_height < small_window_height:
            small_windows_row = small_windows_row[:actual_height, :actual_width]
        
        # 将小窗口放置在主窗口上
        main_display[y_pos:y_end, x_pos:x_end] = small_windows_row[:actual_height, :actual_width]

    # ========== 添加总体标题和帧信息 ==========
    cv2.putText(main_display, " ", (10, 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(main_display, f"Frame: {frame_num} | Status: {lane_status}",
               (10, h_main - 10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return main_display


def display_with_zoom(window_name, image, zoom_manager):
    """
    显示带有缩放功能的图像

    Args:
        window_name: 窗口名称
        image: 要显示的图像
        zoom_manager: ZoomManager实例
    """
    # 获取当前缩放比例
    scale = zoom_manager.get_scale()

    # 计算缩放后的尺寸
    h, w = image.shape[:2]
    h_scaled = int(h * scale)
    w_scaled = int(w * scale)

    # 缩放图像
    scaled_image = cv2.resize(image, (w_scaled, h_scaled))

    # 显示缩放信息
    cv2.putText(scaled_image, f"Zoom: {zoom_manager.get_scale_percentage()}% (Scroll to zoom)",
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # 显示图像
    cv2.imshow(window_name, scaled_image)


def draw_debug_info(image, left_filter, right_filter, frame_num, config,
                   lane_width_tracker, left_confidence, right_confidence):
    """在图像上绘制调试信息，包括车道宽度追踪信息"""
    if not config.SHOW_DEBUG_INFO:
        return image

    height, width = image.shape[:2]
    y_offset = 100
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    color_text = (255, 255, 255)

    # 左车道信息
    cv2.putText(image, "=== LEFT LANE ===", (10, y_offset), font, font_scale, (0, 255, 0), 2)
    y_offset += 30

    left_status = "PREDICTING" if left_filter.is_predicting else "DETECTED"
    left_color = (0, 255, 255) if left_filter.is_predicting else (0, 255, 0)
    cv2.putText(image, f"Status: {left_status}", (10, y_offset), font, font_scale, left_color, 2)
    y_offset += 25

    cv2.putText(image, f"Missing Frames: {left_filter.missing_frames}/{config.KALMAN_MAX_MISSING_FRAMES}",
                (10, y_offset), font, font_scale, color_text, 1)
    y_offset += 25

    # 显示左车道置信度
    cv2.putText(image, f"Confidence: {int(left_confidence*100)}%",
                (10, y_offset), font, font_scale, color_text, 1)
    y_offset += 25

    if config.SHOW_VELOCITY and left_filter.kalman_filter.initialized:
        velocity = left_filter.kalman_filter.get_velocity()
        cv2.putText(image, f"Velocity: ({velocity[0]:.1f}, {velocity[1]:.1f}, {velocity[2]:.1f}, {velocity[3]:.1f})",
                    (10, y_offset), font, font_scale, color_text, 1)
        y_offset += 25

    # 右车道信息
    y_offset += 10
    cv2.putText(image, "=== RIGHT LANE ===", (10, y_offset), font, font_scale, (0, 255, 0), 2)
    y_offset += 30

    right_status = "PREDICTING" if right_filter.is_predicting else "DETECTED"
    right_color = (0, 255, 255) if right_filter.is_predicting else (0, 255, 0)
    cv2.putText(image, f"Status: {right_status}", (10, y_offset), font, font_scale, right_color, 2)
    y_offset += 25

    cv2.putText(image, f"Missing Frames: {right_filter.missing_frames}/{config.KALMAN_MAX_MISSING_FRAMES}",
                (10, y_offset), font, font_scale, color_text, 1)
    y_offset += 25

    # 显示右车道置信度
    cv2.putText(image, f"Confidence: {int(right_confidence*100)}%",
                (10, y_offset), font, font_scale, color_text, 1)
    y_offset += 25

    if config.SHOW_VELOCITY and right_filter.kalman_filter.initialized:
        velocity = right_filter.kalman_filter.get_velocity()
        cv2.putText(image, f"Velocity: ({velocity[0]:.1f}, {velocity[1]:.1f}, {velocity[2]:.1f}, {velocity[3]:.1f})",
                    (10, y_offset), font, font_scale, color_text, 1)
        y_offset += 25

    # 车道宽度追踪信息
    y_offset += 10
    cv2.putText(image, "=== LANE WIDTH TRACKER ===", (10, y_offset), font, font_scale, (255, 255, 0), 2)
    y_offset += 30

    tracker_info = lane_width_tracker.get_info()
    if tracker_info != "No data":
        cv2.putText(image, f"History Frames: {tracker_info['history_frames']}/{config.LANE_WIDTH_HISTORY_SIZE}",
                    (10, y_offset), font, font_scale, color_text, 1)
        y_offset += 25

        cv2.putText(image, f"Avg Bottom Width: {tracker_info['weighted_bottom_width']:.1f}px",
                    (10, y_offset), font, font_scale, color_text, 1)
        y_offset += 25

        cv2.putText(image, f"Avg Top Width: {tracker_info['weighted_top_width']:.1f}px",
                    (10, y_offset), font, font_scale, color_text, 1)
        y_offset += 25

        cv2.putText(image, f"Overall Confidence: {tracker_info['confidence_percentage']}%",
                    (10, y_offset), font, font_scale, (0, 255, 255), 2)
    else:
        cv2.putText(image, "Waiting for data...",
                    (10, y_offset), font, font_scale, (0, 165, 255), 1)

    return image


# ============================================================
# 【主程序】
# ============================================================



# ============================================================
# 【多车检测和车道预测优化函数】
# ============================================================

def is_lane_width_valid(lane_width_tracker, image_width, config):
    """检查车道宽度是否在合理范围内"""
    if not lane_width_tracker.is_ready():
        return False

    weighted_width = lane_width_tracker.get_weighted_width()
    if weighted_width is None:
        return False

    bottom_width = weighted_width['bottom']
    min_width = image_width * config.LANE_WIDTH_MIN_RATIO
    max_width = image_width * config.LANE_WIDTH_MAX_RATIO

    return min_width <= bottom_width <= max_width


def should_use_prediction(lane_width_tracker, missing_frames, config):
    """判断是否应该使用宽度预测"""
    confidence = lane_width_tracker.get_confidence()

    # 条件1：置信度足够高
    if confidence < config.LANE_PREDICTION_CONFIDENCE_THRESHOLD:
        return False

    # 条件2：缺失帧数不能太多
    if missing_frames > config.LANE_PREDICTION_MAX_MISSING_FRAMES:
        return False

    return True

def main():
    config = Config()

    model_path = Path(config.MODEL_PATH)
    video_path = Path(config.VIDEO_PATH)
    audio_path = Path(config.AUDIO_PATH)

    if not model_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    if not video_path.exists():
        raise FileNotFoundError(f"视频文件不存在: {video_path}")

    model = YOLO(str(model_path))
    vehicle_detection_model = YOLO(str(model_path))
    print("=" * 60)
    print("模型支持的类别信息:")
    print("=" * 60)
    if hasattr(model, 'names'):
        for cls_id, cls_name in model.names.items():
            print(f"  类别 ID {cls_id}: {cls_name}")
        print(f"\n总共支持 {len(model.names)} 个类别")
    else:
        print("  无法获取类别信息")
    print("=" * 60)

    cap = cv2.VideoCapture(str(video_path))

    # ========== v2.0 改进：初始化车道线 ==========
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 创建初始化器
    lane_initializer = LaneInitializer(
        image_width=frame_width,
        image_height=frame_height,
        bottom_ratio=0.35,
        top_ratio=0.07,
        init_delay_frames=15  # 15帧 = 0.5秒 @ 30fps
    )

    # 获取初始化的车道线坐标
    init_left_line, init_right_line = lane_initializer.get_init_lane_lines()

    print(f"\n【v2.0 改进】")
    print(f"✅ 初始化车道线已创建（浅蓝色显示）")
    print(f"   左线: ({init_left_line[0]}, {init_left_line[1]}) -> ({init_left_line[2]}, {init_left_line[3]})")
    print(f"   右线: ({init_right_line[0]}, {init_right_line[1]}) -> ({init_right_line[2]}, {init_right_line[3]})")
    print(f"✅ 等待0.5秒有实际数据后再切换到实际跟踪")
    print()

    # 初始化车道宽度追踪器
    lane_width_tracker = LaneWidthTracker(
        history_size=config.LANE_WIDTH_HISTORY_SIZE,
        weight_decay=config.LANE_WIDTH_WEIGHT_DECAY
    )

    # 初始化混合滤波器
    left_lane_filter = HybridLaneFilter(
        process_noise=config.KALMAN_PROCESS_NOISE,
        measurement_noise=config.KALMAN_MEASUREMENT_NOISE,
        max_missing_frames=config.KALMAN_MAX_MISSING_FRAMES,
        fallback_estimate_fn=lambda last_line, missing_frames: last_line.copy()
    )

    # 初始化异常值检测器
    anomaly_detector = AnomalyDetector(history_size=5, threshold_ratio=0.3)

    right_lane_filter = HybridLaneFilter(
        process_noise=config.KALMAN_PROCESS_NOISE,
        measurement_noise=config.KALMAN_MEASUREMENT_NOISE,
        max_missing_frames=config.KALMAN_MAX_MISSING_FRAMES,
        fallback_estimate_fn=lambda last_line, missing_frames: last_line.copy()
    )

    tracked_objects = {}
    current_time = 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_num = 0

    print("=" * 70)
    print("智能前向碰撞预警系统 - 动态车道宽度追踪增强版本 v6.0")
    print("=" * 70)
    print("【核心改进】")
    print("✅ 动态车道宽度追踪 - 记录历史车道宽度")
    print("✅ 加权平均计算 - 最近的帧权重更高")
    print("✅ 智能车道预测 - 基于历史宽度而非固定比例")
    print("✅ 置信度计算 - 显示预测的可靠性")
    print("✅ 可视化标记 - 区分检测和预测的车道线")
    print("=" * 70)
    print("颜色说明：")
    print("  🟢 绿色 = 检测到的车道线")
    print("  🟡 黄色 = 预测的车道线（高置信度）")
    print("  🔴 红色 = 预测的车道线（低置信度）")
    print("=" * 70)

        # ========== 初始化缩放管理器 ==========
    zoom_manager = ZoomManager(initial_scale=1.0, min_scale=0.3, max_scale=3.0)

    # ========== 初始化碰撞预警管理器 ==========
    # 设置警报音效文件路径（可选）
    # 例如：collision_alert_manager = CollisionAlertManager(alert_duration=1.0, audio_file="alert.mp3")
    collision_alert_manager = CollisionAlertManager(
        alert_duration=1.0,
        audio_file=str(audio_path) if audio_path.exists() else None
    )


    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame_num += 1
        current_time += 1.0 / fps

        # ============================================================
        # 车道线检测（前视图）
        # ============================================================

        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, config.GAUSSIAN_BLUR_KERNEL, 0)

        if config.ENABLE_HORIZONTAL_FILTER:
            filtered_blur = remove_horizontal_lines_from_gray(
                blur,
                kernel_width=config.HORIZONTAL_KERNEL_WIDTH,
                kernel_height=config.HORIZONTAL_KERNEL_HEIGHT,
                gamma=config.FILTERED_GRAY_GAMMA
            )
        else:
            filtered_blur = blur

        original_canny = cv2.Canny(blur, config.CANNY_LOW_THRESHOLD, config.CANNY_HIGH_THRESHOLD)
        filtered_canny = cv2.Canny(filtered_blur, config.CANNY_LOW_THRESHOLD, config.CANNY_HIGH_THRESHOLD)

        roi_image = region_of_interest(filtered_canny, config)
        processed_canny_with_roi = roi_image.copy()

        if config.USE_MORPHOLOGY:
            roi_image = apply_morphology_closing(
                roi_image,
                kernel_size=config.MORPHOLOGY_KERNEL_SIZE,
                iterations=config.MORPHOLOGY_ITERATIONS
            )

        lines = cv2.HoughLinesP(
            roi_image,
            rho=1,
            theta=np.pi / 180,
            threshold=config.HOUGH_THRESHOLD,
            minLineLength=config.HOUGH_MIN_LINE_LENGTH,
            maxLineGap=config.HOUGH_MAX_LINE_GAP
        )

        original_lines = lines.copy() if lines is not None else None

        direction_kept_lines = None
        direction_removed_lines = None
        if config.USE_DIRECTION_FILTER and lines is not None:
            direction_kept_lines, direction_removed_lines = filter_lines_by_direction(
                lines,
                slope_threshold=config.SLOPE_THRESHOLD
            )
            lines = direction_kept_lines

        vehicle_kept_lines = None
        vehicle_removed_lines = None
        if config.FILTER_VEHICLE_EDGES and lines is not None:
            vehicle_kept_lines, vehicle_removed_lines = filter_lines_by_vehicle_detection(
                lines, frame, config, vehicle_detection_model
            )
            lines = vehicle_kept_lines

        original_lines_count = len(original_lines) if original_lines is not None else 0
        filtered_lines_count = len(lines) if lines is not None else 0

        averaged_lines = average_slope_intercept(frame, lines)
        left_line, right_line = averaged_lines[0], averaged_lines[1]

        # ============================================================
        # 异常值检测 - 过滤箭头造成的突变
        # ============================================================
        # left_line, right_line = anomaly_detector.detect(left_line, right_line)



        # 记录左右车道是否被检测到
        is_left_detected = left_line is not None
        is_right_detected = right_line is not None

        lane_status = "Both Detected"
        left_confidence = 0.0
        right_confidence = 0.0

        # ============================================================
        # 车道宽度追踪和预测
        # ============================================================

        if is_left_detected and is_right_detected:
            # 两条车道都检测到 - 记录车道宽度
            left_x1, left_y1, left_x2, left_y2 = left_line
            right_x1, right_y1, right_x2, right_y2 = right_line

            bottom_width = abs(right_x1 - left_x1)
            top_width = abs(right_x2 - left_x2)

            lane_width_tracker.add_width(bottom_width, top_width)

            lane_status = "Both Detected"
            left_confidence = 1.0
            right_confidence = 1.0

        elif is_left_detected and not is_right_detected:
            # 只检测到左车道 - 使用历史宽度预测右车道
            right_line, right_confidence = estimate_missing_lane_with_width_tracker(
                left_line, is_left_lane=False, image=frame,
                lane_width_tracker=lane_width_tracker,
                is_left_detected=True
            )
            lane_status = "Right Predicted"
            left_confidence = 1.0

        elif is_right_detected and not is_left_detected:
            # 只检测到右车道 - 使用历史宽度预测左车道
            left_line, left_confidence = estimate_missing_lane_with_width_tracker(
                right_line, is_left_lane=True, image=frame,
                lane_width_tracker=lane_width_tracker,
                is_left_detected=False
            )
            lane_status = "Left Predicted"
            right_confidence = 1.0

        else:
            # 都没检测到 - 使用历史宽度和卡尔曼滤波预测两条车道
            lane_status = "Both Predicted"

            # 获取上一帧的车道线（从滤波器中）
            last_left_line = left_lane_filter.last_detected_line
            last_right_line = right_lane_filter.last_detected_line

            # 如果有历史数据，尝试预测
            if last_left_line is not None and last_right_line is not None:
                # 两条都有历史数据 - 使用卡尔曼滤波预测
                left_line = None  # 让滤波器通过predict()来预测
                right_line = None
                left_confidence = lane_width_tracker.get_confidence() * 0.5  # 降低置信度
                right_confidence = lane_width_tracker.get_confidence() * 0.5
            elif last_left_line is not None:
                # 只有左车道的历史数据
                right_line, right_confidence = estimate_missing_lane_with_width_tracker(
                    last_left_line, is_left_lane=False, image=frame,
                    lane_width_tracker=lane_width_tracker,
                    is_left_detected=True
                )
                left_line = None  # 让滤波器预测
                left_confidence = lane_width_tracker.get_confidence() * 0.5
            elif last_right_line is not None:
                # 只有右车道的历史数据
                left_line, left_confidence = estimate_missing_lane_with_width_tracker(
                    last_right_line, is_left_lane=True, image=frame,
                    lane_width_tracker=lane_width_tracker,
                    is_left_detected=False
                )
                right_line = None  # 让滤波器预测
                right_confidence = lane_width_tracker.get_confidence() * 0.5
            else:
                # 完全没有历史数据
                lane_status = "No Lane"
                left_line = None
                right_line = None
                left_confidence = 0.0
                right_confidence = 0.0

        # ============================================================
        # 卡尔曼滤波平滑
        # ============================================================

        left_line = left_lane_filter.update(left_line)
        if left_line is not None:
            left_line = left_line.astype(int)

        right_line = right_lane_filter.update(right_line)
        if right_line is not None:
            right_line = right_line.astype(int)

        if config.ENABLE_LOGGING and frame_num % 30 == 0:
            print(f"\n【Frame {frame_num}】")
            print(f"  Lane Status: {lane_status}")
            print(f"  Left:  Status={'PREDICTING' if left_lane_filter.is_predicting else 'DETECTED'}, "
                  f"Confidence={int(left_confidence*100)}%, Missing={left_lane_filter.missing_frames}")
            print(f"  Right: Status={'PREDICTING' if right_lane_filter.is_predicting else 'DETECTED'}, "
                  f"Confidence={int(right_confidence*100)}%, Missing={right_lane_filter.missing_frames}")
            tracker_info = lane_width_tracker.get_info()
            if tracker_info != "No data":
                print(f"  Lane Width Tracker: {tracker_info['history_frames']} frames, "
                      f"Avg Bottom={tracker_info['weighted_bottom_width']:.1f}px, "
                      f"Avg Top={tracker_info['weighted_top_width']:.1f}px, "
                      f"Confidence={tracker_info['confidence_percentage']}%")

        # ============================================================
        # 绘制车道区域
        # ============================================================

        lane_detection_result = frame.copy()

        if left_line is not None and right_line is not None:
            lane_detection_result = draw_lane_area_with_boundary(
                lane_detection_result, left_line, right_line,
                color=(0, 255, 0),
                alpha=config.LANE_AREA_ALPHA
            )

        # ========== v2.0 改进：传递初始化线给绘制函数 ==========
        # 检查是否有实际数据
        has_both_lanes = left_line is not None and right_line is not None

        # 如果还没有实际数据，显示初始化线；否则隐藏
        # 注意：在update之前检查，这样第一帧会显示初始化线
        if not lane_initializer.has_real_data:
            display_init_left = init_left_line
            display_init_right = init_right_line
            if frame_num <= 5 or frame_num % 30 == 0:
                print(f"[PASS] Frame {frame_num}: 传递初始化线")
                print(f"[PASS] display_init_left: {display_init_left}")
                print(f"[PASS] display_init_right: {display_init_right}")
        else:
            display_init_left = None
            display_init_right = None
            if frame_num % 30 == 0:
                print(f"[PASS] Frame {frame_num}: 隐藏初始化线")

        # 更新初始化状态
        lane_initializer.update(has_real_data=has_both_lanes)

        lane_detection_result = draw_lane_lines_with_status(
            lane_detection_result, left_line, right_line,
            left_lane_filter, right_lane_filter,
            left_confidence, right_confidence,
            config,
            init_left_line=display_init_left,
            init_right_line=display_init_right
        )

        height, width = frame.shape[:2]
        status_color = (0, 255, 0) if "Both" in lane_status else (0, 165, 255)
        cv2.putText(lane_detection_result, f"Lane Status: {lane_status}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        stats_text = f"Lines: {original_lines_count} -> {filtered_lines_count}"
        cv2.putText(lane_detection_result, stats_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # ============================================================
        # YOLO 检测和 TTC 计算
        # ============================================================

        combo_image = lane_detection_result.copy()

        # ========== v2.0 改进：计算ROI参数（用于单独窗口显示） ==========
        # 计算ROI多边形的四个顶点
        roi_left = int(width * config.ROI_LEFT_RATIO)
        roi_right = int(width * config.ROI_RIGHT_RATIO)
        roi_bottom = int(height * config.ROI_BOTTOM_RATIO)
        roi_top = int(height * config.ROI_TOP_RATIO)
        roi_center_left = int(width * config.ROI_CENTER_LEFT_RATIO)
        roi_center_right = int(width * config.ROI_CENTER_RIGHT_RATIO)

        # ROI多边形的四个顶点
        roi_points = np.array([
            [roi_left, roi_bottom],
            [roi_right, roi_bottom],
            [roi_center_right, roi_top],
            [roi_center_left, roi_top]
        ], dtype=np.int32)

        results = model.track(combo_image, persist=True, classes=config.YOLO_CLASSES)
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            all_boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            all_confs = results[0].boxes.conf.cpu().numpy()
            all_classes = results[0].boxes.cls.cpu().numpy().astype(int)

            # 定义地面标识的类别 ID（根据您的模型）
            ground_marking_classes = [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]  # BUS LANE 到 Bicycle

            for box, conf, cls_id in zip(all_boxes, all_confs, all_classes):
                # 只显示地面标识类别
                if cls_id in ground_marking_classes and conf >= config.CONF_THRESHOLD:
                    x1, y1, x2, y2 = box
                    class_name = model.names[cls_id]

                    # 绘制检测框（使用黄色表示地面标识）
                    cv2.rectangle(combo_image, (x1, y1), (x2, y2), (0, 255, 255), 2)

                    # 绘制类别名称和置信度
                    label = f"{class_name}: {conf:.2f}"
                    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(combo_image, (x1, y1 - label_size[1] - 5),
                                  (x1 + label_size[0], y1), (0, 255, 255), -1)
                    cv2.putText(combo_image, label, (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()
            current_frame_track_ids = set()

            # ========== 优化：第一遍循环，找出车道内的所有车 ==========
            vehicles_in_lane = []  # 存储 (box, track_id, conf, box_area, car_bottom_center_x, car_bottom_center_y)

            for box, track_id, conf in zip(boxes, track_ids, confs):
                if conf < config.CONF_THRESHOLD:
                    continue
                current_h = box[3] - box[1]
                if current_h < config.MIN_BOX_HEIGHT:
                    continue

                car_bottom_center_x = (box[0] + box[2]) // 2
                car_bottom_center_y = box[3]

                # 检查是否在车道内
                is_in_lane = False
                if left_line is not None and right_line is not None:
                    y1_l, y2_l, x1_l, x2_l = left_line[1], left_line[3], left_line[0], left_line[2]
                    y1_r, y2_r, x1_r, x2_r = right_line[1], right_line[3], right_line[0], right_line[2]

                    if (y1_l - y2_l) != 0 and (y1_r - y2_r) != 0:
                        lane_left_x = np.interp(car_bottom_center_y, [y2_l, y1_l], [x2_l, x1_l])
                        lane_right_x = np.interp(car_bottom_center_y, [y2_r, y1_r], [x2_r, x1_r])

                        if lane_left_x < car_bottom_center_x < lane_right_x:
                            is_in_lane = True

                if is_in_lane:
                    # 计算框的面积（用来判断最大的车）
                    box_area = (box[2] - box[0]) * (box[3] - box[1])
                    vehicles_in_lane.append((box, track_id, conf, box_area, car_bottom_center_x, car_bottom_center_y))

            # ========== 优化：只处理最大的车 ==========
            if vehicles_in_lane:
                # 按框面积排序，取最大的
                vehicles_in_lane.sort(key=lambda x: x[3], reverse=True)
                box, track_id, conf, box_area, car_bottom_center_x, car_bottom_center_y = vehicles_in_lane[0]

                current_frame_track_ids.add(track_id)
                current_h = box[3] - box[1]

                display_color = (0, 255, 0)  # 绿色表示在车道内

                if track_id not in tracked_objects:
                    tracked_objects[track_id] = {
                        "history": deque(maxlen=config.HISTORY_LEN),
                        "ttc": float('inf'),
                        "height_smoother": HeightSmoother(window_size=5)
                    }

                smooth_h = tracked_objects[track_id]["height_smoother"].get_smooth_height(box)
                tracked_objects[track_id]["history"].append((current_time, smooth_h))
                ttc = float('inf')
                history = tracked_objects[track_id]["history"]

                if len(history) > config.MIN_POINTS_FOR_FIT:
                    times = np.array([p[0] for p in history])
                    heights = np.array([p[1] for p in history])
                    A = np.vstack([times, np.ones(len(times))]).T
                    m, c = np.linalg.lstsq(A, heights, rcond=None)[0]

                    if m > config.H_CHANGE_RATE_THRESHOLD:
                        current_ttc = current_h / m
                        ttc = current_ttc
                        tracked_objects[track_id]["ttc"] = ttc

                display_text = f"ID:{track_id} H:{current_h}"
                if ttc != float('inf'):
                    display_text += f" TTC:{ttc:.2f}s"
                    if ttc < config.TTC_THRESHOLD:
                        display_color = (0, 0, 255)
                        # 使用碰撞预警管理器
                        combo_image = draw_collision_alert_with_sound(
                            combo_image, ttc, config.TTC_THRESHOLD, collision_alert_manager
                        )

                cv2.rectangle(combo_image, (box[0], box[1]), (box[2], box[3]), display_color, 3)
                cv2.putText(combo_image, display_text, (box[0], box[1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, display_color, 2)

                # ========== 处理车道内其他车（只绘制灰色框） ==========
                for other_box, other_track_id, other_conf, _, _, _ in vehicles_in_lane[1:]:
                    other_display_color = (128, 128, 128)  # 灰色
                    cv2.rectangle(combo_image, (other_box[0], other_box[1]), (other_box[2], other_box[3]), other_display_color, 1)
                    cv2.putText(combo_image, f"ID:{other_track_id}", (other_box[0], other_box[1] - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, other_display_color, 1)

            # 处理不在车道内的车
            for box, track_id, conf in zip(boxes, track_ids, confs):
                if conf < config.CONF_THRESHOLD:
                    continue
                current_h = box[3] - box[1]
                if current_h < config.MIN_BOX_HEIGHT:
                    continue

                car_bottom_center_x = (box[0] + box[2]) // 2
                car_bottom_center_y = box[3]

                is_in_lane = False
                if left_line is not None and right_line is not None:
                    y1_l, y2_l, x1_l, x2_l = left_line[1], left_line[3], left_line[0], left_line[2]
                    y1_r, y2_r, x1_r, x2_r = right_line[1], right_line[3], right_line[0], right_line[2]

                    if (y1_l - y2_l) != 0 and (y1_r - y2_r) != 0:
                        lane_left_x = np.interp(car_bottom_center_y, [y2_l, y1_l], [x2_l, x1_l])
                        lane_right_x = np.interp(car_bottom_center_y, [y2_r, y1_r], [x2_r, x1_r])

                        if lane_left_x < car_bottom_center_x < lane_right_x:
                            is_in_lane = True

                if not is_in_lane:
                    # ========== v2.0 改进：Out目标框改成黄色 ==========
                    display_color = (10, 100, 50)  # 黄色
                    overlay = combo_image.copy()
                    cv2.rectangle(overlay, (box[0], box[1]), (box[2], box[3]), display_color, 1)
                    # 使用透明度混合（0.3表示30%不透明度，70%透明）
                    cv2.addWeighted(overlay, 0.3, combo_image, 0.7, 0, combo_image)

                    cv2.putText(combo_image, f"ID:{track_id} (Out)", (box[0], box[1] - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, display_color, 1)

            # ========== 清理消失的车 ==========
            disappeared_ids = set(tracked_objects.keys()) - current_frame_track_ids
            for track_id in disappeared_ids:
                if track_id in tracked_objects:
                    del tracked_objects[track_id]


        # ============================================================
        # 绘制车头指示器
        # ============================================================

        combo_image = draw_car_head_indicator(combo_image, config)
        combo_image = draw_debug_info(combo_image, left_lane_filter, right_lane_filter, frame_num, config,
                                     lane_width_tracker, left_confidence, right_confidence)

        # ============================================================
        # 显示窗口
        # ============================================================

        display_info = f"Frame: {frame_num} | Lane: {lane_status}"
        #cv2.putText(combo_image, display_info, (10, height - 20),
         #           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # ========== v2.0 改进：创建单独的ROI窗口 ==========
        # 创建ROI显示窗口
        roi_display = combo_image.copy()
        cv2.polylines(roi_display, [roi_points], isClosed=True, color=(0, 255, 255), thickness=2)
        cv2.putText(roi_display, "ROI Region", (roi_left + 10, roi_bottom - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # ========== 整合显示窗口：左侧Result + 右侧三个小窗口（保持原始比例+鼠标缩放） ==========
        # 生成线条过滤可视化图像
        vis_image = None
        if config.SHOW_FILTER_VISUALIZATION:
            vis_image = visualize_line_filtering(
                processed_canny_with_roi,
                lines,
                vehicle_removed_lines if vehicle_removed_lines is not None else direction_removed_lines
            )

        # 创建整合显示窗口
        integrated_display = create_integrated_display_window(
            combo_image,
            original_canny,
            filtered_blur,
            vis_image=vis_image,
            frame_num=frame_num,
            lane_status=lane_status,
            processed_canny=processed_canny_with_roi
        )

        # 显示整合窗口（带缩放功能）
        display_with_zoom("Intelligent FCW System - Integrated Display", integrated_display, zoom_manager)

        # 设置鼠标回调函数
        cv2.setMouseCallback("Intelligent FCW System - Integrated Display", mouse_callback, zoom_manager)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            # 按 'r' 重置缩放
            zoom_manager.reset()

    cap.release()
    cv2.destroyAllWindows()
    print("\n系统已退出")


if __name__ == "__main__":
    main()
