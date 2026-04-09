"""
数据增强模块
提供图像旋转、缩放、亮度调整等增强操作，并同步变换YOLO格式标注
需求: 4.2
"""

import random
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# YOLO格式标注: List of [class_id, cx, cy, w, h]  (归一化坐标 0~1)
YoloBbox = List[float]   # [class_id, cx, cy, w, h]
Annotation = List[YoloBbox]


class DataAugmentor:
    """
    数据增强器
    对图像及其YOLO格式标注同步执行增强变换，保证标注有效性
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化增强器

        Args:
            config: data_augmentation 配置字典，支持以下键：
                - rotation_range (int): 最大旋转角度，默认 30
                - brightness_range (list[float, float]): 亮度缩放范围，默认 [0.8, 1.2]
                - zoom_range (list[float, float]): 缩放范围，默认 [0.8, 1.2]
                - horizontal_flip (bool): 是否启用水平翻转，默认 True
        """
        cfg = config or {}
        self.rotation_range: int = cfg.get("rotation_range", 30)
        self.brightness_range: Tuple[float, float] = tuple(
            cfg.get("brightness_range", [0.8, 1.2])
        )
        self.zoom_range: Tuple[float, float] = tuple(
            cfg.get("zoom_range", [0.8, 1.2])
        )
        self.horizontal_flip: bool = cfg.get("horizontal_flip", True)

    # ------------------------------------------------------------------
    # 单一变换操作
    # ------------------------------------------------------------------

    def rotate(
        self,
        image: np.ndarray,
        annotations: Annotation,
        angle: Optional[float] = None,
    ) -> Tuple[np.ndarray, Annotation]:
        """
        旋转图像并同步更新标注

        Args:
            image: BGR格式图像 (H, W, C)
            annotations: YOLO格式标注列表
            angle: 旋转角度（度），None 时在 [-rotation_range, rotation_range] 随机取值

        Returns:
            (旋转后图像, 更新后标注)
        """
        if angle is None:
            angle = random.uniform(-self.rotation_range, self.rotation_range)

        h, w = image.shape[:2]
        cx, cy = w / 2, h / 2

        M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

        new_annotations: Annotation = []
        for bbox in annotations:
            class_id = bbox[0]
            corners = self._yolo_to_corners(bbox[1:], w, h)
            rotated_corners = self._rotate_corners(corners, M)
            new_bbox = self._corners_to_yolo(rotated_corners, w, h)
            if new_bbox is not None:
                new_annotations.append([class_id] + new_bbox)

        return rotated, new_annotations

    def scale(
        self,
        image: np.ndarray,
        annotations: Annotation,
        scale_factor: Optional[float] = None,
    ) -> Tuple[np.ndarray, Annotation]:
        """
        缩放图像（保持原始尺寸，通过裁剪/填充实现）并同步更新标注

        Args:
            image: BGR格式图像
            annotations: YOLO格式标注列表
            scale_factor: 缩放比例，None 时在 zoom_range 内随机取值

        Returns:
            (缩放后图像, 更新后标注)
        """
        if scale_factor is None:
            scale_factor = random.uniform(*self.zoom_range)

        h, w = image.shape[:2]
        new_h, new_w = int(h * scale_factor), int(w * scale_factor)

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # 裁剪或填充回原始尺寸
        result = np.zeros_like(image)
        if scale_factor >= 1.0:
            # 放大：从中心裁剪
            start_y = (new_h - h) // 2
            start_x = (new_w - w) // 2
            result = resized[start_y:start_y + h, start_x:start_x + w]
        else:
            # 缩小：居中粘贴
            pad_y = (h - new_h) // 2
            pad_x = (w - new_w) // 2
            result[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

        # 更新标注坐标
        new_annotations: Annotation = []
        for bbox in annotations:
            class_id = bbox[0]
            cx_n, cy_n, bw_n, bh_n = bbox[1], bbox[2], bbox[3], bbox[4]

            # 转换到像素坐标
            cx_px = cx_n * w * scale_factor
            cy_px = cy_n * h * scale_factor
            bw_px = bw_n * w * scale_factor
            bh_px = bh_n * h * scale_factor

            if scale_factor >= 1.0:
                start_x_off = (new_w - w) / 2
                start_y_off = (new_h - h) / 2
                cx_px -= start_x_off
                cy_px -= start_y_off
            else:
                cx_px += (w - new_w) / 2
                cy_px += (h - new_h) / 2

            # 归一化回 [0, 1]
            cx_new = cx_px / w
            cy_new = cy_px / h
            bw_new = bw_px / w
            bh_new = bh_px / h

            # 过滤越界标注
            if self._is_valid_bbox(cx_new, cy_new, bw_new, bh_new):
                new_annotations.append([class_id, cx_new, cy_new, bw_new, bh_new])

        return result, new_annotations

    def adjust_brightness(
        self,
        image: np.ndarray,
        annotations: Annotation,
        factor: Optional[float] = None,
    ) -> Tuple[np.ndarray, Annotation]:
        """
        调整图像亮度（标注不变）

        Args:
            image: BGR格式图像
            annotations: YOLO格式标注列表（亮度调整不影响标注）
            factor: 亮度缩放因子，None 时在 brightness_range 内随机取值

        Returns:
            (亮度调整后图像, 原始标注)
        """
        if factor is None:
            factor = random.uniform(*self.brightness_range)

        adjusted = np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        return adjusted, list(annotations)

    def flip_horizontal(
        self,
        image: np.ndarray,
        annotations: Annotation,
    ) -> Tuple[np.ndarray, Annotation]:
        """
        水平翻转图像并同步更新标注

        Args:
            image: BGR格式图像
            annotations: YOLO格式标注列表

        Returns:
            (翻转后图像, 更新后标注)
        """
        flipped = cv2.flip(image, 1)
        new_annotations: Annotation = []
        for bbox in annotations:
            class_id, cx, cy, bw, bh = bbox
            # 水平翻转：cx -> 1 - cx，其余不变
            new_annotations.append([class_id, 1.0 - cx, cy, bw, bh])
        return flipped, new_annotations

    # ------------------------------------------------------------------
    # 组合增强
    # ------------------------------------------------------------------

    def augment(
        self,
        image: np.ndarray,
        annotations: Annotation,
        apply_rotation: bool = True,
        apply_scale: bool = True,
        apply_brightness: bool = True,
        apply_flip: bool = True,
    ) -> Tuple[np.ndarray, Annotation]:
        """
        对图像和标注执行一组随机增强

        Args:
            image: BGR格式图像
            annotations: YOLO格式标注列表
            apply_rotation: 是否应用旋转
            apply_scale: 是否应用缩放
            apply_brightness: 是否应用亮度调整
            apply_flip: 是否应用水平翻转（受 horizontal_flip 配置控制）

        Returns:
            (增强后图像, 更新后标注)
        """
        aug_image = image.copy()
        aug_annotations = [list(a) for a in annotations]

        if apply_rotation:
            aug_image, aug_annotations = self.rotate(aug_image, aug_annotations)

        if apply_scale:
            aug_image, aug_annotations = self.scale(aug_image, aug_annotations)

        if apply_brightness:
            aug_image, aug_annotations = self.adjust_brightness(aug_image, aug_annotations)

        if apply_flip and self.horizontal_flip and random.random() < 0.5:
            aug_image, aug_annotations = self.flip_horizontal(aug_image, aug_annotations)

        return aug_image, aug_annotations

    def validate_annotations(self, annotations: Annotation) -> bool:
        """
        验证标注列表的有效性

        Args:
            annotations: YOLO格式标注列表

        Returns:
            bool: 所有标注均有效时返回 True

        Raises:
            ValueError: 存在无效标注时抛出
        """
        for i, bbox in enumerate(annotations):
            if len(bbox) != 5:
                raise ValueError(f"标注 {i} 格式错误：期望5个元素，实际 {len(bbox)} 个")

            class_id, cx, cy, bw, bh = bbox

            if not isinstance(class_id, (int, float)) or class_id < 0:
                raise ValueError(f"标注 {i} class_id 无效: {class_id}")

            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                raise ValueError(f"标注 {i} 中心坐标超出范围: cx={cx}, cy={cy}")

            if not (0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                raise ValueError(f"标注 {i} 宽高无效: bw={bw}, bh={bh}")

        return True

    # ------------------------------------------------------------------
    # 内部辅助方法
    # ------------------------------------------------------------------

    @staticmethod
    def _yolo_to_corners(
        bbox: List[float], img_w: int, img_h: int
    ) -> np.ndarray:
        """将 YOLO 归一化 [cx, cy, w, h] 转换为四角像素坐标"""
        cx, cy, bw, bh = bbox
        x1 = (cx - bw / 2) * img_w
        y1 = (cy - bh / 2) * img_h
        x2 = (cx + bw / 2) * img_w
        y2 = (cy + bh / 2) * img_h
        return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)

    @staticmethod
    def _rotate_corners(corners: np.ndarray, M: np.ndarray) -> np.ndarray:
        """用旋转矩阵 M 变换四角坐标"""
        ones = np.ones((4, 1), dtype=np.float32)
        pts = np.hstack([corners, ones])  # (4, 3)
        return (M @ pts.T).T  # (4, 2)

    @staticmethod
    def _corners_to_yolo(
        corners: np.ndarray, img_w: int, img_h: int
    ) -> Optional[List[float]]:
        """将四角坐标转换回 YOLO 归一化格式，越界则返回 None"""
        x_min, y_min = corners[:, 0].min(), corners[:, 1].min()
        x_max, y_max = corners[:, 0].max(), corners[:, 1].max()

        # 裁剪到图像边界
        x_min = max(0.0, x_min)
        y_min = max(0.0, y_min)
        x_max = min(float(img_w), x_max)
        y_max = min(float(img_h), y_max)

        bw = (x_max - x_min) / img_w
        bh = (y_max - y_min) / img_h
        cx = (x_min + x_max) / 2 / img_w
        cy = (y_min + y_max) / 2 / img_h

        if bw <= 0 or bh <= 0:
            return None
        return [cx, cy, bw, bh]

    @staticmethod
    def _is_valid_bbox(cx: float, cy: float, bw: float, bh: float) -> bool:
        """检查归一化 bbox 是否在合法范围内"""
        return (
            0.0 <= cx <= 1.0
            and 0.0 <= cy <= 1.0
            and 0.0 < bw <= 1.0
            and 0.0 < bh <= 1.0
        )
