"""
YOLOv8检测器模块
负责模型加载、单张图片推理和模型信息获取
"""

import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np

from src.data.data_models import Detection


class YOLODetector:
    """
    YOLOv8目标检测器
    封装YOLOv8模型的加载和推理功能
    """

    def __init__(self, model_path: str, config: Dict[str, Any]):
        """
        初始化检测器

        Args:
            model_path: 模型文件路径（.pt文件）
            config: 配置字典，需包含 model_config 和 class_names 字段
        """
        self.model_path = Path(model_path)
        self.config = config
        self.model_config = config.get("model_config", {})
        self.class_names: List[str] = config.get("class_names", [])

        self.confidence_threshold: float = self.model_config.get("confidence_threshold", 0.5)
        self.iou_threshold: float = self.model_config.get("iou_threshold", 0.45)
        self.max_detections: int = self.model_config.get("max_detections", 100)

        self._model = None  # 延迟加载，调用 load_model() 后才初始化

    # ------------------------------------------------------------------
    # 模型加载
    # ------------------------------------------------------------------

    def load_model(self) -> bool:
        """
        加载YOLOv8模型

        Returns:
            bool: 加载成功返回True，失败返回False
        """
        try:
            from ultralytics import YOLO  # 延迟导入，避免未安装时启动报错

            if not self.model_path.exists():
                # 如果自定义模型不存在，尝试下载官方预训练模型
                print(f"模型文件不存在: {self.model_path}，尝试加载预训练模型...")
                self._model = YOLO(self.model_path.name)
            else:
                self._model = YOLO(str(self.model_path))

            print(f"模型加载成功: {self.model_path}")
            return True

        except ImportError:
            print("错误: 未安装 ultralytics，请运行 pip install ultralytics")
            return False
        except Exception as e:
            print(f"模型加载失败: {e}")
            return False

    # ------------------------------------------------------------------
    # 单张图片检测
    # ------------------------------------------------------------------

    def detect(self, image: np.ndarray) -> List[Detection]:
        """
        对单张图片进行目标检测

        Args:
            image: BGR格式的numpy数组（OpenCV读取格式）

        Returns:
            List[Detection]: 检测结果列表

        Raises:
            RuntimeError: 模型未加载时抛出
            ValueError: 图像格式不合法时抛出
        """
        if self._model is None:
            raise RuntimeError("模型未加载，请先调用 load_model()")

        if not isinstance(image, np.ndarray) or image.ndim != 3:
            raise ValueError("image 必须是形状为 (H, W, C) 的 numpy 数组")

        results = self._model.predict(
            source=image,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            max_det=self.max_detections,
            verbose=False,
        )

        detections: List[Detection] = []
        timestamp = datetime.now()

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())

                # xyxy -> (x, y, width, height)
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                bbox = (x1, y1, x2 - x1, y2 - y1)

                class_name = (
                    self.class_names[class_id]
                    if class_id < len(self.class_names)
                    else str(class_id)
                )

                detection = Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=bbox,
                    timestamp=timestamp,
                )
                detections.append(detection)

        return detections

    # ------------------------------------------------------------------
    # 批量检测
    # ------------------------------------------------------------------

    def batch_detect(
        self,
        images: List[np.ndarray],
        batch_size: Optional[int] = None,
    ) -> List[List[Detection]]:
        """
        批量检测多张图片，利用 YOLO 内部批处理提升吞吐量

        Args:
            images: 图片列表，每张为BGR格式numpy数组
            batch_size: 每批处理的图片数量，None 时使用配置值（默认8）

        Returns:
            List[List[Detection]]: 与输入顺序对应的检测结果列表

        Raises:
            RuntimeError: 模型未加载时抛出
            ValueError: 图像列表为空或包含非法图像时抛出
        """
        if self._model is None:
            raise RuntimeError("模型未加载，请先调用 load_model()")

        if not images:
            return []

        for i, img in enumerate(images):
            if not isinstance(img, np.ndarray) or img.ndim != 3:
                raise ValueError(f"第 {i} 张图像格式不合法，必须是形状为 (H, W, C) 的 numpy 数组")

        # 确定批大小：优先使用参数，其次配置文件，最后默认 8
        effective_batch_size = (
            batch_size
            or self.config.get("training_config", {}).get("batch_size", 8)
        )

        all_detections: List[List[Detection]] = []
        timestamp = datetime.now()

        # 按批次处理
        for start in range(0, len(images), effective_batch_size):
            batch = images[start : start + effective_batch_size]

            results = self._model.predict(
                source=batch,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                max_det=self.max_detections,
                verbose=False,
            )

            for result in results:
                detections: List[Detection] = []

                if result.boxes is None:
                    all_detections.append(detections)
                    continue

                for box in result.boxes:
                    class_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())

                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    bbox = (x1, y1, x2 - x1, y2 - y1)

                    class_name = (
                        self.class_names[class_id]
                        if class_id < len(self.class_names)
                        else str(class_id)
                    )

                    detections.append(
                        Detection(
                            class_id=class_id,
                            class_name=class_name,
                            confidence=confidence,
                            bbox=bbox,
                            timestamp=timestamp,
                        )
                    )

                all_detections.append(detections)

        return all_detections

    # ------------------------------------------------------------------
    # 模型信息
    # ------------------------------------------------------------------

    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型基本信息

        Returns:
            Dict[str, Any]: 包含模型路径、类别数、配置参数等信息的字典
        """
        info: Dict[str, Any] = {
            "model_path": str(self.model_path),
            "model_loaded": self._model is not None,
            "num_classes": len(self.class_names),
            "class_names": self.class_names,
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "max_detections": self.max_detections,
        }

        if self._model is not None:
            try:
                # ultralytics YOLO 对象提供 info() 方法
                info["model_type"] = type(self._model.model).__name__
            except Exception:
                pass

        return info

    def is_loaded(self) -> bool:
        """返回模型是否已成功加载"""
        return self._model is not None
