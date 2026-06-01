"""
集成层模块
连接所有功能模块（YOLODetector、DataManager、ModelTrainer、DataAugmentor、
PerformanceMetrics、visualization），提供完整的工作流程。
需求: 所有需求
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.data.data_manager import DataManager
from src.data.data_models import Detection, HardwarePart, TrainingRecord
from src.models.yolo_detector import YOLODetector
from src.utils.config_loader import ConfigLoader
from src.utils.logger import Logger
from src.utils.path_manager import PathManager


class HardwareRecognitionSystem:
    """
    五金配件识别系统集成类
    将所有功能模块整合为统一的工作流程：
      - YOLODetector  : 图像检测推理
      - DataManager   : 数据持久化
      - ModelTrainer  : 模型训练与版本管理
      - DataAugmentor : 数据增强
      - PerformanceMetrics : 评估指标计算
      - visualization : 图表与报告生成
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        data_dir: Optional[str] = None,
    ):
        """
        初始化识别系统

        Args:
            config_path: 配置文件路径，None 时使用默认路径
            data_dir: 数据目录路径，None 时使用默认路径
        """
        self.logger = Logger("integration")
        self.path_manager = PathManager()

        # 确保目录结构存在
        self.path_manager.create_all_dirs()

        # 解析路径
        if config_path is None:
            config_path = str(self.path_manager.get_config_file())
        if data_dir is None:
            data_dir = str(self.path_manager.data_dir)

        self.config_path = config_path
        self.data_dir = data_dir

        # 子模块（延迟初始化）
        self._config_loader: Optional[ConfigLoader] = None
        self._config: Optional[Dict[str, Any]] = None
        self._detector: Optional[YOLODetector] = None
        self._data_manager: Optional[DataManager] = None
        self._trainer = None          # ModelTrainer（可选，延迟导入）
        self._augmentor = None        # DataAugmentor（可选，延迟导入）
        self._metrics = None          # PerformanceMetrics（可选，延迟导入）
        self._parts_info: List[HardwarePart] = []

        # 系统状态
        self._initialized: bool = False
        self._model_loaded: bool = False

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def initialize(self) -> bool:
        """
        初始化所有子模块

        Returns:
            bool: 初始化成功返回 True，否则返回 False
        """
        try:
            self.logger.info("系统初始化开始")

            # 1. 加载配置
            self._config_loader = ConfigLoader(self.config_path)
            self._config = self._config_loader.load_config()
            self.logger.info(f"配置文件加载成功: {self.config_path}")

            # 2. 初始化数据管理器
            self._data_manager = DataManager(self.data_dir)
            self.logger.info("数据管理器初始化成功")

            # 3. 加载配件信息
            try:
                self._parts_info = self._data_manager.load_parts_info()
                self.logger.info(f"配件信息加载成功，共 {len(self._parts_info)} 条")
            except FileNotFoundError:
                self.logger.warning("配件信息文件不存在，将使用空列表")
                self._parts_info = []

            # 4. 初始化检测器（不立即加载模型）
            model_cfg = self._config.get("model_config", {})
            model_ref = (
                model_cfg.get("model_path")
                or model_cfg.get("pretrained_model")
                or model_cfg.get("model_name")
                or "yolov8s.pt"
            )
            model_path = str(self.path_manager.get_model_file(model_ref))
            self._detector = YOLODetector(model_path, self._config)
            self.logger.info(f"检测器初始化成功，模型路径: {model_path}")

            # 5. 初始化数据增强器
            try:
                from src.data.data_augmentor import DataAugmentor
                aug_config = self._config.get("data_augmentation", {})
                self._augmentor = DataAugmentor(aug_config)
                self.logger.info("数据增强器初始化成功")
            except Exception as e:
                self.logger.warning(f"数据增强器初始化失败（非致命）: {e}")
                self._augmentor = None

            # 6. 初始化模型训练器
            try:
                from src.models.model_trainer import ModelTrainer
                self._trainer = ModelTrainer(self._config, self.data_dir)
                self.logger.info("模型训练器初始化成功")
            except Exception as e:
                self.logger.warning(f"模型训练器初始化失败（非致命）: {e}")
                self._trainer = None

            # 7. 初始化性能指标计算器
            try:
                from src.utils.metrics import PerformanceMetrics
                class_names = self._config.get("class_names", [])
                iou_threshold = self._config.get("model_config", {}).get("iou_threshold", 0.5)
                self._metrics = PerformanceMetrics(class_names, iou_threshold)
                self.logger.info(f"性能指标计算器初始化成功，类别数: {len(class_names)}")
            except Exception as e:
                self.logger.warning(f"性能指标计算器初始化失败（非致命）: {e}")
                self._metrics = None

            self._initialized = True
            self.logger.info("系统初始化完成")
            return True

        except FileNotFoundError as e:
            self.logger.error(f"初始化失败 — 文件不存在: {e}")
            return False
        except Exception as e:
            self.logger.error(f"初始化失败: {e}")
            return False

    def load_model(self) -> bool:
        """
        加载 YOLO 模型

        Returns:
            bool: 加载成功返回 True
        """
        if not self._initialized:
            self.logger.error("系统未初始化，请先调用 initialize()")
            return False

        if self._detector is None:
            self.logger.error("检测器未创建")
            return False

        try:
            self.logger.info("开始加载模型...")
            success = self._detector.load_model()
            if success:
                self._model_loaded = True
                self.logger.info("模型加载成功")
            else:
                self.logger.warning("模型加载失败，检测功能不可用")
            return success
        except Exception as e:
            self.logger.error(f"模型加载异常: {e}")
            return False

    # ------------------------------------------------------------------
    # 完整检测工作流
    # ------------------------------------------------------------------

    def process_image(
        self,
        image: np.ndarray,
        image_path: str = "unknown",
        save_result: bool = True,
    ) -> Dict[str, Any]:
        """
        完整的图像处理工作流：
          图像上传 → 预处理 → YOLO检测 → 结果后处理 → 数据保存 → 返回结果

        Args:
            image: BGR 格式的 numpy 数组
            image_path: 图像来源路径（用于记录）
            save_result: 是否将结果保存到 CSV

        Returns:
            包含以下键的字典：
              - detections (List[Detection]): 检测结果列表
              - elapsed_ms (float): 检测耗时（毫秒）
              - count (int): 检测到的配件数量
              - parts_detail (List[dict]): 每个检测结果附带的配件详情
              - summary (str): 人类可读的摘要文本

        Raises:
            RuntimeError: 系统未初始化或模型未加载时抛出
            ValueError: 图像格式不合法时抛出
        """
        self._check_ready()

        # --- 1. 预处理：验证输入 ---
        if not isinstance(image, np.ndarray) or image.ndim != 3:
            raise ValueError("image 必须是形状为 (H, W, C) 的 numpy 数组")

        h, w = image.shape[:2]
        self.logger.info(f"开始处理图像: {image_path}  尺寸: {w}×{h}")

        # --- 2. YOLO 检测 ---
        start = time.time()
        try:
            detections = self._detector.detect(image)
        except Exception as e:
            self.logger.error(f"YOLO 检测失败: {e}")
            raise
        elapsed_ms = (time.time() - start) * 1000
        self.logger.info(
            f"检测完成: 发现 {len(detections)} 个配件，耗时 {elapsed_ms:.1f}ms"
        )

        # --- 3. 结果后处理：过滤低置信度结果 ---
        conf_threshold = (
            self._config.get("model_config", {}).get("confidence_threshold", 0.5)
            if self._config else 0.5
        )
        filtered = [d for d in detections if d.confidence >= conf_threshold]
        if len(filtered) < len(detections):
            self.logger.debug(
                f"后处理过滤: {len(detections)} → {len(filtered)} 个检测结果"
            )

        # --- 4. 关联配件详情 ---
        parts_detail = []
        parts_map = {p.category: p for p in self._parts_info}
        for det in filtered:
            part = parts_map.get(det.class_name)
            detail: Dict[str, Any] = det.to_dict()
            if part:
                detail["part_info"] = part.to_dict()
            parts_detail.append(detail)

        # --- 5. 数据保存 ---
        if save_result and self._data_manager:
            model_ver = self._get_model_version()
            saved_count = 0
            for det in filtered:
                try:
                    self._data_manager.save_detection_result(
                        det, image_path, elapsed_ms, model_ver
                    )
                    saved_count += 1
                except Exception as e:
                    self.logger.warning(f"保存检测结果失败: {e}")
            if saved_count:
                self.logger.debug(f"已保存 {saved_count} 条检测记录")

        # --- 6. 生成摘要 ---
        summary = self._build_summary(filtered, elapsed_ms)
        self.logger.info(summary)

        return {
            "detections": filtered,
            "elapsed_ms": elapsed_ms,
            "count": len(filtered),
            "parts_detail": parts_detail,
            "summary": summary,
        }

    def detect_image(
        self,
        image: np.ndarray,
        image_path: str = "unknown",
        save_result: bool = True,
    ) -> Tuple[List[Detection], float]:
        """
        对单张图片执行检测工作流（向后兼容接口）。

        Returns:
            (detections, elapsed_ms)
        """
        result = self.process_image(image, image_path, save_result)
        return result["detections"], result["elapsed_ms"]

    def batch_detect_images(
        self,
        images: List[np.ndarray],
        image_paths: Optional[List[str]] = None,
        save_results: bool = True,
    ) -> List[Tuple[List[Detection], float]]:
        """
        批量检测多张图片

        Args:
            images: 图片列表
            image_paths: 对应的图像路径列表（用于记录）
            save_results: 是否保存结果

        Returns:
            每张图片的 (detections, elapsed_ms) 列表
        """
        self._check_ready()

        if not images:
            return []

        if image_paths is None:
            image_paths = [f"image_{i}" for i in range(len(images))]

        self.logger.info(f"开始批量检测 {len(images)} 张图像")
        start = time.time()

        try:
            all_detections = self._detector.batch_detect(images)
        except Exception as e:
            self.logger.error(f"批量检测失败: {e}")
            raise

        total_ms = (time.time() - start) * 1000
        per_image_ms = total_ms / len(images) if images else 0.0

        results = []
        model_ver = self._get_model_version()

        for i, (detections, img_path) in enumerate(zip(all_detections, image_paths)):
            if save_results and self._data_manager:
                for det in detections:
                    try:
                        self._data_manager.save_detection_result(
                            det, img_path, per_image_ms, model_ver
                        )
                    except Exception as e:
                        self.logger.warning(f"保存检测结果失败 (图像 {i}): {e}")
            results.append((detections, per_image_ms))

        self.logger.info(
            f"批量检测完成，总耗时 {total_ms:.1f}ms，平均 {per_image_ms:.1f}ms/张"
        )
        return results

    # ------------------------------------------------------------------
    # 数据增强工作流
    # ------------------------------------------------------------------

    def augment_image(
        self,
        image: np.ndarray,
        annotations: list,
        apply_rotation: bool = True,
        apply_scale: bool = True,
        apply_brightness: bool = True,
        apply_flip: bool = True,
    ) -> Tuple[np.ndarray, list]:
        """
        对图像和 YOLO 格式标注执行数据增强

        Args:
            image: BGR 格式图像
            annotations: YOLO 格式标注列表 [[class_id, cx, cy, w, h], ...]
            apply_rotation: 是否应用旋转
            apply_scale: 是否应用缩放
            apply_brightness: 是否应用亮度调整
            apply_flip: 是否应用水平翻转

        Returns:
            (增强后图像, 更新后标注)

        Raises:
            RuntimeError: 数据增强器未初始化时抛出
        """
        if self._augmentor is None:
            raise RuntimeError("数据增强器未初始化，请先调用 initialize()")

        self.logger.debug("执行数据增强")
        try:
            aug_image, aug_annotations = self._augmentor.augment(
                image,
                annotations,
                apply_rotation=apply_rotation,
                apply_scale=apply_scale,
                apply_brightness=apply_brightness,
                apply_flip=apply_flip,
            )
            self.logger.debug(
                f"数据增强完成: 标注数 {len(annotations)} → {len(aug_annotations)}"
            )
            return aug_image, aug_annotations
        except Exception as e:
            self.logger.error(f"数据增强失败: {e}")
            raise

    # ------------------------------------------------------------------
    # 模型训练工作流
    # ------------------------------------------------------------------

    def train_model(
        self,
        dataset_yaml: str,
        model_name: Optional[str] = None,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        learning_rate: Optional[float] = None,
        device: Optional[str] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Optional[TrainingRecord]:
        """
        训练 YOLO 模型的完整工作流

        Args:
            dataset_yaml: YOLO 格式数据集配置文件路径
            model_name: 基础模型名称
            epochs: 训练轮数
            batch_size: 批大小
            learning_rate: 学习率
            device: 训练设备（'cuda'/'cpu'）
            progress_callback: 训练进度回调函数

        Returns:
            TrainingRecord: 训练完成后的记录，失败时返回 None

        Raises:
            RuntimeError: 训练器未初始化时抛出
        """
        if self._trainer is None:
            raise RuntimeError("模型训练器未初始化，请先调用 initialize()")

        self.logger.info(f"开始模型训练工作流，数据集: {dataset_yaml}")

        if progress_callback:
            self._trainer.set_progress_callback(progress_callback)

        try:
            record = self._trainer.train(
                dataset_yaml=dataset_yaml,
                model_name=model_name,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                device=device,
            )
            self.logger.info(
                f"模型训练完成: {record.model_name}，"
                f"耗时 {record.training_time}s，"
                f"指标: {record.metrics}"
            )
            return record
        except FileNotFoundError as e:
            self.logger.error(f"训练失败 — 数据集文件不存在: {e}")
            raise
        except ImportError as e:
            self.logger.error(f"训练失败 — 缺少依赖: {e}")
            raise
        except Exception as e:
            self.logger.error(f"训练失败: {e}")
            raise

    def get_training_status(self) -> Dict[str, Any]:
        """获取当前训练状态"""
        if self._trainer is None:
            return {"is_training": False, "error": "训练器未初始化"}
        return self._trainer.get_training_status()

    def list_model_versions(self) -> List[Dict[str, Any]]:
        """列出所有已保存的模型版本"""
        if self._trainer is None:
            return []
        try:
            return self._trainer.list_model_versions()
        except Exception as e:
            self.logger.error(f"获取模型版本列表失败: {e}")
            return []

    def rollback_model(self, model_path: str) -> bool:
        """
        回滚到指定版本的模型

        Args:
            model_path: 目标模型文件路径

        Returns:
            bool: 回滚成功返回 True
        """
        if self._trainer is None:
            self.logger.error("训练器未初始化，无法回滚模型")
            return False
        try:
            result = self._trainer.rollback_model(model_path)
            self.logger.info(f"模型回滚成功: {model_path}")
            return result
        except FileNotFoundError as e:
            self.logger.error(f"模型回滚失败 — 文件不存在: {e}")
            return False
        except Exception as e:
            self.logger.error(f"模型回滚失败: {e}")
            return False

    # ------------------------------------------------------------------
    # 性能评估工作流
    # ------------------------------------------------------------------

    def update_metrics(
        self,
        pred_boxes: List[Tuple[float, float, float, float]],
        pred_classes: List[int],
        pred_scores: List[float],
        gt_boxes: List[Tuple[float, float, float, float]],
        gt_classes: List[int],
    ) -> None:
        """
        向性能指标计算器添加一张图片的预测结果

        Args:
            pred_boxes: 预测边界框列表
            pred_classes: 预测类别列表
            pred_scores: 预测置信度列表
            gt_boxes: 真实边界框列表
            gt_classes: 真实类别列表
        """
        if self._metrics is None:
            self.logger.warning("性能指标计算器未初始化，跳过更新")
            return
        try:
            self._metrics.update(pred_boxes, pred_classes, pred_scores, gt_boxes, gt_classes)
        except Exception as e:
            self.logger.error(f"更新性能指标失败: {e}")

    def compute_evaluation_report(
        self,
        save_json_path: Optional[str] = None,
        save_csv_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        计算并返回完整的评估报告

        Args:
            save_json_path: 若指定，将报告导出为 JSON 文件
            save_csv_path: 若指定，将每类别指标导出为 CSV 文件

        Returns:
            包含 overall、per_class、text_report 的字典
        """
        if self._metrics is None:
            self.logger.warning("性能指标计算器未初始化，返回空报告")
            return {}

        try:
            from src.utils.visualization import (
                export_report_json,
                export_report_csv,
                generate_text_report,
            )

            overall = self._metrics.compute_overall_metrics()
            per_class = self._metrics.compute_per_class_metrics()
            text_report = generate_text_report(overall, per_class)

            self.logger.info(
                f"评估报告生成完成: mAP={overall.get('map', 0):.4f}, "
                f"精确率={overall.get('precision', 0):.4f}, "
                f"召回率={overall.get('recall', 0):.4f}"
            )

            if save_json_path:
                try:
                    export_report_json(overall, per_class, save_json_path)
                    self.logger.info(f"评估报告已导出 JSON: {save_json_path}")
                except Exception as e:
                    self.logger.error(f"导出 JSON 报告失败: {e}")

            if save_csv_path:
                try:
                    export_report_csv(per_class, save_csv_path)
                    self.logger.info(f"评估报告已导出 CSV: {save_csv_path}")
                except Exception as e:
                    self.logger.error(f"导出 CSV 报告失败: {e}")

            return {
                "overall": overall,
                "per_class": per_class,
                "text_report": text_report,
            }
        except Exception as e:
            self.logger.error(f"生成评估报告失败: {e}")
            return {}

    def reset_metrics(self) -> None:
        """重置性能指标累积统计"""
        if self._metrics is not None:
            self._metrics.reset()
            self.logger.info("性能指标已重置")

    def generate_visualization(
        self,
        viz_type: str = "history",
        save_path: Optional[str] = None,
    ) -> Optional[bytes]:
        """
        生成可视化图表

        Args:
            viz_type: 图表类型，可选 'confusion_matrix'、'pr_curve'、'history'
            save_path: 保存路径（PNG），None 时返回字节流

        Returns:
            bytes | None
        """
        try:
            from src.utils import visualization as viz

            if viz_type == "confusion_matrix":
                if self._metrics is None:
                    self.logger.warning("性能指标计算器未初始化，无法生成混淆矩阵")
                    return None
                class_names = self._config.get("class_names", []) if self._config else []
                matrix = self._metrics.get_confusion_matrix()
                return viz.plot_confusion_matrix(matrix, class_names, save_path)

            elif viz_type == "pr_curve":
                if self._metrics is None:
                    self.logger.warning("性能指标计算器未初始化，无法生成 PR 曲线")
                    return None
                per_class = self._metrics.compute_per_class_metrics()
                return viz.plot_pr_curve(per_class, save_path)

            elif viz_type == "history":
                history = self.get_detection_history()
                return viz.plot_detection_history(history, save_path)

            else:
                self.logger.warning(f"未知的图表类型: {viz_type}")
                return None

        except ImportError as e:
            self.logger.error(f"可视化模块导入失败（可能缺少 matplotlib）: {e}")
            return None
        except Exception as e:
            self.logger.error(f"生成可视化图表失败: {e}")
            return None

    # ------------------------------------------------------------------
    # 数据访问
    # ------------------------------------------------------------------

    def get_parts_info(self) -> List[HardwarePart]:
        """返回已加载的配件信息列表"""
        return list(self._parts_info)

    def get_part_by_category(self, category: str) -> Optional[HardwarePart]:
        """根据类别名称查找配件信息"""
        for part in self._parts_info:
            if part.category == category:
                return part
        return None

    def get_detection_history(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        获取检测历史记录

        Args:
            limit: 最大返回条数

        Returns:
            检测历史记录列表
        """
        if self._data_manager is None:
            return []
        try:
            return self._data_manager.load_detection_history(limit=limit)
        except Exception as e:
            self.logger.error(f"加载检测历史失败: {e}")
            return []

    def get_performance_stats(self) -> Dict[str, Any]:
        """获取性能统计信息"""
        if self._data_manager is None:
            return {}
        try:
            return self._data_manager.get_performance_stats()
        except Exception as e:
            self.logger.error(f"获取性能统计失败: {e}")
            return {}

    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        if self._detector is None:
            return {"model_loaded": False}
        return self._detector.get_model_info()

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def is_model_loaded(self) -> bool:
        return self._model_loaded

    @property
    def config(self) -> Optional[Dict[str, Any]]:
        return self._config

    @property
    def data_manager(self) -> Optional[DataManager]:
        return self._data_manager

    @property
    def detector(self) -> Optional[YOLODetector]:
        return self._detector

    @property
    def trainer(self):
        """返回 ModelTrainer 实例（可能为 None）"""
        return self._trainer

    @property
    def augmentor(self):
        """返回 DataAugmentor 实例（可能为 None）"""
        return self._augmentor

    @property
    def metrics(self):
        """返回 PerformanceMetrics 实例（可能为 None）"""
        return self._metrics

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------

    def _check_ready(self) -> None:
        """检查系统是否就绪，否则抛出 RuntimeError"""
        if not self._initialized:
            raise RuntimeError("系统未初始化，请先调用 initialize()")
        if not self._model_loaded or self._detector is None:
            raise RuntimeError("模型未加载，请先调用 load_model()")

    def _get_model_version(self) -> str:
        """获取当前模型版本标识"""
        if self._detector is None:
            return "unknown"
        info = self._detector.get_model_info()
        return Path(info.get("model_path", "unknown")).stem

    def _build_summary(self, detections: List[Detection], elapsed_ms: float) -> str:
        """生成检测结果的人类可读摘要"""
        if not detections:
            return f"未检测到配件（耗时 {elapsed_ms:.1f}ms）"

        # 按类别统计
        counts: Dict[str, int] = {}
        for det in detections:
            counts[det.class_name] = counts.get(det.class_name, 0) + 1

        parts_str = "、".join(f"{name}×{cnt}" for name, cnt in counts.items())
        return (
            f"检测到 {len(detections)} 个配件（{parts_str}），"
            f"耗时 {elapsed_ms:.1f}ms"
        )
