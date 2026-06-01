"""
模型训练器模块
负责YOLOv8模型训练、训练过程监控和模型版本管理
需求: 4.3, 5.1
"""

import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.data.data_models import TrainingRecord
from src.data.data_manager import DataManager
from src.utils.logger import Logger

# YOLO 数据集目录内常见图片后缀（递归统计）
_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})


def _count_images(path: Path) -> int:
    """统计单一路径下的图片数量：文件则按后缀计 1；目录则递归统计。"""
    if not path.exists():
        return 0
    if path.is_file():
        return 1 if path.suffix.lower() in _IMAGE_SUFFIXES else 0
    n = 0
    for p in path.rglob("*"):
        if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES:
            n += 1
    return n


class ModelTrainer:
    """
    YOLOv8模型训练器
    封装模型训练、过程监控和版本管理功能
    """

    def __init__(self, config: Dict[str, Any], data_dir: str = "data"):
        """
        初始化训练器

        Args:
            config: 配置字典，需包含 training_config 和 model_config 字段
            data_dir: 数据目录路径
        """
        self.config = config
        self.training_config = config.get("training_config", {})
        self.model_config = config.get("model_config", {})
        self.data_dir = Path(data_dir)
        self.models_dir = self.data_dir / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.data_manager = DataManager(data_dir)
        self.logger = Logger("model_trainer")

        # 训练状态
        self._is_training: bool = False
        self._current_epoch: int = 0
        self._total_epochs: int = 0
        self._training_metrics: List[Dict[str, Any]] = []

        # 进度回调
        self._progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def set_progress_callback(self, callback: Callable[[Dict[str, Any]], None]) -> None:
        """
        设置训练进度回调函数

        Args:
            callback: 接收进度字典的回调，字典包含 epoch、total_epochs、metrics 等字段
        """
        self._progress_callback = callback

    def train(
        self,
        dataset_yaml: str,
        model_name: Optional[str] = None,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        learning_rate: Optional[float] = None,
        device: Optional[str] = None,
    ) -> TrainingRecord:
        """
        训练YOLOv8模型

        Args:
            dataset_yaml: YOLO格式数据集配置文件路径（.yaml）
            model_name: 基础模型名称，默认使用配置中的 model_name
            epochs: 训练轮数，默认使用配置值
            batch_size: 批大小，默认使用配置值
            learning_rate: 学习率，默认使用配置值
            device: 训练设备（'cuda'/'cpu'），默认使用配置值

        Returns:
            TrainingRecord: 训练完成后的记录对象

        Raises:
            RuntimeError: 已有训练任务正在运行时抛出
            FileNotFoundError: dataset_yaml 不存在时抛出
            ImportError: ultralytics 未安装时抛出
        """
        if self._is_training:
            raise RuntimeError("已有训练任务正在运行，请等待完成后再启动新任务")

        dataset_path = Path(dataset_yaml)
        if not dataset_path.exists():
            raise FileNotFoundError(f"数据集配置文件不存在: {dataset_yaml}")

        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("未安装 ultralytics，请运行: pip install ultralytics")

        # 合并训练参数（参数优先于配置文件）
        effective_model = (
            model_name
            or self.model_config.get("pretrained_model")
            or self.model_config.get("model_name")
            or "yolov8s.pt"
        )
        effective_epochs = epochs or self.training_config.get("epochs", 100)
        effective_batch = batch_size or self.training_config.get("batch_size", 8)
        effective_lr = learning_rate or self.training_config.get("learning_rate", 0.001)
        effective_device = device or self.training_config.get("device", "cpu")
        scheduler_name = self.training_config.get("scheduler", "")
        use_cosine_lr = str(scheduler_name).lower() in {"cosineannealinglr", "cosine", "cos_lr"}

        hyperparameters = {
            "epochs": effective_epochs,
            "batch_size": effective_batch,
            "learning_rate": effective_lr,
            "optimizer": self.training_config.get("optimizer", "AdamW"),
            "scheduler": scheduler_name or "default",
            "cos_lr": use_cosine_lr,
            "device": effective_device,
        }

        self.logger.info(f"开始训练模型: {effective_model}, epochs={effective_epochs}")
        self._is_training = True
        self._current_epoch = 0
        self._total_epochs = effective_epochs
        self._training_metrics = []
        start_time = time.time()

        try:
            model = YOLO(effective_model)

            # 注册 epoch 回调以监控训练进度
            model.add_callback("on_train_epoch_end", self._on_epoch_end)

            # Ultralytics 默认把 runs 写在当前工作目录下；统一到 data/yolo_train，便于与配置、推理路径一致
            yolo_train_root = self.data_dir / "yolo_train"
            yolo_train_root.mkdir(parents=True, exist_ok=True)

            results = model.train(
                data=str(dataset_path),
                epochs=effective_epochs,
                batch=effective_batch,
                lr0=effective_lr,
                optimizer=self.training_config.get("optimizer", "AdamW"),
                cos_lr=use_cosine_lr,
                device=effective_device,
                workers=self.training_config.get("workers", 4),
                amp=self.training_config.get("amp", True),
                verbose=False,
                project=str(yolo_train_root),
                name="train",
            )

            training_time = int(time.time() - start_time)

            # 提取最终指标
            metrics = self._extract_metrics(results)

            # 保存并版本化模型
            session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            saved_model_path = self._save_model_version(model, effective_model, session_id)

            record = TrainingRecord(
                model_name=f"{Path(effective_model).stem}_custom_{session_id}",
                dataset_size=self._estimate_dataset_size(dataset_path),
                hyperparameters=hyperparameters,
                metrics=metrics,
                model_path=str(saved_model_path),
                training_time=training_time,
            )

            self.data_manager.save_training_record(record)
            self.logger.info(f"训练完成，模型已保存至: {saved_model_path}")
            return record

        except Exception as e:
            self.logger.error(f"训练过程中发生错误: {e}")
            raise
        finally:
            self._is_training = False

    def get_training_status(self) -> Dict[str, Any]:
        """
        获取当前训练状态

        Returns:
            Dict[str, Any]: 包含 is_training、current_epoch、total_epochs、metrics_history 的字典
        """
        return {
            "is_training": self._is_training,
            "current_epoch": self._current_epoch,
            "total_epochs": self._total_epochs,
            "progress_pct": (
                round(self._current_epoch / self._total_epochs * 100, 1)
                if self._total_epochs > 0
                else 0.0
            ),
            "metrics_history": list(self._training_metrics),
        }

    def list_model_versions(self) -> List[Dict[str, Any]]:
        """
        列出所有已保存的模型版本

        Returns:
            List[Dict[str, Any]]: 每个版本包含 model_name、model_path、metrics、training_time
        """
        records = self.data_manager.get_training_records()
        return [
            {
                "model_name": r.model_name,
                "model_path": r.model_path,
                "metrics": r.metrics,
                "training_time": r.training_time,
                "hyperparameters": r.hyperparameters,
            }
            for r in records
        ]

    def rollback_model(self, model_path: str) -> bool:
        """
        回滚到指定版本的模型（将其复制为当前活跃模型）

        Args:
            model_path: 目标模型文件路径

        Returns:
            bool: 回滚成功返回 True

        Raises:
            FileNotFoundError: 目标模型文件不存在时抛出
        """
        source = Path(model_path)
        if not source.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        active_model_path = self.models_dir / "active_model.pt"
        shutil.copy2(source, active_model_path)
        self.logger.info(f"已回滚模型至: {model_path} -> {active_model_path}")
        return True

    # ------------------------------------------------------------------
    # 内部辅助方法
    # ------------------------------------------------------------------

    def _on_epoch_end(self, trainer) -> None:
        """ultralytics 训练 epoch 结束回调"""
        try:
            self._current_epoch = trainer.epoch + 1
            epoch_metrics: Dict[str, Any] = {
                "epoch": self._current_epoch,
                "total_epochs": self._total_epochs,
            }

            # 尝试提取损失和指标（ultralytics trainer 属性）
            if hasattr(trainer, "loss") and trainer.loss is not None:
                epoch_metrics["loss"] = float(trainer.loss)
            if hasattr(trainer, "metrics") and trainer.metrics:
                for k, v in trainer.metrics.items():
                    try:
                        epoch_metrics[k] = float(v)
                    except (TypeError, ValueError):
                        pass

            self._training_metrics.append(epoch_metrics)

            if self._progress_callback:
                self._progress_callback(epoch_metrics)

            self.logger.debug(
                f"Epoch {self._current_epoch}/{self._total_epochs} 完成: {epoch_metrics}"
            )
        except Exception:
            pass  # 回调错误不应中断训练

    def _extract_metrics(self, results) -> Dict[str, float]:
        """从 ultralytics 训练结果中提取最终指标"""
        metrics: Dict[str, float] = {}
        try:
            if hasattr(results, "results_dict"):
                for k, v in results.results_dict.items():
                    try:
                        metrics[k] = float(v)
                    except (TypeError, ValueError):
                        pass
            # 兜底：从 metrics_history 取最后一条
            if not metrics and self._training_metrics:
                last = self._training_metrics[-1]
                metrics = {k: v for k, v in last.items()
                           if k not in ("epoch", "total_epochs") and isinstance(v, float)}
        except Exception:
            pass
        return metrics if metrics else {"map_50": 0.0}

    def _save_model_version(self, model, base_model_name: str, session_id: str) -> Path:
        """保存模型到版本化路径"""
        stem = Path(base_model_name).stem
        versioned_name = f"{stem}_custom_{session_id}.pt"
        dest = self.models_dir / versioned_name

        # 以 trainer.save_dir 为准（train / train2 / train3 等由 Ultralytics 自动递增）
        best_weights: Optional[Path] = None
        trainer = getattr(model, "trainer", None)
        if trainer is not None and getattr(trainer, "save_dir", None):
            candidate = Path(trainer.save_dir) / "weights" / "best.pt"
            if candidate.exists():
                best_weights = candidate
        if best_weights is None:
            legacy = Path("runs") / "detect" / "train" / "weights" / "best.pt"
            if legacy.exists():
                best_weights = legacy

        if best_weights is not None and best_weights.exists():
            shutil.copy2(best_weights, dest)
        else:
            # 如果找不到标准路径，尝试通过 model 对象保存
            try:
                model.save(str(dest))
            except Exception:
                dest.touch()  # 占位，避免后续路径引用失败

        return dest

    def _estimate_dataset_size(self, dataset_yaml: Path) -> int:
        """从 dataset yaml 估算训练集图片数量（相对 yaml 解析路径，支持多路径与递归子目录）。"""
        try:
            import yaml  # PyYAML

            with open(dataset_yaml, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            yaml_dir = dataset_yaml.parent.resolve()
            raw_train = data.get("train")
            if raw_train is None:
                self.logger.warning("data.yaml 中未配置 train，dataset_size 记为占位值")
                return 1

            entries = raw_train if isinstance(raw_train, (list, tuple)) else [raw_train]
            total = 0
            resolved: List[str] = []
            for item in entries:
                if not item:
                    continue
                p = Path(item)
                if not p.is_absolute():
                    p = (yaml_dir / p).resolve()
                resolved.append(str(p))
                total += _count_images(p)

            if total > 0:
                return total

            self.logger.warning(
                "未在 train 路径下统计到图片（请检查 data.yaml 与数据目录）。"
                f" 已解析路径: {resolved or '(无)'}"
            )
        except Exception as e:
            self.logger.warning(f"估算 dataset_size 失败: {e}")
        # TrainingRecord 要求 dataset_size 为正整数；无法估算时保留 1
        return 1
