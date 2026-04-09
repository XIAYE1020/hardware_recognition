"""
端到端集成测试
测试 HardwareRecognitionSystem 的完整用户工作流、模块协同和异常处理
需求: 所有需求
"""

import json
import sys
import os
from datetime import datetime
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest

# 将项目根目录加入路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.integration import HardwareRecognitionSystem
from src.data.data_models import Detection, HardwarePart


# ---------------------------------------------------------------------------
# 辅助工具
# ---------------------------------------------------------------------------

SAMPLE_CONFIG = {
    "model_config": {
        "model_name": "yolov8n.pt",
        "input_size": [640, 640],
        "confidence_threshold": 0.5,
        "iou_threshold": 0.45,
        "max_detections": 100,
    },
    "class_names": ["hex_nut", "cross_screw", "flat_washer", "l_bracket", "eccentric_wheel"],
    "data_augmentation": {
        "rotation_range": 30,
        "brightness_range": [0.8, 1.2],
        "zoom_range": [0.8, 1.2],
        "horizontal_flip": True,
    },
    "training_config": {
        "epochs": 10,
        "batch_size": 4,
        "learning_rate": 0.001,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "device": "cpu",
        "workers": 0,
        "amp": False,
    },
}

SAMPLE_PARTS = [
    {
        "id": 0,
        "name": "M6六角螺母",
        "category": "hex_nut",
        "specification": "M6螺纹，对边距离10mm",
        "description": "标准六角螺母，用于螺栓连接",
        "image_path": None,
    },
    {
        "id": 1,
        "name": "十字槽螺丝",
        "category": "cross_screw",
        "specification": "M6×20mm，十字槽",
        "description": "十字槽圆头螺丝，常用于家具组装",
        "image_path": None,
    },
]


def _make_synthetic_image(h: int = 480, w: int = 640) -> np.ndarray:
    """创建合成测试图像（BGR格式）"""
    return np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)


def _make_mock_box(class_id: int, confidence: float,
                   x1=10.0, y1=10.0, x2=60.0, y2=60.0) -> MagicMock:
    """构造模拟的 YOLO box 对象"""
    box = MagicMock()
    box.cls = [MagicMock()]
    box.cls[0].item.return_value = class_id
    box.conf = [MagicMock()]
    box.conf[0].item.return_value = confidence
    box.xyxy = [MagicMock()]
    box.xyxy[0].tolist.return_value = [x1, y1, x2, y2]
    return box


def _make_mock_yolo_result(boxes_data: list) -> MagicMock:
    """构造模拟的 YOLO result 对象"""
    result = MagicMock()
    result.boxes = [_make_mock_box(*b) for b in boxes_data] if boxes_data else None
    return result


def _write_config(tmp_path: Path) -> Path:
    """在临时目录写入配置文件，返回路径"""
    config_dir = tmp_path / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_file = config_dir / "config.json"
    config_file.write_text(json.dumps(SAMPLE_CONFIG), encoding="utf-8")
    return config_file


def _write_parts_info(tmp_path: Path) -> None:
    """在临时目录写入配件信息文件"""
    parts_dir = tmp_path / "parts_info"
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts_file = parts_dir / "hardware_parts.json"
    parts_file.write_text(
        json.dumps({"parts": SAMPLE_PARTS}), encoding="utf-8"
    )


def _build_initialized_system(tmp_path: Path) -> HardwareRecognitionSystem:
    """
    构建已初始化（但模型未加载）的系统实例，使用临时目录隔离文件 I/O。
    通过 mock 避免真实模型文件依赖。
    """
    config_file = _write_config(tmp_path)
    _write_parts_info(tmp_path)

    system = HardwareRecognitionSystem(
        config_path=str(config_file),
        data_dir=str(tmp_path),
    )
    # mock 掉 PathManager.create_all_dirs 避免在项目目录创建文件夹
    with patch.object(system.path_manager, "create_all_dirs"):
        pass

    result = system.initialize()
    assert result is True, "系统初始化应成功"
    return system


def _inject_mock_model(system: HardwareRecognitionSystem, boxes_data: list) -> MagicMock:
    """
    向已初始化的系统注入 mock 模型，并设置 detect/predict 返回值。
    返回 mock 模型对象。
    """
    mock_model = MagicMock()
    mock_result = _make_mock_yolo_result(boxes_data)
    mock_model.predict.return_value = [mock_result]

    system._detector._model = mock_model
    system._model_loaded = True
    return mock_model


# ---------------------------------------------------------------------------
# 测试类 1: 完整用户工作流
# ---------------------------------------------------------------------------

class TestCompleteUserWorkflow:
    """测试完整的用户工作流：初始化 → 加载模型 → 检测 → 保存 → 查询"""

    def test_system_initialization(self, tmp_path):
        """系统初始化应成功，并正确加载配置和配件信息"""
        system = _build_initialized_system(tmp_path)

        assert system.is_initialized is True
        assert system.config is not None
        assert system.config["class_names"] == SAMPLE_CONFIG["class_names"]

        # 配件信息应已加载
        parts = system.get_parts_info()
        assert len(parts) == len(SAMPLE_PARTS)
        assert parts[0].category == "hex_nut"

    def test_load_model_after_initialization(self, tmp_path):
        """初始化后调用 load_model 应成功（mock 掉真实模型加载）"""
        system = _build_initialized_system(tmp_path)

        with patch.object(system._detector, "load_model", return_value=True):
            success = system.load_model()

        assert success is True
        assert system.is_model_loaded is True

    def test_single_image_detection_workflow(self, tmp_path):
        """单张图像检测工作流：process_image 应返回完整结果字典"""
        system = _build_initialized_system(tmp_path)
        # 注入 mock 模型：返回一个 hex_nut 检测结果（置信度 0.9 > 阈值 0.5）
        _inject_mock_model(system, [(0, 0.9, 10.0, 10.0, 60.0, 60.0)])

        image = _make_synthetic_image()
        result = system.process_image(image, image_path="test/img001.jpg", save_result=True)

        # 验证返回结构
        assert "detections" in result
        assert "elapsed_ms" in result
        assert "count" in result
        assert "parts_detail" in result
        assert "summary" in result

        # 验证检测结果
        assert result["count"] == 1
        assert len(result["detections"]) == 1
        det = result["detections"][0]
        assert det.class_name == "hex_nut"
        assert 0.0 <= det.confidence <= 1.0
        assert result["elapsed_ms"] >= 0.0

    def test_single_image_detection_attaches_parts_detail(self, tmp_path):
        """process_image 应将配件详情附加到 parts_detail 中"""
        system = _build_initialized_system(tmp_path)
        _inject_mock_model(system, [(0, 0.9, 10.0, 10.0, 60.0, 60.0)])

        image = _make_synthetic_image()
        result = system.process_image(image, save_result=False)

        assert len(result["parts_detail"]) == 1
        detail = result["parts_detail"][0]
        # 配件详情应包含 part_info（因为 hex_nut 在 SAMPLE_PARTS 中）
        assert "part_info" in detail
        assert detail["part_info"]["category"] == "hex_nut"

    def test_batch_detection_workflow(self, tmp_path):
        """批量检测工作流：batch_detect_images 应返回与输入数量相同的结果"""
        system = _build_initialized_system(tmp_path)

        mock_model = MagicMock()
        # 每张图像返回一个检测结果
        mock_model.predict.return_value = [
            _make_mock_yolo_result([(0, 0.9, 10.0, 10.0, 60.0, 60.0)]),
            _make_mock_yolo_result([(1, 0.85, 20.0, 20.0, 80.0, 80.0)]),
            _make_mock_yolo_result([]),
        ]
        system._detector._model = mock_model
        system._model_loaded = True

        images = [_make_synthetic_image() for _ in range(3)]
        results = system.batch_detect_images(
            images,
            image_paths=["img0.jpg", "img1.jpg", "img2.jpg"],
            save_results=True,
        )

        assert len(results) == 3
        # 每个元素是 (detections, elapsed_ms) 元组
        for detections, elapsed_ms in results:
            assert isinstance(detections, list)
            assert elapsed_ms >= 0.0

    def test_result_saving_and_retrieval(self, tmp_path):
        """检测结果应被保存，并可通过 get_detection_history 检索"""
        system = _build_initialized_system(tmp_path)
        _inject_mock_model(system, [(0, 0.9, 10.0, 10.0, 60.0, 60.0)])

        image = _make_synthetic_image()
        system.process_image(image, image_path="test/img001.jpg", save_result=True)

        history = system.get_detection_history()
        assert len(history) >= 1
        assert history[0]["part_category"] == "hex_nut"

    def test_detection_history_limit(self, tmp_path):
        """get_detection_history 的 limit 参数应正确限制返回数量"""
        system = _build_initialized_system(tmp_path)
        _inject_mock_model(system, [(0, 0.9, 10.0, 10.0, 60.0, 60.0)])

        image = _make_synthetic_image()
        # 保存 5 条记录
        for i in range(5):
            system.process_image(image, image_path=f"img{i}.jpg", save_result=True)

        limited = system.get_detection_history(limit=3)
        assert len(limited) == 3

    def test_performance_stats_retrieval(self, tmp_path):
        """get_performance_stats 应返回包含统计信息的字典"""
        system = _build_initialized_system(tmp_path)
        _inject_mock_model(system, [(0, 0.9, 10.0, 10.0, 60.0, 60.0)])

        image = _make_synthetic_image()
        system.process_image(image, save_result=True)

        stats = system.get_performance_stats()
        assert "total_detections" in stats
        assert "avg_confidence" in stats
        assert "avg_detection_time_ms" in stats
        assert "detections_by_category" in stats
        assert stats["total_detections"] >= 1


# ---------------------------------------------------------------------------
# 测试类 2: 模块协同工作
# ---------------------------------------------------------------------------

class TestModuleIntegration:
    """验证所有模块协同工作"""

    def test_data_manager_saves_and_loads_detection_results(self, tmp_path):
        """DataManager 应正确保存并加载检测结果"""
        system = _build_initialized_system(tmp_path)
        _inject_mock_model(system, [(0, 0.92, 10.0, 10.0, 60.0, 60.0)])

        image = _make_synthetic_image()
        system.process_image(image, image_path="test/img.jpg", save_result=True)

        # 直接通过 DataManager 验证数据持久化
        dm = system.data_manager
        assert dm is not None
        history = dm.load_detection_history()
        assert len(history) == 1
        assert float(history[0]["confidence"]) == pytest.approx(0.92, abs=1e-3)

    def test_config_is_used_across_modules(self, tmp_path):
        """配置应在各模块间一致使用"""
        system = _build_initialized_system(tmp_path)

        # 检测器应使用配置中的置信度阈值
        assert system._detector.confidence_threshold == \
            SAMPLE_CONFIG["model_config"]["confidence_threshold"]
        assert system._detector.iou_threshold == \
            SAMPLE_CONFIG["model_config"]["iou_threshold"]
        assert system._detector.class_names == SAMPLE_CONFIG["class_names"]

    def test_parts_info_loaded_and_matched_to_detections(self, tmp_path):
        """配件信息应被加载并与检测结果正确匹配"""
        system = _build_initialized_system(tmp_path)
        _inject_mock_model(system, [(1, 0.88, 5.0, 5.0, 55.0, 55.0)])  # cross_screw

        image = _make_synthetic_image()
        result = system.process_image(image, save_result=False)

        assert result["count"] == 1
        detail = result["parts_detail"][0]
        assert "part_info" in detail
        assert detail["part_info"]["name"] == "十字槽螺丝"
        assert detail["part_info"]["category"] == "cross_screw"

    def test_get_part_by_category(self, tmp_path):
        """get_part_by_category 应返回正确的配件信息"""
        system = _build_initialized_system(tmp_path)

        part = system.get_part_by_category("hex_nut")
        assert part is not None
        assert part.category == "hex_nut"
        assert part.name == "M6六角螺母"

        # 不存在的类别应返回 None
        missing = system.get_part_by_category("nonexistent_category")
        assert missing is None

    def test_get_model_info_returns_required_fields(self, tmp_path):
        """get_model_info 应返回包含所有必需字段的字典"""
        system = _build_initialized_system(tmp_path)

        info = system.get_model_info()
        required_fields = [
            "model_path", "model_loaded", "num_classes",
            "class_names", "confidence_threshold", "iou_threshold", "max_detections",
        ]
        for field in required_fields:
            assert field in info, f"缺少必需字段: {field}"

        assert info["num_classes"] == len(SAMPLE_CONFIG["class_names"])
        assert info["class_names"] == SAMPLE_CONFIG["class_names"]

    def test_yolo_detector_integrates_with_data_manager(self, tmp_path):
        """YOLODetector 通过系统与 DataManager 集成：检测结果应被持久化"""
        system = _build_initialized_system(tmp_path)
        _inject_mock_model(system, [
            (0, 0.91, 10.0, 10.0, 60.0, 60.0),
            (2, 0.75, 100.0, 100.0, 200.0, 200.0),
        ])

        image = _make_synthetic_image()
        result = system.process_image(image, image_path="integration_test.jpg", save_result=True)

        # 两个检测结果都应被保存
        assert result["count"] == 2
        history = system.get_detection_history()
        assert len(history) == 2

    def test_batch_detect_results_are_saved_per_image(self, tmp_path):
        """批量检测时，每张图像的结果都应被独立保存"""
        system = _build_initialized_system(tmp_path)

        mock_model = MagicMock()
        mock_model.predict.return_value = [
            _make_mock_yolo_result([(0, 0.9, 10.0, 10.0, 60.0, 60.0)]),
            _make_mock_yolo_result([(1, 0.8, 20.0, 20.0, 80.0, 80.0)]),
        ]
        system._detector._model = mock_model
        system._model_loaded = True

        images = [_make_synthetic_image(), _make_synthetic_image()]
        system.batch_detect_images(images, save_results=True)

        history = system.get_detection_history()
        assert len(history) == 2


# ---------------------------------------------------------------------------
# 测试类 3: 异常情况处理
# ---------------------------------------------------------------------------

class TestExceptionHandling:
    """测试各种异常情况的处理"""

    def test_process_image_raises_when_not_initialized(self, tmp_path):
        """未初始化时调用 process_image 应抛出 RuntimeError"""
        config_file = _write_config(tmp_path)
        system = HardwareRecognitionSystem(
            config_path=str(config_file),
            data_dir=str(tmp_path),
        )
        # 不调用 initialize()

        image = _make_synthetic_image()
        with pytest.raises(RuntimeError, match="系统未初始化"):
            system.process_image(image)

    def test_process_image_raises_when_model_not_loaded(self, tmp_path):
        """初始化后未加载模型时调用 process_image 应抛出 RuntimeError"""
        system = _build_initialized_system(tmp_path)
        # 不调用 load_model()，_model_loaded 保持 False

        image = _make_synthetic_image()
        with pytest.raises(RuntimeError, match="模型未加载"):
            system.process_image(image)

    def test_process_image_raises_on_invalid_image_1d(self, tmp_path):
        """传入 1D 数组时 process_image 应抛出 ValueError"""
        system = _build_initialized_system(tmp_path)
        _inject_mock_model(system, [])

        with pytest.raises(ValueError):
            system.process_image(np.zeros(100))

    def test_process_image_raises_on_invalid_image_2d(self, tmp_path):
        """传入 2D 数组时 process_image 应抛出 ValueError"""
        system = _build_initialized_system(tmp_path)
        _inject_mock_model(system, [])

        with pytest.raises(ValueError):
            system.process_image(np.zeros((100, 100)))

    def test_process_image_raises_on_non_ndarray(self, tmp_path):
        """传入非 numpy 数组时 process_image 应抛出 ValueError"""
        system = _build_initialized_system(tmp_path)
        _inject_mock_model(system, [])

        with pytest.raises((ValueError, TypeError)):
            system.process_image([[1, 2, 3], [4, 5, 6]])  # type: ignore

    def test_load_model_handles_missing_model_file(self, tmp_path):
        """load_model 在模型文件不存在时应优雅处理（返回 False 或 True 取决于 ultralytics 行为）"""
        system = _build_initialized_system(tmp_path)

        # mock load_model 返回 False（模拟文件缺失场景）
        with patch.object(system._detector, "load_model", return_value=False):
            success = system.load_model()

        assert success is False
        assert system.is_model_loaded is False

    def test_augment_image_raises_when_augmentor_not_initialized(self, tmp_path):
        """数据增强器未初始化时调用 augment_image 应抛出 RuntimeError"""
        system = _build_initialized_system(tmp_path)
        # 强制将增强器设为 None
        system._augmentor = None

        image = _make_synthetic_image()
        annotations = [[0, 0.5, 0.5, 0.3, 0.3]]
        with pytest.raises(RuntimeError, match="数据增强器未初始化"):
            system.augment_image(image, annotations)

    def test_detect_image_backward_compat(self, tmp_path):
        """detect_image 向后兼容接口应返回 (detections, elapsed_ms) 元组"""
        system = _build_initialized_system(tmp_path)
        _inject_mock_model(system, [(0, 0.9, 10.0, 10.0, 60.0, 60.0)])

        image = _make_synthetic_image()
        detections, elapsed_ms = system.detect_image(image, save_result=False)

        assert isinstance(detections, list)
        assert isinstance(elapsed_ms, float)
        assert elapsed_ms >= 0.0

    def test_get_detection_history_returns_empty_when_no_data_manager(self, tmp_path):
        """data_manager 为 None 时 get_detection_history 应返回空列表"""
        config_file = _write_config(tmp_path)
        system = HardwareRecognitionSystem(
            config_path=str(config_file),
            data_dir=str(tmp_path),
        )
        # 不初始化，_data_manager 为 None
        history = system.get_detection_history()
        assert history == []

    def test_get_performance_stats_returns_empty_when_no_data_manager(self, tmp_path):
        """data_manager 为 None 时 get_performance_stats 应返回空字典"""
        config_file = _write_config(tmp_path)
        system = HardwareRecognitionSystem(
            config_path=str(config_file),
            data_dir=str(tmp_path),
        )
        stats = system.get_performance_stats()
        assert stats == {}

    def test_batch_detect_empty_list(self, tmp_path):
        """空列表输入时 batch_detect_images 应返回空列表"""
        system = _build_initialized_system(tmp_path)
        _inject_mock_model(system, [])

        results = system.batch_detect_images([], save_results=False)
        assert results == []


# ---------------------------------------------------------------------------
# 测试类 4: 属性测试 — 批处理一致性
# Feature: hardware-parts-recognition, Property 5: 批处理一致性
# 对于任何图像集合，单张处理和批量处理的结果应当保持一致
# ---------------------------------------------------------------------------

class TestBatchConsistencyProperty:
    """
    **Validates: Requirements 2.2**
    Property 5: 批处理一致性 — 单张处理与批量处理结果数量应一致
    """

    def test_single_vs_batch_detection_count_consistency(self, tmp_path):
        """
        对于相同图像，单张处理和批量处理应返回相同数量的检测结果。
        **Validates: Requirements 2.2**
        """
        system = _build_initialized_system(tmp_path)

        boxes_data = [(0, 0.9, 10.0, 10.0, 60.0, 60.0), (1, 0.85, 100.0, 100.0, 200.0, 200.0)]
        mock_result = _make_mock_yolo_result(boxes_data)

        mock_model = MagicMock()
        # 单张和批量都返回相同的检测结果
        mock_model.predict.return_value = [mock_result]
        system._detector._model = mock_model
        system._model_loaded = True

        image = _make_synthetic_image()

        # 单张处理
        single_result = system.process_image(image, save_result=False)
        single_count = single_result["count"]

        # 重置 mock（批量处理时 predict 被调用一次，返回列表中每个元素对应一张图）
        mock_model.predict.return_value = [mock_result]
        batch_results = system.batch_detect_images([image], save_results=False)
        batch_count = len(batch_results[0][0])  # (detections, elapsed_ms)[0] = detections

        assert single_count == batch_count, (
            f"单张处理({single_count})与批量处理({batch_count})结果数量不一致"
        )

    def test_batch_result_count_matches_input_count(self, tmp_path):
        """
        批量检测返回的结果数量应与输入图像数量完全一致。
        **Validates: Requirements 2.2**
        """
        system = _build_initialized_system(tmp_path)

        n_images = 4
        mock_model = MagicMock()
        mock_model.predict.return_value = [
            _make_mock_yolo_result([(0, 0.9, 10.0, 10.0, 60.0, 60.0)])
            for _ in range(n_images)
        ]
        system._detector._model = mock_model
        system._model_loaded = True

        images = [_make_synthetic_image() for _ in range(n_images)]
        results = system.batch_detect_images(images, save_results=False)

        assert len(results) == n_images, (
            f"批量检测结果数量({len(results)})应等于输入图像数量({n_images})"
        )

    def test_batch_detection_preserves_class_names(self, tmp_path):
        """
        批量检测中每个检测结果的 class_name 应在已知类别列表中。
        **Validates: Requirements 2.2**
        """
        system = _build_initialized_system(tmp_path)

        mock_model = MagicMock()
        mock_model.predict.return_value = [
            _make_mock_yolo_result([(0, 0.9, 10.0, 10.0, 60.0, 60.0)]),
            _make_mock_yolo_result([(2, 0.8, 20.0, 20.0, 80.0, 80.0)]),
        ]
        system._detector._model = mock_model
        system._model_loaded = True

        images = [_make_synthetic_image(), _make_synthetic_image()]
        results = system.batch_detect_images(images, save_results=False)

        known_classes = set(SAMPLE_CONFIG["class_names"])
        for detections, _ in results:
            for det in detections:
                assert det.class_name in known_classes, (
                    f"未知类别名称: {det.class_name}"
                )
