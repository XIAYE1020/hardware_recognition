"""
YOLODetector 属性测试
Feature: hardware-parts-recognition, Property 1: 模型性能基准验证

使用 Hypothesis 框架对 YOLODetector 进行属性测试，验证：
- 检测结果结构完整性（置信度范围、bbox格式、类别名称）
- 批量处理与单张处理的一致性
- 模型信息字典的完整性
- 无效输入的错误处理
"""

import sys
import os
import pytest
import numpy as np
from datetime import datetime
from unittest.mock import MagicMock, patch, PropertyMock
from typing import List

from hypothesis import given, settings, assume, HealthCheck
from hypothesis import strategies as st

# 将项目根目录加入路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.yolo_detector import YOLODetector
from src.data.data_models import Detection


# ---------------------------------------------------------------------------
# 测试配置和辅助工具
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
}


def make_detector(loaded: bool = True) -> YOLODetector:
    """创建一个带有 mock 模型的 YOLODetector"""
    detector = YOLODetector("data/models/yolov8n.pt", SAMPLE_CONFIG)
    if loaded:
        detector._model = MagicMock()
    return detector


def make_mock_box(class_id: int, confidence: float, x1=10.0, y1=10.0, x2=50.0, y2=50.0):
    """构造一个模拟的 YOLO box 对象"""
    box = MagicMock()
    box.cls = [MagicMock()]
    box.cls[0].item.return_value = class_id
    box.conf = [MagicMock()]
    box.conf[0].item.return_value = confidence
    box.xyxy = [MagicMock()]
    box.xyxy[0].tolist.return_value = [x1, y1, x2, y2]
    return box


def make_mock_result(boxes_data: list):
    """构造一个模拟的 YOLO result 对象"""
    result = MagicMock()
    result.boxes = [make_mock_box(*b) for b in boxes_data] if boxes_data else None
    return result


# ---------------------------------------------------------------------------
# 属性测试策略
# ---------------------------------------------------------------------------

# 生成合法的图像（随机尺寸、随机像素值）
image_strategy = st.builds(
    lambda h, w: np.random.randint(0, 256, (h, w, 3), dtype=np.uint8),
    h=st.integers(min_value=32, max_value=640),
    w=st.integers(min_value=32, max_value=640),
)

# 生成合法的检测框数据 (class_id, confidence, x1, y1, x2, y2)
box_data_strategy = st.tuples(
    st.integers(min_value=0, max_value=4),   # class_id
    st.floats(min_value=0.5, max_value=1.0), # confidence（高于阈值）
    st.floats(min_value=0.0, max_value=100.0),  # x1
    st.floats(min_value=0.0, max_value=100.0),  # y1
    st.floats(min_value=101.0, max_value=300.0), # x2 > x1
    st.floats(min_value=101.0, max_value=300.0), # y2 > y1
)


# ---------------------------------------------------------------------------
# 属性 1: 检测结果结构完整性
# 对于任何输入图像，detect() 返回的每个 Detection 对象必须满足：
#   - confidence ∈ [0.0, 1.0]
#   - bbox 包含 4 个元素且宽高为正数
#   - class_name 在已知类别列表中
#   - timestamp 为 datetime 对象
# ---------------------------------------------------------------------------

@given(boxes=st.lists(box_data_strategy, min_size=0, max_size=10))
@settings(max_examples=50, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_property1_detection_result_structure(boxes):
    """
    Feature: hardware-parts-recognition, Property 1: 模型性能基准验证
    验证检测结果的数据结构在任意输入下都符合规范
    """
    detector = make_detector(loaded=True)
    mock_result = make_mock_result(boxes)
    detector._model.predict.return_value = [mock_result]

    image = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.detect(image)

    for det in detections:
        # 置信度必须在合法范围内
        assert 0.0 <= det.confidence <= 1.0, \
            f"置信度超出范围: {det.confidence}"

        # bbox 必须有 4 个元素
        assert len(det.bbox) == 4, \
            f"bbox 元素数量错误: {len(det.bbox)}"

        # 宽高必须为正数
        _, _, w, h = det.bbox
        assert w > 0 and h > 0, \
            f"bbox 宽高必须为正数: w={w}, h={h}"

        # class_name 必须在已知类别中
        assert det.class_name in SAMPLE_CONFIG["class_names"], \
            f"未知类别名称: {det.class_name}"

        # timestamp 必须是 datetime 对象
        assert isinstance(det.timestamp, datetime), \
            f"timestamp 类型错误: {type(det.timestamp)}"

        # 验证 Detection 自身的 validate() 方法也通过
        assert det.validate()


# ---------------------------------------------------------------------------
# 属性 5（基础）: 批量处理与单张处理结果数量一致性
# 对于相同图像，单张处理和批量处理应返回相同数量的检测结果
# ---------------------------------------------------------------------------

@given(boxes=st.lists(box_data_strategy, min_size=1, max_size=5))
@settings(max_examples=30, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_property5_batch_single_consistency(boxes):
    """
    Feature: hardware-parts-recognition, Property 1: 模型性能基准验证
    验证批量处理与单张处理结果数量一致
    """
    detector = make_detector(loaded=True)
    mock_result = make_mock_result(boxes)
    detector._model.predict.return_value = [mock_result]

    image = np.zeros((480, 640, 3), dtype=np.uint8)

    single_result = detector.detect(image)
    batch_results = detector.batch_detect([image])

    assert len(batch_results) == 1, "批量处理应返回与输入图像数量相同的结果列表"
    assert len(batch_results[0]) == len(single_result), \
        f"单张处理({len(single_result)})与批量处理({len(batch_results[0])})结果数量不一致"


# ---------------------------------------------------------------------------
# 模型信息完整性测试
# get_model_info() 必须始终包含所有必需字段
# ---------------------------------------------------------------------------

def test_model_info_contains_required_fields():
    """
    Feature: hardware-parts-recognition, Property 1: 模型性能基准验证
    验证 get_model_info() 返回的字典包含所有必需字段
    """
    required_fields = [
        "model_path",
        "model_loaded",
        "num_classes",
        "class_names",
        "confidence_threshold",
        "iou_threshold",
        "max_detections",
    ]

    # 未加载状态
    detector_unloaded = make_detector(loaded=False)
    info_unloaded = detector_unloaded.get_model_info()
    for field in required_fields:
        assert field in info_unloaded, f"未加载状态缺少字段: {field}"
    assert info_unloaded["model_loaded"] is False

    # 已加载状态
    detector_loaded = make_detector(loaded=True)
    info_loaded = detector_loaded.get_model_info()
    for field in required_fields:
        assert field in info_loaded, f"已加载状态缺少字段: {field}"
    assert info_loaded["model_loaded"] is True
    assert info_loaded["num_classes"] == len(SAMPLE_CONFIG["class_names"])


# ---------------------------------------------------------------------------
# 错误处理测试
# ---------------------------------------------------------------------------

def test_detect_raises_when_model_not_loaded():
    """未加载模型时调用 detect() 应抛出 RuntimeError"""
    detector = make_detector(loaded=False)
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="模型未加载"):
        detector.detect(image)


def test_detect_raises_on_invalid_image():
    """传入非法图像时应抛出 ValueError"""
    detector = make_detector(loaded=True)

    # 1D 数组
    with pytest.raises(ValueError):
        detector.detect(np.zeros(100))

    # 2D 数组（灰度图未扩展维度）
    with pytest.raises(ValueError):
        detector.detect(np.zeros((100, 100)))


def test_detect_returns_empty_list_when_no_boxes():
    """当 YOLO 没有检测到任何目标时，应返回空列表"""
    detector = make_detector(loaded=True)
    mock_result = MagicMock()
    mock_result.boxes = None
    detector._model.predict.return_value = [mock_result]

    image = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.detect(image)
    assert detections == []


# ---------------------------------------------------------------------------
# 配置参数传递测试
# ---------------------------------------------------------------------------

def test_confidence_threshold_passed_to_predict():
    """detect() 应将配置中的置信度阈值传递给模型"""
    detector = make_detector(loaded=True)
    mock_result = MagicMock()
    mock_result.boxes = None
    detector._model.predict.return_value = [mock_result]

    image = np.zeros((480, 640, 3), dtype=np.uint8)
    detector.detect(image)

    call_kwargs = detector._model.predict.call_args[1]
    assert call_kwargs["conf"] == SAMPLE_CONFIG["model_config"]["confidence_threshold"]
    assert call_kwargs["iou"] == SAMPLE_CONFIG["model_config"]["iou_threshold"]


# ---------------------------------------------------------------------------
# 任务 3.3 — 批量检测功能测试
# ---------------------------------------------------------------------------

def test_batch_detect_returns_correct_count():
    """batch_detect 返回的结果数量应与输入图片数量相同"""
    detector = make_detector(loaded=True)

    n_images = 5
    mock_results = [make_mock_result([(0, 0.9, 10, 10, 50, 50)]) for _ in range(n_images)]
    detector._model.predict.return_value = mock_results

    images = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(n_images)]
    results = detector.batch_detect(images)

    assert len(results) == n_images, f"期望 {n_images} 个结果，实际 {len(results)}"


def test_batch_detect_empty_input_returns_empty():
    """空列表输入应返回空列表"""
    detector = make_detector(loaded=True)
    assert detector.batch_detect([]) == []


def test_batch_detect_raises_when_model_not_loaded():
    """未加载模型时调用 batch_detect 应抛出 RuntimeError"""
    detector = make_detector(loaded=False)
    with pytest.raises(RuntimeError, match="模型未加载"):
        detector.batch_detect([np.zeros((480, 640, 3), dtype=np.uint8)])


def test_batch_detect_raises_on_invalid_image():
    """批量检测中包含非法图像时应抛出 ValueError"""
    detector = make_detector(loaded=True)
    images = [
        np.zeros((480, 640, 3), dtype=np.uint8),
        np.zeros((100, 100)),  # 非法：2D 数组
    ]
    with pytest.raises(ValueError):
        detector.batch_detect(images)


@given(
    n_images=st.integers(min_value=1, max_value=8),
    boxes=st.lists(box_data_strategy, min_size=0, max_size=3),
)
@settings(max_examples=20, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_batch_detect_result_structure(n_images, boxes):
    """
    Feature: hardware-parts-recognition, Property 1: 模型性能基准验证
    批量检测返回的每个 Detection 对象结构必须合法
    """
    detector = make_detector(loaded=True)
    mock_results = [make_mock_result(boxes) for _ in range(n_images)]
    detector._model.predict.return_value = mock_results

    images = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(n_images)]
    all_results = detector.batch_detect(images)

    assert len(all_results) == n_images

    for img_detections in all_results:
        for det in img_detections:
            assert 0.0 <= det.confidence <= 1.0
            assert len(det.bbox) == 4
            _, _, w, h = det.bbox
            assert w > 0 and h > 0
            assert det.class_name in SAMPLE_CONFIG["class_names"]
