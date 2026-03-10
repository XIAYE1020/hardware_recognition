"""
数据模型单元测试
测试Detection、HardwarePart和TrainingRecord数据类的功能
"""

import pytest
from datetime import datetime
from src.data.data_models import Detection, HardwarePart, TrainingRecord


class TestDetection:
    """Detection数据类测试"""
    
    def test_detection_creation(self):
        """测试Detection对象创建"""
        timestamp = datetime.now()
        detection = Detection(
            class_id=0,
            class_name="hex_nut",
            confidence=0.95,
            bbox=(100.0, 150.0, 80.0, 75.0),
            timestamp=timestamp
        )
        
        assert detection.class_id == 0
        assert detection.class_name == "hex_nut"
        assert detection.confidence == 0.95
        assert detection.bbox == (100.0, 150.0, 80.0, 75.0)
        assert detection.timestamp == timestamp
    
    def test_detection_validation_valid(self):
        """测试有效Detection数据的验证"""
        detection = Detection(
            class_id=1,
            class_name="cross_screw",
            confidence=0.87,
            bbox=(200.0, 300.0, 60.0, 120.0),
            timestamp=datetime.now()
        )
        
        assert detection.validate() is True
    
    def test_detection_validation_negative_class_id(self):
        """测试负数class_id的验证"""
        detection = Detection(
            class_id=-1,
            class_name="hex_nut",
            confidence=0.95,
            bbox=(100.0, 150.0, 80.0, 75.0),
            timestamp=datetime.now()
        )
        
        with pytest.raises(ValueError, match="class_id必须为非负整数"):
            detection.validate()
    
    def test_detection_validation_empty_class_name(self):
        """测试空class_name的验证"""
        detection = Detection(
            class_id=0,
            class_name="",
            confidence=0.95,
            bbox=(100.0, 150.0, 80.0, 75.0),
            timestamp=datetime.now()
        )
        
        with pytest.raises(ValueError, match="class_name必须为非空字符串"):
            detection.validate()
    
    def test_detection_validation_invalid_confidence(self):
        """测试无效confidence值的验证"""
        # 测试confidence > 1.0
        detection = Detection(
            class_id=0,
            class_name="hex_nut",
            confidence=1.5,
            bbox=(100.0, 150.0, 80.0, 75.0),
            timestamp=datetime.now()
        )
        
        with pytest.raises(ValueError, match="confidence必须在0.0到1.0之间"):
            detection.validate()
        
        # 测试confidence < 0.0
        detection.confidence = -0.1
        with pytest.raises(ValueError, match="confidence必须在0.0到1.0之间"):
            detection.validate()
    
    def test_detection_validation_invalid_bbox(self):
        """测试无效bbox的验证"""
        # 测试bbox长度不为4
        detection = Detection(
            class_id=0,
            class_name="hex_nut",
            confidence=0.95,
            bbox=(100.0, 150.0, 80.0),
            timestamp=datetime.now()
        )
        
        with pytest.raises(ValueError, match="bbox必须包含4个元素"):
            detection.validate()
        
        # 测试负数宽度
        detection = Detection(
            class_id=0,
            class_name="hex_nut",
            confidence=0.95,
            bbox=(100.0, 150.0, -80.0, 75.0),
            timestamp=datetime.now()
        )
        
        with pytest.raises(ValueError, match="bbox的宽度和高度必须为正数"):
            detection.validate()
        
        # 测试负数坐标
        detection = Detection(
            class_id=0,
            class_name="hex_nut",
            confidence=0.95,
            bbox=(-100.0, 150.0, 80.0, 75.0),
            timestamp=datetime.now()
        )
        
        with pytest.raises(ValueError, match="bbox的x和y坐标必须为非负数"):
            detection.validate()
    
    def test_detection_to_dict(self):
        """测试Detection转换为字典"""
        timestamp = datetime(2024, 1, 15, 10, 30, 25)
        detection = Detection(
            class_id=0,
            class_name="hex_nut",
            confidence=0.95,
            bbox=(100.0, 150.0, 80.0, 75.0),
            timestamp=timestamp
        )
        
        result = detection.to_dict()
        
        assert result['class_id'] == 0
        assert result['class_name'] == "hex_nut"
        assert result['confidence'] == 0.95
        assert result['bbox'] == [100.0, 150.0, 80.0, 75.0]
        assert result['timestamp'] == timestamp.isoformat()
    
    def test_detection_from_dict(self):
        """测试从字典创建Detection"""
        data = {
            'class_id': 1,
            'class_name': "cross_screw",
            'confidence': 0.87,
            'bbox': [200.0, 300.0, 60.0, 120.0],
            'timestamp': "2024-01-15T10:30:25"
        }
        
        detection = Detection.from_dict(data)
        
        assert detection.class_id == 1
        assert detection.class_name == "cross_screw"
        assert detection.confidence == 0.87
        assert detection.bbox == (200.0, 300.0, 60.0, 120.0)
        assert detection.timestamp == datetime(2024, 1, 15, 10, 30, 25)
    
    def test_detection_serialization_roundtrip(self):
        """测试Detection序列化和反序列化的往返转换"""
        original = Detection(
            class_id=2,
            class_name="flat_washer",
            confidence=0.92,
            bbox=(50.0, 75.0, 40.0, 40.0),
            timestamp=datetime(2024, 1, 15, 12, 0, 0)
        )
        
        # 序列化
        data = original.to_dict()
        
        # 反序列化
        restored = Detection.from_dict(data)
        
        assert restored.class_id == original.class_id
        assert restored.class_name == original.class_name
        assert restored.confidence == original.confidence
        assert restored.bbox == original.bbox
        assert restored.timestamp == original.timestamp


class TestHardwarePart:
    """HardwarePart数据类测试"""
    
    def test_hardware_part_creation(self):
        """测试HardwarePart对象创建"""
        part = HardwarePart(
            id=0,
            name="M6六角螺母",
            category="hex_nut",
            specification="M6螺纹，对边距离10mm",
            description="标准六角螺母，用于螺栓连接",
            image_path="data/reference_images/hex_nut.jpg"
        )
        
        assert part.id == 0
        assert part.name == "M6六角螺母"
        assert part.category == "hex_nut"
        assert part.specification == "M6螺纹，对边距离10mm"
        assert part.description == "标准六角螺母，用于螺栓连接"
        assert part.image_path == "data/reference_images/hex_nut.jpg"
    
    def test_hardware_part_creation_without_image(self):
        """测试创建没有图片路径的HardwarePart"""
        part = HardwarePart(
            id=1,
            name="十字槽螺丝",
            category="cross_screw",
            specification="M6×20mm，十字槽",
            description="十字槽圆头螺丝，常用于家具组装"
        )
        
        assert part.image_path is None
    
    def test_hardware_part_validation_valid(self):
        """测试有效HardwarePart数据的验证"""
        part = HardwarePart(
            id=0,
            name="M6六角螺母",
            category="hex_nut",
            specification="M6螺纹",
            description="标准六角螺母"
        )
        
        assert part.validate() is True
    
    def test_hardware_part_validation_negative_id(self):
        """测试负数id的验证"""
        part = HardwarePart(
            id=-1,
            name="M6六角螺母",
            category="hex_nut",
            specification="M6螺纹",
            description="标准六角螺母"
        )
        
        with pytest.raises(ValueError, match="id必须为非负整数"):
            part.validate()
    
    def test_hardware_part_validation_empty_fields(self):
        """测试空字段的验证"""
        # 空name
        part = HardwarePart(
            id=0,
            name="",
            category="hex_nut",
            specification="M6螺纹",
            description="标准六角螺母"
        )
        
        with pytest.raises(ValueError, match="name必须为非空字符串"):
            part.validate()
        
        # 空category
        part = HardwarePart(
            id=0,
            name="M6六角螺母",
            category="",
            specification="M6螺纹",
            description="标准六角螺母"
        )
        
        with pytest.raises(ValueError, match="category必须为非空字符串"):
            part.validate()
    
    def test_hardware_part_to_dict(self):
        """测试HardwarePart转换为字典"""
        part = HardwarePart(
            id=0,
            name="M6六角螺母",
            category="hex_nut",
            specification="M6螺纹，对边距离10mm",
            description="标准六角螺母，用于螺栓连接",
            image_path="data/reference_images/hex_nut.jpg"
        )
        
        result = part.to_dict()
        
        assert result['id'] == 0
        assert result['name'] == "M6六角螺母"
        assert result['category'] == "hex_nut"
        assert result['specification'] == "M6螺纹，对边距离10mm"
        assert result['description'] == "标准六角螺母，用于螺栓连接"
        assert result['image_path'] == "data/reference_images/hex_nut.jpg"
    
    def test_hardware_part_from_dict(self):
        """测试从字典创建HardwarePart"""
        data = {
            'id': 1,
            'name': "十字槽螺丝",
            'category': "cross_screw",
            'specification': "M6×20mm，十字槽",
            'description': "十字槽圆头螺丝，常用于家具组装",
            'image_path': "data/reference_images/cross_screw.jpg"
        }
        
        part = HardwarePart.from_dict(data)
        
        assert part.id == 1
        assert part.name == "十字槽螺丝"
        assert part.category == "cross_screw"
        assert part.specification == "M6×20mm，十字槽"
        assert part.description == "十字槽圆头螺丝，常用于家具组装"
        assert part.image_path == "data/reference_images/cross_screw.jpg"
    
    def test_hardware_part_serialization_roundtrip(self):
        """测试HardwarePart序列化和反序列化的往返转换"""
        original = HardwarePart(
            id=2,
            name="平垫片",
            category="flat_washer",
            specification="M6，外径12mm",
            description="平垫片，用于增大接触面积",
            image_path="data/reference_images/flat_washer.jpg"
        )
        
        # 序列化
        data = original.to_dict()
        
        # 反序列化
        restored = HardwarePart.from_dict(data)
        
        assert restored.id == original.id
        assert restored.name == original.name
        assert restored.category == original.category
        assert restored.specification == original.specification
        assert restored.description == original.description
        assert restored.image_path == original.image_path


class TestTrainingRecord:
    """TrainingRecord数据类测试"""
    
    def test_training_record_creation(self):
        """测试TrainingRecord对象创建"""
        record = TrainingRecord(
            model_name="yolov8n_custom",
            dataset_size=500,
            hyperparameters={
                "epochs": 100,
                "batch_size": 16,
                "learning_rate": 0.001
            },
            metrics={
                "map_50": 0.87,
                "precision": 0.89,
                "recall": 0.85
            },
            model_path="models/yolov8n_custom.pt",
            training_time=3600
        )
        
        assert record.model_name == "yolov8n_custom"
        assert record.dataset_size == 500
        assert record.hyperparameters["epochs"] == 100
        assert record.metrics["map_50"] == 0.87
        assert record.model_path == "models/yolov8n_custom.pt"
        assert record.training_time == 3600
    
    def test_training_record_validation_valid(self):
        """测试有效TrainingRecord数据的验证"""
        record = TrainingRecord(
            model_name="yolov8n_custom",
            dataset_size=500,
            hyperparameters={"epochs": 100},
            metrics={"map_50": 0.87},
            model_path="models/yolov8n_custom.pt",
            training_time=3600
        )
        
        assert record.validate() is True
    
    def test_training_record_validation_empty_model_name(self):
        """测试空model_name的验证"""
        record = TrainingRecord(
            model_name="",
            dataset_size=500,
            hyperparameters={"epochs": 100},
            metrics={"map_50": 0.87},
            model_path="models/yolov8n_custom.pt",
            training_time=3600
        )
        
        with pytest.raises(ValueError, match="model_name必须为非空字符串"):
            record.validate()
    
    def test_training_record_validation_invalid_dataset_size(self):
        """测试无效dataset_size的验证"""
        record = TrainingRecord(
            model_name="yolov8n_custom",
            dataset_size=0,
            hyperparameters={"epochs": 100},
            metrics={"map_50": 0.87},
            model_path="models/yolov8n_custom.pt",
            training_time=3600
        )
        
        with pytest.raises(ValueError, match="dataset_size必须为正整数"):
            record.validate()
    
    def test_training_record_validation_invalid_hyperparameters(self):
        """测试无效hyperparameters的验证"""
        record = TrainingRecord(
            model_name="yolov8n_custom",
            dataset_size=500,
            hyperparameters="not a dict",
            metrics={"map_50": 0.87},
            model_path="models/yolov8n_custom.pt",
            training_time=3600
        )
        
        with pytest.raises(ValueError, match="hyperparameters必须为字典类型"):
            record.validate()
    
    def test_training_record_validation_invalid_metrics_type(self):
        """测试无效metrics类型的验证"""
        record = TrainingRecord(
            model_name="yolov8n_custom",
            dataset_size=500,
            hyperparameters={"epochs": 100},
            metrics="not a dict",
            model_path="models/yolov8n_custom.pt",
            training_time=3600
        )
        
        with pytest.raises(ValueError, match="metrics必须为字典类型"):
            record.validate()
    
    def test_training_record_validation_invalid_metrics_values(self):
        """测试metrics中包含非数值类型的验证"""
        record = TrainingRecord(
            model_name="yolov8n_custom",
            dataset_size=500,
            hyperparameters={"epochs": 100},
            metrics={"map_50": "not a number"},
            model_path="models/yolov8n_custom.pt",
            training_time=3600
        )
        
        with pytest.raises(ValueError, match="metrics中的值必须为数值类型"):
            record.validate()
    
    def test_training_record_validation_negative_training_time(self):
        """测试负数training_time的验证"""
        record = TrainingRecord(
            model_name="yolov8n_custom",
            dataset_size=500,
            hyperparameters={"epochs": 100},
            metrics={"map_50": 0.87},
            model_path="models/yolov8n_custom.pt",
            training_time=-100
        )
        
        with pytest.raises(ValueError, match="training_time必须为非负整数"):
            record.validate()
    
    def test_training_record_to_dict(self):
        """测试TrainingRecord转换为字典"""
        record = TrainingRecord(
            model_name="yolov8n_custom",
            dataset_size=500,
            hyperparameters={
                "epochs": 100,
                "batch_size": 16,
                "learning_rate": 0.001
            },
            metrics={
                "map_50": 0.87,
                "precision": 0.89,
                "recall": 0.85
            },
            model_path="models/yolov8n_custom.pt",
            training_time=3600
        )
        
        result = record.to_dict()
        
        assert result['model_name'] == "yolov8n_custom"
        assert result['dataset_size'] == 500
        assert result['hyperparameters']['epochs'] == 100
        assert result['metrics']['map_50'] == 0.87
        assert result['model_path'] == "models/yolov8n_custom.pt"
        assert result['training_time'] == 3600
    
    def test_training_record_from_dict(self):
        """测试从字典创建TrainingRecord"""
        data = {
            'model_name': "yolov8n_custom",
            'dataset_size': 500,
            'hyperparameters': {
                "epochs": 100,
                "batch_size": 16,
                "learning_rate": 0.001
            },
            'metrics': {
                "map_50": 0.87,
                "precision": 0.89,
                "recall": 0.85
            },
            'model_path': "models/yolov8n_custom.pt",
            'training_time': 3600
        }
        
        record = TrainingRecord.from_dict(data)
        
        assert record.model_name == "yolov8n_custom"
        assert record.dataset_size == 500
        assert record.hyperparameters["epochs"] == 100
        assert record.metrics["map_50"] == 0.87
        assert record.model_path == "models/yolov8n_custom.pt"
        assert record.training_time == 3600
    
    def test_training_record_serialization_roundtrip(self):
        """测试TrainingRecord序列化和反序列化的往返转换"""
        original = TrainingRecord(
            model_name="yolov8n_custom",
            dataset_size=500,
            hyperparameters={
                "epochs": 100,
                "batch_size": 16,
                "learning_rate": 0.001,
                "optimizer": "AdamW"
            },
            metrics={
                "map_50": 0.87,
                "map_95": 0.65,
                "precision": 0.89,
                "recall": 0.85,
                "f1_score": 0.87
            },
            model_path="models/yolov8n_custom.pt",
            training_time=3600
        )
        
        # 序列化
        data = original.to_dict()
        
        # 反序列化
        restored = TrainingRecord.from_dict(data)
        
        assert restored.model_name == original.model_name
        assert restored.dataset_size == original.dataset_size
        assert restored.hyperparameters == original.hyperparameters
        assert restored.metrics == original.metrics
        assert restored.model_path == original.model_path
        assert restored.training_time == original.training_time


# ============================================================================
# Property-Based Tests using Hypothesis
# Feature: hardware-parts-recognition, Property 6: 数据格式标准化
# ============================================================================

from hypothesis import given, strategies as st, settings
import json


# Hypothesis strategies for generating test data
@st.composite
def detection_strategy(draw):
    """生成有效的Detection对象数据"""
    class_id = draw(st.integers(min_value=0, max_value=100))
    class_name = draw(st.text(min_size=1, max_size=50, alphabet=st.characters(blacklist_characters='\x00')))
    confidence = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    x = draw(st.floats(min_value=0.0, max_value=10000.0, allow_nan=False, allow_infinity=False))
    y = draw(st.floats(min_value=0.0, max_value=10000.0, allow_nan=False, allow_infinity=False))
    width = draw(st.floats(min_value=0.1, max_value=10000.0, allow_nan=False, allow_infinity=False))
    height = draw(st.floats(min_value=0.1, max_value=10000.0, allow_nan=False, allow_infinity=False))
    bbox = (x, y, width, height)
    timestamp = datetime.now()
    
    return Detection(
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
        bbox=bbox,
        timestamp=timestamp
    )


@st.composite
def hardware_part_strategy(draw):
    """生成有效的HardwarePart对象数据"""
    part_id = draw(st.integers(min_value=0, max_value=1000))
    name = draw(st.text(min_size=1, max_size=100, alphabet=st.characters(blacklist_characters='\x00')))
    category = draw(st.text(min_size=1, max_size=50, alphabet=st.characters(blacklist_characters='\x00')))
    specification = draw(st.text(min_size=1, max_size=200, alphabet=st.characters(blacklist_characters='\x00')))
    description = draw(st.text(min_size=1, max_size=500, alphabet=st.characters(blacklist_characters='\x00')))
    image_path = draw(st.one_of(
        st.none(),
        st.text(min_size=1, max_size=200, alphabet=st.characters(blacklist_characters='\x00'))
    ))
    
    return HardwarePart(
        id=part_id,
        name=name,
        category=category,
        specification=specification,
        description=description,
        image_path=image_path
    )


@st.composite
def training_record_strategy(draw):
    """生成有效的TrainingRecord对象数据"""
    model_name = draw(st.text(min_size=1, max_size=100, alphabet=st.characters(blacklist_characters='\x00')))
    dataset_size = draw(st.integers(min_value=1, max_value=100000))
    
    # 生成hyperparameters字典
    hyperparameters = {
        "epochs": draw(st.integers(min_value=1, max_value=1000)),
        "batch_size": draw(st.integers(min_value=1, max_value=256)),
        "learning_rate": draw(st.floats(min_value=0.00001, max_value=0.1, allow_nan=False, allow_infinity=False))
    }
    
    # 生成metrics字典（只包含数值类型）
    metrics = {
        "map_50": draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)),
        "precision": draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)),
        "recall": draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    }
    
    model_path = draw(st.text(min_size=1, max_size=200, alphabet=st.characters(blacklist_characters='\x00')))
    training_time = draw(st.integers(min_value=0, max_value=86400))
    
    return TrainingRecord(
        model_name=model_name,
        dataset_size=dataset_size,
        hyperparameters=hyperparameters,
        metrics=metrics,
        model_path=model_path,
        training_time=training_time
    )


class TestDetectionProperties:
    """Detection数据类的属性测试"""
    
    @given(detection_strategy())
    @settings(max_examples=100)
    def test_detection_validation_always_succeeds_for_valid_data(self, detection):
        """
        属性: 对于任何有效的Detection数据，验证应当总是成功
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        assert detection.validate() is True
    
    @given(detection_strategy())
    @settings(max_examples=100)
    def test_detection_serialization_preserves_data(self, detection):
        """
        属性: Detection序列化和反序列化应当保持数据完整性
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        # 序列化
        data_dict = detection.to_dict()
        
        # 反序列化
        restored = Detection.from_dict(data_dict)
        
        # 验证所有字段保持一致
        assert restored.class_id == detection.class_id
        assert restored.class_name == detection.class_name
        assert abs(restored.confidence - detection.confidence) < 1e-9
        assert len(restored.bbox) == len(detection.bbox)
        for i in range(4):
            assert abs(restored.bbox[i] - detection.bbox[i]) < 1e-9
        assert restored.timestamp == detection.timestamp
    
    @given(detection_strategy())
    @settings(max_examples=100)
    def test_detection_to_dict_produces_json_serializable_output(self, detection):
        """
        属性: Detection.to_dict()的输出应当可以被JSON序列化
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        data_dict = detection.to_dict()
        
        # 尝试JSON序列化，不应抛出异常
        json_str = json.dumps(data_dict)
        
        # 验证可以反序列化
        parsed = json.loads(json_str)
        assert parsed is not None
        assert 'class_id' in parsed
        assert 'class_name' in parsed
        assert 'confidence' in parsed
        assert 'bbox' in parsed
        assert 'timestamp' in parsed
    
    @given(detection_strategy())
    @settings(max_examples=100)
    def test_detection_dict_contains_all_required_fields(self, detection):
        """
        属性: Detection.to_dict()应当包含所有必需字段
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        data_dict = detection.to_dict()
        
        required_fields = ['class_id', 'class_name', 'confidence', 'bbox', 'timestamp']
        for field in required_fields:
            assert field in data_dict, f"缺少必需字段: {field}"
    
    @given(detection_strategy())
    @settings(max_examples=100)
    def test_detection_bbox_format_consistency(self, detection):
        """
        属性: Detection的bbox在序列化后应当保持格式一致性（列表格式，4个元素）
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        data_dict = detection.to_dict()
        
        assert isinstance(data_dict['bbox'], list)
        assert len(data_dict['bbox']) == 4
        for coord in data_dict['bbox']:
            assert isinstance(coord, (int, float))


class TestHardwarePartProperties:
    """HardwarePart数据类的属性测试"""
    
    @given(hardware_part_strategy())
    @settings(max_examples=100)
    def test_hardware_part_validation_always_succeeds_for_valid_data(self, part):
        """
        属性: 对于任何有效的HardwarePart数据，验证应当总是成功
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        assert part.validate() is True
    
    @given(hardware_part_strategy())
    @settings(max_examples=100)
    def test_hardware_part_serialization_preserves_data(self, part):
        """
        属性: HardwarePart序列化和反序列化应当保持数据完整性
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        # 序列化
        data_dict = part.to_dict()
        
        # 反序列化
        restored = HardwarePart.from_dict(data_dict)
        
        # 验证所有字段保持一致
        assert restored.id == part.id
        assert restored.name == part.name
        assert restored.category == part.category
        assert restored.specification == part.specification
        assert restored.description == part.description
        assert restored.image_path == part.image_path
    
    @given(hardware_part_strategy())
    @settings(max_examples=100)
    def test_hardware_part_to_dict_produces_json_serializable_output(self, part):
        """
        属性: HardwarePart.to_dict()的输出应当可以被JSON序列化
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        data_dict = part.to_dict()
        
        # 尝试JSON序列化，不应抛出异常
        json_str = json.dumps(data_dict)
        
        # 验证可以反序列化
        parsed = json.loads(json_str)
        assert parsed is not None
        assert 'id' in parsed
        assert 'name' in parsed
        assert 'category' in parsed
    
    @given(hardware_part_strategy())
    @settings(max_examples=100)
    def test_hardware_part_dict_contains_all_required_fields(self, part):
        """
        属性: HardwarePart.to_dict()应当包含所有必需字段
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        data_dict = part.to_dict()
        
        required_fields = ['id', 'name', 'category', 'specification', 'description', 'image_path']
        for field in required_fields:
            assert field in data_dict, f"缺少必需字段: {field}"
    
    @given(hardware_part_strategy())
    @settings(max_examples=100)
    def test_hardware_part_optional_image_path_handling(self, part):
        """
        属性: HardwarePart的image_path字段应当正确处理None值
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        data_dict = part.to_dict()
        
        # image_path可以是None或字符串
        assert data_dict['image_path'] is None or isinstance(data_dict['image_path'], str)


class TestTrainingRecordProperties:
    """TrainingRecord数据类的属性测试"""
    
    @given(training_record_strategy())
    @settings(max_examples=100)
    def test_training_record_validation_always_succeeds_for_valid_data(self, record):
        """
        属性: 对于任何有效的TrainingRecord数据，验证应当总是成功
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        assert record.validate() is True
    
    @given(training_record_strategy())
    @settings(max_examples=100)
    def test_training_record_serialization_preserves_data(self, record):
        """
        属性: TrainingRecord序列化和反序列化应当保持数据完整性
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        # 序列化
        data_dict = record.to_dict()
        
        # 反序列化
        restored = TrainingRecord.from_dict(data_dict)
        
        # 验证所有字段保持一致
        assert restored.model_name == record.model_name
        assert restored.dataset_size == record.dataset_size
        assert restored.hyperparameters == record.hyperparameters
        assert restored.model_path == record.model_path
        assert restored.training_time == record.training_time
        
        # 验证metrics字典
        for key in record.metrics:
            assert key in restored.metrics
            assert abs(restored.metrics[key] - record.metrics[key]) < 1e-9
    
    @given(training_record_strategy())
    @settings(max_examples=100)
    def test_training_record_to_dict_produces_json_serializable_output(self, record):
        """
        属性: TrainingRecord.to_dict()的输出应当可以被JSON序列化
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        data_dict = record.to_dict()
        
        # 尝试JSON序列化，不应抛出异常
        json_str = json.dumps(data_dict)
        
        # 验证可以反序列化
        parsed = json.loads(json_str)
        assert parsed is not None
        assert 'model_name' in parsed
        assert 'dataset_size' in parsed
        assert 'hyperparameters' in parsed
        assert 'metrics' in parsed
    
    @given(training_record_strategy())
    @settings(max_examples=100)
    def test_training_record_dict_contains_all_required_fields(self, record):
        """
        属性: TrainingRecord.to_dict()应当包含所有必需字段
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        data_dict = record.to_dict()
        
        required_fields = ['model_name', 'dataset_size', 'hyperparameters', 'metrics', 'model_path', 'training_time']
        for field in required_fields:
            assert field in data_dict, f"缺少必需字段: {field}"
    
    @given(training_record_strategy())
    @settings(max_examples=100)
    def test_training_record_metrics_are_numeric(self, record):
        """
        属性: TrainingRecord的metrics字典中所有值应当是数值类型
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        data_dict = record.to_dict()
        
        for key, value in data_dict['metrics'].items():
            assert isinstance(value, (int, float)), f"metrics['{key}']不是数值类型: {type(value)}"
    
    @given(training_record_strategy())
    @settings(max_examples=100)
    def test_training_record_hyperparameters_is_dict(self, record):
        """
        属性: TrainingRecord的hyperparameters应当是字典类型
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        data_dict = record.to_dict()
        
        assert isinstance(data_dict['hyperparameters'], dict)


class TestCrossModelProperties:
    """跨数据模型的属性测试"""
    
    @given(
        st.one_of(
            detection_strategy(),
            hardware_part_strategy(),
            training_record_strategy()
        )
    )
    @settings(max_examples=100)
    def test_all_models_support_validation(self, model):
        """
        属性: 所有数据模型都应当支持validate()方法并返回True
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        assert hasattr(model, 'validate')
        assert callable(model.validate)
        assert model.validate() is True
    
    @given(
        st.one_of(
            detection_strategy(),
            hardware_part_strategy(),
            training_record_strategy()
        )
    )
    @settings(max_examples=100)
    def test_all_models_support_serialization(self, model):
        """
        属性: 所有数据模型都应当支持to_dict()和from_dict()方法
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        # 验证to_dict方法存在
        assert hasattr(model, 'to_dict')
        assert callable(model.to_dict)
        
        # 验证from_dict方法存在
        assert hasattr(model.__class__, 'from_dict')
        assert callable(model.__class__.from_dict)
        
        # 验证序列化和反序列化
        data_dict = model.to_dict()
        assert isinstance(data_dict, dict)
        
        restored = model.__class__.from_dict(data_dict)
        assert restored is not None
    
    @given(
        st.one_of(
            detection_strategy(),
            hardware_part_strategy(),
            training_record_strategy()
        )
    )
    @settings(max_examples=100)
    def test_all_models_produce_json_compatible_dicts(self, model):
        """
        属性: 所有数据模型的to_dict()输出都应当兼容JSON序列化
        Feature: hardware-parts-recognition, Property 6: 数据格式标准化
        """
        data_dict = model.to_dict()
        
        # 尝试JSON序列化，不应抛出异常
        json_str = json.dumps(data_dict)
        assert json_str is not None
        
        # 验证可以反序列化
        parsed = json.loads(json_str)
        assert parsed is not None
        assert isinstance(parsed, dict)
