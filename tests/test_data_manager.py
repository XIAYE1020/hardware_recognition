"""
DataManager类的单元测试
测试JSON/CSV文件操作和配件信息管理功能
"""

import pytest
import json
import csv
import tempfile
import shutil
from pathlib import Path
from datetime import datetime

from src.data.data_manager import DataManager
from src.data.data_models import Detection, HardwarePart, TrainingRecord


@pytest.fixture
def temp_data_dir():
    """创建临时数据目录"""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture
def data_manager(temp_data_dir):
    """创建DataManager实例"""
    return DataManager(temp_data_dir)


@pytest.fixture
def sample_hardware_part():
    """创建示例配件信息"""
    return HardwarePart(
        id=0,
        name="M6六角螺母",
        category="hex_nut",
        specification="M6螺纹，对边距离10mm",
        description="标准六角螺母，用于螺栓连接",
        image_path="data/reference_images/hex_nut.jpg"
    )


@pytest.fixture
def sample_detection():
    """创建示例检测结果"""
    return Detection(
        class_id=0,
        class_name="hex_nut",
        confidence=0.92,
        bbox=(150.0, 200.0, 80.0, 75.0),
        timestamp=datetime.now()
    )


@pytest.fixture
def sample_training_record():
    """创建示例训练记录"""
    return TrainingRecord(
        model_name="yolov8n_custom",
        dataset_size=500,
        hyperparameters={
            "epochs": 100,
            "batch_size": 16,
            "learning_rate": 0.001
        },
        metrics={
            "map_50": 0.87,
            "precision_avg": 0.89,
            "recall_avg": 0.85
        },
        model_path="models/yolov8n_custom.pt",
        training_time=3600
    )


class TestDataManagerInit:
    """测试DataManager初始化"""
    
    def test_init_creates_directories(self, temp_data_dir):
        """测试初始化时创建必要的目录"""
        manager = DataManager(temp_data_dir)
        
        assert (Path(temp_data_dir) / "parts_info").exists()
        assert (Path(temp_data_dir) / "results").exists()
        assert (Path(temp_data_dir) / "config").exists()
        assert (Path(temp_data_dir) / "models").exists()
        assert (Path(temp_data_dir) / "datasets").exists()
        assert (Path(temp_data_dir) / "reference_images").exists()


class TestPartsInfoManagement:
    """测试配件信息管理功能"""
    
    def test_save_and_load_parts_info(self, data_manager, sample_hardware_part):
        """测试保存和加载配件信息"""
        # 保存配件信息
        data_manager.save_parts_info([sample_hardware_part])
        
        # 加载配件信息
        parts = data_manager.load_parts_info()
        
        assert len(parts) == 1
        assert parts[0].id == sample_hardware_part.id
        assert parts[0].name == sample_hardware_part.name
        assert parts[0].category == sample_hardware_part.category
    
    def test_load_parts_info_file_not_found(self, data_manager):
        """测试加载不存在的配件信息文件"""
        with pytest.raises(FileNotFoundError):
            data_manager.load_parts_info()
    
    def test_add_hardware_part(self, data_manager, sample_hardware_part):
        """测试添加配件信息"""
        data_manager.add_hardware_part(sample_hardware_part)
        
        parts = data_manager.load_parts_info()
        assert len(parts) == 1
        assert parts[0].id == sample_hardware_part.id
    
    def test_add_duplicate_hardware_part(self, data_manager, sample_hardware_part):
        """测试添加重复ID的配件信息"""
        data_manager.add_hardware_part(sample_hardware_part)
        
        with pytest.raises(ValueError, match="配件ID .* 已存在"):
            data_manager.add_hardware_part(sample_hardware_part)
    
    def test_update_hardware_part(self, data_manager, sample_hardware_part):
        """测试更新配件信息"""
        data_manager.add_hardware_part(sample_hardware_part)
        
        # 更新配件信息
        updated_part = HardwarePart(
            id=0,
            name="M8六角螺母",
            category="hex_nut",
            specification="M8螺纹",
            description="更新后的描述"
        )
        data_manager.update_hardware_part(updated_part)
        
        parts = data_manager.load_parts_info()
        assert len(parts) == 1
        assert parts[0].name == "M8六角螺母"
        assert parts[0].description == "更新后的描述"
    
    def test_update_nonexistent_hardware_part(self, data_manager, sample_hardware_part):
        """测试更新不存在的配件信息"""
        with pytest.raises(ValueError, match="配件ID .* 不存在"):
            data_manager.update_hardware_part(sample_hardware_part)
    
    def test_delete_hardware_part(self, data_manager, sample_hardware_part):
        """测试删除配件信息"""
        data_manager.add_hardware_part(sample_hardware_part)
        data_manager.delete_hardware_part(sample_hardware_part.id)
        
        parts = data_manager.load_parts_info()
        assert len(parts) == 0
    
    def test_delete_nonexistent_hardware_part(self, data_manager):
        """测试删除不存在的配件信息"""
        with pytest.raises(ValueError, match="配件ID .* 不存在"):
            data_manager.delete_hardware_part(999)
    
    def test_get_hardware_part_by_id(self, data_manager, sample_hardware_part):
        """测试根据ID获取配件信息"""
        data_manager.add_hardware_part(sample_hardware_part)
        
        part = data_manager.get_hardware_part_by_id(0)
        assert part is not None
        assert part.id == 0
        assert part.name == sample_hardware_part.name
    
    def test_get_nonexistent_hardware_part_by_id(self, data_manager):
        """测试获取不存在的配件信息"""
        part = data_manager.get_hardware_part_by_id(999)
        assert part is None
    
    def test_get_hardware_part_by_category(self, data_manager):
        """测试根据类别获取配件信息"""
        part1 = HardwarePart(
            id=0, name="M6螺母", category="hex_nut",
            specification="M6", description="描述1"
        )
        part2 = HardwarePart(
            id=1, name="M8螺母", category="hex_nut",
            specification="M8", description="描述2"
        )
        part3 = HardwarePart(
            id=2, name="十字螺丝", category="cross_screw",
            specification="M6", description="描述3"
        )
        
        data_manager.save_parts_info([part1, part2, part3])
        
        hex_nuts = data_manager.get_hardware_part_by_category("hex_nut")
        assert len(hex_nuts) == 2
        assert all(p.category == "hex_nut" for p in hex_nuts)


class TestDetectionResults:
    """测试检测结果记录功能"""
    
    def test_save_detection_result(self, data_manager, sample_detection):
        """测试保存检测结果"""
        data_manager.save_detection_result(
            detection=sample_detection,
            image_path="test_images/img001.jpg",
            detection_time_ms=45.5,
            model_version="yolov8n_custom"
        )
        
        # 验证CSV文件存在
        assert data_manager.detection_results_path.exists()
        
        # 读取CSV文件验证内容
        with open(data_manager.detection_results_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            
            assert len(rows) == 1
            assert rows[0]['part_category'] == "hex_nut"
            assert float(rows[0]['confidence']) == pytest.approx(0.92, rel=1e-3)
            assert rows[0]['model_version'] == "yolov8n_custom"
    
    def test_save_multiple_detection_results(self, data_manager, sample_detection):
        """测试保存多个检测结果"""
        for i in range(3):
            data_manager.save_detection_result(
                detection=sample_detection,
                image_path=f"test_images/img{i:03d}.jpg",
                detection_time_ms=45.5 + i,
                model_version="yolov8n_custom"
            )
        
        results = data_manager.load_detection_history()
        assert len(results) == 3
    
    def test_load_detection_history(self, data_manager, sample_detection):
        """测试加载检测历史记录"""
        data_manager.save_detection_result(
            detection=sample_detection,
            image_path="test_images/img001.jpg",
            detection_time_ms=45.5,
            model_version="yolov8n_custom"
        )
        
        results = data_manager.load_detection_history()
        assert len(results) == 1
        assert results[0]['part_category'] == "hex_nut"
    
    def test_load_detection_history_with_limit(self, data_manager, sample_detection):
        """测试限制加载的检测历史记录数量"""
        for i in range(5):
            data_manager.save_detection_result(
                detection=sample_detection,
                image_path=f"test_images/img{i:03d}.jpg",
                detection_time_ms=45.5,
                model_version="yolov8n_custom"
            )
        
        results = data_manager.load_detection_history(limit=3)
        assert len(results) == 3
    
    def test_load_detection_history_empty(self, data_manager):
        """测试加载空的检测历史记录"""
        results = data_manager.load_detection_history()
        assert len(results) == 0


class TestTrainingRecords:
    """测试训练记录功能"""
    
    def test_save_training_record(self, data_manager, sample_training_record):
        """测试保存训练记录"""
        data_manager.save_training_record(sample_training_record)
        
        # 验证JSON文件存在
        assert data_manager.training_history_path.exists()
        
        # 读取JSON文件验证内容
        with open(data_manager.training_history_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
            assert 'training_sessions' in data
            assert len(data['training_sessions']) == 1
            assert data['training_sessions'][0]['model_name'] == "yolov8n_custom"
    
    def test_save_multiple_training_records(self, data_manager, sample_training_record):
        """测试保存多个训练记录"""
        for i in range(3):
            record = TrainingRecord(
                model_name=f"model_{i}",
                dataset_size=500 + i * 100,
                hyperparameters={"epochs": 100},
                metrics={"map_50": 0.85 + i * 0.01},
                model_path=f"models/model_{i}.pt",
                training_time=3600
            )
            data_manager.save_training_record(record)
        
        records = data_manager.get_training_records()
        assert len(records) == 3
    
    def test_get_training_records(self, data_manager, sample_training_record):
        """测试获取训练记录"""
        data_manager.save_training_record(sample_training_record)
        
        records = data_manager.get_training_records()
        assert len(records) == 1
        assert records[0].model_name == "yolov8n_custom"
        assert records[0].dataset_size == 500


class TestPerformanceStats:
    """测试性能统计功能"""
    
    def test_get_performance_stats(self, data_manager, sample_detection):
        """测试获取性能统计信息"""
        # 保存多个检测结果
        for i in range(5):
            detection = Detection(
                class_id=i % 2,
                class_name="hex_nut" if i % 2 == 0 else "cross_screw",
                confidence=0.85 + i * 0.02,
                bbox=(100.0, 100.0, 50.0, 50.0),
                timestamp=datetime.now()
            )
            data_manager.save_detection_result(
                detection=detection,
                image_path=f"test_images/img{i:03d}.jpg",
                detection_time_ms=40.0 + i * 5,
                model_version="yolov8n_custom"
            )
        
        stats = data_manager.get_performance_stats()
        
        assert stats['total_detections'] == 5
        assert stats['avg_confidence'] > 0
        assert stats['avg_detection_time_ms'] > 0
        assert 'hex_nut' in stats['detections_by_category']
        assert 'cross_screw' in stats['detections_by_category']
    
    def test_get_performance_stats_empty(self, data_manager):
        """测试获取空的性能统计信息"""
        stats = data_manager.get_performance_stats()
        
        assert stats['total_detections'] == 0
        assert stats['avg_confidence'] == 0.0
        assert stats['avg_detection_time_ms'] == 0.0
        assert stats['detections_by_category'] == {}


class TestConfigManagement:
    """测试配置文件管理功能"""
    
    def test_save_and_load_config(self, data_manager):
        """测试保存和加载配置文件"""
        config = {
            "model_config": {
                "model_name": "yolov8n.pt",
                "confidence_threshold": 0.5
            },
            "class_names": ["hex_nut", "cross_screw"]
        }
        
        data_manager.save_config(config)
        loaded_config = data_manager.load_config()
        
        assert loaded_config == config
    
    def test_load_config_file_not_found(self, data_manager):
        """测试加载不存在的配置文件"""
        with pytest.raises(FileNotFoundError):
            data_manager.load_config()
