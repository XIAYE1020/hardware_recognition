"""
数据模型类
定义系统中使用的核心数据结构，包括检测结果、配件信息和训练记录
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Tuple, Optional, Dict, Any
import json


@dataclass
class Detection:
    """
    检测结果数据类
    存储单个目标检测的结果信息
    """
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # (x, y, width, height)
    timestamp: datetime

    def validate(self) -> bool:
        """
        验证检测结果数据的有效性
        
        Returns:
            bool: 数据是否有效
            
        Raises:
            ValueError: 当数据无效时抛出异常
        """
        if self.class_id < 0:
            raise ValueError(f"class_id必须为非负整数，当前值: {self.class_id}")
        
        if not self.class_name or not isinstance(self.class_name, str):
            raise ValueError(f"class_name必须为非空字符串，当前值: {self.class_name}")
        
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence必须在0.0到1.0之间，当前值: {self.confidence}")
        
        if len(self.bbox) != 4:
            raise ValueError(f"bbox必须包含4个元素(x, y, width, height)，当前长度: {len(self.bbox)}")
        
        x, y, width, height = self.bbox
        if width <= 0 or height <= 0:
            raise ValueError(f"bbox的宽度和高度必须为正数，当前值: width={width}, height={height}")
        
        if x < 0 or y < 0:
            raise ValueError(f"bbox的x和y坐标必须为非负数，当前值: x={x}, y={y}")
        
        if not isinstance(self.timestamp, datetime):
            raise ValueError(f"timestamp必须为datetime对象，当前类型: {type(self.timestamp)}")
        
        return True

    def to_dict(self) -> Dict[str, Any]:
        """
        将检测结果转换为字典格式，用于JSON序列化
        
        Returns:
            Dict[str, Any]: 字典格式的检测结果
        """
        return {
            'class_id': self.class_id,
            'class_name': self.class_name,
            'confidence': self.confidence,
            'bbox': list(self.bbox),
            'timestamp': self.timestamp.isoformat()
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Detection':
        """
        从字典创建Detection对象
        
        Args:
            data: 包含检测结果信息的字典
            
        Returns:
            Detection: 创建的Detection对象
        """
        return cls(
            class_id=data['class_id'],
            class_name=data['class_name'],
            confidence=data['confidence'],
            bbox=tuple(data['bbox']),
            timestamp=datetime.fromisoformat(data['timestamp'])
        )


@dataclass
class HardwarePart:
    """
    五金配件信息数据类
    存储配件的详细信息
    """
    id: int
    name: str
    category: str
    specification: str
    description: str
    image_path: Optional[str] = None

    def validate(self) -> bool:
        """
        验证配件信息数据的有效性
        
        Returns:
            bool: 数据是否有效
            
        Raises:
            ValueError: 当数据无效时抛出异常
        """
        if self.id < 0:
            raise ValueError(f"id必须为非负整数，当前值: {self.id}")
        
        if not self.name or not isinstance(self.name, str):
            raise ValueError(f"name必须为非空字符串，当前值: {self.name}")
        
        if not self.category or not isinstance(self.category, str):
            raise ValueError(f"category必须为非空字符串，当前值: {self.category}")
        
        if not self.specification or not isinstance(self.specification, str):
            raise ValueError(f"specification必须为非空字符串，当前值: {self.specification}")
        
        if not self.description or not isinstance(self.description, str):
            raise ValueError(f"description必须为非空字符串，当前值: {self.description}")
        
        if self.image_path is not None and not isinstance(self.image_path, str):
            raise ValueError(f"image_path必须为字符串或None，当前类型: {type(self.image_path)}")
        
        return True

    def to_dict(self) -> Dict[str, Any]:
        """
        将配件信息转换为字典格式，用于JSON序列化
        
        Returns:
            Dict[str, Any]: 字典格式的配件信息
        """
        return {
            'id': self.id,
            'name': self.name,
            'category': self.category,
            'specification': self.specification,
            'description': self.description,
            'image_path': self.image_path
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'HardwarePart':
        """
        从字典创建HardwarePart对象
        
        Args:
            data: 包含配件信息的字典
            
        Returns:
            HardwarePart: 创建的HardwarePart对象
        """
        return cls(
            id=data['id'],
            name=data['name'],
            category=data['category'],
            specification=data['specification'],
            description=data['description'],
            image_path=data.get('image_path')
        )


@dataclass
class TrainingRecord:
    """
    训练记录数据类
    存储模型训练过程的详细信息
    """
    model_name: str
    dataset_size: int
    hyperparameters: Dict[str, Any]
    metrics: Dict[str, float]
    model_path: str
    training_time: int  # 训练时间（秒）

    def validate(self) -> bool:
        """
        验证训练记录数据的有效性
        
        Returns:
            bool: 数据是否有效
            
        Raises:
            ValueError: 当数据无效时抛出异常
        """
        if not self.model_name or not isinstance(self.model_name, str):
            raise ValueError(f"model_name必须为非空字符串，当前值: {self.model_name}")
        
        if self.dataset_size <= 0:
            raise ValueError(f"dataset_size必须为正整数，当前值: {self.dataset_size}")
        
        if not isinstance(self.hyperparameters, dict):
            raise ValueError(f"hyperparameters必须为字典类型，当前类型: {type(self.hyperparameters)}")
        
        if not isinstance(self.metrics, dict):
            raise ValueError(f"metrics必须为字典类型，当前类型: {type(self.metrics)}")
        
        # 验证metrics中的值都是数值类型
        for key, value in self.metrics.items():
            if not isinstance(value, (int, float)):
                raise ValueError(f"metrics中的值必须为数值类型，键'{key}'的值类型为: {type(value)}")
        
        if not self.model_path or not isinstance(self.model_path, str):
            raise ValueError(f"model_path必须为非空字符串，当前值: {self.model_path}")
        
        if self.training_time < 0:
            raise ValueError(f"training_time必须为非负整数，当前值: {self.training_time}")
        
        return True

    def to_dict(self) -> Dict[str, Any]:
        """
        将训练记录转换为字典格式，用于JSON序列化
        
        Returns:
            Dict[str, Any]: 字典格式的训练记录
        """
        return {
            'model_name': self.model_name,
            'dataset_size': self.dataset_size,
            'hyperparameters': self.hyperparameters,
            'metrics': self.metrics,
            'model_path': self.model_path,
            'training_time': self.training_time
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TrainingRecord':
        """
        从字典创建TrainingRecord对象
        
        Args:
            data: 包含训练记录信息的字典
            
        Returns:
            TrainingRecord: 创建的TrainingRecord对象
        """
        return cls(
            model_name=data['model_name'],
            dataset_size=data['dataset_size'],
            hyperparameters=data['hyperparameters'],
            metrics=data['metrics'],
            model_path=data['model_path'],
            training_time=data['training_time']
        )
