"""
数据管理类
负责JSON文件读写、CSV检测结果记录和配件信息管理
"""

import json
import csv
import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from .data_models import Detection, HardwarePart, TrainingRecord


class DataManager:
    """
    数据管理器类
    提供JSON/CSV文件操作和数据管理功能
    """
    
    def __init__(self, data_dir: str = "data"):
        """
        初始化数据管理器
        
        Args:
            data_dir: 数据目录路径，默认为"data"
        """
        self.data_dir = Path(data_dir)
        self.parts_info_path = self.data_dir / "parts_info" / "hardware_parts.json"
        self.detection_results_path = self.data_dir / "results" / "detection_results.csv"
        self.training_history_path = self.data_dir / "results" / "training_history.json"
        self.config_path = self.data_dir / "config" / "config.json"
        
        # 确保必要的目录存在
        self._ensure_directories()
    
    def _ensure_directories(self) -> None:
        """
        确保所有必要的目录存在
        """
        directories = [
            self.data_dir / "parts_info",
            self.data_dir / "results",
            self.data_dir / "config",
            self.data_dir / "models",
            self.data_dir / "datasets",
            self.data_dir / "reference_images"
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    def load_parts_info(self) -> List[HardwarePart]:
        """
        从JSON文件加载配件信息
        
        Returns:
            List[HardwarePart]: 配件信息列表
            
        Raises:
            FileNotFoundError: 当配件信息文件不存在时
            json.JSONDecodeError: 当JSON格式错误时
            ValueError: 当数据验证失败时
        """
        if not self.parts_info_path.exists():
            raise FileNotFoundError(f"配件信息文件不存在: {self.parts_info_path}")
        
        try:
            with open(self.parts_info_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            parts = []
            for part_data in data.get('parts', []):
                part = HardwarePart.from_dict(part_data)
                part.validate()
                parts.append(part)
            
            return parts
        
        except json.JSONDecodeError as e:
            raise json.JSONDecodeError(
                f"配件信息JSON格式错误: {e.msg}",
                e.doc,
                e.pos
            )
        except KeyError as e:
            raise ValueError(f"配件信息数据缺少必需字段: {e}")
    
    def save_parts_info(self, parts: List[HardwarePart]) -> None:
        """
        保存配件信息到JSON文件
        
        Args:
            parts: 配件信息列表
            
        Raises:
            ValueError: 当数据验证失败时
        """
        # 验证所有配件信息
        for part in parts:
            part.validate()
        
        data = {
            'parts': [part.to_dict() for part in parts]
        }
        
        with open(self.parts_info_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def save_detection_result(self, detection: Detection, image_path: str,
                             detection_time_ms: float, model_version: str) -> None:
        """
        保存检测结果到CSV文件
        
        Args:
            detection: 检测结果对象
            image_path: 图像路径
            detection_time_ms: 检测耗时（毫秒）
            model_version: 模型版本
            
        Raises:
            ValueError: 当数据验证失败时
        """
        # 验证检测结果
        detection.validate()
        
        # 检查CSV文件是否存在，如果不存在则创建并写入表头
        file_exists = self.detection_results_path.exists()
        
        with open(self.detection_results_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # 如果文件不存在，写入表头
            if not file_exists:
                writer.writerow([
                    'timestamp',
                    'image_path',
                    'part_category',
                    'confidence',
                    'bbox_x',
                    'bbox_y',
                    'bbox_width',
                    'bbox_height',
                    'detection_time_ms',
                    'model_version'
                ])
            
            # 写入检测结果
            x, y, width, height = detection.bbox
            writer.writerow([
                detection.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                image_path,
                detection.class_name,
                f"{detection.confidence:.4f}",
                f"{x:.2f}",
                f"{y:.2f}",
                f"{width:.2f}",
                f"{height:.2f}",
                f"{detection_time_ms:.2f}",
                model_version
            ])

    def load_detection_history(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        从CSV文件加载检测历史记录
        
        Args:
            limit: 限制返回的记录数量，None表示返回所有记录
            
        Returns:
            List[Dict[str, Any]]: 检测历史记录列表
            
        Raises:
            FileNotFoundError: 当检测结果文件不存在时
        """
        if not self.detection_results_path.exists():
            return []
        
        results = []
        with open(self.detection_results_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                results.append(row)
                if limit and len(results) >= limit:
                    break
        
        return results
    
    def save_training_record(self, record: TrainingRecord) -> None:
        """
        保存训练记录到JSON文件
        
        Args:
            record: 训练记录对象
            
        Raises:
            ValueError: 当数据验证失败时
        """
        # 验证训练记录
        record.validate()
        
        # 加载现有的训练历史
        training_history = self._load_training_history()
        
        # 添加新记录
        training_history['training_sessions'].append(record.to_dict())
        
        # 保存到文件
        with open(self.training_history_path, 'w', encoding='utf-8') as f:
            json.dump(training_history, f, ensure_ascii=False, indent=2)
    
    def _load_training_history(self) -> Dict[str, Any]:
        """
        加载训练历史记录
        
        Returns:
            Dict[str, Any]: 训练历史数据
        """
        if not self.training_history_path.exists():
            return {'training_sessions': []}
        
        try:
            with open(self.training_history_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError:
            return {'training_sessions': []}
    
    def get_training_records(self) -> List[TrainingRecord]:
        """
        获取所有训练记录
        
        Returns:
            List[TrainingRecord]: 训练记录列表
        """
        training_history = self._load_training_history()
        records = []
        
        for session_data in training_history.get('training_sessions', []):
            try:
                record = TrainingRecord.from_dict(session_data)
                records.append(record)
            except (KeyError, ValueError) as e:
                # 跳过无效的记录
                print(f"警告: 跳过无效的训练记录: {e}")
                continue
        
        return records
    
    def get_performance_stats(self, date_range: Optional[Tuple[datetime, datetime]] = None) -> Dict[str, Any]:
        """
        获取性能统计信息
        
        Args:
            date_range: 日期范围元组 (start_date, end_date)，None表示所有记录
            
        Returns:
            Dict[str, Any]: 性能统计信息
        """
        results = self.load_detection_history()
        
        if not results:
            return {
                'total_detections': 0,
                'avg_confidence': 0.0,
                'avg_detection_time_ms': 0.0,
                'detections_by_category': {}
            }
        
        # 过滤日期范围
        if date_range:
            start_date, end_date = date_range
            filtered_results = []
            for result in results:
                timestamp = datetime.strptime(result['timestamp'], '%Y-%m-%d %H:%M:%S')
                if start_date <= timestamp <= end_date:
                    filtered_results.append(result)
            results = filtered_results
        
        if not results:
            return {
                'total_detections': 0,
                'avg_confidence': 0.0,
                'avg_detection_time_ms': 0.0,
                'detections_by_category': {}
            }
        
        # 计算统计信息
        total_detections = len(results)
        total_confidence = sum(float(r['confidence']) for r in results)
        total_time = sum(float(r['detection_time_ms']) for r in results)
        
        # 按类别统计
        detections_by_category = {}
        for result in results:
            category = result['part_category']
            if category not in detections_by_category:
                detections_by_category[category] = 0
            detections_by_category[category] += 1
        
        return {
            'total_detections': total_detections,
            'avg_confidence': total_confidence / total_detections,
            'avg_detection_time_ms': total_time / total_detections,
            'detections_by_category': detections_by_category
        }
    
    def load_config(self) -> Dict[str, Any]:
        """
        加载配置文件
        
        Returns:
            Dict[str, Any]: 配置信息
            
        Raises:
            FileNotFoundError: 当配置文件不存在时
            json.JSONDecodeError: 当JSON格式错误时
        """
        if not self.config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {self.config_path}")
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def save_config(self, config: Dict[str, Any]) -> None:
        """
        保存配置文件
        
        Args:
            config: 配置信息字典
        """
        with open(self.config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
    
    def add_hardware_part(self, part: HardwarePart) -> None:
        """
        添加新的配件信息
        
        Args:
            part: 配件信息对象
            
        Raises:
            ValueError: 当配件ID已存在或数据验证失败时
        """
        # 验证配件信息
        part.validate()
        
        # 加载现有配件信息
        try:
            parts = self.load_parts_info()
        except FileNotFoundError:
            parts = []
        
        # 检查ID是否已存在
        if any(p.id == part.id for p in parts):
            raise ValueError(f"配件ID {part.id} 已存在")
        
        # 添加新配件
        parts.append(part)
        
        # 保存
        self.save_parts_info(parts)
    
    def update_hardware_part(self, part: HardwarePart) -> None:
        """
        更新配件信息
        
        Args:
            part: 配件信息对象
            
        Raises:
            ValueError: 当配件ID不存在或数据验证失败时
        """
        # 验证配件信息
        part.validate()
        
        # 加载现有配件信息
        try:
            parts = self.load_parts_info()
        except FileNotFoundError:
            raise ValueError(f"配件ID {part.id} 不存在")
        
        # 查找并更新配件
        found = False
        for i, p in enumerate(parts):
            if p.id == part.id:
                parts[i] = part
                found = True
                break
        
        if not found:
            raise ValueError(f"配件ID {part.id} 不存在")
        
        # 保存
        self.save_parts_info(parts)
    
    def delete_hardware_part(self, part_id: int) -> None:
        """
        删除配件信息
        
        Args:
            part_id: 配件ID
            
        Raises:
            ValueError: 当配件ID不存在时
        """
        # 加载现有配件信息
        try:
            parts = self.load_parts_info()
        except FileNotFoundError:
            raise ValueError(f"配件ID {part_id} 不存在")
        
        # 查找并删除配件
        original_length = len(parts)
        parts = [p for p in parts if p.id != part_id]
        
        if len(parts) == original_length:
            raise ValueError(f"配件ID {part_id} 不存在")
        
        # 保存
        self.save_parts_info(parts)
    
    def get_hardware_part_by_id(self, part_id: int) -> Optional[HardwarePart]:
        """
        根据ID获取配件信息
        
        Args:
            part_id: 配件ID
            
        Returns:
            Optional[HardwarePart]: 配件信息对象，如果不存在则返回None
        """
        try:
            parts = self.load_parts_info()
            for part in parts:
                if part.id == part_id:
                    return part
            return None
        except FileNotFoundError:
            return None
    
    def get_hardware_part_by_category(self, category: str) -> List[HardwarePart]:
        """
        根据类别获取配件信息列表
        
        Args:
            category: 配件类别
            
        Returns:
            List[HardwarePart]: 配件信息列表
        """
        try:
            parts = self.load_parts_info()
            return [p for p in parts if p.category == category]
        except FileNotFoundError:
            return []
