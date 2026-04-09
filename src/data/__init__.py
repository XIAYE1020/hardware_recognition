"""
Data module for data management and processing
"""

from .data_models import Detection, HardwarePart, TrainingRecord
from .data_manager import DataManager

__all__ = ['Detection', 'HardwarePart', 'TrainingRecord', 'DataManager']