#!/usr/bin/env python3
"""
基础设置测试脚本
测试项目基础功能是否正常工作
"""

import sys
import os
from pathlib import Path

# 添加src目录到Python路径
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_config_loader():
    """测试配置加载器"""
    from src.utils.config_loader import config

    config_data = config.load_config()
    assert isinstance(config_data, dict)
    assert len(config_data) > 0

    model_config = config.model_config
    assert isinstance(model_config, dict)
    assert (
        "model_path" in model_config
        or "pretrained_model" in model_config
        or "model_name" in model_config
    )

    class_names = config.class_names
    assert isinstance(class_names, list)
    assert len(class_names) > 0


def test_logger():
    """测试日志记录器"""
    from src.utils.logger import logger

    logger.info("这是一条测试信息")
    logger.warning("这是一条测试警告")
    logger.debug("这是一条测试调试信息")

    assert logger is not None


def test_path_manager():
    """测试路径管理器"""
    from src.utils.path_manager import path_manager

    config_file = path_manager.get_config_file()
    parts_file = path_manager.get_parts_info_file()
    assert config_file.exists(), f"配置文件不存在: {config_file}"
    assert parts_file.exists(), f"配件信息文件不存在: {parts_file}"


def test_core_imports():
    """测试核心库导入"""
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    import pandas as pd
    import matplotlib.pyplot as plt

    assert cv2.__version__
    assert np.__version__
    assert torch.__version__
    assert pd.__version__
    assert plt.matplotlib.__version__
    assert YOLO is not None


def test_data_files():
    """测试数据文件"""
    import json
    import pandas as pd

    config_path = Path("data/config/config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        config_data = json.load(f)
    assert isinstance(config_data, dict)
    assert len(config_data) > 0

    parts_path = Path("data/parts_info/hardware_parts.json")
    with open(parts_path, "r", encoding="utf-8") as f:
        parts_data = json.load(f)
    assert "parts" in parts_data
    assert len(parts_data["parts"]) > 0

    csv_path = Path("data/results/detection_results.csv")
    df = pd.read_csv(csv_path)
    assert len(df.columns) > 0


def main():
    """主函数"""
    print("=" * 50)
    print("五金配件识别系统 - 基础设置测试")
    print("=" * 50)
    
    tests = [
        ("配置加载器", test_config_loader),
        ("日志记录器", test_logger),
        ("路径管理器", test_path_manager),
        ("核心库导入", test_core_imports),
        ("数据文件", test_data_files),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"❌ {name}测试异常: {e}")
            results.append((name, False))
    
    print("\n" + "=" * 50)
    print("测试结果汇总:")
    print("=" * 50)
    
    all_passed = True
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{name}: {status}")
        if not result:
            all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("🎉 所有基础功能测试通过！项目环境搭建成功。")
    else:
        print("⚠️ 部分测试失败，请检查相关配置。")
    print("=" * 50)
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)