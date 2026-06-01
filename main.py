#!/usr/bin/env python3
"""
Hardware Parts Recognition System
基于YOLOv8的五金配件识别系统

Main entry point for the application.
"""

import sys
import os
from pathlib import Path

# Add project root to Python path so `src.*` imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    """主应用程序入口点"""
    print("Hardware Parts Recognition System")
    print("基于YOLOv8的五金配件识别系统")
    print("=" * 50)

    # ------------------------------------------------------------------ #
    # 1. 初始化日志（最先执行，确保后续所有模块都能记录日志）
    # ------------------------------------------------------------------ #
    try:
        from src.utils.logger import Logger
        app_logger = Logger("main")
    except Exception as e:
        print(f"❌ 日志初始化失败: {e}")
        return 1

    app_logger.info("系统启动中...")

    # ------------------------------------------------------------------ #
    # 2. 确保目录结构存在
    # ------------------------------------------------------------------ #
    try:
        from src.utils.path_manager import PathManager
        pm = PathManager()
        pm.create_all_dirs()
        app_logger.info("项目目录结构检查完成")
    except Exception as e:
        app_logger.error(f"目录初始化失败: {e}")
        print(f"❌ 目录初始化失败: {e}")
        return 1

    # ------------------------------------------------------------------ #
    # 3. 加载配置
    # ------------------------------------------------------------------ #
    try:
        from src.utils.config_loader import ConfigLoader
        config_path = str(pm.get_config_file())
        loader = ConfigLoader(config_path)
        config_data = loader.load_config()
        app_logger.info(f"配置文件加载成功: {config_path}")

        model_cfg = loader.model_config
        model_name = (
            model_cfg.get("model_path")
            or model_cfg.get("pretrained_model")
            or model_cfg.get("model_name")
            or "yolov8s.pt"
        )
        resolved_model_path = pm.get_model_file(model_name)
        class_names = loader.class_names
        conf_threshold = model_cfg.get("confidence_threshold", 0.5)

        print(f"✅ 模型配置: {model_name}")
        print(f"✅ 实际模型路径: {resolved_model_path}")
        print(f"✅ 支持的配件类别: {', '.join(class_names)}")
        print(f"✅ 置信度阈值: {conf_threshold}")
    except FileNotFoundError as e:
        app_logger.error(f"配置文件不存在: {e}")
        print(f"❌ 配置文件不存在: {e}")
        return 1
    except Exception as e:
        app_logger.error(f"配置加载失败: {e}")
        print(f"❌ 配置加载失败: {e}")
        return 1

    # ------------------------------------------------------------------ #
    # 4. 初始化集成层（连接所有功能模块）
    # ------------------------------------------------------------------ #
    try:
        from src.integration import HardwareRecognitionSystem
        system = HardwareRecognitionSystem(
            config_path=config_path,
            data_dir=str(pm.data_dir),
        )
        ok = system.initialize()
        if not ok:
            app_logger.error("集成层初始化失败")
            print("❌ 集成层初始化失败，请检查配置和数据目录")
            return 1
        app_logger.info("集成层初始化成功")
        print("✅ 集成层初始化成功")
    except Exception as e:
        app_logger.error(f"集成层初始化异常: {e}")
        print(f"❌ 集成层初始化异常: {e}")
        return 1

    # ------------------------------------------------------------------ #
    # 5. 尝试加载模型（失败时降级运行，GUI 仍可打开）
    # ------------------------------------------------------------------ #
    model_loaded = system.load_model()
    if model_loaded:
        app_logger.info("模型加载成功")
        print("✅ 模型加载成功")
    else:
        app_logger.warning("模型加载失败，检测功能将不可用（GUI 仍可打开）")
        print("⚠️  模型加载失败，检测功能不可用。请确认模型文件存在。")

    # ------------------------------------------------------------------ #
    # 6. 启动 GUI
    # ------------------------------------------------------------------ #
    print("\n🎉 系统初始化完成！正在启动GUI...")
    app_logger.info("系统初始化完成，启动GUI界面")

    try:
        from src.ui.main_window import launch
        launch()
        app_logger.info("GUI 已关闭，程序正常退出")
        return 0
    except ImportError as e:
        app_logger.error(f"GUI 模块导入失败（可能缺少 tkinter）: {e}")
        print(f"❌ GUI 启动失败: {e}")
        return 1
    except Exception as e:
        app_logger.error(f"GUI 运行时异常: {e}")
        print(f"❌ GUI 运行时异常: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
