#!/usr/bin/env python3
"""
快速训练脚本
用法: python train.py [--epochs 100] [--batch 16] [--model yolov8n.pt]
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def parse_args():
    parser = argparse.ArgumentParser(description="训练五金配件识别模型")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数（默认读取config.json）")
    parser.add_argument("--batch",  type=int, default=None, help="批大小（默认读取config.json）")
    parser.add_argument("--model",  type=str, default=None, help="基础模型，如 yolov8n.pt / yolov8s.pt")
    parser.add_argument("--device", type=str, default="cuda", help="训练设备 cuda/cpu（默认cuda）")
    return parser.parse_args()


def main():
    args = parse_args()

    from src.utils.logger import Logger
    from src.utils.path_manager import PathManager
    from src.utils.config_loader import ConfigLoader
    from src.models.model_trainer import ModelTrainer

    logger = Logger("train")

    pm = PathManager()
    pm.create_all_dirs()

    config_path = str(pm.get_config_file())
    loader = ConfigLoader(config_path)
    config = loader.load_config()

    # 训练用预训练权重：
    # 命令行 --model 优先，其次 pretrained_model（新键），兼容 pretrain_model（旧键），最后 model_name
    pretrain = args.model or (
        config.get("model_config", {}).get("pretrained_model")
        or config.get("model_config", {}).get("pretrain_model")
        or config.get("model_config", {}).get("model_name", "yolov8s.pt")
    )
    # 解析为绝对路径（相对于 train.py 所在目录）。
    # 若是 yolov8s.pt 这类官方权重名，允许 Ultralytics 自动下载，不做本地存在性拦截。
    pretrain_path = Path(pretrain)
    if not pretrain_path.is_absolute():
        pretrain_path = (Path(__file__).parent / pretrain).resolve()

    model_basename = Path(pretrain).name if isinstance(pretrain, str) else ""
    is_official_model_name = (
        isinstance(pretrain, str)
        and model_basename.startswith("yolov")
        and model_basename.endswith(".pt")
    )
    if not pretrain_path.exists() and not is_official_model_name:
        print(f"❌ 预训练模型不存在: {pretrain_path}")
        sys.exit(1)
    # 官方模型名需保留原始字符串，让 Ultralytics 负责下载与解析
    model_for_train = pretrain if is_official_model_name else str(pretrain_path)

    # 数据集 yaml 路径
    dataset_yaml = Path(__file__).parent / "data" / "datasets" / "data.yaml"
    if not dataset_yaml.exists():
        print(f"❌ 找不到数据集配置: {dataset_yaml}")
        sys.exit(1)

    trainer = ModelTrainer(config=config, data_dir=str(pm.data_dir))

    # 进度回调
    def on_progress(info: dict):
        epoch = info.get("epoch", 0)
        total = info.get("total_epochs", 0)
        metrics = info.get("metrics", {})
        box_loss = metrics.get("train/box_loss", "-")
        map50 = metrics.get("metrics/mAP50(B)", "-")
        print(f"  Epoch {epoch}/{total}  box_loss={box_loss}  mAP50={map50}")

    trainer.set_progress_callback(on_progress)

    print("=" * 50)
    print("开始训练五金配件识别模型")
    print(f"  数据集: {dataset_yaml}")
    print(f"  设备:   {args.device}")
    print("=" * 50)

    try:
        record = trainer.train(
            dataset_yaml=str(dataset_yaml),
            model_name=model_for_train,
            epochs=args.epochs,
            batch_size=args.batch,
            device=args.device,
        )
        print("\n✅ 训练完成！")
        print(f"  模型保存路径: {record.model_path}")
        print(f"  训练时长:     {record.training_time}s")
        print(f"  最终指标:     {record.metrics}")
    except Exception as e:
        logger.error(f"训练失败: {e}")
        print(f"\n❌ 训练失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
