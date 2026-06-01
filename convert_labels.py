#!/usr/bin/env python3
"""
标签格式转换脚本
将多边形分割格式（segmentation）转换为YOLO边界框格式（bounding box）

用法: python convert_labels.py [--backup]
"""

import argparse
import shutil
from pathlib import Path
from typing import List, Tuple


def parse_polygon_line(line: str) -> Tuple[int, List[float]]:
    """
    解析标签行，返回类别ID和坐标列表
    
    Args:
        line: 标签文件中的一行
        
    Returns:
        (class_id, coordinates): 类别ID和坐标列表
    """
    parts = line.strip().split()
    if len(parts) < 3:
        return -1, []
    
    class_id = int(parts[0])
    coordinates = [float(x) for x in parts[1:]]
    return class_id, coordinates


def polygon_to_bbox(coordinates: List[float]) -> Tuple[float, float, float, float]:
    """
    将多边形坐标转换为边界框（取外接矩形）
    
    Args:
        coordinates: [x1, y1, x2, y2, ..., xn, yn] 归一化坐标列表
        
    Returns:
        (x_center, y_center, width, height): YOLO格式的边界框
    """
    if len(coordinates) < 4:
        return 0.0, 0.0, 0.0, 0.0
    
    # 提取所有x和y坐标
    x_coords = coordinates[0::2]  # 偶数索引是x
    y_coords = coordinates[1::2]  # 奇数索引是y
    
    # 计算边界
    x_min = min(x_coords)
    x_max = max(x_coords)
    y_min = min(y_coords)
    y_max = max(y_coords)
    
    # 转换为YOLO格式 (x_center, y_center, width, height)
    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2
    width = x_max - x_min
    height = y_max - y_min
    
    return x_center, y_center, width, height


def is_bbox_format(coordinates: List[float]) -> bool:
    """
    判断是否已经是边界框格式（只有4个值）
    
    Args:
        coordinates: 坐标列表
        
    Returns:
        True如果是边界框格式
    """
    return len(coordinates) == 4


def convert_label_file(label_path: Path) -> Tuple[int, int, int]:
    """
    转换单个标签文件
    
    Args:
        label_path: 标签文件路径
        
    Returns:
        (total_lines, converted_lines, bbox_lines): 总行数、转换行数、原本就是bbox的行数
    """
    lines = label_path.read_text(encoding='utf-8').strip().split('\n')
    new_lines = []
    
    total_lines = 0
    converted_lines = 0
    bbox_lines = 0
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        total_lines += 1
        class_id, coordinates = parse_polygon_line(line)
        
        if class_id < 0:
            continue
            
        if is_bbox_format(coordinates):
            # 已经是边界框格式，保持不变
            new_lines.append(line)
            bbox_lines += 1
        else:
            # 多边形格式，转换为边界框
            x_center, y_center, width, height = polygon_to_bbox(coordinates)
            new_line = f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
            new_lines.append(new_line)
            converted_lines += 1
    
    # 写回文件
    label_path.write_text('\n'.join(new_lines) + '\n', encoding='utf-8')
    
    return total_lines, converted_lines, bbox_lines


def convert_dataset_labels(dataset_dir: Path, backup: bool = True) -> None:
    """
    转换数据集中所有标签文件
    
    Args:
        dataset_dir: 数据集目录（包含train/val/test子目录）
        backup: 是否备份原始标签
    """
    splits = ['train', 'val', 'test']
    
    total_stats = {
        'files': 0,
        'total_lines': 0,
        'converted_lines': 0,
        'bbox_lines': 0
    }
    
    for split in splits:
        labels_dir = dataset_dir / split / 'labels'
        
        if not labels_dir.exists():
            print(f"⚠️  {split}/labels 目录不存在，跳过")
            continue
        
        # 备份原始标签
        if backup:
            backup_dir = dataset_dir / f"{split}_labels_backup"
            if not backup_dir.exists():
                print(f"📦 备份 {split}/labels -> {split}_labels_backup")
                shutil.copytree(labels_dir, backup_dir)
        
        # 转换所有标签文件
        label_files = list(labels_dir.glob('*.txt'))
        print(f"\n🔄 处理 {split} 集: {len(label_files)} 个标签文件")
        
        for label_file in label_files:
            total, converted, bbox = convert_label_file(label_file)
            total_stats['files'] += 1
            total_stats['total_lines'] += total
            total_stats['converted_lines'] += converted
            total_stats['bbox_lines'] += bbox
    
    # 打印统计信息
    print("\n" + "=" * 50)
    print("✅ 转换完成！")
    print("=" * 50)
    print(f"  处理文件数:     {total_stats['files']}")
    print(f"  总标签行数:     {total_stats['total_lines']}")
    print(f"  多边形->边界框: {total_stats['converted_lines']}")
    print(f"  原边界框格式:   {total_stats['bbox_lines']}")
    
    if backup:
        print("\n💡 原始标签已备份到 *_labels_backup 目录")


def main():
    parser = argparse.ArgumentParser(description="将多边形标签转换为YOLO边界框格式")
    parser.add_argument(
        '--backup', 
        action='store_true',
        default=True,
        help='备份原始标签文件（默认开启）'
    )
    parser.add_argument(
        '--no-backup',
        action='store_true',
        help='不备份原始标签文件'
    )
    args = parser.parse_args()
    
    # 确定数据集目录
    script_dir = Path(__file__).parent
    dataset_dir = script_dir / 'data' / 'datasets'
    
    if not dataset_dir.exists():
        print(f"❌ 数据集目录不存在: {dataset_dir}")
        return 1
    
    print("=" * 50)
    print("标签格式转换工具")
    print("多边形分割格式 -> YOLO边界框格式")
    print("=" * 50)
    print(f"数据集目录: {dataset_dir}")
    
    backup = args.backup and not args.no_backup
    
    convert_dataset_labels(dataset_dir, backup=backup)
    
    return 0


if __name__ == '__main__':
    exit(main())
