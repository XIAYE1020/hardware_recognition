"""
可视化图表生成模块
提供混淆矩阵、精确率-召回率曲线、检测报告等可视化功能
"""

import csv
import json
import io
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np


# ---------------------------------------------------------------------------
# 内部辅助：尝试导入 matplotlib（可选依赖）
# ---------------------------------------------------------------------------

def _get_plt():
    """延迟导入 matplotlib，未安装时返回 None"""
    try:
        import matplotlib
        matplotlib.use("Agg")  # 非交互后端，适合服务器/无显示器环境
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# 图表生成
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
    title: str = "混淆矩阵",
) -> Optional[bytes]:
    """
    绘制混淆矩阵热力图

    Args:
        matrix: shape (n_classes, n_classes) 的混淆矩阵，行=预测，列=真实
        class_names: 类别名称列表
        save_path: 保存路径（PNG），None 时返回图像字节流
        title: 图表标题

    Returns:
        bytes | None: save_path 为 None 时返回 PNG 字节流，否则返回 None
    """
    plt = _get_plt()
    if plt is None:
        raise ImportError("需要安装 matplotlib：pip install matplotlib")

    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(6, n), max(5, n - 1)))

    # 归一化（按真实类别）
    row_sums = matrix.sum(axis=1, keepdims=True)
    norm_matrix = np.where(row_sums > 0, matrix / row_sums, 0.0)

    im = ax.imshow(norm_matrix, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(n),
        yticks=np.arange(n),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="真实类别",
        ylabel="预测类别",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = 0.5
    for i in range(n):
        for j in range(n):
            color = "white" if norm_matrix[i, j] > thresh else "black"
            ax.text(j, i, f"{matrix[i, j]}\n({norm_matrix[i, j]:.0%})",
                    ha="center", va="center", color=color, fontsize=9)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return None
    else:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf.read()


def plot_pr_curve(
    per_class_metrics: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
    title: str = "各类别精确率-召回率",
) -> Optional[bytes]:
    """
    绘制各类别精确率/召回率柱状图

    Args:
        per_class_metrics: compute_per_class_metrics() 的返回值
        save_path: 保存路径（PNG）
        title: 图表标题

    Returns:
        bytes | None
    """
    plt = _get_plt()
    if plt is None:
        raise ImportError("需要安装 matplotlib：pip install matplotlib")

    classes = list(per_class_metrics.keys())
    precisions = [per_class_metrics[c]["precision"] for c in classes]
    recalls = [per_class_metrics[c]["recall"] for c in classes]
    f1s = [per_class_metrics[c]["f1"] for c in classes]

    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(8, len(classes) * 1.5), 5))
    ax.bar(x - width, precisions, width, label="精确率", color="#4c72b0")
    ax.bar(x, recalls, width, label="召回率", color="#dd8452")
    ax.bar(x + width, f1s, width, label="F1分数", color="#55a868")

    ax.set(
        xticks=x,
        xticklabels=classes,
        ylim=(0, 1.05),
        xlabel="类别",
        ylabel="分数",
        title=title,
    )
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return None
    else:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf.read()


def plot_detection_history(
    history: List[Dict[str, Any]],
    save_path: Optional[str] = None,
    title: str = "检测历史统计",
) -> Optional[bytes]:
    """
    绘制检测历史中各类别数量的饼图

    Args:
        history: DataManager.load_detection_history() 的返回值
        save_path: 保存路径（PNG）
        title: 图表标题

    Returns:
        bytes | None
    """
    plt = _get_plt()
    if plt is None:
        raise ImportError("需要安装 matplotlib：pip install matplotlib")

    counts: Dict[str, int] = {}
    for row in history:
        cat = row.get("part_category", "unknown")
        counts[cat] = counts.get(cat, 0) + 1

    if not counts:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.text(0.5, 0.5, "暂无检测数据", ha="center", va="center",
                transform=ax.transAxes, fontsize=14)
        ax.axis("off")
    else:
        fig, ax = plt.subplots(figsize=(7, 5))
        labels = list(counts.keys())
        sizes = list(counts.values())
        ax.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=140)
        ax.set_title(title)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return None
    else:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf.read()


# ---------------------------------------------------------------------------
# 报告导出
# ---------------------------------------------------------------------------

def export_report_json(
    overall_metrics: Dict[str, float],
    per_class_metrics: Dict[str, Dict[str, float]],
    save_path: str,
    extra_info: Optional[Dict[str, Any]] = None,
) -> None:
    """
    将评估报告导出为 JSON 文件

    Args:
        overall_metrics: compute_overall_metrics() 的返回值
        per_class_metrics: compute_per_class_metrics() 的返回值
        save_path: 输出文件路径（.json）
        extra_info: 附加信息（模型名称、数据集大小等）
    """
    report = {
        "generated_at": datetime.now().isoformat(),
        "overall": overall_metrics,
        "per_class": per_class_metrics,
    }
    if extra_info:
        report["info"] = extra_info

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def export_report_csv(
    per_class_metrics: Dict[str, Dict[str, float]],
    save_path: str,
) -> None:
    """
    将每类别指标导出为 CSV 文件

    Args:
        per_class_metrics: compute_per_class_metrics() 的返回值
        save_path: 输出文件路径（.csv）
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["class_name", "precision", "recall", "f1", "ap", "support"]

    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for cls_name, metrics in per_class_metrics.items():
            writer.writerow({"class_name": cls_name, **metrics})


def generate_text_report(
    overall_metrics: Dict[str, float],
    per_class_metrics: Dict[str, Dict[str, float]],
    extra_info: Optional[Dict[str, Any]] = None,
) -> str:
    """
    生成纯文本格式的检测报告

    Args:
        overall_metrics: compute_overall_metrics() 的返回值
        per_class_metrics: compute_per_class_metrics() 的返回值
        extra_info: 附加信息

    Returns:
        str: 格式化的报告文本
    """
    lines = [
        "=" * 60,
        "        五金配件识别系统 — 性能评估报告",
        f"        生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 60,
    ]

    if extra_info:
        lines.append("\n【基本信息】")
        for k, v in extra_info.items():
            lines.append(f"  {k}: {v}")

    lines += [
        "\n【整体指标】",
        f"  mAP@0.5   : {overall_metrics.get('map', 0):.4f}",
        f"  精确率    : {overall_metrics.get('precision', 0):.4f}",
        f"  召回率    : {overall_metrics.get('recall', 0):.4f}",
        f"  F1 分数   : {overall_metrics.get('f1', 0):.4f}",
        "\n【各类别指标】",
        f"  {'类别':<20} {'精确率':>8} {'召回率':>8} {'F1':>8} {'AP':>8} {'样本数':>8}",
        "  " + "-" * 60,
    ]

    for cls_name, m in per_class_metrics.items():
        lines.append(
            f"  {cls_name:<20} {m['precision']:>8.4f} {m['recall']:>8.4f} "
            f"{m['f1']:>8.4f} {m['ap']:>8.4f} {m['support']:>8}"
        )

    lines.append("=" * 60)
    return "\n".join(lines)
