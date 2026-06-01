"""
结果查看器模块
负责在图片上绘制检测框、标签，并显示检测结果列表
"""

import time
import tkinter as tk
from tkinter import ttk
from typing import List, Optional, Tuple
from pathlib import Path

import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont, ImageTk
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

from src.data.data_models import Detection, HardwarePart
from src.utils.logger import Logger

logger = Logger()

# 每个类别对应的颜色 (BGR for OpenCV, RGB for PIL)
CLASS_COLORS_RGB = [
    (255, 87, 87),    # 红 - hex_nut
    (87, 196, 229),   # 蓝 - cross_screw
    (87, 229, 141),   # 绿 - flat_washer
    (255, 196, 87),   # 橙 - l_bracket
    (196, 87, 229),   # 紫 - eccentric_wheel
]


def _get_color(class_id: int) -> Tuple[int, int, int]:
    """根据类别ID返回RGB颜色"""
    return CLASS_COLORS_RGB[class_id % len(CLASS_COLORS_RGB)]


def draw_detections_on_image(
    image: np.ndarray,
    detections: List[Detection],
    processing_time_ms: float = 0.0,
) -> "Image.Image":
    """
    在图片上绘制检测框和标签，返回PIL Image。

    Args:
        image: BGR格式的numpy数组（OpenCV读取格式）
        detections: 检测结果列表
        processing_time_ms: 处理时间（毫秒），显示在图片左上角

    Returns:
        PIL Image（RGB格式）
    """
    if not PIL_AVAILABLE:
        raise ImportError("需要安装 Pillow: pip install Pillow")

    # BGR -> RGB
    if CV2_AVAILABLE:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        rgb = image[:, :, ::-1].copy()

    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    # 尝试加载字体，失败则使用默认字体
    try:
        font = ImageFont.truetype("arial.ttf", 16)
        small_font = ImageFont.truetype("arial.ttf", 13)
    except Exception:
        font = ImageFont.load_default()
        small_font = font

    h, w = image.shape[:2]

    for det in detections:
        x, y, bw, bh = det.bbox
        x1, y1, x2, y2 = int(x), int(y), int(x + bw), int(y + bh)
        # 边界裁剪
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        color = _get_color(det.class_id)

        # 绘制边界框（线宽2）
        for offset in range(2):
            draw.rectangle(
                [x1 - offset, y1 - offset, x2 + offset, y2 + offset],
                outline=color,
            )

        # 标签文字
        label = f"{det.class_name} {det.confidence:.2f}"
        bbox_text = draw.textbbox((0, 0), label, font=font)
        text_w = bbox_text[2] - bbox_text[0]
        text_h = bbox_text[3] - bbox_text[1]

        # 标签背景
        label_y1 = max(0, y1 - text_h - 4)
        draw.rectangle([x1, label_y1, x1 + text_w + 4, y1], fill=color)
        draw.text((x1 + 2, label_y1 + 1), label, fill=(255, 255, 255), font=font)

    # 左上角显示处理时间
    if processing_time_ms > 0:
        time_text = f"处理时间: {processing_time_ms:.1f}ms"
        draw.rectangle([4, 4, 200, 22], fill=(0, 0, 0))
        draw.text((6, 5), time_text, fill=(255, 255, 255), font=small_font)

    return pil_img


class ResultViewer(tk.Frame):
    """
    结果查看器组件
    - 左侧：带检测框的图片
    - 右侧：检测结果列表（Treeview）
    """

    def __init__(self, parent: tk.Widget, **kwargs):
        super().__init__(parent, **kwargs)
        self._annotated_photo: Optional["ImageTk.PhotoImage"] = None
        self._annotated_image: Optional["Image.Image"] = None  # 保存带检测框的原始PIL图片
        self._build_ui()

    # ------------------------------------------------------------------
    # UI 构建
    # ------------------------------------------------------------------

    def _build_ui(self):
        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=2)
        self.rowconfigure(0, weight=1)

        # 左侧：图片画布
        img_frame = tk.Frame(self, bg="#1e1e1e")
        img_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        img_frame.rowconfigure(0, weight=1)
        img_frame.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(img_frame, bg="#1e1e1e", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")

        # 右侧：结果面板
        right_frame = tk.Frame(self, bg="#2d2d2d")
        right_frame.grid(row=0, column=1, sticky="nsew")
        right_frame.rowconfigure(2, weight=1)  # Treeview占据剩余空间
        right_frame.columnconfigure(0, weight=1)

        # 统计信息标签
        self.stats_label = tk.Label(
            right_frame,
            text="暂无检测结果",
            bg="#2d2d2d",
            fg="#cccccc",
            font=("Microsoft YaHei", 10),
            anchor="w",
            padx=8,
            pady=6,
        )
        self.stats_label.grid(row=0, column=0, sticky="ew")

        # 类别统计区域
        self.category_stats_frame = tk.Frame(right_frame, bg="#252525")
        self.category_stats_frame.grid(row=1, column=0, columnspan=2, sticky="ew", padx=4, pady=(4, 2))
        self.category_stats_frame.columnconfigure(0, weight=1)

        self.category_stats_label = tk.Label(
            self.category_stats_frame,
            text="类别统计",
            bg="#252525",
            fg="#aaaaaa",
            font=("Microsoft YaHei", 9, "bold"),
            anchor="w",
            padx=8,
            pady=4,
        )
        self.category_stats_label.pack(fill="x")

        self.category_counts_inner = tk.Frame(self.category_stats_frame, bg="#252525")
        self.category_counts_inner.pack(fill="x", padx=4, pady=2)

        # Treeview 结果列表
        cols = ("序号", "类别", "置信度", "位置")
        self.tree = ttk.Treeview(right_frame, columns=cols, show="headings", height=15)
        for col in cols:
            self.tree.heading(col, text=col)
        self.tree.column("序号", width=40, anchor="center")
        self.tree.column("类别", width=110, anchor="w")
        self.tree.column("置信度", width=70, anchor="center")
        self.tree.column("位置", width=130, anchor="w")
        self.tree.grid(row=2, column=0, sticky="nsew", padx=4, pady=4)

        scrollbar = ttk.Scrollbar(right_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.grid(row=2, column=1, sticky="ns", pady=4)

        # 配件详情
        self.detail_label = tk.Label(
            right_frame,
            text="",
            bg="#2d2d2d",
            fg="#aaaaaa",
            font=("Microsoft YaHei", 9),
            anchor="nw",
            justify="left",
            wraplength=220,
            padx=8,
            pady=4,
        )
        self.detail_label.grid(row=3, column=0, columnspan=2, sticky="ew")

        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)
        self._detections: List[Detection] = []
        self._parts_map: dict = {}

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def show_results(
        self,
        image: np.ndarray,
        detections: List[Detection],
        processing_time_ms: float = 0.0,
        parts_info: Optional[List[HardwarePart]] = None,
    ):
        """
        显示检测结果：更新图片和结果列表。

        Args:
            image: 原始BGR图片
            detections: 检测结果列表
            processing_time_ms: 处理耗时（毫秒）
            parts_info: 配件信息列表（可选，用于显示详情）
        """
        self._detections = detections
        self._parts_map = {}
        if parts_info:
            for p in parts_info:
                self._parts_map[p.category] = p

        # 绘制检测框
        try:
            annotated = draw_detections_on_image(image, detections, processing_time_ms)
            self._annotated_image = annotated  # 保存带检测框的原始图片
            self._display_image(annotated)
        except Exception as e:
            logger.error(f"绘制检测框失败: {e}")

        # 更新结果列表
        self._update_tree(detections, processing_time_ms)

    def get_annotated_image(self) -> Optional["Image.Image"]:
        """
        获取带检测框的原始PIL图片，用于保存。

        Returns:
            PIL Image 或 None（如果没有检测结果）
        """
        return self._annotated_image

    def clear(self):
        """清空结果显示"""
        self.canvas.delete("all")
        self._annotated_photo = None
        self._annotated_image = None  # 清空保存的图片
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.stats_label.config(text="暂无检测结果")
        self.detail_label.config(text="")
        # 清空类别统计
        for w in self.category_counts_inner.winfo_children():
            w.destroy()
        self.category_stats_frame.grid_remove()

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _display_image(self, pil_img: "Image.Image"):
        """将PIL图片缩放后显示在Canvas上"""
        if not PIL_AVAILABLE:
            return

        self.update_idletasks()
        cw = self.canvas.winfo_width() or 480
        ch = self.canvas.winfo_height() or 360

        img_w, img_h = pil_img.size
        scale = min(cw / img_w, ch / img_h, 1.0)
        new_w = max(1, int(img_w * scale))
        new_h = max(1, int(img_h * scale))

        resized = pil_img.resize((new_w, new_h), Image.LANCZOS)
        self._annotated_photo = ImageTk.PhotoImage(resized)

        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, anchor="center", image=self._annotated_photo)

    def _update_tree(self, detections: List[Detection], processing_time_ms: float):
        """更新Treeview结果列表"""
        for item in self.tree.get_children():
            self.tree.delete(item)

        for i, det in enumerate(detections, 1):
            x, y, bw, bh = det.bbox
            pos_str = f"({int(x)},{int(y)}) {int(bw)}×{int(bh)}"
            self.tree.insert(
                "",
                "end",
                iid=str(i - 1),
                values=(i, det.class_name, f"{det.confidence:.2%}", pos_str),
            )

        count = len(detections)
        time_str = f"  |  处理时间: {processing_time_ms:.1f}ms" if processing_time_ms > 0 else ""
        self.stats_label.config(text=f"检测到 {count} 个配件{time_str}")

        # 更新类别统计
        self._update_category_stats(detections)

    def _update_category_stats(self, detections: List[Detection]):
        """更新每个类别的数量统计显示"""
        # 清空旧的统计内容
        for w in self.category_counts_inner.winfo_children():
            w.destroy()

        if not detections:
            self.category_stats_frame.grid_remove()
            return

        self.category_stats_frame.grid()

        # 统计各类别数量
        counts: dict = {}
        for det in detections:
            counts[det.class_name] = counts.get(det.class_name, 0) + 1

        # 显示每个类别的统计（按数量降序）
        for category, cnt in sorted(counts.items(), key=lambda x: -x[1]):
            row = tk.Frame(self.category_counts_inner, bg="#2a2a2a", pady=1)
            row.pack(fill="x", pady=1)
            row.columnconfigure(0, weight=1)

            # 获取类别对应的显示名称
            part = self._parts_map.get(category)
            display_name = part.name if part else category

            # 类别名称标签
            tk.Label(
                row,
                text=f"  {display_name}",
                bg="#2a2a2a",
                fg="#88aaff",
                font=("Microsoft YaHei", 9),
                anchor="w",
            ).grid(row=0, column=0, sticky="ew", padx=(4, 0))

            # 数量徽章
            tk.Label(
                row,
                text=f"×{cnt}",
                bg="#0f3460",
                fg="#e0e0e0",
                font=("Consolas", 9, "bold"),
                padx=6,
                pady=1,
            ).grid(row=0, column=1, padx=4)

    def _on_tree_select(self, event):
        """点击结果列表时显示配件详情"""
        selected = self.tree.selection()
        if not selected:
            return
        idx = int(selected[0])
        if idx >= len(self._detections):
            return
        det = self._detections[idx]
        part = self._parts_map.get(det.class_name)
        if part:
            detail = (
                f"名称: {part.name}\n"
                f"规格: {part.specification}\n"
                f"说明: {part.description}"
            )
        else:
            detail = f"类别: {det.class_name}\n置信度: {det.confidence:.2%}"
        self.detail_label.config(text=detail)
