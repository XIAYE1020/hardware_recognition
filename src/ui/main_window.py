"""
主窗口模块
基于Tkinter的五金配件识别系统GUI主界面
两个独立标签页：图片检测 / 实时摄像头
"""

import os
import sys
import time
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from typing import Optional, List

import numpy as np

try:
    from PIL import Image, ImageTk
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

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
CAMERA_REFRESH_MS = 30


class MainWindow:
    """主应用窗口 — 图片检测 / 实时摄像头 双标签页"""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("五金配件识别系统")
        self.root.geometry("1100x720")
        self.root.minsize(800, 560)
        self.root.configure(bg="#1a1a2e")

        # 图片检测状态
        self._current_image: Optional[np.ndarray] = None
        self._current_image_path: Optional[str] = None
        self._photo_image: Optional["ImageTk.PhotoImage"] = None
        self._detecting = False

        # 摄像头状态
        self._camera: Optional["cv2.VideoCapture"] = None
        self._camera_active = False
        self._camera_after_id: Optional[str] = None
        self._fps_counter = 0
        self._fps_last_time = 0.0
        self._fps_display = 0.0
        self._camera_index = 0
        self._cam_photo_image: Optional["ImageTk.PhotoImage"] = None

        # 后端
        self._detector = None
        self._data_manager = None
        self._parts_info: List[HardwarePart] = []

        self._init_backend()
        self._build_ui()
        self._setup_drag_drop()

    # ------------------------------------------------------------------
    # 后端初始化
    # ------------------------------------------------------------------

    def _init_backend(self):
        try:
            from src.utils.config_loader import ConfigLoader
            from src.models.yolo_detector import YOLODetector
            from src.data.data_manager import DataManager
            from src.utils.path_manager import PathManager

            project_root = Path(__file__).parent.parent.parent
            config_path = project_root / "data" / "config" / "config.json"
            data_dir = project_root / "data"

            loader = ConfigLoader(str(config_path))
            config = loader.load_config()

            model_cfg = config.get("model_config", {})
            model_ref = (
                model_cfg.get("model_path")
                or model_cfg.get("pretrained_model")
                or model_cfg.get("model_name")
                or "yolov8s.pt"
            )
            model_path = PathManager().get_model_file(model_ref)

            self._detector = YOLODetector(str(model_path), config)
            if not self._detector.load_model():
                logger.warning("模型加载失败，检测功能不可用")
                self._detector = None

            self._data_manager = DataManager(str(data_dir))
            try:
                self._parts_info = self._data_manager.load_parts_info()
            except Exception:
                self._parts_info = []

        except Exception as e:
            logger.error(f"后端初始化失败: {e}")
            self._detector = None
            self._data_manager = None

    # ------------------------------------------------------------------
    # UI 构建
    # ------------------------------------------------------------------

    def _build_ui(self):
        # ---- 顶部标题栏 ----
        header = tk.Frame(self.root, bg="#16213e", height=48)
        header.pack(side="top", fill="x")
        header.pack_propagate(False)
        tk.Label(
            header, text="⚙  五金配件识别系统",
            bg="#16213e", fg="#e0e0e0",
            font=("Microsoft YaHei", 14, "bold"),
        ).pack(side="left", padx=16, pady=10)

        # ---- Notebook 标签页 ----
        style = ttk.Style()
        style.theme_use("default")
        style.configure("Dark.TNotebook", background="#1a1a2e", borderwidth=0)
        style.configure("Dark.TNotebook.Tab",
                        background="#16213e", foreground="#aaaaaa",
                        font=("Microsoft YaHei", 10), padding=[16, 6])
        style.map("Dark.TNotebook.Tab",
                  background=[("selected", "#0f3460")],
                  foreground=[("selected", "#ffffff")])

        self.notebook = ttk.Notebook(self.root, style="Dark.TNotebook")
        self.notebook.pack(fill="both", expand=True, padx=8, pady=(4, 0))

        # 标签页 1：图片检测
        self._tab_image = tk.Frame(self.notebook, bg="#1a1a2e")
        self.notebook.add(self._tab_image, text="📂  图片检测")

        # 标签页 2：实时摄像头
        self._tab_camera = tk.Frame(self.notebook, bg="#1a1a2e")
        self.notebook.add(self._tab_camera, text="📷  实时摄像头")

        self._build_image_tab(self._tab_image)
        self._build_camera_tab(self._tab_camera)

        # ---- 状态栏 ----
        self.status_var = tk.StringVar(value="就绪 — 请上传图片或切换到摄像头标签页")
        tk.Label(
            self.root, textvariable=self.status_var,
            bg="#0d0d1a", fg="#888888",
            font=("Microsoft YaHei", 9),
            anchor="w", padx=10, pady=4,
        ).pack(side="bottom", fill="x")

        if self._detector is None:
            self._set_status("⚠  模型未加载，检测功能不可用。请确认模型文件存在。", warning=True)

        # 切换标签页时停止摄像头
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

    # ---- 图片检测标签页 ----

    def _build_image_tab(self, parent: tk.Frame):
        # 工具栏
        toolbar = tk.Frame(parent, bg="#16213e", height=46)
        toolbar.pack(side="top", fill="x")
        toolbar.pack_propagate(False)

        btn_style = dict(bg="#0f3460", fg="#e0e0e0", relief="flat",
                         font=("Microsoft YaHei", 10), padx=14, pady=5,
                         cursor="hand2", activebackground="#1a5276",
                         activeforeground="#ffffff")

        upload_btn = tk.Button(toolbar, text="📂  上传图片",
                               command=self._on_upload, **btn_style)
        upload_btn.pack(side="left", padx=8, pady=6)

        self.detect_btn = tk.Button(toolbar, text="▶  开始检测",
                                    command=self._on_detect, **btn_style)
        self.detect_btn.pack(side="left", padx=4, pady=6)
        if self._detector is None:
            self.detect_btn.config(state="disabled")

        self.download_btn = tk.Button(toolbar, text="💾  保存结果",
                                      command=self._on_download, **btn_style)
        self.download_btn.pack(side="left", padx=4, pady=6)
        self.download_btn.config(state="disabled")  # 初始禁用，检测完成后启用

        # 内容区：左图 + 右结果
        content = tk.PanedWindow(parent, orient="horizontal", bg="#1a1a2e",
                                 sashwidth=6, sashrelief="flat")
        content.pack(fill="both", expand=True)

        left = tk.Frame(content, bg="#1e1e2e")
        content.add(left, minsize=400, stretch="always")
        self._build_image_panel(left)

        right = tk.Frame(content, bg="#2d2d3d")
        content.add(right, minsize=300, stretch="always")
        self._build_result_panel(right)

    def _build_image_panel(self, parent: tk.Frame):
        parent.rowconfigure(0, weight=1)
        parent.columnconfigure(0, weight=1)

        self.drop_hint = tk.Label(
            parent,
            text="📁\n\n拖拽图片到此处\n或点击「上传图片」按钮",
            bg="#1e1e2e", fg="#555577",
            font=("Microsoft YaHei", 13), justify="center",
        )
        self.drop_hint.grid(row=0, column=0, sticky="nsew")

        self.image_canvas = tk.Canvas(parent, bg="#1e1e2e", highlightthickness=0)

    def _build_result_panel(self, parent: tk.Frame):
        from src.ui.result_viewer import ResultViewer
        parent.rowconfigure(0, weight=1)
        parent.columnconfigure(0, weight=1)
        self.result_viewer = ResultViewer(parent, bg="#2d2d3d")
        self.result_viewer.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

    # ---- 实时摄像头标签页 ----

    def _build_camera_tab(self, parent: tk.Frame):
        # 工具栏
        toolbar = tk.Frame(parent, bg="#16213e", height=46)
        toolbar.pack(side="top", fill="x")
        toolbar.pack_propagate(False)

        btn_style = dict(bg="#0f3460", fg="#e0e0e0", relief="flat",
                         font=("Microsoft YaHei", 10), padx=14, pady=5,
                         cursor="hand2", activebackground="#1a5276",
                         activeforeground="#ffffff")

        self.camera_btn = tk.Button(toolbar, text="📷  开启摄像头",
                                    command=self._on_toggle_camera, **btn_style)
        self.camera_btn.pack(side="left", padx=8, pady=6)

        # 摄像头选择
        tk.Label(toolbar, text="摄像头:", bg="#16213e", fg="#aaaaaa",
                 font=("Microsoft YaHei", 9)).pack(side="left", padx=(12, 2), pady=6)

        camera_options = self._enumerate_cameras()
        self._camera_index_var = tk.StringVar(
            value=camera_options[0] if camera_options else "摄像头 0")
        self.camera_combo = ttk.Combobox(
            toolbar, textvariable=self._camera_index_var,
            values=camera_options, state="readonly",
            width=10, font=("Microsoft YaHei", 9),
        )
        self.camera_combo.pack(side="left", padx=4, pady=6)

        # FPS 信息
        self.camera_info_var = tk.StringVar(value="")
        tk.Label(toolbar, textvariable=self.camera_info_var,
                 bg="#16213e", fg="#44cc88",
                 font=("Consolas", 10), padx=10).pack(side="left", padx=8)

        # 主内容区：左画面 + 右侧边栏
        body = tk.PanedWindow(parent, orient="horizontal", bg="#1a1a2e",
                              sashwidth=5, sashrelief="flat")
        body.pack(fill="both", expand=True)

        # 左：摄像头画布
        cam_frame = tk.Frame(body, bg="#111122")
        body.add(cam_frame, minsize=400, stretch="always")
        cam_frame.rowconfigure(0, weight=1)
        cam_frame.columnconfigure(0, weight=1)

        self.camera_canvas = tk.Canvas(cam_frame, bg="#111122", highlightthickness=0)
        self.camera_canvas.grid(row=0, column=0, sticky="nsew")

        # 占位提示
        self._cam_hint_id = self.camera_canvas.create_text(
            320, 240,
            text="📷\n\n点击「开启摄像头」开始实时检测",
            fill="#555577", font=("Microsoft YaHei", 13),
            justify="center",
        )

        # 右：侧边栏
        sidebar = tk.Frame(body, bg="#1e1e2e", width=220)
        body.add(sidebar, minsize=200, stretch="never")
        self._build_camera_sidebar(sidebar)

    def _build_camera_sidebar(self, parent: tk.Frame):
        """构建摄像头侧边栏：实时配件种类/数量 + 可点击查看安装说明"""
        parent.columnconfigure(0, weight=1)

        # 标题
        tk.Label(
            parent, text="检测到的配件",
            bg="#1e1e2e", fg="#cccccc",
            font=("Microsoft YaHei", 11, "bold"),
            anchor="w", padx=10, pady=8,
        ).pack(fill="x")

        ttk.Separator(parent, orient="horizontal").pack(fill="x", padx=8)

        # 滚动区域（配件列表）
        container = tk.Frame(parent, bg="#1e1e2e")
        container.pack(fill="both", expand=True, pady=4)

        canvas = tk.Canvas(container, bg="#1e1e2e", highlightthickness=0)
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        self._sidebar_inner = tk.Frame(canvas, bg="#1e1e2e")
        self._sidebar_window = canvas.create_window(
            (0, 0), window=self._sidebar_inner, anchor="nw")

        def _on_frame_configure(e):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def _on_canvas_configure(e):
            canvas.itemconfig(self._sidebar_window, width=e.width)

        self._sidebar_inner.bind("<Configure>", _on_frame_configure)
        canvas.bind("<Configure>", _on_canvas_configure)

        # 底部提示
        self._sidebar_hint = tk.Label(
            parent,
            text="点击配件名称\n查看安装说明",
            bg="#1e1e2e", fg="#444466",
            font=("Microsoft YaHei", 9),
            justify="center", pady=8,
        )
        self._sidebar_hint.pack(side="bottom", fill="x")

    def _update_camera_sidebar(self, detections: List[Detection]):
        """每帧更新侧边栏：统计各类别数量，生成可点击按钮"""
        # 统计
        counts: dict = {}
        for det in detections:
            counts[det.class_name] = counts.get(det.class_name, 0) + 1

        # 清空旧内容
        for w in self._sidebar_inner.winfo_children():
            w.destroy()

        if not counts:
            tk.Label(
                self._sidebar_inner,
                text="画面中暂无配件",
                bg="#1e1e2e", fg="#555577",
                font=("Microsoft YaHei", 10),
                pady=20,
            ).pack(fill="x")
            self._sidebar_hint.config(fg="#444466")
            return

        self._sidebar_hint.config(fg="#666688")

        for category, count in sorted(counts.items()):
            part = next(
                (p for p in self._parts_info if p.category == category), None)
            display_name = part.name if part else category

            row = tk.Frame(self._sidebar_inner, bg="#252535", pady=1)
            row.pack(fill="x", padx=6, pady=3)
            row.columnconfigure(0, weight=1)

            # 配件名按钮（可点击）
            btn = tk.Button(
                row,
                text=f"  {display_name}",
                bg="#252535", fg="#88aaff",
                font=("Microsoft YaHei", 10),
                relief="flat", anchor="w",
                cursor="hand2",
                activebackground="#2e2e4e",
                activeforeground="#aaccff",
                command=lambda p=part, c=category: self._show_install_guide(p, c),
            )
            btn.grid(row=0, column=0, sticky="ew", padx=(4, 0))

            # 数量徽章
            tk.Label(
                row,
                text=f"×{count}",
                bg="#0f3460", fg="#e0e0e0",
                font=("Consolas", 10, "bold"),
                padx=6, pady=2,
            ).grid(row=0, column=1, padx=4)

    def _show_install_guide(self, part: Optional["HardwarePart"], category: str):
        """弹出安装说明窗口"""
        win = tk.Toplevel(self.root)
        win.title("安装说明")
        win.geometry("480x360")
        win.resizable(False, False)
        win.configure(bg="#1e1e2e")
        win.grab_set()  # 模态

        if part:
            title = part.name
            lines = [
                ("规格", part.specification),
                ("说明", part.description),
            ]
            image_path = part.image_path
        else:
            title = category
            lines = [("说明", "暂无详细信息")]
            image_path = None

        # 标题
        tk.Label(
            win, text=title,
            bg="#1e1e2e", fg="#ffffff",
            font=("Microsoft YaHei", 13, "bold"),
            pady=12,
        ).pack(fill="x", padx=16)

        ttk.Separator(win, orient="horizontal").pack(fill="x", padx=16)

        # 主内容区：左侧图片 + 右侧文字
        body = tk.Frame(win, bg="#1e1e2e")
        body.pack(fill="both", expand=True, padx=16, pady=10)

        # 左侧：参考图片
        img_frame = tk.Frame(body, bg="#2a2a3e", width=150, height=150)
        img_frame.pack(side="left", padx=(0, 12), fill="y")
        img_frame.pack_propagate(False)

        # 尝试加载并显示图片
        if image_path and PIL_AVAILABLE:
            try:
                # 获取项目根目录
                project_root = Path(__file__).parent.parent.parent
                full_path = project_root / image_path

                if full_path.exists():
                    pil_img = Image.open(full_path)
                    # 缩放到合适大小
                    pil_img.thumbnail((140, 140), Image.LANCZOS)
                    photo = ImageTk.PhotoImage(pil_img)

                    img_label = tk.Label(img_frame, image=photo, bg="#2a2a3e")
                    img_label.image = photo  # 保持引用
                    img_label.pack(expand=True)
                else:
                    tk.Label(
                        img_frame, text="暂无图片",
                        bg="#2a2a3e", fg="#555577",
                        font=("Microsoft YaHei", 9),
                    ).pack(expand=True)
            except Exception as e:
                logger.warning(f"加载参考图片失败: {e}")
                tk.Label(
                    img_frame, text="图片加载失败",
                    bg="#2a2a3e", fg="#555577",
                    font=("Microsoft YaHei", 9),
                ).pack(expand=True)
        else:
            tk.Label(
                img_frame, text="暂无图片",
                bg="#2a2a3e", fg="#555577",
                font=("Microsoft YaHei", 9),
            ).pack(expand=True)

        # 右侧：文字信息
        info_frame = tk.Frame(body, bg="#1e1e2e")
        info_frame.pack(side="left", fill="both", expand=True)

        for label, value in lines:
            row = tk.Frame(info_frame, bg="#1e1e2e")
            row.pack(fill="x", pady=4)
            tk.Label(row, text=f"{label}：",
                     bg="#1e1e2e", fg="#888888",
                     font=("Microsoft YaHei", 10),
                     width=5, anchor="nw").pack(side="left")
            tk.Label(row, text=value,
                     bg="#1e1e2e", fg="#dddddd",
                     font=("Microsoft YaHei", 10),
                     wraplength=260, justify="left", anchor="nw").pack(side="left", fill="x")

        tk.Button(
            win, text="关闭",
            bg="#0f3460", fg="#e0e0e0",
            font=("Microsoft YaHei", 10),
            relief="flat", padx=20, pady=6,
            cursor="hand2",
            command=win.destroy,
        ).pack(pady=(0, 14))

    # ------------------------------------------------------------------
    # 拖拽支持（图片检测标签页）
    # ------------------------------------------------------------------

    def _setup_drag_drop(self):
        try:
            from tkinterdnd2 import DND_FILES
            self._tab_image.drop_target_register(DND_FILES)
            self._tab_image.dnd_bind("<<Drop>>", self._on_drop)
            logger.info("拖拽功能已启用")
        except Exception:
            logger.info("tkinterdnd2 未安装，仅支持点击上传")

    def _on_drop(self, event):
        raw = event.data.strip()
        if raw.startswith("{") and raw.endswith("}"):
            raw = raw[1:-1]
        path = raw.split()[0] if " " in raw else raw
        self._load_image(path)

    # ------------------------------------------------------------------
    # 标签页切换
    # ------------------------------------------------------------------

    def _on_tab_changed(self, event):
        """离开摄像头标签页时自动停止摄像头"""
        selected = self.notebook.index(self.notebook.select())
        if selected != 1 and self._camera_active:
            self._stop_camera()

    # ------------------------------------------------------------------
    # 图片检测事件
    # ------------------------------------------------------------------

    def _on_upload(self):
        filetypes = [
            ("图片文件", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif *.webp"),
            ("所有文件", "*.*"),
        ]
        path = filedialog.askopenfilename(title="选择图片", filetypes=filetypes)
        if path:
            self._load_image(path)

    def _on_detect(self):
        if self._current_image is None:
            messagebox.showwarning("提示", "请先上传图片")
            return
        if self._detector is None:
            messagebox.showerror("错误", "模型未加载，无法进行检测")
            return
        if self._detecting:
            return

        self._detecting = True
        self.detect_btn.config(state="disabled", text="检测中...")
        self._set_status("正在检测，请稍候...")
        threading.Thread(target=self._run_detection, daemon=True).start()

    def _load_image(self, path: str):
        path = str(path).strip()
        ext = Path(path).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            messagebox.showerror("格式不支持", f"不支持的图片格式: {ext}")
            return
        if not Path(path).exists():
            messagebox.showerror("文件不存在", f"找不到文件: {path}")
            return

        try:
            if CV2_AVAILABLE:
                img = cv2.imread(path)
                if img is None:
                    raise ValueError("OpenCV 无法读取该图片")
            else:
                if not PIL_AVAILABLE:
                    raise ImportError("需要安装 Pillow 或 OpenCV")
                pil_img = Image.open(path).convert("RGB")
                img = np.array(pil_img)[:, :, ::-1]

            self._current_image = img
            self._current_image_path = path
            self._show_preview(img)
            self.result_viewer.clear()
            self._set_status(f"已加载: {Path(path).name}  ({img.shape[1]}×{img.shape[0]})")
            if self._detector is not None:
                self.detect_btn.config(state="normal")

        except Exception as e:
            logger.error(f"图片加载失败: {e}")
            messagebox.showerror("加载失败", f"无法加载图片:\n{e}")

    def _show_preview(self, image: np.ndarray):
        if not PIL_AVAILABLE:
            return

        self.drop_hint.grid_remove()
        self.image_canvas.grid(row=0, column=0, sticky="nsew")
        self.image_canvas.master.rowconfigure(0, weight=1)
        self.image_canvas.master.columnconfigure(0, weight=1)

        self.root.update_idletasks()
        cw = self.image_canvas.winfo_width() or 480
        ch = self.image_canvas.winfo_height() or 400

        h, w = image.shape[:2]
        scale = min(cw / w, ch / h, 1.0)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))

        rgb = image[:, :, ::-1] if CV2_AVAILABLE else image
        pil_img = Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS)
        self._photo_image = ImageTk.PhotoImage(pil_img)

        self.image_canvas.delete("all")
        self.image_canvas.create_image(cw // 2, ch // 2, anchor="center",
                                       image=self._photo_image)

    def _run_detection(self):
        try:
            start = time.time()
            detections = self._detector.detect(self._current_image)
            elapsed_ms = (time.time() - start) * 1000

            if self._data_manager and self._current_image_path:
                try:
                    model_info = self._detector.get_model_info()
                    model_ver = Path(model_info.get("model_path", "unknown")).stem
                    for det in detections:
                        self._data_manager.save_detection_result(
                            det, self._current_image_path, elapsed_ms, model_ver)
                except Exception as e:
                    logger.warning(f"保存检测结果失败: {e}")

            self.root.after(0, self._on_detection_done, detections, elapsed_ms)

        except Exception as e:
            logger.error(f"检测失败: {e}")
            self.root.after(0, self._on_detection_error, str(e))

    def _on_detection_done(self, detections: List[Detection], elapsed_ms: float):
        self._detecting = False
        self.detect_btn.config(state="normal", text="▶  开始检测")
        self._set_status(f"检测完成 — 发现 {len(detections)} 个配件，耗时 {elapsed_ms:.1f}ms")
        self.result_viewer.show_results(
            self._current_image, detections,
            processing_time_ms=elapsed_ms, parts_info=self._parts_info)
        # 检测完成后启用下载按钮
        if detections:
            self.download_btn.config(state="normal")

    def _on_detection_error(self, error_msg: str):
        self._detecting = False
        self.detect_btn.config(state="normal", text="▶  开始检测")
        self._set_status(f"检测失败: {error_msg}", warning=True)
        messagebox.showerror("检测失败", f"检测过程中发生错误:\n{error_msg}")

    def _on_download(self):
        """保存带检测框的识别结果图片"""
        annotated_img = self.result_viewer.get_annotated_image()
        if annotated_img is None:
            messagebox.showwarning("提示", "暂无识别结果可保存，请先进行检测")
            return

        # 生成默认文件名
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"detection_result_{timestamp}.png"

        # 弹出保存对话框
        filetypes = [
            ("PNG 图片", "*.png"),
            ("JPEG 图片", "*.jpg"),
            ("所有文件", "*.*"),
        ]
        save_path = filedialog.asksaveasfilename(
            title="保存识别结果图片",
            initialfile=default_name,
            filetypes=filetypes,
            defaultextension=".png",
        )

        if not save_path:
            return  # 用户取消

        try:
            # 根据扩展名选择格式
            ext = Path(save_path).suffix.lower()
            if ext in [".jpg", ".jpeg"]:
                # JPEG 不支持透明通道，确保 RGB 模式
                if annotated_img.mode == "RGBA":
                    annotated_img = annotated_img.convert("RGB")
                annotated_img.save(save_path, "JPEG", quality=95)
            else:
                annotated_img.save(save_path, "PNG")

            self._set_status(f"已保存: {Path(save_path).name}")
            logger.info(f"识别结果图片已保存: {save_path}")

        except Exception as e:
            logger.error(f"保存图片失败: {e}")
            messagebox.showerror("保存失败", f"无法保存图片:\n{e}")

    # ------------------------------------------------------------------
    # 摄像头功能
    # ------------------------------------------------------------------

    def _enumerate_cameras(self, max_test: int = 5) -> list:
        if not CV2_AVAILABLE:
            return ["摄像头 0"]
        available = []
        for i in range(max_test):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                available.append(f"摄像头 {i}")
                cap.release()
        return available if available else ["摄像头 0"]

    def _on_toggle_camera(self):
        if self._camera_active:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        if not CV2_AVAILABLE:
            messagebox.showerror("错误", "未安装 OpenCV，无法使用摄像头功能")
            return

        selected = self._camera_index_var.get()
        try:
            self._camera_index = int(selected.split()[-1])
        except (ValueError, IndexError):
            self._camera_index = 0

        cap = cv2.VideoCapture(self._camera_index)
        if not cap.isOpened():
            messagebox.showerror("错误", "无法打开摄像头，请检查设备连接")
            return

        self._camera = cap
        self._camera_active = True
        self._fps_counter = 0
        self._fps_last_time = time.time()
        self._fps_display = 0.0

        self.camera_btn.config(text="⏹  关闭摄像头")
        self.camera_combo.config(state="disabled")
        self._set_status("摄像头已开启，实时检测中...")

        # 清除占位提示
        self.camera_canvas.delete(self._cam_hint_id)

        self._schedule_camera_frame()

    def _stop_camera(self):
        self._camera_active = False

        if self._camera_after_id is not None:
            self.root.after_cancel(self._camera_after_id)
            self._camera_after_id = None

        if self._camera is not None:
            self._camera.release()
            self._camera = None

        self.camera_btn.config(text="📷  开启摄像头")
        self.camera_combo.config(state="readonly")
        self.camera_info_var.set("")
        self._set_status("摄像头已关闭")

        # 恢复占位提示
        self.camera_canvas.delete("all")
        self._cam_hint_id = self.camera_canvas.create_text(
            self.camera_canvas.winfo_width() // 2 or 320,
            self.camera_canvas.winfo_height() // 2 or 240,
            text="📷\n\n点击「开启摄像头」开始实时检测",
            fill="#555577", font=("Microsoft YaHei", 13), justify="center",
        )

    def _schedule_camera_frame(self):
        if self._camera_active:
            self._camera_after_id = self.root.after(
                CAMERA_REFRESH_MS, self._process_camera_frame)

    def _process_camera_frame(self):
        if not self._camera_active or self._camera is None:
            return

        ret, frame = self._camera.read()
        if not ret:
            logger.warning("摄像头读帧失败")
            self._schedule_camera_frame()
            return

        detections: List[Detection] = []
        frame_time_ms = 0.0
        if self._detector is not None:
            try:
                t0 = time.time()
                detections = self._detector.detect(frame)
                frame_time_ms = (time.time() - t0) * 1000
            except Exception as e:
                logger.warning(f"摄像头帧检测失败: {e}")

        # 计算 FPS
        self._fps_counter += 1
        now = time.time()
        elapsed = now - self._fps_last_time
        if elapsed >= 1.0:
            self._fps_display = self._fps_counter / elapsed
            self._fps_counter = 0
            self._fps_last_time = now

        self.camera_info_var.set(
            f"FPS: {self._fps_display:.1f}  |  帧处理: {frame_time_ms:.1f}ms")

        self._update_camera_sidebar(detections)
        self._display_camera_frame(frame, detections, frame_time_ms)
        self._schedule_camera_frame()

    def _display_camera_frame(self, frame: np.ndarray,
                               detections: List[Detection], frame_time_ms: float):
        if not PIL_AVAILABLE:
            return
        try:
            from src.ui.result_viewer import draw_detections_on_image
            from PIL import ImageDraw, ImageFont

            annotated = draw_detections_on_image(frame, detections, frame_time_ms)

            draw = ImageDraw.Draw(annotated)
            try:
                fps_font = ImageFont.truetype("arial.ttf", 14)
            except Exception:
                fps_font = ImageFont.load_default()
            draw.rectangle([4, 26, 130, 44], fill=(0, 0, 0))
            draw.text((6, 27), f"FPS: {self._fps_display:.1f}",
                      fill=(0, 255, 128), font=fps_font)

            self.root.update_idletasks()
            cw = self.camera_canvas.winfo_width() or 640
            ch = self.camera_canvas.winfo_height() or 480

            img_w, img_h = annotated.size
            scale = min(cw / img_w, ch / img_h, 1.0)
            nw = max(1, int(img_w * scale))
            nh = max(1, int(img_h * scale))

            resized = annotated.resize((nw, nh), Image.LANCZOS)
            self._cam_photo_image = ImageTk.PhotoImage(resized)

            self.camera_canvas.delete("all")
            self.camera_canvas.create_image(
                cw // 2, ch // 2, anchor="center", image=self._cam_photo_image)

        except Exception as e:
            logger.warning(f"摄像头帧渲染失败: {e}")

    # ------------------------------------------------------------------
    # 通用
    # ------------------------------------------------------------------

    def _set_status(self, message: str, warning: bool = False):
        self.status_var.set(message)

    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _on_close(self):
        if self._camera_active:
            self._stop_camera()
        self.root.destroy()


def launch():
    try:
        from tkinterdnd2 import TkinterDnD
        root = TkinterDnD.Tk()
    except ImportError:
        root = tk.Tk()

    app = MainWindow(root)
    app.run()
