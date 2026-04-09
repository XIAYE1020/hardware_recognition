"""
性能指标计算模块
提供准确率、召回率、F1分数、混淆矩阵和mAP等评估指标
"""

from typing import List, Dict, Tuple, Optional
import numpy as np


def compute_iou(box_a: Tuple[float, float, float, float],
                box_b: Tuple[float, float, float, float]) -> float:
    """
    计算两个边界框的IoU（交并比）

    Args:
        box_a: (x, y, width, height)
        box_b: (x, y, width, height)

    Returns:
        float: IoU值，范围[0, 1]
    """
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = aw * ah
    area_b = bw * bh
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def match_predictions(
    pred_boxes: List[Tuple[float, float, float, float]],
    pred_classes: List[int],
    pred_scores: List[float],
    gt_boxes: List[Tuple[float, float, float, float]],
    gt_classes: List[int],
    iou_threshold: float = 0.5,
) -> Tuple[List[bool], List[bool]]:
    """
    将预测框与真实框进行匹配，返回TP/FP标记

    Args:
        pred_boxes: 预测边界框列表
        pred_classes: 预测类别列表
        pred_scores: 预测置信度列表
        gt_boxes: 真实边界框列表
        gt_classes: 真实类别列表
        iou_threshold: IoU匹配阈值

    Returns:
        (tp_flags, matched_gt): 每个预测是否为TP，每个GT是否被匹配
    """
    n_pred = len(pred_boxes)
    n_gt = len(gt_boxes)

    # 按置信度降序排列预测
    order = sorted(range(n_pred), key=lambda i: pred_scores[i], reverse=True)

    tp_flags = [False] * n_pred
    matched_gt = [False] * n_gt

    for pred_idx in order:
        best_iou = iou_threshold
        best_gt = -1

        for gt_idx in range(n_gt):
            if matched_gt[gt_idx]:
                continue
            if pred_classes[pred_idx] != gt_classes[gt_idx]:
                continue
            iou = compute_iou(pred_boxes[pred_idx], gt_boxes[gt_idx])
            if iou >= best_iou:
                best_iou = iou
                best_gt = gt_idx

        if best_gt >= 0:
            tp_flags[pred_idx] = True
            matched_gt[best_gt] = True

    return tp_flags, matched_gt


def compute_precision_recall_f1(
    tp: int, fp: int, fn: int
) -> Tuple[float, float, float]:
    """
    计算精确率、召回率和F1分数

    Args:
        tp: 真正例数量
        fp: 假正例数量
        fn: 假负例数量

    Returns:
        (precision, recall, f1)
    """
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    return precision, recall, f1


def compute_average_precision(
    tp_flags: List[bool],
    n_gt: int,
) -> float:
    """
    计算单类别的平均精度（AP），使用11点插值法

    Args:
        tp_flags: 按置信度降序排列的TP标记列表
        n_gt: 该类别的真实框总数

    Returns:
        float: AP值，范围[0, 1]
    """
    if n_gt == 0:
        return 0.0

    tp_cumsum = np.cumsum(tp_flags).astype(float)
    fp_cumsum = np.cumsum([not t for t in tp_flags]).astype(float)

    recalls = tp_cumsum / n_gt
    precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-9)

    # 11点插值
    ap = 0.0
    for threshold in np.linspace(0, 1, 11):
        prec_at_rec = precisions[recalls >= threshold]
        ap += (prec_at_rec.max() if len(prec_at_rec) > 0 else 0.0)
    return ap / 11.0


class PerformanceMetrics:
    """
    性能指标计算器
    支持多类别目标检测评估，包括mAP、混淆矩阵、精确率/召回率/F1
    """

    def __init__(self, class_names: List[str], iou_threshold: float = 0.5):
        """
        Args:
            class_names: 类别名称列表
            iou_threshold: IoU匹配阈值，默认0.5（对应mAP@0.5）
        """
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.iou_threshold = iou_threshold

        # 每个类别的预测记录：(score, is_tp)
        self._per_class_preds: Dict[int, List[Tuple[float, bool]]] = {
            i: [] for i in range(self.num_classes)
        }
        # 每个类别的GT数量
        self._per_class_gt_count: Dict[int, int] = {
            i: 0 for i in range(self.num_classes)
        }
        # 混淆矩阵 [pred_class, gt_class]
        self._confusion: np.ndarray = np.zeros(
            (self.num_classes + 1, self.num_classes + 1), dtype=int
        )  # 最后一行/列为背景（FP/FN）

    def update(
        self,
        pred_boxes: List[Tuple[float, float, float, float]],
        pred_classes: List[int],
        pred_scores: List[float],
        gt_boxes: List[Tuple[float, float, float, float]],
        gt_classes: List[int],
    ) -> None:
        """
        添加一张图片的预测结果和真实标注

        Args:
            pred_boxes: 预测边界框列表 [(x,y,w,h), ...]
            pred_classes: 预测类别列表
            pred_scores: 预测置信度列表
            gt_boxes: 真实边界框列表
            gt_classes: 真实类别列表
        """
        # 更新GT计数
        for cls in gt_classes:
            if 0 <= cls < self.num_classes:
                self._per_class_gt_count[cls] += 1

        if not pred_boxes:
            # 所有GT都是FN
            for cls in gt_classes:
                if 0 <= cls < self.num_classes:
                    self._confusion[self.num_classes][cls] += 1
            return

        tp_flags, matched_gt = match_predictions(
            pred_boxes, pred_classes, pred_scores,
            gt_boxes, gt_classes, self.iou_threshold
        )

        # 记录每个预测的TP/FP
        for i, (cls, score, is_tp) in enumerate(
            zip(pred_classes, pred_scores, tp_flags)
        ):
            if 0 <= cls < self.num_classes:
                self._per_class_preds[cls].append((score, is_tp))

        # 更新混淆矩阵
        for pred_idx, (cls, is_tp) in enumerate(zip(pred_classes, tp_flags)):
            if not (0 <= cls < self.num_classes):
                continue
            if is_tp:
                self._confusion[cls][cls] += 1
            else:
                # FP：预测为cls但没有匹配的GT
                self._confusion[cls][self.num_classes] += 1

        # FN：未被匹配的GT
        for gt_idx, (gt_cls, was_matched) in enumerate(
            zip(gt_classes, matched_gt)
        ):
            if not was_matched and 0 <= gt_cls < self.num_classes:
                self._confusion[self.num_classes][gt_cls] += 1

    def compute_map(self) -> float:
        """
        计算所有类别的mAP@IoU

        Returns:
            float: mAP值，范围[0, 1]
        """
        aps = []
        for cls_id in range(self.num_classes):
            preds = sorted(
                self._per_class_preds[cls_id], key=lambda x: x[0], reverse=True
            )
            tp_flags = [p[1] for p in preds]
            n_gt = self._per_class_gt_count[cls_id]
            ap = compute_average_precision(tp_flags, n_gt)
            aps.append(ap)
        return float(np.mean(aps)) if aps else 0.0

    def compute_per_class_metrics(self) -> Dict[str, Dict[str, float]]:
        """
        计算每个类别的精确率、召回率、F1和AP

        Returns:
            Dict: {class_name: {precision, recall, f1, ap, support}}
        """
        result = {}
        for cls_id, cls_name in enumerate(self.class_names):
            preds = sorted(
                self._per_class_preds[cls_id], key=lambda x: x[0], reverse=True
            )
            tp_flags = [p[1] for p in preds]
            n_gt = self._per_class_gt_count[cls_id]

            tp = sum(tp_flags)
            fp = len(tp_flags) - tp
            fn = n_gt - tp

            precision, recall, f1 = compute_precision_recall_f1(tp, fp, fn)
            ap = compute_average_precision(tp_flags, n_gt)

            result[cls_name] = {
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "ap": round(ap, 4),
                "support": n_gt,
            }
        return result

    def compute_overall_metrics(self) -> Dict[str, float]:
        """
        计算整体（macro平均）精确率、召回率、F1和mAP

        Returns:
            Dict: {precision, recall, f1, map}
        """
        per_class = self.compute_per_class_metrics()
        classes_with_support = [
            v for v in per_class.values() if v["support"] > 0
        ]

        if not classes_with_support:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "map": 0.0}

        avg_precision = np.mean([v["precision"] for v in classes_with_support])
        avg_recall = np.mean([v["recall"] for v in classes_with_support])
        avg_f1 = np.mean([v["f1"] for v in classes_with_support])
        map_score = self.compute_map()

        return {
            "precision": round(float(avg_precision), 4),
            "recall": round(float(avg_recall), 4),
            "f1": round(float(avg_f1), 4),
            "map": round(map_score, 4),
        }

    def get_confusion_matrix(self) -> np.ndarray:
        """
        返回混淆矩阵（不含背景行/列）

        Returns:
            np.ndarray: shape (num_classes, num_classes)，行=预测，列=真实
        """
        return self._confusion[: self.num_classes, : self.num_classes].copy()

    def reset(self) -> None:
        """重置所有累积统计"""
        self._per_class_preds = {i: [] for i in range(self.num_classes)}
        self._per_class_gt_count = {i: 0 for i in range(self.num_classes)}
        self._confusion = np.zeros(
            (self.num_classes + 1, self.num_classes + 1), dtype=int
        )
