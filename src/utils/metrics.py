"""
Evaluation metrics for detection and recognition.

Provides:
- Detection metrics: IoU, mAP, Precision, Recall, F1
- Recognition metrics: CER, WER, Accuracy, Normalized Edit Distance
"""

import numpy as np
from typing import List, Tuple, Dict, Any
import editdistance
from collections import defaultdict


def calculate_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Calculate Intersection over Union (IoU) between two boxes.
    
    Args:
        box1: [x1, y1, x2, y2] or [x1, y1, w, h]
        box2: [x1, y1, x2, y2] or [x1, y1, w, h]
        
    Returns:
        IoU score
    """
    # Convert to [x1, y1, x2, y2] format if needed
    if len(box1) == 4 and box1[2] < box1[0]:
        box1 = [box1[0], box1[1], box1[0] + box1[2], box1[1] + box1[3]]
    if len(box2) == 4 and box2[2] < box2[0]:
        box2 = [box2[0], box2[1], box2[0] + box2[2], box2[1] + box2[3]]
    
    # Calculate intersection
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    # Calculate union
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    # Calculate IoU
    if union == 0:
        return 0.0
    
    return intersection / union


def calculate_map(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    iou_threshold: float = 0.5
) -> Dict[str, float]:
    """
    Calculate mean Average Precision (mAP) for detection.
    
    Args:
        predictions: List of predictions, each with 'boxes' and 'scores'
        ground_truths: List of ground truths, each with 'boxes'
        iou_threshold: IoU threshold for matching
        
    Returns:
        Dictionary with mAP, precision, recall, F1
    """
    all_pred_boxes = []
    all_pred_scores = []
    all_gt_boxes = []
    
    for pred, gt in zip(predictions, ground_truths):
        all_pred_boxes.extend(pred['boxes'])
        all_pred_scores.extend(pred['scores'])
        all_gt_boxes.extend(gt['boxes'])
    
    # Sort predictions by confidence
    sorted_indices = np.argsort(all_pred_scores)[::-1]
    all_pred_boxes = [all_pred_boxes[i] for i in sorted_indices]
    all_pred_scores = [all_pred_scores[i] for i in sorted_indices]
    
    # Match predictions to ground truths
    tp = np.zeros(len(all_pred_boxes))
    fp = np.zeros(len(all_pred_boxes))
    matched_gt = set()
    
    for i, pred_box in enumerate(all_pred_boxes):
        best_iou = 0
        best_gt_idx = -1
        
        for j, gt_box in enumerate(all_gt_boxes):
            if j in matched_gt:
                continue
            
            iou = calculate_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = j
        
        if best_iou >= iou_threshold and best_gt_idx != -1:
            tp[i] = 1
            matched_gt.add(best_gt_idx)
        else:
            fp[i] = 1
    
    # Calculate precision and recall
    tp_cumsum = np.cumsum(tp)
    fp_cumsum = np.cumsum(fp)
    
    recalls = tp_cumsum / len(all_gt_boxes) if len(all_gt_boxes) > 0 else np.zeros_like(tp_cumsum)
    precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)
    
    # Calculate AP
    ap = 0
    for t in np.arange(0, 1.1, 0.1):
        if np.sum(recalls >= t) == 0:
            p = 0
        else:
            p = np.max(precisions[recalls >= t])
        ap += p / 11
    
    # Calculate overall metrics
    total_tp = np.sum(tp)
    total_fp = np.sum(fp)
    total_fn = len(all_gt_boxes) - total_tp
    
    precision = total_tp / (total_tp + total_fp + 1e-6)
    recall = total_tp / (total_tp + total_fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    
    return {
        'mAP': ap,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def calculate_cer(predictions: List[str], ground_truths: List[str]) -> float:
    """
    Calculate Character Error Rate (CER).
    
    Args:
        predictions: List of predicted strings
        ground_truths: List of ground truth strings
        
    Returns:
        CER score
    """
    total_distance = 0
    total_length = 0
    
    for pred, gt in zip(predictions, ground_truths):
        distance = editdistance.eval(pred, gt)
        total_distance += distance
        total_length += len(gt)
    
    return total_distance / total_length if total_length > 0 else 0.0


def calculate_wer(predictions: List[str], ground_truths: List[str]) -> float:
    """
    Calculate Word Error Rate (WER).
    
    Args:
        predictions: List of predicted strings
        ground_truths: List of ground truth strings
        
    Returns:
        WER score
    """
    total_distance = 0
    total_words = 0
    
    for pred, gt in zip(predictions, ground_truths):
        pred_words = pred.split()
        gt_words = gt.split()
        
        distance = editdistance.eval(pred_words, gt_words)
        total_distance += distance
        total_words += len(gt_words)
    
    return total_distance / total_words if total_words > 0 else 0.0


def calculate_accuracy(predictions: List[str], ground_truths: List[str]) -> float:
    """
    Calculate exact match accuracy.
    
    Args:
        predictions: List of predicted strings
        ground_truths: List of ground truth strings
        
    Returns:
        Accuracy score
    """
    correct = sum(1 for pred, gt in zip(predictions, ground_truths) if pred == gt)
    return correct / len(predictions) if len(predictions) > 0 else 0.0


def calculate_normalized_ed(predictions: List[str], ground_truths: List[str]) -> float:
    """
    Calculate normalized edit distance.
    
    Args:
        predictions: List of predicted strings
        ground_truths: List of ground truth strings
        
    Returns:
        Normalized edit distance (0 = perfect, 1 = completely wrong)
    """
    total_score = 0
    
    for pred, gt in zip(predictions, ground_truths):
        if len(gt) == 0:
            score = 0 if len(pred) == 0 else 1
        else:
            distance = editdistance.eval(pred, gt)
            score = distance / len(gt)
        total_score += score
    
    return total_score / len(predictions) if len(predictions) > 0 else 0.0


class MetricTracker:
    """
    Track metrics during training and evaluation.
    """
    
    def __init__(self):
        self.metrics = defaultdict(list)
        self.best_metrics = {}
    
    def update(self, metric_dict: Dict[str, float]):
        """Update metrics with new values."""
        for key, value in metric_dict.items():
            self.metrics[key].append(value)
            
            # Track best value
            if key not in self.best_metrics:
                self.best_metrics[key] = value
            else:
                # For loss-like metrics (lower is better)
                if 'loss' in key.lower() or 'error' in key.lower():
                    if value < self.best_metrics[key]:
                        self.best_metrics[key] = value
                # For accuracy-like metrics (higher is better)
                else:
                    if value > self.best_metrics[key]:
                        self.best_metrics[key] = value
    
    def get_average(self, key: str, last_n: int = None) -> float:
        """Get average of a metric."""
        values = self.metrics[key]
        if last_n:
            values = values[-last_n:]
        return np.mean(values) if values else 0.0
    
    def get_best(self, key: str) -> float:
        """Get best value of a metric."""
        return self.best_metrics.get(key, 0.0)
    
    def get_latest(self, key: str) -> float:
        """Get latest value of a metric."""
        values = self.metrics[key]
        return values[-1] if values else 0.0
    
    def reset(self):
        """Reset all metrics."""
        self.metrics.clear()
        self.best_metrics.clear()
    
    def summary(self) -> Dict[str, Dict[str, float]]:
        """Get summary of all metrics."""
        summary = {}
        for key in self.metrics:
            summary[key] = {
                'latest': self.get_latest(key),
                'average': self.get_average(key),
                'best': self.get_best(key)
            }
        return summary


# Example usage
if __name__ == '__main__':
    # Test CER and WER
    predictions = ["hello world", "test string"]
    ground_truths = ["hello world", "test strng"]
    
    print(f"CER: {calculate_cer(predictions, ground_truths):.4f}")
    print(f"WER: {calculate_wer(predictions, ground_truths):.4f}")
    print(f"Accuracy: {calculate_accuracy(predictions, ground_truths):.4f}")
    print(f"Normalized ED: {calculate_normalized_ed(predictions, ground_truths):.4f}")
