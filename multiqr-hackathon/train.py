"""
Training and Validation Script
Tests the QR detection pipeline on training data
"""

import cv2
import json
import argparse
from pathlib import Path
import numpy as np
from typing import List, Dict
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.patches as patches


class QRDetector:
    """Simplified QR detector for training"""
    
    def __init__(self):
        self.qr_detector = cv2.QRCodeDetector()
    
    def detect(self, image: np.ndarray) -> List[Dict]:
        """Detect QR codes using both OpenCV and pyzbar"""
        from pyzbar import pyzbar
        
        detections = []
        
        # OpenCV detection
        try:
            success, decoded_info, points, _ = self.qr_detector.detectAndDecodeMulti(image)
            if success and points is not None:
                for i, point in enumerate(points):
                    if point is not None and len(point) > 0:
                        pts = point.reshape(-1, 2).astype(np.int32)
                        x_min, y_min = pts.min(axis=0)
                        x_max, y_max = pts.max(axis=0)
                        
                        det = {
                            'bbox': [int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)],
                            'confidence': 1.0,
                            'method': 'opencv'
                        }
                        if decoded_info and i < len(decoded_info):
                            det['data'] = decoded_info[i]
                        detections.append(det)
        except:
            pass
        
        # Pyzbar detection
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
            decoded_objects = pyzbar.decode(gray)
            
            for obj in decoded_objects:
                det = {
                    'bbox': [obj.rect.left, obj.rect.top, obj.rect.width, obj.rect.height],
                    'confidence': 1.0,
                    'method': 'pyzbar',
                    'data': obj.data.decode('utf-8', errors='ignore')
                }
                detections.append(det)
        except:
            pass
        
        return detections


def calculate_iou(box1: List[int], box2: List[int]) -> float:
    """Calculate IoU between two boxes [x, y, w, h]"""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Convert to corners
    x1_max, y1_max = x1 + w1, y1 + h1
    x2_max, y2_max = x2 + w2, y2 + h2
    
    # Intersection
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1_max, x2_max)
    yi2 = min(y1_max, y2_max)
    
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    
    # Union
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0


def evaluate_detection(predictions: List[Dict], ground_truth: List[Dict], iou_threshold: float = 0.5) -> Dict:
    """Evaluate detection performance"""
    tp = 0  # True positives
    fp = 0  # False positives
    fn = 0  # False negatives
    
    gt_matched = [False] * len(ground_truth)
    
    for pred in predictions:
        matched = False
        for i, gt in enumerate(ground_truth):
            if gt_matched[i]:
                continue
            
            iou = calculate_iou(pred['bbox'], gt['bbox'])
            if iou >= iou_threshold:
                tp += 1
                gt_matched[i] = True
                matched = True
                break
        
        if not matched:
            fp += 1
    
    fn = sum(1 for m in gt_matched if not m)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'fp': fp,
        'fn': fn
    }


def visualize_detections(image: np.ndarray, predictions: List[Dict], 
                        ground_truth: List[Dict], save_path: str = None):
    """Visualize predictions vs ground truth"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
    
    # Ground truth
    ax1.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax1.set_title('Ground Truth', fontsize=14)
    for gt in ground_truth:
        x, y, w, h = gt['bbox']
        rect = patches.Rectangle((x, y), w, h, linewidth=2, 
                                 edgecolor='green', facecolor='none')
        ax1.add_patch(rect)
    
    # Predictions
    ax2.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax2.set_title('Predictions', fontsize=14)
    for pred in predictions:
        x, y, w, h = pred['bbox']
        color = 'blue' if pred['method'] == 'opencv' else 'red'
        rect = patches.Rectangle((x, y), w, h, linewidth=2, 
                                 edgecolor=color, facecolor='none')
        ax2.add_patch(rect)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def train(data_dir: str, annotations_file: str, visualize: bool = False):
    """Main training loop"""
    # Load annotations
    with open(annotations_file, 'r') as f:
        annotations = json.load(f)
    
    # Initialize detector
    detector = QRDetector()
    
    # Process images
    all_metrics = []
    vis_count = 0
    max_vis = 10
    
    print(f"Processing {len(annotations)} images...")
    
    for ann in tqdm(annotations):
        image_path = Path(data_dir) / ann['image_path']
        if not image_path.exists():
            continue
        
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        
        # Detect
        predictions = detector.detect(image)
        
        # Evaluate
        metrics = evaluate_detection(predictions, ann['qrs'])
        all_metrics.append(metrics)
        
        # Visualize some examples
        if visualize and vis_count < max_vis and (metrics['fp'] > 0 or metrics['fn'] > 0):
            vis_path = f"outputs/vis_{ann['image_id']}.png"
            Path("outputs").mkdir(exist_ok=True)
            visualize_detections(image, predictions, ann['qrs'], vis_path)
            vis_count += 1
    
    # Calculate average metrics
    avg_precision = np.mean([m['precision'] for m in all_metrics])
    avg_recall = np.mean([m['recall'] for m in all_metrics])
    avg_f1 = np.mean([m['f1'] for m in all_metrics])
    
    total_tp = sum(m['tp'] for m in all_metrics)
    total_fp = sum(m['fp'] for m in all_metrics)
    total_fn = sum(m['fn'] for m in all_metrics)
    
    # Print results
    print("\n" + "="*50)
    print("VALIDATION RESULTS")
    print("="*50)
    print(f"Average Precision: {avg_precision:.4f}")
    print(f"Average Recall:    {avg_recall:.4f}")
    print(f"Average F1 Score:  {avg_f1:.4f}")
    print(f"\nTotal True Positives:  {total_tp}")
    print(f"Total False Positives: {total_fp}")
    print(f"Total False Negatives: {total_fn}")
    print("="*50)
    
    # Save metrics
    metrics_file = "outputs/training_metrics.json"
    Path("outputs").mkdir(exist_ok=True)
    with open(metrics_file, 'w') as f:
        json.dump({
            'avg_precision': avg_precision,
            'avg_recall': avg_recall,
            'avg_f1': avg_f1,
            'total_tp': total_tp,
            'total_fp': total_fp,
            'total_fn': total_fn,
            'per_image_metrics': all_metrics
        }, f, indent=2)
    
    print(f"\nMetrics saved to {metrics_file}")


def main():
    parser = argparse.ArgumentParser(description='Train and validate QR detection')
    parser.add_argument('--data', type=str, required=True, help='Training data directory')
    parser.add_argument('--annotations', type=str, required=True, help='Annotations JSON file')
    parser.add_argument('--visualize', action='store_true', help='Visualize detections')
    
    args = parser.parse_args()
    
    train(args.data, args.annotations, args.visualize)


if __name__ == '__main__':
    main()