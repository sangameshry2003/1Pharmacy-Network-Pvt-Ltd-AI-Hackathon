"""
Evaluation Script for QR Detection
Compares predictions against ground truth annotations
"""

import json
import argparse
import numpy as np
from typing import List, Dict, Tuple
from collections import defaultdict


def calculate_iou(box1: List[int], box2: List[int], box1_format='xywh', box2_format='xywh') -> float:
    """Calculate IoU between two boxes. Supports both [x,y,w,h] and [x1,y1,x2,y2] formats"""
    # Convert box1 to x1,y1,x2,y2 format
    if box1_format == 'xywh':
        x1, y1, w1, h1 = box1
        x1_max, y1_max = x1 + w1, y1 + h1
    else:  # x1y1x2y2 format
        x1, y1, x1_max, y1_max = box1
    
    # Convert box2 to x1,y1,x2,y2 format  
    if box2_format == 'xywh':
        x2, y2, w2, h2 = box2
        x2_max, y2_max = x2 + w2, y2 + h2
    else:  # x1y1x2y2 format
        x2, y2, x2_max, y2_max = box2
    
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1_max, x2_max)
    yi2 = min(y1_max, y2_max)
    
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    
    # Calculate areas based on format
    if box1_format == 'xywh':
        box1_area = w1 * h1
    else:
        box1_area = (x1_max - x1) * (y1_max - y1)
        
    if box2_format == 'xywh':
        box2_area = w2 * h2
    else:
        box2_area = (x2_max - x2) * (y2_max - y2)
        
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0


def calculate_map(predictions: Dict, ground_truths: Dict, iou_threshold: float = 0.5) -> Tuple[float, Dict]:
    """Calculate mean Average Precision"""
    
    # Match predictions to ground truth by image_id
    all_precisions = []
    all_recalls = []
    
    image_results = {}
    
    for img_id, pred_data in predictions.items():
        if img_id not in ground_truths:
            continue
        
        pred_boxes = pred_data['qrs']
        gt_boxes = ground_truths[img_id]['qrs']
        
        # Calculate matches
        tp = 0
        fp = 0
        fn = 0
        
        gt_matched = [False] * len(gt_boxes)
        
        for pred in pred_boxes:
            matched = False
            for i, gt in enumerate(gt_boxes):
                if gt_matched[i]:
                    continue
                
                iou = calculate_iou(pred['bbox'], gt['bbox'], box1_format='x1y1x2y2', box2_format='xywh')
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
        
        all_precisions.append(precision)
        all_recalls.append(recall)
        
        image_results[img_id] = {
            'precision': precision,
            'recall': recall,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'num_predictions': len(pred_boxes),
            'num_ground_truth': len(gt_boxes)
        }
    
    mAP = np.mean(all_precisions) if all_precisions else 0
    mean_recall = np.mean(all_recalls) if all_recalls else 0
    
    return mAP, mean_recall, image_results


def evaluate_decoding(predictions: Dict, ground_truths: Dict) -> Dict:
    """Evaluate decoding accuracy (Stage 2)"""
    
    total_matches = 0
    correct_decodes = 0
    total_gt_with_data = 0
    
    for img_id, pred_data in predictions.items():
        if img_id not in ground_truths:
            continue
        
        pred_boxes = pred_data['qrs']
        gt_boxes = ground_truths[img_id]['qrs']
        
        # Match based on IoU
        for pred in pred_boxes:
            if 'value' not in pred:
                continue
            
            for gt in gt_boxes:
                if 'data' not in gt:
                    continue
                
                iou = calculate_iou(pred['bbox'], gt['bbox'], box1_format='x1y1x2y2', box2_format='xywh')
                if iou >= 0.5:
                    total_matches += 1
                    if pred['value'] == gt['data']:
                        correct_decodes += 1
                    break
        
        # Count total GT with data
        total_gt_with_data += sum(1 for gt in gt_boxes if 'data' in gt)
    
    decode_accuracy = correct_decodes / total_matches if total_matches > 0 else 0
    coverage = total_matches / total_gt_with_data if total_gt_with_data > 0 else 0
    
    return {
        'decode_accuracy': decode_accuracy,
        'coverage': coverage,
        'correct_decodes': correct_decodes,
        'total_matches': total_matches,
        'total_gt_with_data': total_gt_with_data
    }


def print_evaluation_report(mAP: float, mean_recall: float, 
                           image_results: Dict, decode_metrics: Dict = None):
    """Print comprehensive evaluation report"""
    
    print("\n" + "="*70)
    print(" " * 20 + "EVALUATION REPORT")
    print("="*70)
    
    # Detection metrics
    print("\n📊 DETECTION METRICS (Stage 1)")
    print("-" * 70)
    print(f"Mean Average Precision (mAP@0.5): {mAP:.4f}")
    print(f"Mean Recall:                       {mean_recall:.4f}")
    print(f"F1 Score:                          {2 * mAP * mean_recall / (mAP + mean_recall) if (mAP + mean_recall) > 0 else 0:.4f}")
    
    # Aggregate statistics
    total_tp = sum(r['tp'] for r in image_results.values())
    total_fp = sum(r['fp'] for r in image_results.values())
    total_fn = sum(r['fn'] for r in image_results.values())
    total_pred = sum(r['num_predictions'] for r in image_results.values())
    total_gt = sum(r['num_ground_truth'] for r in image_results.values())
    
    print(f"\nTotal Predictions:                 {total_pred}")
    print(f"Total Ground Truth:                {total_gt}")
    print(f"True Positives:                    {total_tp}")
    print(f"False Positives:                   {total_fp}")
    print(f"False Negatives:                   {total_fn}")
    
    # Decoding metrics (Stage 2)
    if decode_metrics:
        print("\n" + "-" * 70)
        print("🔍 DECODING METRICS (Stage 2 - Bonus)")
        print("-" * 70)
        print(f"Decode Accuracy:                   {decode_metrics['decode_accuracy']:.4f}")
        print(f"Coverage:                          {decode_metrics['coverage']:.4f}")
        print(f"Correct Decodes:                   {decode_metrics['correct_decodes']}")
        print(f"Total Matched:                     {decode_metrics['total_matches']}")
        print(f"Total GT with Data:                {decode_metrics['total_gt_with_data']}")
    
    # Per-image statistics
    print("\n" + "-" * 70)
    print("📈 PER-IMAGE STATISTICS")
    print("-" * 70)
    
    precisions = [r['precision'] for r in image_results.values()]
    recalls = [r['recall'] for r in image_results.values()]
    
    print(f"Images Evaluated:                  {len(image_results)}")
    print(f"Perfect Detections (P=R=1):        {sum(1 for p, r in zip(precisions, recalls) if p == 1.0 and r == 1.0)}")
    print(f"Images with False Positives:       {sum(1 for r in image_results.values() if r['fp'] > 0)}")
    print(f"Images with False Negatives:       {sum(1 for r in image_results.values() if r['fn'] > 0)}")
    
    # Worst performers
    print("\n" + "-" * 70)
    print("⚠️  WORST PERFORMING IMAGES (Top 5)")
    print("-" * 70)
    
    sorted_images = sorted(image_results.items(), 
                          key=lambda x: x[1]['recall'], 
                          reverse=False)[:5]
    
    for img_id, metrics in sorted_images:
        print(f"{img_id:15s} | Precision: {metrics['precision']:.3f} | "
              f"Recall: {metrics['recall']:.3f} | "
              f"FP: {metrics['fp']:2d} | FN: {metrics['fn']:2d}")
    
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Evaluate QR detection predictions')
    parser.add_argument('--predictions', type=str, required=True, 
                       help='Path to predictions JSON file')
    parser.add_argument('--ground_truth', type=str, required=True, 
                       help='Path to ground truth JSON file')
    parser.add_argument('--iou_threshold', type=float, default=0.5, 
                       help='IoU threshold for matching')
    parser.add_argument('--output', type=str, default='outputs/evaluation_results.json',
                       help='Output file for detailed results')
    
    args = parser.parse_args()
    
    # Load data
    print(f"Loading predictions from: {args.predictions}")
    with open(args.predictions, 'r') as f:
        predictions_list = json.load(f)
    
    print(f"Loading ground truth from: {args.ground_truth}")
    with open(args.ground_truth, 'r') as f:
        ground_truth_list = json.load(f)
    
    # Convert to dictionaries for easier lookup
    predictions = {item['image_id']: item for item in predictions_list}
    ground_truths = {item['image_id']: item for item in ground_truth_list}
    
    print(f"\nEvaluating {len(predictions)} predictions against {len(ground_truths)} ground truth annotations...")
    
    # Calculate detection metrics
    mAP, mean_recall, image_results = calculate_map(predictions, ground_truths, args.iou_threshold)
    
    # Check if stage 2 (decoding)
    has_decoding = any('value' in qr for item in predictions_list for qr in item.get('qrs', []))
    decode_metrics = None
    
    if has_decoding:
        print("Stage 2 submission detected - evaluating decoding accuracy...")
        decode_metrics = evaluate_decoding(predictions, ground_truths)
    
    # Print report
    print_evaluation_report(mAP, mean_recall, image_results, decode_metrics)
    
    # Save detailed results
    results = {
        'detection_metrics': {
            'mAP': mAP,
            'mean_recall': mean_recall,
            'iou_threshold': args.iou_threshold
        },
        'decode_metrics': decode_metrics,
        'per_image_results': image_results
    }
    
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Detailed results saved to: {args.output}")


if __name__ == '__main__':
    main()