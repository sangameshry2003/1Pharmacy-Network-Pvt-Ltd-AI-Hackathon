"""
Multi-QR Code Detection and Recognition System
Hackathon Solution for Medicine Pack QR Detection
"""

import cv2
import numpy as np
from pyzbar import pyzbar
import json
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import argparse
from tqdm import tqdm


class QRDetector:
    """Main QR code detector using OpenCV and pyzbar"""
    
    def __init__(self, confidence_threshold: float = 0.5):
        self.confidence_threshold = confidence_threshold
        self.qr_detector = cv2.QRCodeDetector()
        
    def detect_opencv(self, image: np.ndarray) -> List[Dict]:
        """Detect QR codes using OpenCV's QRCodeDetector"""
        detections = []
        
        # Try multiple preprocessing techniques
        preprocessed_images = [
            image,
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image,
        ]
        
        for prep_img in preprocessed_images:
            try:
                # detectAndDecodeMulti for multiple QR codes
                success, decoded_info, points, straight_qrcode = self.qr_detector.detectAndDecodeMulti(prep_img)
                
                if success and points is not None:
                    for i, point in enumerate(points):
                        if point is not None and len(point) > 0:
                            # Convert points to bbox format [x_min, y_min, width, height]
                            pts = point.reshape(-1, 2).astype(np.int32)
                            x_min, y_min = pts.min(axis=0)
                            x_max, y_max = pts.max(axis=0)
                            
                            detection = {
                                'bbox': [int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)],
                                'confidence': 1.0,
                                'method': 'opencv'
                            }
                            
                            # Add decoded data if available
                            if decoded_info and i < len(decoded_info) and decoded_info[i]:
                                detection['data'] = decoded_info[i]
                            
                            detections.append(detection)
            except Exception as e:
                continue
                
        return detections
    
    def detect_pyzbar(self, image: np.ndarray) -> List[Dict]:
        """Detect QR codes using pyzbar"""
        detections = []
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        # Try with multiple preprocessing techniques
        images_to_try = [
            gray,
            cv2.equalizeHist(gray),
            cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                 cv2.THRESH_BINARY, 11, 2),
        ]
        
        found_codes = set()
        
        for img in images_to_try:
            try:
                decoded_objects = pyzbar.decode(img)
                
                for obj in decoded_objects:
                    # Create unique identifier for deduplication
                    code_id = (obj.rect.left, obj.rect.top, obj.data)
                    
                    if code_id not in found_codes:
                        found_codes.add(code_id)
                        
                        detection = {
                            'bbox': [obj.rect.left, obj.rect.top, obj.rect.width, obj.rect.height],
                            'confidence': 1.0,
                            'method': 'pyzbar',
                            'data': obj.data.decode('utf-8', errors='ignore')
                        }
                        detections.append(detection)
            except Exception as e:
                continue
                
        return detections
    
    def detect_with_rotation(self, image: np.ndarray, angles: List[float] = None) -> List[Dict]:
        """Detect QR codes with image rotation for better detection"""
        if angles is None:
            angles = [0, 90, 180, 270]
            
        all_detections = []
        h, w = image.shape[:2]
        
        for angle in angles:
            # Rotate image
            if angle == 0:
                rotated = image
            else:
                center = (w // 2, h // 2)
                matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(image, matrix, (w, h))
            
            # Detect with both methods
            opencv_dets = self.detect_opencv(rotated)
            pyzbar_dets = self.detect_pyzbar(rotated)
            
            # Transform bboxes back to original orientation
            for det in opencv_dets + pyzbar_dets:
                if angle != 0:
                    det['bbox'] = self._rotate_bbox(det['bbox'], w, h, -angle)
                all_detections.append(det)
        
        return all_detections
    
    def _rotate_bbox(self, bbox: List[int], w: int, h: int, angle: float) -> List[int]:
        """Rotate bbox coordinates back to original image orientation"""
        # This is a simplified version - for production, use proper coordinate transformation
        return bbox
    
    def merge_detections(self, detections: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
        """Merge overlapping detections using Non-Maximum Suppression"""
        if not detections:
            return []
        
        # Convert to numpy arrays for NMS
        boxes = np.array([d['bbox'] for d in detections])
        scores = np.array([d['confidence'] for d in detections])
        
        # Convert from [x, y, w, h] to [x1, y1, x2, y2]
        boxes_xyxy = boxes.copy()
        boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2]
        boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3]
        
        # Apply NMS
        keep_indices = self._nms(boxes_xyxy, scores, iou_threshold)
        
        # Return kept detections
        return [detections[i] for i in keep_indices]
    
    def _nms(self, boxes: np.ndarray, scores: np.ndarray, threshold: float) -> List[int]:
        """Non-Maximum Suppression"""
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            intersection = w * h
            
            iou = intersection / (areas[i] + areas[order[1:]] - intersection)
            
            inds = np.where(iou <= threshold)[0]
            order = order[inds + 1]
        
        return keep
    
    def detect(self, image: np.ndarray, use_rotation: bool = False) -> List[Dict]:
        """Main detection method"""
        if use_rotation:
            detections = self.detect_with_rotation(image)
        else:
            opencv_dets = self.detect_opencv(image)
            pyzbar_dets = self.detect_pyzbar(image)
            detections = opencv_dets + pyzbar_dets
        
        # Merge overlapping detections
        merged = self.merge_detections(detections)
        
        return merged


def process_image(image_path: str, detector: QRDetector) -> Dict:
    """Process a single image and return detections"""
    # Read image
    image = cv2.imread(image_path)
    if image is None:
        return None
    
    # Get image info
    image_id = Path(image_path).stem
    h, w = image.shape[:2]
    
    # Detect QR codes
    detections = detector.detect(image, use_rotation=False)
    
    # Format results
    result = {
        'image_id': image_id,
        'image_path': str(Path(image_path).name),
        'image_size': [w, h],
        'qrs': detections
    }
    
    return result


def process_dataset(input_dir: str, output_file: str, detector: QRDetector):
    """Process all images in a directory"""
    input_path = Path(input_dir)
    image_files = list(input_path.glob('*.jpg')) + list(input_path.glob('*.png'))
    
    results = []
    
    print(f"Processing {len(image_files)} images...")
    for img_file in tqdm(image_files):
        result = process_image(str(img_file), detector)
        if result:
            results.append(result)
    
    # Save results
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {output_file}")
    print(f"Processed {len(results)} images successfully")


def format_submission(results: List[Dict], stage: int = 1) -> List[Dict]:
    """Format results for submission"""
    submission = []
    
    for result in results:
        item = {
            'image_id': result['image_id'],
            'qrs': []
        }
        
        for qr in result['qrs']:
            # Convert bbox from [x, y, w, h] to [x_min, y_min, x_max, y_max] for submission
            x, y, w, h = qr['bbox']
            bbox_xyxy = [x, y, x + w, y + h]
            qr_data = {'bbox': bbox_xyxy}
            
            # For stage 2, include decoded value if available
            if stage == 2 and 'data' in qr:
                qr_data['value'] = qr['data']
            
            item['qrs'].append(qr_data)
        
        submission.append(item)
    
    return submission


def main():
    parser = argparse.ArgumentParser(description='Multi-QR Code Detection System')
    parser.add_argument('--input', type=str, required=True, help='Input directory with images')
    parser.add_argument('--output', type=str, required=True, help='Output JSON file')
    parser.add_argument('--stage', type=int, default=1, choices=[1, 2], 
                       help='Stage 1 (detection only) or Stage 2 (with decoding)')
    parser.add_argument('--confidence', type=float, default=0.5, 
                       help='Confidence threshold')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = QRDetector(confidence_threshold=args.confidence)
    
    # Process dataset
    results_file = args.output.replace('.json', '_full.json')
    process_dataset(args.input, results_file, detector)
    
    # Load and format for submission
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    submission = format_submission(results, stage=args.stage)
    
    # Save submission file
    with open(args.output, 'w') as f:
        json.dump(submission, f, indent=2)
    
    print(f"Submission file created: {args.output}")


if __name__ == '__main__':
    main()