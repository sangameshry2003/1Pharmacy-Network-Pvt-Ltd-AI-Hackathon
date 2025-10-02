"""
Demo Script - Test QR Detection on Sample Images
Quick way to test the system before full submission
"""

import cv2
import sys
from pathlib import Path
from pyzbar import pyzbar
import numpy as np
import argparse


def simple_detect(image_path: str):
    """Simple QR detection for demo"""
    print(f"\n{'='*60}")
    print(f"Processing: {Path(image_path).name}")
    print('='*60)
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print("❌ Error: Could not load image")
        return
    
    h, w = image.shape[:2]
    print(f"Image size: {w}x{h}")
    
    detections = []
    
    # Method 1: OpenCV
    print("\n🔍 Method 1: OpenCV QRCodeDetector")
    qr_detector = cv2.QRCodeDetector()
    try:
        success, decoded_info, points, _ = qr_detector.detectAndDecodeMulti(image)
        if success and points is not None:
            for i, point in enumerate(points):
                if point is not None and len(point) > 0:
                    pts = point.reshape(-1, 2).astype(np.int32)
                    x_min, y_min = pts.min(axis=0)
                    x_max, y_max = pts.max(axis=0)
                    
                    det = {
                        'bbox': [int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)],
                        'method': 'opencv',
                        'data': decoded_info[i] if decoded_info and i < len(decoded_info) else None
                    }
                    detections.append(det)
                    print(f"  ✓ Found QR at ({x_min}, {y_min}), size: {x_max-x_min}x{y_max-y_min}")
                    if det['data']:
                        print(f"    Data: {det['data']}")
        else:
            print("  ✗ No QR codes found")
    except Exception as e:
        print(f"  ✗ Error: {e}")
    
    # Method 2: Pyzbar
    print("\n🔍 Method 2: Pyzbar")
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        decoded_objects = pyzbar.decode(gray)
        
        if decoded_objects:
            for obj in decoded_objects:
                det = {
                    'bbox': [obj.rect.left, obj.rect.top, obj.rect.width, obj.rect.height],
                    'method': 'pyzbar',
                    'data': obj.data.decode('utf-8', errors='ignore')
                }
                detections.append(det)
                print(f"  ✓ Found QR at ({obj.rect.left}, {obj.rect.top}), "
                      f"size: {obj.rect.width}x{obj.rect.height}")
                print(f"    Data: {det['data']}")
        else:
            print("  ✗ No QR codes found")
    except Exception as e:
        print(f"  ✗ Error: {e}")
    
    # Summary
    print(f"\n{'='*60}")
    print(f"📊 Summary: Detected {len(detections)} QR code(s)")
    print('='*60)
    
    # Visualize
    if detections:
        output_image = image.copy()
        for i, det in enumerate(detections):
            x, y, w, h = det['bbox']
            color = (0, 255, 0) if det['method'] == 'opencv' else (0, 0, 255)
            cv2.rectangle(output_image, (x, y), (x + w, y + h), color, 3)
            
            label = f"#{i+1} ({det['method']})"
            cv2.putText(output_image, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Save output
        output_path = f"outputs/demo_{Path(image_path).stem}_result.jpg"
        Path("outputs").mkdir(exist_ok=True)
        cv2.imwrite(output_path, output_image)
        print(f"\n💾 Result saved to: {output_path}")
    
    return detections


def demo_batch(input_dir: str, num_images: int = 5):
    """Run demo on multiple images"""
    input_path = Path(input_dir)
    image_files = list(input_path.glob('*.jpg'))[:num_images]
    
    print(f"\n🚀 Running demo on {len(image_files)} images from {input_dir}")
    
    total_detections = 0
    for img_file in image_files:
        detections = simple_detect(str(img_file))
        if detections:
            total_detections += len(detections)
    
    print(f"\n{'='*60}")
    print(f"✅ Demo complete!")
    print(f"Total images processed: {len(image_files)}")
    print(f"Total QR codes detected: {total_detections}")
    print('='*60)


def main():
    parser = argparse.ArgumentParser(description='Demo QR detection system')
    parser.add_argument('--image', type=str, help='Single image path')
    parser.add_argument('--dir', type=str, help='Directory with images')
    parser.add_argument('--num', type=int, default=5, help='Number of images to test')
    
    args = parser.parse_args()
    
    if args.image:
        simple_detect(args.image)
    elif args.dir:
        demo_batch(args.dir, args.num)
    else:
        print("Usage:")
        print("  Single image: python demo.py --image path/to/image.jpg")
        print("  Batch demo:   python demo.py --dir path/to/images/ --num 5")


if __name__ == '__main__':
    main()