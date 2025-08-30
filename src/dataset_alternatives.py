"""
Dataset ทางเลือกสำหรับ Anomaly Detection ที่มีเหตุการณ์ผิดปกติชัดเจน
====================================================================

1. 🚗 Avenue Dataset
   - เหตุการณ์: คนวิ่ง, คนขี่จักรยาน, คนลากกระเป๋า, คนเดินย้อนทิศทาง
   - ลิงก์: https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html
   - ขนาด: ~3GB

2. 🏫 ShanghaiTech Campus Dataset
   - เหตุการณ์: คนวิ่ง, คนขี่จักรยาน, คนลากกระเป๋า, คนเดินย้อนทิศทาง
   - ลิงก์: https://github.com/StevenLiuWen/ano_pred_cvpr2018
   - ขนาด: ~2.7GB

3. 🚶‍♂️ CUHK Avenue Dataset
   - เหตุการณ์: คนวิ่ง, คนขี่จักรยาน, คนลากกระเป๋า
   - ลิงก์: https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html
   - ขนาด: ~3GB

4. 🎬 UCF Crime Dataset
   - เหตุการณ์: การชกต่อย, การขโมย, การทำลายทรัพย์สิน, การใช้ปืน
   - ลิงก์: https://webpages.uncc.edu/cchen62/dataset.html
   - ขนาด: ~2.3GB

5. 🏢 Subway Dataset
   - เหตุการณ์: คนวิ่ง, คนขี่จักรยาน, คนลากกระเป๋า
   - ลิงก์: https://www.svcl.ucsd.edu/projects/anomaly/dataset.htm
   - ขนาด: ~1.5GB
"""

import os
import requests
import zipfile
import tarfile
from pathlib import Path

def download_avenue_dataset():
    """
    ดาวน์โหลด Avenue Dataset
    """
    print("Downloading Avenue Dataset...")
    
    # URLs for Avenue dataset
    base_url = "http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html"
    
    print("Avenue Dataset URLs:")
    print("1. Training videos: http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/Avenue_Dataset.zip")
    print("2. Testing videos: http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/Avenue_Dataset.zip")
    
    print("\nManual download required:")
    print("1. ไปที่: https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html")
    print("2. ดาวน์โหลด Avenue_Dataset.zip")
    print("3. แตกไฟล์ใส่โฟลเดอร์ data/avenue/")
    
    return False

def create_simple_anomaly_dataset():
    """
    สร้าง simple anomaly dataset จากวิดีโอ YouTube หรือไฟล์ที่มีอยู่
    """
    print("Creating simple anomaly dataset...")
    
    # สร้างโฟลเดอร์
    output_dir = "data/simple_anomalies"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Created directory: {output_dir}")
    print("\nTo add your own videos:")
    print("1. ใส่ไฟล์วิดีโอ (.mp4, .avi) ในโฟลเดอร์ data/simple_anomalies/")
    print("2. ใช้ชื่อไฟล์ที่สื่อความหมาย เช่น:")
    print("   - running.mp4")
    print("   - fighting.mp4") 
    print("   - theft.mp4")
    print("   - vehicle.mp4")
    
    return output_dir

def create_webcam_anomaly_detector():
    """
    สร้าง real-time anomaly detector จาก webcam
    """
    print("Creating real-time webcam anomaly detector...")
    
    code = '''
import cv2
import numpy as np
from improved_anomaly_detector import ImprovedAnomalyDetector
import torch

def webcam_anomaly_detection():
    """
    Real-time anomaly detection จาก webcam
    """
    # Initialize detector
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    detector = ImprovedAnomalyDetector('autoencoder_ucsd.pth', device)
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Cannot open webcam")
        return
    
    print("Webcam anomaly detection started!")
    print("Press 'q' to quit, 's' to save frame")
    
    frame_count = 0
    anomaly_frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Resize frame
        frame_resized = cv2.resize(frame, (128, 128))
        
        # Detect anomalies
        detection_result = detector.detect_anomalies(frame_resized, method='adaptive', sensitivity=1.5)
        
        # Draw results
        if detection_result['is_anomaly']:
            cv2.putText(frame, "ANOMALY DETECTED!", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.rectangle(frame, (0, 0), (frame.shape[1]-1, frame.shape[0]-1), (0, 0, 255), 3)
            anomaly_frames.append(frame_count)
        
        # Add frame info
        cv2.putText(frame, f"Frame: {frame_count}", (10, frame.shape[0]-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Error: {detection_result['frame_error']:.4f}", (10, frame.shape[0]-50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show frame
        cv2.imshow('Real-time Anomaly Detection', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save anomaly frame
            cv2.imwrite(f'anomaly_frame_{frame_count}.jpg', frame)
            print(f"Saved anomaly frame: anomaly_frame_{frame_count}.jpg")
        
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"Total frames processed: {frame_count}")
    print(f"Anomaly frames detected: {len(anomaly_frames)}")
    print(f"Anomaly percentage: {len(anomaly_frames)/frame_count*100:.1f}%")

if __name__ == "__main__":
    webcam_anomaly_detection()
'''
    
    with open('src/webcam_anomaly_detection.py', 'w') as f:
        f.write(code)
    
    print("Created: src/webcam_anomaly_detection.py")
    print("Run with: python3 src/webcam_anomaly_detection.py")
    
    return True

def main():
    print("Dataset Alternatives for Better Anomaly Detection")
    print("=" * 50)
    
    print("\n1. Avenue Dataset (Recommended)")
    print("   - เหตุการณ์ผิดปกติชัดเจน")
    print("   - คนวิ่ง, คนขี่จักรยาน, คนลากกระเป๋า")
    download_avenue_dataset()
    
    print("\n2. Simple Anomaly Dataset")
    print("   - สร้างจากวิดีโอของคุณเอง")
    output_dir = create_simple_anomaly_dataset()
    
    print("\n3. Real-time Webcam Detection")
    print("   - ตรวจจับจากกล้อง webcam")
    create_webcam_anomaly_detector()
    
    print("\n" + "=" * 50)
    print("RECOMMENDATIONS:")
    print("=" * 50)
    print("1. สำหรับการทดลอง: ใช้ webcam detection")
    print("2. สำหรับ dataset ดี: ดาวน์โหลด Avenue Dataset")
    print("3. สำหรับวิดีโอของคุณ: ใส่ไฟล์ใน data/simple_anomalies/")

if __name__ == "__main__":
    main() 