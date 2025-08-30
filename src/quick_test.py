#!/usr/bin/env python3
"""
Quick test script for anomaly detection
ทดสอบระบบตรวจจับความผิดปกติแบบเร็ว
"""

import cv2
import torch
import numpy as np
import time
from pathlib import Path
import sys
import os

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import ConvAutoencoder
from spatial_anomaly_detector import SpatialAnomalyDetector
from motion_anomaly_detector import MotionAnomalyDetector

def load_model(model_path):
    """โหลดโมเดล autoencoder"""
    print(f"กำลังโหลดโมเดลจาก: {model_path}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"ใช้ device: {device}")
    
    model = ConvAutoencoder()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    print("โหลดโมเดลสำเร็จ!")
    return model, device

def test_with_video(video_path, model, device, max_frames=50):
    """ทดสอบกับวิดีโอแบบเร็ว (จำกัดจำนวนเฟรม)"""
    print(f"กำลังทดสอบกับวิดีโอ: {video_path}")
    print(f"จำกัดจำนวนเฟรม: {max_frames}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("ไม่สามารถเปิดวิดีโอได้!")
        return
    
    # สร้าง detector
    spatial_detector = SpatialAnomalyDetector(model, device)
    motion_detector = MotionAnomalyDetector()
    
    # เตรียม VideoWriter สำหรับบันทึกผลลัพธ์
    fourcc = cv2.VideoWriter_fourcc(*'XVID')  # เปลี่ยนเป็น XVID codec
    out_path = video_path.replace('.mp4', '_anomaly_output.mp4')
    out_path = out_path.replace('.avi', '_anomaly_output.avi')  # แก้ไข extension สำหรับ .avi
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width, height = 256, 256
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print(f"ไม่สามารถสร้างไฟล์วิดีโอได้: {out_path}")
        return
    
    frame_count = 0
    start_time = time.time()
    prev_frame = None
    
    while cap.isOpened() and frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        print(f"ประมวลผลเฟรม: {frame_count}/{max_frames}")
        
        # ลดขนาดภาพเพื่อความเร็ว
        frame = cv2.resize(frame, (256, 256))
        display_frame = frame.copy()
        
        # ตรวจจับ spatial anomaly
        error_map, heatmap, bounding_boxes = spatial_detector.detect_spatial_anomalies(frame)
        spatial_score = float(np.mean(error_map))
        
        # วาด bounding box spatial anomaly
        if bounding_boxes:
            display_frame = spatial_detector.draw_anomaly_regions(display_frame, bounding_boxes, error_map, heatmap)
        
        # ตรวจจับ motion anomaly (ทุก 5 เฟรม)
        motion_score = 0
        if frame_count % 5 == 0 and prev_frame is not None:
            anomalies = motion_detector.detect_anomalies(frame, prev_frame)
            if anomalies:
                motion_score = max(a['confidence'] for a in anomalies.values())
                # วาด label motion anomaly (อังกฤษ)
                y0 = 30
                for k, a in anomalies.items():
                    label = k.replace('_', ' ').capitalize()  # ใช้ชื่อ key เป็น label ภาษาอังกฤษ
                    cv2.putText(display_frame, label, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
                    y0 += 35
        prev_frame = frame.copy()
        
        # แสดงผลลัพธ์
        if spatial_score > 0.5 or motion_score > 0.5:
            print(f"  เฟรม {frame_count}: Spatial={spatial_score:.3f}, Motion={motion_score:.3f} [ANOMALY!]")
        else:
            print(f"  เฟรม {frame_count}: Spatial={spatial_score:.3f}, Motion={motion_score:.3f}")
        
        # ไม่ต้องแสดง real-time
        # cv2.imshow('Anomaly Detection', display_frame)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break
        # บันทึกวิดีโอ
        out.write(display_frame)
    
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    end_time = time.time()
    print(f"\nเสร็จสิ้น! ใช้เวลา: {end_time - start_time:.2f} วินาที")
    print(f"ความเร็ว: {frame_count/(end_time - start_time):.2f} เฟรม/วินาที")
    print(f"วิดีโอผลลัพธ์ถูกบันทึกที่: {out_path}")

def main():
    """ฟังก์ชันหลัก"""
    print("=== ระบบทดสอบ Anomaly Detection แบบเร็ว ===\n")
    
    # ตรวจสอบโมเดล
    model_path = "../autoencoder_avenue.pth"
    if not Path(model_path).exists():
        print(f"ไม่พบโมเดล: {model_path}")
        return
    
    # โหลดโมเดล
    model, device = load_model(model_path)
    
    # หาวิดีโอทดสอบ
    test_videos = [
        "/Users/rungpilinanantathanavit/Documents/Avenue_Dataset/testing_videos/08.avi",
        "/Users/rungpilinanantathanavit/Documents/Avenue_Dataset/testing_videos/21.avi",
        "/Users/rungpilinanantathanavit/Documents/Avenue_Dataset/testing_videos/20.avi"
    ]
    
    for video_path in test_videos:
        if Path(video_path).exists():
            print(f"\n{'='*50}")
            test_with_video(video_path, model, device, max_frames=30)
            break
    else:
        print("ไม่พบวิดีโอทดสอบ! กรุณาเตรียมวิดีโอทดสอบก่อน")

if __name__ == "__main__":
    main() 