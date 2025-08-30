import os
import shutil
import cv2
import numpy as np
from pathlib import Path

def prepare_ucsd_dataset(source_path, target_path, max_videos=None):
    """
    เตรียม UCSD dataset สำหรับใช้ในโปรเจกต์
    :param source_path: path ของ UCSD dataset
    :param target_path: path ปลายทางในโปรเจกต์
    :param max_videos: จำนวนวิดีโอสูงสุดที่จะใช้ (None = ใช้ทั้งหมด)
    """
    
    # สร้างโฟลเดอร์ปลายทาง
    train_target = os.path.join(target_path, 'frames_train')
    test_target = os.path.join(target_path, 'frames_test')
    os.makedirs(train_target, exist_ok=True)
    os.makedirs(test_target, exist_ok=True)
    
    # เตรียม Train data
    train_source = os.path.join(source_path, 'UCSDped1', 'Train')
    train_videos = sorted([d for d in os.listdir(train_source) if d.startswith('Train')])
    
    if max_videos:
        train_videos = train_videos[:max_videos]
    
    print(f"Preparing {len(train_videos)} training videos...")
    
    for i, video_name in enumerate(train_videos):
        video_path = os.path.join(train_source, video_name)
        frames = sorted([f for f in os.listdir(video_path) if f.endswith('.tif')])
        
        # สร้างโฟลเดอร์สำหรับวิดีโอนี้
        video_target = os.path.join(train_target, f"video_{i:03d}")
        os.makedirs(video_target, exist_ok=True)
        
        # คัดลอกและแปลงเฟรม
        for j, frame_name in enumerate(frames):
            frame_path = os.path.join(video_path, frame_name)
            target_frame = os.path.join(video_target, f"frame_{j:04d}.jpg")
            
            # อ่านไฟล์ .tif และแปลงเป็น .jpg
            img = cv2.imread(frame_path)
            if img is not None:
                cv2.imwrite(target_frame, img)
        
        print(f"  Processed {video_name}: {len(frames)} frames")
    
    # เตรียม Test data (เลือกบางส่วน)
    test_source = os.path.join(source_path, 'UCSDped1', 'Test')
    test_videos = sorted([d for d in os.listdir(test_source) if d.startswith('Test') and not d.endswith('_gt')])
    
    if max_videos:
        test_videos = test_videos[:max_videos//2]  # ใช้ครึ่งหนึ่งของ train
    
    print(f"Preparing {len(test_videos)} test videos...")
    
    for i, video_name in enumerate(test_videos):
        video_path = os.path.join(test_source, video_name)
        frames = sorted([f for f in os.listdir(video_path) if f.endswith('.tif')])
        
        # สร้างโฟลเดอร์สำหรับวิดีโอนี้
        video_target = os.path.join(test_target, f"video_{i:03d}")
        os.makedirs(video_target, exist_ok=True)
        
        # คัดลอกและแปลงเฟรม
        for j, frame_name in enumerate(frames):
            frame_path = os.path.join(video_path, frame_name)
            target_frame = os.path.join(video_target, f"frame_{j:04d}.jpg")
            
            # อ่านไฟล์ .tif และแปลงเป็น .jpg
            img = cv2.imread(frame_path)
            if img is not None:
                cv2.imwrite(target_frame, img)
        
        print(f"  Processed {video_name}: {len(frames)} frames")
    
    print(f"Dataset prepared successfully!")
    print(f"Train frames: {train_target}")
    print(f"Test frames: {test_target}")

if __name__ == "__main__":
    # ตั้งค่า path
    source_dataset = "/Users/rungpilinanantathanavit/Documents/UCSD_Anomaly_Dataset.v1p2"
    target_dataset = "data"
    
    # เตรียม dataset (ใช้ 5 วิดีโอแรกสำหรับทดลอง)
    prepare_ucsd_dataset(source_dataset, target_dataset, max_videos=5) 