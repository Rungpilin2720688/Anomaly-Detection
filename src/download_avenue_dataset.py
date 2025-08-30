"""
Download and prepare Avenue Dataset for anomaly detection
========================================================

Avenue Dataset มีเหตุการณ์ผิดปกติที่ชัดเจน:
- คนวิ่ง (running)
- คนขี่จักรยาน (cycling) 
- คนลากกระเป๋า (pulling suitcase)
- คนเดินย้อนทิศทาง (walking in wrong direction)
"""

import os
import requests
import zipfile
import tarfile
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

def download_file(url, filename):
    """
    ดาวน์โหลดไฟล์พร้อม progress bar
    """
    print(f"Downloading {filename}...")
    
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(filename, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
        
        print(f"✅ Downloaded: {filename}")
        return True
        
    except Exception as e:
        print(f"❌ Download failed: {e}")
        return False

def extract_zip(zip_path, extract_to):
    """
    แตกไฟล์ ZIP
    """
    print(f"Extracting {zip_path}...")
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print(f"✅ Extracted to: {extract_to}")
        return True
    except Exception as e:
        print(f"❌ Extraction failed: {e}")
        return False

def convert_video_to_frames(video_path, output_dir, max_frames=None):
    """
    แปลงวิดีโอเป็นเฟรม
    """
    print(f"Converting video to frames: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {video_path}")
        return False
    
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if max_frames and saved_count >= max_frames:
            break
        
        # Save frame
        frame_filename = os.path.join(output_dir, f"frame_{saved_count:06d}.jpg")
        cv2.imwrite(frame_filename, frame)
        saved_count += 1
        
        frame_count += 1
        
        if frame_count % 100 == 0:
            print(f"Processed {frame_count} frames, saved {saved_count}")
    
    cap.release()
    print(f"✅ Converted {saved_count} frames from {video_path}")
    return True

def prepare_avenue_dataset(data_dir=None):
    print("Preparing Avenue Dataset...")
    if data_dir is None:
        data_dir = Path("/Users/rungpilinanantathanavit/Documents/Avenue_Dataset")
    else:
        data_dir = Path(data_dir)

    # Create directories
    data_dir.mkdir(parents=True, exist_ok=True)

    # รองรับทั้งแบบมีโฟลเดอร์ Avenue_Dataset ซ้อน และไม่มี
    if (data_dir / "Avenue_Dataset").exists():
        dataset_path = data_dir / "Avenue_Dataset"
    else:
        dataset_path = data_dir

    train_dir = data_dir / "train"
    test_dir = data_dir / "test"
    train_dir.mkdir(exist_ok=True)
    test_dir.mkdir(exist_ok=True)

    # Check if dataset already exists
    if (dataset_path / "training_videos").exists() and (dataset_path / "testing_videos").exists():
        print(f"\n✅ Dataset found at: {dataset_path}")
        print("Processing existing dataset...")
        process_existing_dataset(dataset_path, train_dir, test_dir)
    else:
        print(f"\n❌ Dataset not found at: {dataset_path}")
        print("Please check your dataset structure. Should contain training_videos/ and testing_videos/ in the specified directory.")

def process_existing_dataset(dataset_path, train_dir, test_dir):
    """
    ประมวลผล dataset ที่มีอยู่แล้ว
    """
    print("Processing existing Avenue dataset...")
    
    # Avenue dataset structure:
    # Avenue_Dataset/
    # ├── training_videos/
    # │   ├── 01.avi
    # │   ├── 02.avi
    # │   └── ...
    # └── testing_videos/
    #     ├── 01.avi
    #     ├── 02.avi
    #     └── ...
    
    training_videos = dataset_path / "training_videos"
    testing_videos = dataset_path / "testing_videos"
    
    if not training_videos.exists():
        print(f"❌ Training videos not found at: {training_videos}")
        return
    
    if not testing_videos.exists():
        print(f"❌ Testing videos not found at: {testing_videos}")
        return
    
    # Process training videos
    print("\nProcessing training videos...")
    for video_file in training_videos.glob("*.avi"):
        video_name = video_file.stem
        output_dir = train_dir / video_name
        output_dir.mkdir(exist_ok=True)
        
        print(f"Converting {video_file.name}...")
        convert_video_to_frames(str(video_file), str(output_dir))
    
    # Process testing videos
    print("\nProcessing testing videos...")
    for video_file in testing_videos.glob("*.avi"):
        video_name = video_file.stem
        output_dir = test_dir / video_name
        output_dir.mkdir(exist_ok=True)
        
        print(f"Converting {video_file.name}...")
        convert_video_to_frames(str(video_file), str(output_dir))
    
    print("\n✅ Avenue dataset preparation completed!")
    print(f"Training frames: {count_frames(train_dir)}")
    print(f"Testing frames: {count_frames(test_dir)}")

def count_frames(directory):
    """
    นับจำนวนเฟรมในโฟลเดอร์
    """
    count = 0
    for ext in ['*.jpg', '*.png']:
        count += len(list(Path(directory).rglob(ext)))
    return count

def create_avenue_demo():
    """
    สร้าง demo สำหรับ Avenue dataset
    """
    print("Creating Avenue dataset demo...")
    
    demo_code = '''
import cv2
import numpy as np
import torch
import sys
import os

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from improved_anomaly_detector import ImprovedAnomalyDetector

def avenue_demo():
    """
    Demo สำหรับ Avenue dataset
    """
    print("Avenue Dataset Demo")
    print("=" * 30)
    
    # Check if model exists
    model_path = 'autoencoder_ucsd.pth'
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        print("Please train the model first using: python3 src/train.py")
        return
    
    # Initialize detector
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    detector = ImprovedAnomalyDetector(model_path, device)
    
    # Test video path
    test_video = "data/avenue/test/01/frame_000000.jpg"
    
    if not os.path.exists(test_video):
        print(f"Test video not found: {test_video}")
        print("Please prepare Avenue dataset first")
        return
    
    print("Testing on Avenue dataset...")
    
    # Process test frames
    test_dir = "data/avenue/test"
    for video_dir in os.listdir(test_dir):
        video_path = os.path.join(test_dir, video_dir)
        if os.path.isdir(video_path):
            print(f"Processing {video_dir}...")
            
            frames = sorted([f for f in os.listdir(video_path) if f.endswith('.jpg')])
            
            for i, frame_file in enumerate(frames[:100]):  # Process first 100 frames
                frame_path = os.path.join(video_path, frame_file)
                frame = cv2.imread(frame_path)
                
                if frame is None:
                    continue
                
                # Resize frame
                frame_resized = cv2.resize(frame, (128, 128))
                
                # Detect anomalies
                result = detector.detect_anomalies(frame_resized, method='adaptive', sensitivity=1.5)
                
                if result['is_anomaly']:
                    print(f"Anomaly detected in {video_dir}/{frame_file} (Error: {result['frame_error']:.4f})")
                    
                    # Save anomaly frame
                    output_path = f"avenue_anomaly_{video_dir}_{frame_file}"
                    cv2.imwrite(output_path, frame)
                    print(f"Saved: {output_path}")

if __name__ == "__main__":
    avenue_demo()
'''
    
    with open('src/avenue_demo.py', 'w') as f:
        f.write(demo_code)
    
    print("Created: src/avenue_demo.py")
    print("Run with: python3 src/avenue_demo.py")

def main(data_dir=None):
    print("Avenue Dataset Preparation")
    print("=" * 40)
    
    # Prepare dataset
    prepare_avenue_dataset(data_dir)
    
    # Create demo
    create_avenue_demo()
    
    print("\n" + "=" * 40)
    print("NEXT STEPS:")
    print("=" * 40)
    print("1. ดาวน์โหลด Avenue_Dataset.zip")
    print("2. แตกไฟล์ใส่โฟลเดอร์ data/avenue/")
    print("3. รัน: python3 src/download_avenue_dataset.py")
    print("4. ทดสอบ: python3 src/avenue_demo.py")
    print("5. ฝึกโมเดลใหม่: python3 src/train.py --dataset avenue")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='/Users/rungpilinanantathanavit/Documents/Avenue_Dataset', help='Avenue dataset directory')
    args = parser.parse_args()
    main(args.data_dir) 