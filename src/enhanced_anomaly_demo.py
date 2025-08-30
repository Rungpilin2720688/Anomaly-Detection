#!/usr/bin/env python3
"""
Enhanced Anomaly Detection Demo
ระบบตรวจจับ anomaly ที่ทนทานต่อสภาพแวดล้อมจริง:
- LLNet: Low-light enhancement
- DehazeNet: Rain/haze removal  
- FSRNet: Super resolution
- YOLOv8: Object detection
"""

import cv2
import numpy as np
import torch
import argparse
import os
import sys
from pathlib import Path

# Add enhancement modules to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'enhancement'))

from enhanced_yolo_detector import EnhancedYOLODetector

def create_synthetic_test_data(output_dir='test_data', num_frames=10):
    """
    สร้างข้อมูลทดสอบสังเคราะห์ที่มีปัญหาต่างๆ
    """
    print("Creating synthetic test data...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # สร้างวิดีโอทดสอบ
    height, width = 158, 238
    fps = 10
    
    # สร้างวิดีโอปกติ
    normal_video_path = os.path.join(output_dir, 'normal_walking.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(normal_video_path, fourcc, fps, (width, height))
    
    for i in range(num_frames):
        # สร้างเฟรมที่มีคนเดิน
        frame = np.random.randint(100, 200, (height, width, 3), dtype=np.uint8)
        
        # เพิ่มคนเดิน (สี่เหลี่ยมเคลื่อนไหว)
        person_x = int(width * 0.3 + i * 2)
        person_y = int(height * 0.5)
        cv2.rectangle(frame, (person_x, person_y), (person_x + 20, person_y + 40), (255, 255, 255), -1)
        
        out.write(frame)
    
    out.release()
    print(f"✅ Created normal video: {normal_video_path}")
    
    # สร้างวิดีโอที่มี anomalies
    anomaly_video_path = os.path.join(output_dir, 'anomaly_detection.mp4')
    out = cv2.VideoWriter(anomaly_video_path, fourcc, fps, (width, height))
    
    for i in range(num_frames):
        frame = np.random.randint(100, 200, (height, width, 3), dtype=np.uint8)
        
        if i < num_frames // 2:
            # คนเดินปกติ
            person_x = int(width * 0.3 + i * 2)
            person_y = int(height * 0.5)
            cv2.rectangle(frame, (person_x, person_y), (person_x + 20, person_y + 40), (255, 255, 255), -1)
        else:
            # คนวิ่ง (anomaly)
            person_x = int(width * 0.3 + i * 4)  # เคลื่อนไหวเร็วขึ้น
            person_y = int(height * 0.5)
            cv2.rectangle(frame, (person_x, person_y), (person_x + 20, person_y + 40), (0, 0, 255), -1)  # สีแดง
        
        out.write(frame)
    
    out.release()
    print(f"✅ Created anomaly video: {anomaly_video_path}")
    
    return normal_video_path, anomaly_video_path

def test_enhancement_pipeline():
    """
    ทดสอบ enhancement pipeline แยกกัน
    """
    print("\n" + "="*50)
    print("Testing Enhancement Pipeline")
    print("="*50)
    
    # สร้างข้อมูลทดสอบ
    test_image = np.random.randint(0, 255, (158, 238, 3), dtype=np.uint8)
    
    # ทดสอบ LLNet
    print("\n🔆 Testing LLNet...")
    try:
        from llnet import LLNet
        llnet = LLNet()
        enhanced = llnet.enhance_image(test_image)
        print(f"✅ LLNet: {test_image.shape} -> {enhanced.shape}")
    except Exception as e:
        print(f"❌ LLNet error: {e}")
    
    # ทดสอบ DehazeNet
    print("\n🌧️ Testing DehazeNet...")
    try:
        from dehazenet import DehazeNet
        dehazenet = DehazeNet()
        cleaned = dehazenet.dehaze_image(test_image)
        print(f"✅ DehazeNet: {test_image.shape} -> {cleaned.shape}")
    except Exception as e:
        print(f"❌ DehazeNet error: {e}")
    
    # ทดสอบ FSRNet
    print("\n📐 Testing FSRNet...")
    try:
        from fsrnet import FSRNet
        fsrnet = FSRNet(scale_factor=2)
        upscaled = fsrnet.upsample_image(test_image)
        print(f"✅ FSRNet: {test_image.shape} -> {upscaled.shape}")
    except Exception as e:
        print(f"❌ FSRNet error: {e}")

def test_enhanced_detector():
    """
    ทดสอบ Enhanced YOLO Detector
    """
    print("\n" + "="*50)
    print("Testing Enhanced YOLO Detector")
    print("="*50)
    
    # สร้างข้อมูลทดสอบ
    test_image = np.random.randint(0, 255, (158, 238, 3), dtype=np.uint8)
    
    # ทดสอบโหมดต่างๆ
    modes = ['light_only', 'rain_only', 'sr_only', 'full']
    
    for mode in modes:
        print(f"\n🎯 Testing mode: {mode}")
        try:
            detector = EnhancedYOLODetector(enhancement_mode=mode)
            
            # Process frame
            result = detector.process_frame(test_image)
            
            print(f"✅ {mode}: {result['frame_info']['original_shape']} -> {result['frame_info']['enhanced_shape']}")
            print(f"   Detections: {len(result['detections'])}")
            print(f"   Time: {result['processing_time']['total']:.3f}s")
            
        except Exception as e:
            print(f"❌ {mode} error: {e}")

def demo_video_processing(input_video, output_dir='output/enhanced'):
    """
    Demo การประมวลผลวิดีโอด้วยระบบใหม่
    """
    print("\n" + "="*50)
    print("Video Processing Demo")
    print("="*50)
    
    if not os.path.exists(input_video):
        print(f"❌ Input video not found: {input_video}")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    # สร้าง detector
    print("Initializing Enhanced YOLO Detector...")
    detector = EnhancedYOLODetector(enhancement_mode='full')
    
    # ประมวลผลวิดีโอ
    output_video = os.path.join(output_dir, 'enhanced_detection.mp4')
    
    print(f"Processing video: {input_video}")
    print(f"Output: {output_video}")
    
    results = detector.process_video(
        input_path=input_video,
        output_path=output_video,
        confidence=0.4,
        classes=['person'],  # ตรวจจับเฉพาะคน
        show_progress=True
    )
    
    if results:
        print(f"✅ Video processing completed!")
        
        # แสดงสถิติ
        stats = detector.get_statistics()
        print(f"\n📊 Processing Statistics:")
        print(f"   Frames processed: {stats['frames_processed']}")
        print(f"   Average time per frame: {stats['average_total_time']:.3f}s")
        print(f"   FPS: {stats['fps']:.1f}")
        
        # แสดงผลลัพธ์
        print(f"\n🎬 Enhanced video saved: {output_video}")
        
        # เปิดวิดีโอผลลัพธ์
        print("\nOpening enhanced video...")
        os.system(f"open {output_video}")
    else:
        print("❌ Video processing failed!")

def interactive_demo():
    """
    Interactive demo สำหรับทดสอบระบบ
    """
    print("\n" + "="*50)
    print("Interactive Demo")
    print("="*50)
    
    while True:
        print("\nOptions:")
        print("1. Test enhancement pipeline")
        print("2. Test enhanced detector")
        print("3. Process video file")
        print("4. Create synthetic test data")
        print("5. Exit")
        
        choice = input("\nEnter your choice (1-5): ").strip()
        
        if choice == '1':
            test_enhancement_pipeline()
        
        elif choice == '2':
            test_enhanced_detector()
        
        elif choice == '3':
            video_path = input("Enter video file path: ").strip()
            if video_path and os.path.exists(video_path):
                demo_video_processing(video_path)
            else:
                print("❌ Invalid video path!")
        
        elif choice == '4':
            output_dir = input("Enter output directory (default: test_data): ").strip()
            if not output_dir:
                output_dir = 'test_data'
            
            num_frames = input("Enter number of frames (default: 10): ").strip()
            if not num_frames:
                num_frames = 10
            else:
                num_frames = int(num_frames)
            
            normal_path, anomaly_path = create_synthetic_test_data(output_dir, num_frames)
            print(f"✅ Test data created:")
            print(f"   Normal: {normal_path}")
            print(f"   Anomaly: {anomaly_path}")
        
        elif choice == '5':
            print("👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid choice! Please enter 1-5.")

def main():
    """
    Main function
    """
    parser = argparse.ArgumentParser(description='Enhanced Anomaly Detection Demo')
    parser.add_argument('--mode', type=str, default='interactive',
                       choices=['interactive', 'test', 'video'],
                       help='Demo mode')
    parser.add_argument('--input', type=str, help='Input video file')
    parser.add_argument('--output', type=str, default='output/enhanced',
                       help='Output directory')
    parser.add_argument('--create-test-data', action='store_true',
                       help='Create synthetic test data')
    
    args = parser.parse_args()
    
    print("🚀 Enhanced Anomaly Detection Demo")
    print("="*50)
    print("Features:")
    print("  🔆 LLNet: Low-light enhancement")
    print("  🌧️ DehazeNet: Rain/haze removal")
    print("  📐 FSRNet: Super resolution")
    print("  🎯 YOLOv8: Object detection")
    print("="*50)
    
    # Check dependencies
    if not torch.cuda.is_available():
        print("⚠️ CUDA not available, using CPU")
    else:
        print("✅ CUDA available")
    
    # Create test data if requested
    if args.create_test_data:
        create_synthetic_test_data()
    
    # Run demo based on mode
    if args.mode == 'test':
        test_enhancement_pipeline()
        test_enhanced_detector()
    
    elif args.mode == 'video':
        if args.input:
            demo_video_processing(args.input, args.output)
        else:
            print("❌ Please provide input video with --input")
    
    else:  # interactive
        interactive_demo()

if __name__ == "__main__":
    main() 