import cv2
import numpy as np
import torch
import sys
import os
import argparse
from pathlib import Path

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from improved_anomaly_detector import ImprovedAnomalyDetector
from behavior_detector import BehaviorDetector
from yolo_detector import YOLODetector

class DatasetDetectionDemo:
    """
    ระบบแสดงผลการตรวจจับบน dataset จริง
    """
    
    def __init__(self, anomaly_model_path, device='cpu'):
        self.device = device
        
        # โหลด anomaly detector
        if os.path.exists(anomaly_model_path):
            self.anomaly_detector = ImprovedAnomalyDetector(anomaly_model_path, device)
            print("✅ Anomaly detector loaded")
        else:
            self.anomaly_detector = None
            print("⚠️ Anomaly model not found, using behavior detection only")
        
        # โหลด behavior detector
        self.behavior_detector = BehaviorDetector(device=device)
        print("✅ Behavior detector loaded")
        
        # YOLO detector
        self.yolo = YOLODetector(model_name='yolov8n.pt', device=device)
        # class ที่ถือว่าเป็น anomaly (ตัวอย่าง)
        self.yolo_alarm_classes = ['person', 'car', 'bicycle', 'backpack', 'knife', 'fire', 'truck']
        
        # เก็บ motion history
        self.motion_history = []
        
        # สถิติการตรวจจับ
        self.detection_stats = {
            'anomalies': 0,
            'behaviors': 0,
            'falling': 0,
            'running': 0,
            'cycling': 0,
            'loitering': 0
        }
    
    def detect_on_dataset(self, dataset_path, output_dir, sensitivity=1.5):
        """
        ตรวจจับบน dataset และแสดงผล
        """
        print(f"Processing dataset: {dataset_path}")
        
        # สร้างโฟลเดอร์ output
        os.makedirs(output_dir, exist_ok=True)
        
        # หาวิดีโอใน dataset
        video_files = []
        if os.path.isdir(dataset_path):
            # ค้นหาวิดีโอในโฟลเดอร์
            for ext in ['*.mp4', '*.avi', '*.mov', '*.mkv']:
                video_files.extend(Path(dataset_path).rglob(ext))
        else:
            # ไฟล์เดียว
            video_files = [Path(dataset_path)]
        
        if not video_files:
            print(f"❌ No video files found in: {dataset_path}")
            return
        
        print(f"Found {len(video_files)} video files")
        
        # ประมวลผลแต่ละวิดีโอ
        for i, video_path in enumerate(video_files):
            print(f"\nProcessing video {i+1}/{len(video_files)}: {video_path.name}")
            
            # สร้างชื่อไฟล์ output
            output_name = f"detection_{video_path.stem}.mp4"
            output_path = os.path.join(output_dir, output_name)
            
            # ประมวลผลวิดีโอ
            success = self.process_single_video(str(video_path), output_path, sensitivity)
            
            if success:
                print(f"✅ Completed: {output_name}")
            else:
                print(f"❌ Failed: {video_path.name}")
    
    def process_single_video(self, input_path, output_path, sensitivity=1.5):
        """
        ประมวลผลวิดีโอเดียว
        """
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"❌ Cannot open video: {input_path}")
            return False
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"  Video properties: {width}x{height}, {fps}fps, {total_frames} frames")
        
        # Setup output video
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print(f"❌ Cannot create output video: {output_path}")
            cap.release()
            return False
        
        # Reset motion history for new video
        self.motion_history = []
        
        print(f"  Processing frames...")
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # ตรวจจับ
            results = self.detect_frame(frame, sensitivity)
            
            # วาดผลลัพธ์
            result_frame = self.draw_results(frame, results)
            
            # บันทึกวิดีโอ
            out.write(result_frame)
            
            # แสดงข้อมูล
            if results['anomaly_detected'] or results['behaviors']:
                print(f"    Frame {frame_count}: ", end="")
                if results['anomaly_detected']:
                    print(f"ANOMALY (score: {results['anomaly_score']:.4f}) ", end="")
                if results['behaviors']:
                    behaviors = [f"{d['behavior']}({d['confidence']:.2f})" for d in results['behaviors']]
                    print(f"Behaviors: {', '.join(behaviors)}", end="")
                print()
            
            frame_count += 1
            
            # Progress indicator
            if frame_count % 50 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"    Progress: {progress:.1f}% ({frame_count}/{total_frames})")
        
        cap.release()
        out.release()
        
        # Print summary for this video
        print(f"  Summary: {self.detection_stats['anomalies']} anomalies, {self.detection_stats['behaviors']} behaviors")
        
        return True
    
    def detect_frame(self, frame, sensitivity=1.5):
        """
        ตรวจจับในเฟรมเดียว
        """
        results = {
            'anomaly_detected': False,
            'anomaly_score': 0.0,
            'behaviors': [],
            'yolo_detections': [],
            'combined_result': frame.copy()
        }
        
        # YOLO detection
        yolo_dets = self.yolo.detect(frame, conf=0.4)
        results['yolo_detections'] = yolo_dets
        
        # 1. anomaly detection
        if self.anomaly_detector:
            frame_resized = cv2.resize(frame, (128, 128))
            anomaly_result = self.anomaly_detector.detect_anomalies(
                frame_resized, 
                method='adaptive', 
                sensitivity=sensitivity
            )
            
            results['anomaly_detected'] = anomaly_result['is_anomaly']
            results['anomaly_score'] = anomaly_result['frame_error']
            
            if anomaly_result['is_anomaly']:
                self.detection_stats['anomalies'] += 1
        
        # 2. behavior detection
        behavior_detections, self.motion_history = self.behavior_detector.detect_behaviors(
            frame, self.motion_history
        )
        
        results['behaviors'] = behavior_detections
        
        # อัปเดตสถิติ
        for detection in behavior_detections:
            behavior = detection['behavior']
            if behavior in self.detection_stats:
                self.detection_stats[behavior] += 1
            self.detection_stats['behaviors'] += 1
        
        return results
    
    def draw_results(self, frame, results):
        result_frame = frame.copy()
        # 1. วาดกรอบเฉพาะ anomaly (cross-check YOLO + behavior)
        # --- วาดกรอบคนที่เป็น anomaly (วิ่ง, เดินย้อนทิศ, ขี่จักรยาน) ---
        person_detections = [d for d in results['yolo_detections'] if d['class_name'] == 'person']
        for behavior in results['behaviors']:
            if behavior['behavior'] in ['running', 'wrong_direction', 'cycling']:
                # หา YOLO bbox ที่ overlap กับ motion anomaly
                bx, by, bw, bh = behavior['bbox']
                for det in person_detections:
                    x, y, w, h = det['bbox']
                    # เช็ค overlap
                    if (bx < x+w and bx+bw > x and by < y+h and by+bh > y):
                        color = (0,0,255)
                        label = self.behavior_detector.behavior_labels.get(behavior['behavior'], behavior['behavior'])
                        cv2.rectangle(result_frame, (x, y), (x+w, y+h), color, 2)
                        self.yolo._draw_text_with_outline(result_frame, label, (x, y-10), font_scale=0.8, color=color)
        # --- abnormal object: bicycle, car ---
        for det in results['yolo_detections']:
            if det['class_name'] in ['bicycle', 'car']:
                x, y, w, h = det['bbox']
                color = (0,0,255)
                label = 'abnormal object'
                cv2.rectangle(result_frame, (x, y), (x+w, y+h), color, 2)
                self.yolo._draw_text_with_outline(result_frame, label, (x, y-10), font_scale=0.8, color=color)
        # --- abandoned object: backpack, suitcase อยู่ตำแหน่งเดิมหลายเฟรม ---
        if not hasattr(self, 'abandoned_history'):
            self.abandoned_history = {}
        for det in results['yolo_detections']:
            if det['class_name'] in ['backpack','suitcase']:
                key = (det['class_name'], det['bbox'])
                self.abandoned_history[key] = self.abandoned_history.get(key, 0) + 1
                if self.abandoned_history[key] > 20:
                    x, y, w, h = det['bbox']
                    color = (0,0,255)
                    label = 'abandoned object'
                    cv2.rectangle(result_frame, (x, y), (x+w, y+h), color, 2)
                    self.yolo._draw_text_with_outline(result_frame, label, (x, y-10), font_scale=0.8, color=color)
        return result_frame
    
    def show_live_demo(self, dataset_path, sensitivity=1.5):
        """
        แสดงผลแบบ real-time
        """
        print(f"Live demo on dataset: {dataset_path}")
        
        # หาวิดีโอใน dataset
        video_files = []
        if os.path.isdir(dataset_path):
            for ext in ['*.mp4', '*.avi', '*.mov', '*.mkv']:
                video_files.extend(Path(dataset_path).rglob(ext))
        else:
            video_files = [Path(dataset_path)]
        
        if not video_files:
            print(f"❌ No video files found in: {dataset_path}")
            return
        
        print(f"Found {len(video_files)} video files")
        print("Press 'n' for next video, 'q' to quit, 'p' to pause")
        
        current_video_idx = 0
        
        while current_video_idx < len(video_files):
            video_path = video_files[current_video_idx]
            print(f"\nPlaying: {video_path.name}")
            
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                print(f"❌ Cannot open video: {video_path}")
                current_video_idx += 1
                continue
            
            # Create window
            cv2.namedWindow('Dataset Detection Demo', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('Dataset Detection Demo', 800, 600)
            
            # Reset motion history
            self.motion_history = []
            
            paused = False
            
            while True:
                if not paused:
                    ret, frame = cap.read()
                    if not ret:
                        break
                
                # ตรวจจับ
                results = self.detect_frame(frame, sensitivity)
                
                # วาดผลลัพธ์
                result_frame = self.draw_results(frame, results)
                
                # แสดงผลลัพธ์
                cv2.imshow('Dataset Detection Demo', result_frame)
                
                # แสดงข้อมูล
                if results['anomaly_detected'] or results['behaviors']:
                    print(f"  Frame: ", end="")
                    if results['anomaly_detected']:
                        print(f"ANOMALY (score: {results['anomaly_score']:.4f}) ", end="")
                    if results['behaviors']:
                        behaviors = [f"{d['behavior']}({d['confidence']:.2f})" for d in results['behaviors']]
                        print(f"Behaviors: {', '.join(behaviors)}", end="")
                    print()
                
                # Handle keyboard
                key = cv2.waitKey(30) & 0xFF
                if key == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    return
                elif key == ord('n'):
                    break
                elif key == ord('p'):
                    paused = not paused
                    print(f"  Video {'paused' if paused else 'resumed'}")
                elif key == ord('s'):
                    # Save current frame
                    filename = f'dataset_frame_{current_video_idx}_{len(self.motion_history):06d}.jpg'
                    cv2.imwrite(filename, result_frame)
                    print(f"  Saved: {filename}")
            
            cap.release()
            current_video_idx += 1
        
        cv2.destroyAllWindows()
        print("\nDemo completed!")

def main():
    parser = argparse.ArgumentParser(description='Dataset Detection Demo')
    parser.add_argument('--dataset', type=str, required=False, default='/Users/rungpilinanantathanavit/Documents/Avenue_Dataset/testing_videos', help='Dataset path (folder or video file)')
    parser.add_argument('--output', type=str, default='output/dataset_detection', help='Output directory')
    parser.add_argument('--model', type=str, default='autoencoder_ucsd.pth', help='Anomaly model path')
    parser.add_argument('--sensitivity', type=float, default=1.5, help='Detection sensitivity')
    parser.add_argument('--live', action='store_true', help='Show live demo instead of processing')
    
    args = parser.parse_args()
    
    print("Dataset Detection Demo")
    print("=" * 40)
    
    # สร้าง detector
    demo = DatasetDetectionDemo(args.model)
    
    if args.live:
        # แสดงผลแบบ live
        demo.show_live_demo(args.dataset, args.sensitivity)
    else:
        # ประมวลผลและบันทึก
        demo.detect_on_dataset(args.dataset, args.output, args.sensitivity)
        print(f"\n🎉 Dataset detection completed!")
        print(f"Output saved to: {args.output}")

if __name__ == "__main__":
    main() 