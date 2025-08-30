import cv2
import numpy as np
import torch
import sys
import os
import argparse

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from improved_anomaly_detector import ImprovedAnomalyDetector
from behavior_detector import BehaviorDetector

class IntegratedDetector:
    """
    ระบบตรวจจับที่รวม anomaly detection กับ behavior detection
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
    
    def detect_all(self, frame, sensitivity=1.5):
        """
        ตรวจจับทั้ง anomalies และ behaviors
        """
        results = {
            'anomaly_detected': False,
            'anomaly_score': 0.0,
            'behaviors': [],
            'combined_result': frame.copy()
        }
        
        # 1. ตรวจจับ anomalies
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
        
        # 2. ตรวจจับ behaviors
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
        
        # 3. วาดผลลัพธ์
        results['combined_result'] = self.draw_combined_results(frame, results)
        
        return results
    
    def draw_combined_results(self, frame, results):
        """
        วาดผลลัพธ์รวม
        """
        result_frame = frame.copy()
        
        # วาด anomaly detection
        if results['anomaly_detected']:
            # วาดกรอบแดงรอบทั้งเฟรม
            cv2.rectangle(result_frame, (0, 0), (frame.shape[1]-1, frame.shape[0]-1), (0, 0, 255), 3)
            
            # ข้อความ anomaly
            cv2.putText(result_frame, "ANOMALY DETECTED!", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # แสดง anomaly score
            cv2.putText(result_frame, f"Score: {results['anomaly_score']:.4f}", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # วาด behavior detections
        for detection in results['behaviors']:
            bbox = detection['bbox']
            behavior = detection['behavior']
            confidence = detection['confidence']
            
            x, y, w, h = bbox
            
            # เลือกสีตามพฤติกรรม
            color = self.behavior_detector.behavior_colors.get(behavior, (255, 255, 255))
            
            # วาดกรอบ
            cv2.rectangle(result_frame, (x, y), (x + w, y + h), color, 2)
            
            # เตรียมข้อความ
            label = self.behavior_detector.behavior_labels.get(behavior, behavior)
            confidence_text = f"{confidence:.2f}"
            text = f"{label} ({confidence_text})"
            
            # กำหนดขนาดข้อความ
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            
            # คำนวณขนาดข้อความ
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            
            # วาดพื้นหลังข้อความ
            cv2.rectangle(result_frame, 
                         (x, y - text_height - 10), 
                         (x + text_width, y), 
                         color, -1)
            
            # วาดข้อความ
            cv2.putText(result_frame, text, (x, y - 5), font, font_scale, (255, 255, 255), thickness)
        
        # แสดงสถิติ
        self.draw_stats(result_frame)
        
        return result_frame
    
    def draw_stats(self, frame):
        """
        แสดงสถิติการตรวจจับ
        """
        y_offset = frame.shape[0] - 150
        
        # พื้นหลังสถิติ
        cv2.rectangle(frame, (10, y_offset - 10), (300, frame.shape[0] - 10), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, y_offset - 10), (300, frame.shape[0] - 10), (255, 255, 255), 2)
        
        # แสดงสถิติ
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        
        stats_text = [
            f"Anomalies: {self.detection_stats['anomalies']}",
            f"Behaviors: {self.detection_stats['behaviors']}",
            f"Falling: {self.detection_stats['falling']}",
            f"Running: {self.detection_stats['running']}",
            f"Cycling: {self.detection_stats['cycling']}",
            f"Loitering: {self.detection_stats['loitering']}"
        ]
        
        for i, text in enumerate(stats_text):
            y_pos = y_offset + (i + 1) * 20
            cv2.putText(frame, text, (20, y_pos), font, font_scale, (255, 255, 255), thickness)
    
    def process_video(self, input_path, output_path, sensitivity=1.5, show_preview=True):
        """
        ประมวลผลวิดีโอ
        """
        print(f"Processing video: {input_path}")
        
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"❌ Cannot open video: {input_path}")
            return False
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Video properties:")
        print(f"- FPS: {fps}")
        print(f"- Resolution: {width}x{height}")
        print(f"- Total frames: {total_frames}")
        print(f"- Duration: {total_frames/fps:.1f}s")
        
        # Setup output video
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print(f"❌ Cannot create output video: {output_path}")
            cap.release()
            return False
        
        # Create window
        if show_preview:
            cv2.namedWindow('Integrated Detection', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('Integrated Detection', 800, 600)
        
        print("\nProcessing frames...")
        print("Controls:")
        print("- Press 'q' to quit")
        print("- Press 's' to save current frame")
        print("- Press 'p' to pause/resume")
        
        frame_count = 0
        paused = False
        
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    break
            
            # ตรวจจับ
            results = self.detect_all(frame, sensitivity)
            
            # แสดงผลลัพธ์
            if show_preview:
                cv2.imshow('Integrated Detection', results['combined_result'])
            
            # บันทึกวิดีโอ
            out.write(results['combined_result'])
            
            # แสดงข้อมูล
            if results['anomaly_detected'] or results['behaviors']:
                print(f"Frame {frame_count}: ", end="")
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
                print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames})")
            
            # Handle keyboard
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save current frame
                filename = f'integrated_frame_{frame_count:06d}.jpg'
                cv2.imwrite(filename, results['combined_result'])
                print(f"Saved: {filename}")
            elif key == ord('p'):
                paused = not paused
                print(f"Video {'paused' if paused else 'resumed'}")
        
        cap.release()
        out.release()
        if show_preview:
            cv2.destroyAllWindows()
        
        # Print summary
        print("\n" + "=" * 50)
        print("DETECTION SUMMARY")
        print("=" * 50)
        print(f"Total frames processed: {frame_count}")
        print(f"Anomalies detected: {self.detection_stats['anomalies']}")
        print(f"Behaviors detected: {self.detection_stats['behaviors']}")
        print(f"Falling incidents: {self.detection_stats['falling']}")
        print(f"Running detected: {self.detection_stats['running']}")
        print(f"Cycling detected: {self.detection_stats['cycling']}")
        print(f"Loitering detected: {self.detection_stats['loitering']}")
        print(f"Output saved to: {output_path}")
        
        return True

def main():
    parser = argparse.ArgumentParser(description='Integrated Anomaly and Behavior Detection')
    parser.add_argument('--input', type=str, required=True, help='Input video path')
    parser.add_argument('--output', type=str, default='output/integrated_detection.mp4', help='Output video path')
    parser.add_argument('--model', type=str, default='autoencoder_ucsd.pth', help='Anomaly model path')
    parser.add_argument('--sensitivity', type=float, default=1.5, help='Detection sensitivity')
    parser.add_argument('--no_preview', action='store_true', help='Disable preview window')
    
    args = parser.parse_args()
    
    print("Integrated Anomaly and Behavior Detection")
    print("=" * 50)
    
    # สร้าง detector
    detector = IntegratedDetector(args.model)
    
    # ประมวลผลวิดีโอ
    success = detector.process_video(
        args.input, 
        args.output, 
        args.sensitivity, 
        not args.no_preview
    )
    
    if success:
        print(f"\n🎉 Integrated detection completed!")
        print(f"Output: {args.output}")
    else:
        print(f"\n❌ Detection failed!")

if __name__ == "__main__":
    main() 