import cv2
import numpy as np
import torch
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

class ImprovedBehaviorDetector:
    """
    ระบบตรวจจับพฤติกรรมที่ปรับปรุงแล้ว
    - คนล้ม (Falling) - ตรวจจับได้ดีขึ้น
    - คนวิ่ง (Running)
    - คนขี่จักรยาน (Cycling)
    - คนลากกระเป๋า (Pulling suitcase)
    - คนเดินย้อนทิศทาง (Wrong direction)
    """
    
    def __init__(self, device='cpu'):
        self.device = device
        
        # กำหนดสีสำหรับแต่ละพฤติกรรม
        self.behavior_colors = {
            'falling': (0, 0, 255),      # แดง
            'running': (0, 255, 0),      # เขียว
            'cycling': (255, 0, 0),      # น้ำเงิน
            'pulling_suitcase': (255, 255, 0),  # เหลือง
            'wrong_direction': (255, 0, 255),   # ม่วง
            'fighting': (0, 255, 255),   # ฟ้า
            'theft': (128, 0, 128),      # ม่วงเข้ม
            'loitering': (255, 165, 0)   # ส้ม
        }
        
        # ข้อความภาษาไทย
        self.behavior_labels = {
            'falling': 'หกล้ม',
            'running': 'วิ่ง',
            'cycling': 'ขี่จักรยาน',
            'pulling_suitcase': 'ลากกระเป๋า',
            'wrong_direction': 'เดินย้อนทิศทาง',
            'fighting': 'ชกต่อย',
            'theft': 'ขโมย',
            'loitering': 'ลอยนวล'
        }
        
        # เก็บ motion history
        self.motion_history = []
        self.flow_history = []
        
        # ตั้งค่า thresholds
        self.falling_threshold = 2.5
        self.running_threshold = 2.0
        self.cycling_threshold = 2.5
        
    def detect_falling_improved(self, frame, motion_history):
        """
        ตรวจจับคนล้มแบบปรับปรุง
        """
        if len(motion_history) < 5:
            return []
        
        falling_detections = []
        
        # ใช้หลายเฟรมในการวิเคราะห์
        recent_frames = motion_history[-5:]
        
        # คำนวณ optical flow ระหว่างเฟรม
        flows = []
        for i in range(len(recent_frames) - 1):
            prev_gray = cv2.cvtColor(recent_frames[i], cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(recent_frames[i+1], cv2.COLOR_BGR2GRAY)
            
            flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            flows.append(flow)
        
        # วิเคราะห์การเคลื่อนไหวในแนวตั้ง
        vertical_motions = []
        for flow in flows:
            vertical_motion = np.mean(flow[:, :, 1])
            vertical_motions.append(vertical_motion)
        
        # ตรวจสอบการเปลี่ยนแปลงความเร็วในแนวตั้ง
        if len(vertical_motions) >= 3:
            # คำนวณความเร่งในแนวตั้ง
            vertical_acceleration = []
            for i in range(len(vertical_motions) - 1):
                acc = vertical_motions[i+1] - vertical_motions[i]
                vertical_acceleration.append(acc)
            
            # ถ้ามีการเร่งในแนวตั้งมาก แสดงว่าอาจมีคนล้ม
            max_acc = max(vertical_acceleration) if vertical_acceleration else 0
            avg_vertical = np.mean(vertical_motions)
            
            if abs(max_acc) > 1.0 and abs(avg_vertical) > self.falling_threshold:
                # หา regions ที่มีการเคลื่อนไหวมาก
                latest_flow = flows[-1]
                magnitude = np.sqrt(latest_flow[:, :, 0]**2 + latest_flow[:, :, 1]**2)
                
                # ใช้ threshold ที่สูงขึ้นสำหรับการตรวจจับคนล้ม
                motion_threshold = np.mean(magnitude) + 2.5 * np.std(magnitude)
                motion_mask = magnitude > motion_threshold
                
                # หา contours
                contours, _ = cv2.findContours(motion_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if area > 800:  # ขนาดขั้นต่ำสำหรับคน
                        x, y, w, h = cv2.boundingRect(contour)
                        
                        # ตรวจสอบ aspect ratio (คนล้มมักจะมี aspect ratio ใกล้ 1)
                        aspect_ratio = w / h
                        if 0.3 < aspect_ratio < 3.0:
                            confidence = min(abs(max_acc) / 3.0, 1.0)
                            falling_detections.append({
                                'bbox': (x, y, w, h),
                                'confidence': confidence,
                                'behavior': 'falling'
                            })
        
        return falling_detections
    
    def detect_running_improved(self, frame, motion_history):
        """
        ตรวจจับคนวิ่งแบบปรับปรุง
        """
        if len(motion_history) < 3:
            return []
        
        running_detections = []
        
        # ใช้หลายเฟรมในการวิเคราะห์
        recent_frames = motion_history[-3:]
        
        # คำนวณ optical flow
        flows = []
        for i in range(len(recent_frames) - 1):
            prev_gray = cv2.cvtColor(recent_frames[i], cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(recent_frames[i+1], cv2.COLOR_BGR2GRAY)
            
            flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            flows.append(flow)
        
        # วิเคราะห์การเคลื่อนไหวในแนวนอน
        horizontal_motions = []
        total_motions = []
        
        for flow in flows:
            horizontal_motion = np.mean(flow[:, :, 0])
            total_motion = np.mean(np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2))
            horizontal_motions.append(horizontal_motion)
            total_motions.append(total_motion)
        
        # ตรวจสอบความเร็วและทิศทาง
        avg_horizontal = np.mean(horizontal_motions)
        avg_total = np.mean(total_motions)
        
        if abs(avg_horizontal) > 1.5 and avg_total > self.running_threshold:
            # หา regions ที่มีการเคลื่อนไหว
            latest_flow = flows[-1]
            magnitude = np.sqrt(latest_flow[:, :, 0]**2 + latest_flow[:, :, 1]**2)
            
            motion_threshold = np.mean(magnitude) + 1.5 * np.std(magnitude)
            motion_mask = magnitude > motion_threshold
            
            contours, _ = cv2.findContours(motion_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 500:
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # ตรวจสอบ aspect ratio (คนวิ่งมักจะสูงกว่ากว้าง)
                    aspect_ratio = h / w
                    if aspect_ratio > 1.2:
                        confidence = min(avg_total / 5.0, 1.0)
                        running_detections.append({
                            'bbox': (x, y, w, h),
                            'confidence': confidence,
                            'behavior': 'running'
                        })
        
        return running_detections
    
    def detect_cycling_improved(self, frame, motion_history):
        """
        ตรวจจับคนขี่จักรยานแบบปรับปรุง
        """
        if len(motion_history) < 5:
            return []
        
        cycling_detections = []
        
        # ใช้หลายเฟรมในการวิเคราะห์
        recent_frames = motion_history[-5:]
        
        # คำนวณความเร็วเฉลี่ย
        speeds = []
        for i in range(len(recent_frames) - 1):
            prev_gray = cv2.cvtColor(recent_frames[i], cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(recent_frames[i+1], cv2.COLOR_BGR2GRAY)
            
            flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            speed = np.mean(np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2))
            speeds.append(speed)
        
        avg_speed = np.mean(speeds)
        speed_consistency = 1.0 - np.std(speeds) / (avg_speed + 1e-6)
        
        # ถ้าความเร็วสูงและสม่ำเสมอ แสดงว่าอาจมีคนขี่จักรยาน
        if avg_speed > self.cycling_threshold and speed_consistency > 0.6:
            # ใช้ edge detection เพื่อหาจักรยาน
            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(curr_gray, 50, 150)
            
            # ใช้ morphological operations เพื่อเชื่อมต่อ edges
            kernel = np.ones((3, 3), np.uint8)
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if 1500 < area < 15000:  # ขนาดที่เหมาะสมสำหรับจักรยาน
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / h
                    
                    # จักรยานมักจะมี aspect ratio ใกล้ 1
                    if 0.4 < aspect_ratio < 2.5:
                        confidence = min(avg_speed / 6.0, 1.0)
                        cycling_detections.append({
                            'bbox': (x, y, w, h),
                            'confidence': confidence,
                            'behavior': 'cycling'
                        })
        
        return cycling_detections
    
    def detect_behaviors(self, frame, motion_history=None):
        """
        ตรวจจับพฤติกรรมทั้งหมด
        """
        if motion_history is None:
            motion_history = []
        
        # เพิ่ม frame ปัจจุบันเข้า motion history
        motion_history.append(frame.copy())
        
        # จำกัดขนาด motion history
        if len(motion_history) > 30:
            motion_history = motion_history[-30:]
        
        all_detections = []
        
        # ตรวจจับพฤติกรรมต่างๆ
        falling_detections = self.detect_falling_improved(frame, motion_history)
        running_detections = self.detect_running_improved(frame, motion_history)
        cycling_detections = self.detect_cycling_improved(frame, motion_history)
        
        all_detections.extend(falling_detections)
        all_detections.extend(running_detections)
        all_detections.extend(cycling_detections)
        
        return all_detections, motion_history
    
    def draw_detections(self, frame, detections):
        """
        วาดกรอบและข้อความสำหรับพฤติกรรมที่ตรวจจับได้
        """
        result_frame = frame.copy()
        
        for detection in detections:
            bbox = detection['bbox']
            behavior = detection['behavior']
            confidence = detection['confidence']
            
            x, y, w, h = bbox
            
            # เลือกสีตามพฤติกรรม
            color = self.behavior_colors.get(behavior, (255, 255, 255))
            
            # วาดกรอบ
            cv2.rectangle(result_frame, (x, y), (x + w, y + h), color, 3)
            
            # เตรียมข้อความ
            label = self.behavior_labels.get(behavior, behavior)
            confidence_text = f"{confidence:.2f}"
            text = f"{label} ({confidence_text})"
            
            # กำหนดขนาดข้อความ
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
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
            
            # เพิ่ม timestamp
            timestamp = f"Time: {len(detections)}"
            cv2.putText(result_frame, timestamp, (x, y + h + 20), font, 0.5, color, 1)
        
        return result_frame

def main():
    """
    ทดสอบ Improved Behavior Detector
    """
    print("Improved Behavior Detector Test")
    print("=" * 40)
    
    # สร้าง detector
    detector = ImprovedBehaviorDetector()
    
    # ทดสอบกับวิดีโอคนล้ม
    video_path = "data/falling_test/falling_test.mp4"
    
    if not os.path.exists(video_path):
        print(f"Video not found: {video_path}")
        return
    
    print(f"Testing with: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Cannot open video")
        return
    
    # Setup output video
    output_path = "output/improved_behavior_detection.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print("Processing video...")
    print("Press 'q' to quit")
    
    motion_history = []
    frame_count = 0
    detection_stats = {'falling': 0, 'running': 0, 'cycling': 0}
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # ตรวจจับพฤติกรรม
        detections, motion_history = detector.detect_behaviors(frame, motion_history)
        
        # วาดผลลัพธ์
        result_frame = detector.draw_detections(frame, detections)
        
        # แสดงผลลัพธ์
        cv2.imshow('Improved Behavior Detection', result_frame)
        
        # บันทึกวิดีโอ
        out.write(result_frame)
        
        # อัปเดตสถิติ
        for detection in detections:
            behavior = detection['behavior']
            if behavior in detection_stats:
                detection_stats[behavior] += 1
        
        # แสดงข้อมูล
        if detections:
            print(f"Frame {frame_count}: Detected {len(detections)} behaviors")
            for detection in detections:
                print(f"  - {detection['behavior']}: {detection['confidence']:.2f}")
        
        frame_count += 1
        
        # Handle keyboard
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    print(f"\nImproved behavior detection completed!")
    print(f"Output saved to: {output_path}")
    print(f"Total frames processed: {frame_count}")
    print(f"Detection statistics:")
    for behavior, count in detection_stats.items():
        print(f"  - {behavior}: {count}")

if __name__ == "__main__":
    main() 