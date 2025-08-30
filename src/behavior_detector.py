import cv2
import numpy as np
import torch
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

class BehaviorDetector:
    """
    ระบบตรวจจับพฤติกรรมเฉพาะเจาะจง
    - คนล้ม (Falling)
    - คนวิ่ง (Running)
    - คนขี่จักรยาน (Cycling)
    - คนลากกระเป๋า (Pulling suitcase)
    - คนเดินย้อนทิศทาง (Wrong direction)
    """
    
    def __init__(self, model_path=None, device='cpu'):
        self.device = device
        self.model_path = model_path
        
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
        
        # โหลด YOLO model สำหรับ object detection
        self.load_yolo_model()
        
    def load_yolo_model(self):
        """
        โหลด YOLO model สำหรับตรวจจับคน
        """
        try:
            # ใช้ YOLOv5 หรือ YOLOv8
            self.yolo_model = None
            
            # ถ้าไม่มี YOLO ให้ใช้ simple detection
            print("Using simple motion-based detection")
            self.use_simple_detection = True
            
        except Exception as e:
            print(f"YOLO model not available, using simple detection: {e}")
            self.use_simple_detection = True
    
    def detect_falling(self, frame, motion_history):
        """
        ตรวจจับคนล้มจาก motion patterns
        """
        if len(motion_history) < 10:
            return []
        
        # วิเคราะห์ motion patterns
        recent_motion = motion_history[-10:]
        
        # คนล้มจะมีลักษณะ:
        # 1. การเคลื่อนไหวเร็วในแนวตั้ง
        # 2. การเปลี่ยนแปลงความสูงของ object
        # 3. การเคลื่อนไหวแบบ sudden drop
        
        falling_detections = []
        
        # ใช้ optical flow เพื่อตรวจจับการเคลื่อนไหว
        if len(recent_motion) >= 2:
            prev_frame = recent_motion[-2]
            curr_frame = recent_motion[-1]
            
            # แปลงเป็น grayscale
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            
            # คำนวณ optical flow
            flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            
            # วิเคราะห์การเคลื่อนไหวในแนวตั้ง
            vertical_motion = np.mean(flow[:, :, 1])
            
            # ถ้าการเคลื่อนไหวในแนวตั้งมาก แสดงว่าอาจมีคนล้ม
            if abs(vertical_motion) > 2.0:
                # หา regions ที่มีการเคลื่อนไหว
                magnitude = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)
                motion_mask = magnitude > np.mean(magnitude) + 2 * np.std(magnitude)
                
                # หา contours ของ motion regions
                contours, _ = cv2.findContours(motion_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    if cv2.contourArea(contour) > 500:  # ขนาดขั้นต่ำ
                        x, y, w, h = cv2.boundingRect(contour)
                        falling_detections.append({
                            'bbox': (x, y, w, h),
                            'confidence': min(abs(vertical_motion) / 5.0, 1.0),
                            'behavior': 'falling'
                        })
        
        return falling_detections
    
    def detect_running(self, frame, motion_history):
        """
        ตรวจจับคนวิ่งจาก motion patterns
        """
        if len(motion_history) < 5:
            return []
        
        running_detections = []
        
        # คนวิ่งจะมีลักษณะ:
        # 1. การเคลื่อนไหวเร็วในแนวนอน
        # 2. การเคลื่อนไหวแบบ repetitive
        # 3. ความเร็วสูงกว่าการเดินปกติ
        
        if len(motion_history) >= 2:
            prev_frame = motion_history[-2]
            curr_frame = motion_history[-1]
            
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            
            flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            
            # วิเคราะห์การเคลื่อนไหวในแนวนอน
            horizontal_motion = np.mean(flow[:, :, 0])
            total_motion = np.mean(np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2))
            
            # ถ้าการเคลื่อนไหวในแนวนอนมากและเร็ว แสดงว่าอาจมีคนวิ่ง
            if abs(horizontal_motion) > 1.5 and total_motion > 3.0:
                magnitude = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)
                motion_mask = magnitude > np.mean(magnitude) + 1.5 * np.std(magnitude)
                
                contours, _ = cv2.findContours(motion_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    if cv2.contourArea(contour) > 300:
                        x, y, w, h = cv2.boundingRect(contour)
                        running_detections.append({
                            'bbox': (x, y, w, h),
                            'confidence': min(total_motion / 5.0, 1.0),
                            'behavior': 'running'
                        })
        
        return running_detections
    
    def detect_cycling(self, frame, motion_history):
        """
        ตรวจจับคนขี่จักรยาน
        """
        cycling_detections = []
        
        # คนขี่จักรยานจะมีลักษณะ:
        # 1. การเคลื่อนไหวเร็วและสม่ำเสมอ
        # 2. รูปทรงที่แตกต่างจากคนเดิน
        # 3. ความเร็วคงที่
        
        if len(motion_history) >= 3:
            # วิเคราะห์การเคลื่อนไหวในช่วงเวลา
            recent_motion = motion_history[-3:]
            
            # คำนวณความเร็วเฉลี่ย
            speeds = []
            for i in range(len(recent_motion) - 1):
                prev_gray = cv2.cvtColor(recent_motion[i], cv2.COLOR_BGR2GRAY)
                curr_gray = cv2.cvtColor(recent_motion[i+1], cv2.COLOR_BGR2GRAY)
                
                flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                speed = np.mean(np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2))
                speeds.append(speed)
            
            avg_speed = np.mean(speeds)
            speed_consistency = 1.0 - np.std(speeds) / (avg_speed + 1e-6)
            
            # ถ้าความเร็วสูงและสม่ำเสมอ แสดงว่าอาจมีคนขี่จักรยาน
            if avg_speed > 2.5 and speed_consistency > 0.7:
                curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # ใช้ edge detection เพื่อหาจักรยาน
                edges = cv2.Canny(curr_gray, 50, 150)
                contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if 1000 < area < 10000:  # ขนาดที่เหมาะสมสำหรับจักรยาน
                        x, y, w, h = cv2.boundingRect(contour)
                        aspect_ratio = w / h
                        
                        # จักรยานมักจะมี aspect ratio ใกล้ 1
                        if 0.5 < aspect_ratio < 2.0:
                            cycling_detections.append({
                                'bbox': (x, y, w, h),
                                'confidence': min(avg_speed / 5.0, 1.0),
                                'behavior': 'cycling'
                            })
        
        return cycling_detections
    
    def detect_loitering(self, frame, motion_history, time_threshold=30):
        """
        ตรวจจับคนลอยนวล (อยู่ที่เดิมนานเกินไป)
        """
        loitering_detections = []
        
        # คนลอยนวลจะมีลักษณะ:
        # 1. อยู่ที่เดิมนานเกินไป
        # 2. การเคลื่อนไหวน้อย
        # 3. ไม่มีทิศทางที่ชัดเจน
        
        if len(motion_history) >= time_threshold:
            # วิเคราะห์การเคลื่อนไหวในช่วงเวลานาน
            recent_motion = motion_history[-time_threshold:]
            
            # คำนวณการเคลื่อนไหวเฉลี่ย
            total_movement = 0
            for i in range(len(recent_motion) - 1):
                prev_gray = cv2.cvtColor(recent_motion[i], cv2.COLOR_BGR2GRAY)
                curr_gray = cv2.cvtColor(recent_motion[i+1], cv2.COLOR_BGR2GRAY)
                
                flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                movement = np.mean(np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2))
                total_movement += movement
            
            avg_movement = total_movement / (len(recent_motion) - 1)
            
            # ถ้าการเคลื่อนไหวน้อย แสดงว่าอาจมีคนลอยนวล
            if avg_movement < 0.5:
                # หา regions ที่มีการเคลื่อนไหวน้อย
                curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                blur = cv2.GaussianBlur(curr_gray, (21, 21), 0)
                
                # หา regions ที่มี contrast ต่ำ (อาจเป็นคนที่อยู่นิ่ง)
                _, thresh = cv2.threshold(blur, 127, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if 500 < area < 5000:  # ขนาดที่เหมาะสมสำหรับคน
                        x, y, w, h = cv2.boundingRect(contour)
                        loitering_detections.append({
                            'bbox': (x, y, w, h),
                            'confidence': 1.0 - min(avg_movement, 1.0),
                            'behavior': 'loitering'
                        })
        
        return loitering_detections
    
    def detect_wrong_direction(self, frame, motion_history):
        """
        ตรวจจับเดินย้อนทิศทาง (wrong direction) ด้วย optical flow
        """
        if len(motion_history) < 5:
            return []
        wrong_direction_detections = []
        prev_frame = motion_history[-2]
        curr_frame = motion_history[-1]
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mean_flow = np.mean(flow, axis=(0,1))
        # ถ้าทิศทางเฉลี่ยย้อนกลับ (เช่น x < 0) ให้ถือว่าเป็นเดินย้อนทิศ
        if mean_flow[0] < -1.0:
            h, w = frame.shape[:2]
            wrong_direction_detections.append({
                'bbox': (0, 0, w, h//2),
                'confidence': min(abs(mean_flow[0]) / 5.0, 1.0),
                'behavior': 'wrong_direction'
            })
        return wrong_direction_detections
    
    def detect_behaviors(self, frame, motion_history=None):
        """
        ตรวจจับพฤติกรรมทั้งหมด
        """
        if motion_history is None:
            motion_history = []
        
        # เพิ่ม frame ปัจจุบันเข้า motion history
        motion_history.append(frame.copy())
        
        # จำกัดขนาด motion history
        if len(motion_history) > 50:
            motion_history = motion_history[-50:]
        
        all_detections = []
        
        # ตรวจจับพฤติกรรมต่างๆ
        falling_detections = self.detect_falling(frame, motion_history)
        running_detections = self.detect_running(frame, motion_history)
        cycling_detections = self.detect_cycling(frame, motion_history)
        wrong_direction_detections = self.detect_wrong_direction(frame, motion_history)
        loitering_detections = self.detect_loitering(frame, motion_history)
        
        all_detections.extend(falling_detections)
        all_detections.extend(running_detections)
        all_detections.extend(cycling_detections)
        all_detections.extend(wrong_direction_detections)
        all_detections.extend(loitering_detections)
        
        return all_detections, motion_history
    
    def draw_detections(self, frame, detections):
        result_frame = frame.copy()
        for detection in detections:
            bbox = detection['bbox']
            behavior = detection['behavior']
            confidence = detection['confidence']
            x, y, w, h = bbox
            color = self.behavior_colors.get(behavior, (255, 255, 255))
            cv2.rectangle(result_frame, (x, y), (x + w, y + h), color, 1)
            label = self.behavior_labels.get(behavior, behavior)
            confidence_text = f"{confidence:.2f}"
            text = f"{label} ({confidence_text})"
            font_scale = 0.6
            self._draw_text_with_outline(result_frame, text, (x, y - 5), font_scale=font_scale, color=(255,255,255))
            # เพิ่ม timestamp
            timestamp = f"Time: {len(detections)}"
            self._draw_text_with_outline(result_frame, timestamp, (x, y + h + 15), font_scale=0.45, color=color)
        return result_frame

    def _draw_text_with_outline(self, img, text, pos, font_scale=0.6, color=(255,255,255), outline_color=(0,0,0), thickness=1):
        font = cv2.FONT_HERSHEY_SIMPLEX
        x, y = pos
        cv2.putText(img, text, (x, y), font, font_scale, outline_color, thickness+2, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)

def main():
    """
    ทดสอบ Behavior Detector
    """
    print("Behavior Detector Test")
    print("=" * 30)
    
    # สร้าง detector
    detector = BehaviorDetector()
    
    # ทดสอบกับวิดีโอ
    video_path = "output/comparison_video_0.mp4"
    
    if not os.path.exists(video_path):
        print(f"Video not found: {video_path}")
        return
    
    print(f"Testing with: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Cannot open video")
        return
    
    # Setup output video
    output_path = "output/behavior_detection.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print("Processing video...")
    print("Press 'q' to quit")
    
    motion_history = []
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # ตรวจจับพฤติกรรม
        detections, motion_history = detector.detect_behaviors(frame, motion_history)
        
        # วาดผลลัพธ์
        result_frame = detector.draw_detections(frame, detections)
        
        # แสดงผลลัพธ์
        cv2.imshow('Behavior Detection', result_frame)
        
        # บันทึกวิดีโอ
        out.write(result_frame)
        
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
    
    print(f"\nBehavior detection completed!")
    print(f"Output saved to: {output_path}")
    print(f"Total frames processed: {frame_count}")

if __name__ == "__main__":
    main() 