import cv2
import numpy as np
from collections import deque
import math

class MotionAnomalyDetector:
    def __init__(self, history_length=30):
        """
        ตรวจจับ anomaly จาก motion patterns
        """
        self.history_length = history_length
        self.motion_history = deque(maxlen=history_length)
        self.flow_history = deque(maxlen=history_length)
        
        # Parameters for different anomaly types
        self.running_threshold = 0.8  # ความเร็วสูง
        self.cycling_threshold = 0.6  # การเคลื่อนไหวเป็นวงกลม
        self.reverse_threshold = 0.7  # การเดินย้อนทิศทาง
        self.loitering_threshold = 0.3  # การหยุดนิ่งนาน
        
    def compute_optical_flow(self, frame1, frame2):
        """
        คำนวณ optical flow ระหว่างเฟรม
        """
        # Convert to grayscale
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        # Compute optical flow
        flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        
        return flow
    
    def analyze_motion_pattern(self, flow):
        """
        วิเคราะห์ pattern การเคลื่อนไหว
        """
        # Calculate magnitude and direction
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        # Compute statistics
        mean_magnitude = np.mean(magnitude)
        std_magnitude = np.std(magnitude)
        mean_angle = np.mean(angle)
        
        # Detect motion patterns
        patterns = {
            'speed': mean_magnitude,
            'speed_variance': std_magnitude,
            'direction': mean_angle,
            'total_motion': np.sum(magnitude),
            'motion_density': np.sum(magnitude > 0.1) / magnitude.size
        }
        
        return patterns
    
    def detect_running(self, motion_patterns):
        """
        ตรวจจับการวิ่ง
        """
        # Running: ความเร็วสูง + ความแปรปรวนต่ำ
        is_running = (motion_patterns['speed'] > self.running_threshold and 
                     motion_patterns['speed_variance'] < 0.3)
        confidence = min(1.0, motion_patterns['speed'] / self.running_threshold)
        
        return is_running, confidence
    
    def detect_cycling(self, motion_patterns, flow):
        """
        ตรวจจับการขี่จักรยาน (การเคลื่อนไหวเป็นวงกลม)
        """
        # Analyze circular motion patterns
        h, w = flow.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        # Check for circular motion around center
        circular_motion = 0
        for y in range(0, h, 10):
            for x in range(0, w, 10):
                fx, fy = flow[y, x]
                if abs(fx) > 0.1 or abs(fy) > 0.1:
                    # Calculate distance from center
                    dist = math.sqrt((x - center_x)**2 + (y - center_y)**2)
                    if dist > 20:  # Only consider motion away from center
                        circular_motion += 1
        
        circular_ratio = circular_motion / ((h//10) * (w//10))
        is_cycling = circular_ratio > self.cycling_threshold
        
        return is_cycling, circular_ratio
    
    def detect_reverse_walking(self, motion_patterns):
        """
        ตรวจจับการเดินย้อนทิศทาง
        """
        # Analyze direction consistency
        if len(self.motion_history) > 5:
            recent_directions = [p['direction'] for p in list(self.motion_history)[-5:]]
            direction_variance = np.var(recent_directions)
            
            # Reverse walking: ความแปรปรวนของทิศทางสูง
            is_reverse = direction_variance > self.reverse_threshold
            confidence = min(1.0, direction_variance / self.reverse_threshold)
            
            return is_reverse, confidence
        
        return False, 0.0
    
    def detect_loitering(self, motion_patterns):
        """
        ตรวจจับการหยุดนิ่งนาน
        """
        # Loitering: ความเร็วต่ำ + ความหนาแน่นของการเคลื่อนไหวต่ำ
        is_loitering = (motion_patterns['speed'] < self.loitering_threshold and 
                       motion_patterns['motion_density'] < 0.1)
        confidence = 1.0 - min(1.0, motion_patterns['speed'] / self.loitering_threshold)
        
        return is_loitering, confidence
    
    def detect_falling(self, motion_patterns):
        """
        ตรวจจับการล้ม (การเคลื่อนไหวลงด้านล่างอย่างรวดเร็ว)
        """
        if len(self.motion_history) > 3:
            recent_motions = list(self.motion_history)[-3:]
            
            # Check for downward motion pattern
            downward_motion = 0
            for motion in recent_motions:
                if motion['direction'] > np.pi/2 and motion['direction'] < 3*np.pi/2:
                    downward_motion += 1
            
            is_falling = (downward_motion >= 2 and 
                         motion_patterns['speed'] > 0.5)
            confidence = downward_motion / 3.0
            
            return is_falling, confidence
        
        return False, 0.0
    
    def detect_anomalies(self, frame, prev_frame=None):
        """
        ตรวจจับ anomaly ทั้งหมด
        """
        if prev_frame is None:
            return {}
        
        # Compute optical flow
        flow = self.compute_optical_flow(prev_frame, frame)
        
        # Analyze motion patterns
        motion_patterns = self.analyze_motion_pattern(flow)
        self.motion_history.append(motion_patterns)
        self.flow_history.append(flow)
        
        # Detect different types of anomalies
        anomalies = {}
        
        # Running detection
        is_running, running_conf = self.detect_running(motion_patterns)
        if is_running:
            anomalies['running'] = {
                'confidence': running_conf,
                'description': 'คนวิ่ง - พฤติกรรมเคลื่อนไหวผิดแบบ'
            }
        
        # Cycling detection
        is_cycling, cycling_conf = self.detect_cycling(motion_patterns, flow)
        if is_cycling:
            anomalies['cycling'] = {
                'confidence': cycling_conf,
                'description': 'คนขี่จักรยาน - วัตถุผิดที่ผิดทาง'
            }
        
        # Reverse walking detection
        is_reverse, reverse_conf = self.detect_reverse_walking(motion_patterns)
        if is_reverse:
            anomalies['reverse_walking'] = {
                'confidence': reverse_conf,
                'description': 'เดินย้อนทิศทาง - พฤติกรรมเคลื่อนไหวผิดแบบ'
            }
        
        # Loitering detection
        is_loitering, loitering_conf = self.detect_loitering(motion_patterns)
        if is_loitering:
            anomalies['loitering'] = {
                'confidence': loitering_conf,
                'description': 'คนหยุดนิ่งนาน - พฤติกรรมเคลื่อนไหวผิดแบบ'
            }
        
        # Falling detection
        is_falling, falling_conf = self.detect_falling(motion_patterns)
        if is_falling:
            anomalies['falling'] = {
                'confidence': falling_conf,
                'description': 'คนล้ม - ความหนาแน่นผิดปกติ'
            }
        
        return anomalies
    
    def draw_motion_analysis(self, frame, anomalies, motion_patterns):
        """
        วาดผลการวิเคราะห์ motion
        """
        result_frame = frame.copy()
        
        # Draw motion statistics
        cv2.putText(result_frame, f"Speed: {motion_patterns['speed']:.3f}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(result_frame, f"Motion Density: {motion_patterns['motion_density']:.3f}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw detected anomalies
        y_offset = 90
        for anomaly_type, info in anomalies.items():
            color = (0, 0, 255)  # Red for anomalies
            cv2.putText(result_frame, f"{anomaly_type.upper()}: {info['confidence']:.2f}", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(result_frame, info['description'], 
                       (10, y_offset + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            y_offset += 50
        
        return result_frame 