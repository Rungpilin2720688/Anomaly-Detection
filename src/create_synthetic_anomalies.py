import cv2
import numpy as np
from data_utils import load_ucsd_frames, create_video_from_frames
import argparse

def create_running_anomaly(frames, start_frame=20, end_frame=30):
    """
    สร้าง anomaly การวิ่งโดยการเพิ่มความเร็วของ motion
    """
    modified_frames = frames.copy()
    
    for i in range(start_frame, min(end_frame, len(frames))):
        # เพิ่ม motion blur เพื่อจำลองการวิ่ง
        if i > 0:
            # สร้าง motion blur effect
            blur_kernel = np.array([[0.1, 0.2, 0.1],
                                   [0.2, 0.4, 0.2],
                                   [0.1, 0.2, 0.1]])
            modified_frames[i] = cv2.filter2D(frames[i], -1, blur_kernel)
            
            # เพิ่มความสว่างเพื่อจำลองการเคลื่อนไหวเร็ว
            modified_frames[i] = cv2.addWeighted(modified_frames[i], 1.1, modified_frames[i], 0, 10)
    
    return modified_frames

def create_vehicle_anomaly(frames, start_frame=40, end_frame=50):
    """
    สร้าง anomaly รถขับผ่านโดยการเพิ่มวัตถุสี่เหลี่ยมเคลื่อนที่
    """
    modified_frames = frames.copy()
    
    for i in range(start_frame, min(end_frame, len(frames))):
        frame = frames[i].copy()
        
        # สร้างรถสี่เหลี่ยมเคลื่อนที่
        progress = (i - start_frame) / (end_frame - start_frame)
        x = int(progress * frame.shape[1])
        y = frame.shape[0] // 2
        
        # วาดรถ
        cv2.rectangle(frame, (x-20, y-10), (x+20, y+10), (0, 0, 255), -1)
        cv2.rectangle(frame, (x-20, y-10), (x+20, y+10), (255, 255, 255), 2)
        
        # เพิ่มข้อความ "VEHICLE"
        cv2.putText(frame, "VEHICLE", (x-15, y+5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        modified_frames[i] = frame
    
    return modified_frames

def create_falling_anomaly(frames, start_frame=60, end_frame=70):
    """
    สร้าง anomaly การล้มโดยการเพิ่มวัตถุที่เคลื่อนที่ลงด้านล่าง
    """
    modified_frames = frames.copy()
    
    for i in range(start_frame, min(end_frame, len(frames))):
        frame = frames[i].copy()
        
        # สร้างคนล้ม (สี่เหลี่ยมเคลื่อนที่ลง)
        progress = (i - start_frame) / (end_frame - start_frame)
        x = frame.shape[1] // 2
        y = int(50 + progress * 100)  # เคลื่อนที่ลง
        
        # วาดคนล้ม
        cv2.rectangle(frame, (x-15, y-20), (x+15, y+20), (255, 0, 0), -1)
        cv2.rectangle(frame, (x-15, y-20), (x+15, y+20), (255, 255, 255), 2)
        
        # เพิ่มข้อความ "FALLING"
        cv2.putText(frame, "FALLING", (x-15, y-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        modified_frames[i] = frame
    
    return modified_frames

def create_loitering_anomaly(frames, start_frame=80, end_frame=90):
    """
    สร้าง anomaly การหยุดนิ่งนานโดยการเพิ่มวัตถุที่หยุดนิ่ง
    """
    modified_frames = frames.copy()
    
    for i in range(start_frame, min(end_frame, len(frames))):
        frame = frames[i].copy()
        
        # สร้างคนหยุดนิ่ง (สี่เหลี่ยมสีเหลือง)
        x = frame.shape[1] // 3
        y = frame.shape[0] // 2
        
        # วาดคนหยุดนิ่ง
        cv2.rectangle(frame, (x-15, y-20), (x+15, y+20), (0, 255, 255), -1)
        cv2.rectangle(frame, (x-15, y-20), (x+15, y+20), (0, 0, 0), 2)
        
        # เพิ่มข้อความ "LOITERING"
        cv2.putText(frame, "LOITERING", (x-20, y-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        
        modified_frames[i] = frame
    
    return modified_frames

def create_synthetic_dataset():
    """
    สร้าง synthetic dataset ที่มี anomalies ชัดเจน
    """
    print("Creating synthetic anomalies for testing...")
    
    # โหลด frames ปกติ
    frames = load_ucsd_frames(
        'data/frames_test',
        video_indices=[0],
        max_frames_per_video=100,
        resize=(256, 256)
    )
    
    if len(frames) == 0:
        print("No frames found!")
        return
    
    print(f"Loaded {len(frames)} normal frames")
    
    # สร้าง anomalies ต่างๆ
    print("Adding synthetic anomalies...")
    
    # 1. Running anomaly (เฟรม 20-30)
    frames = create_running_anomaly(frames, 20, 30)
    print("  - Added running anomaly (frames 20-30)")
    
    # 2. Vehicle anomaly (เฟรม 40-50)
    frames = create_vehicle_anomaly(frames, 40, 50)
    print("  - Added vehicle anomaly (frames 40-50)")
    
    # 3. Falling anomaly (เฟรม 60-70)
    frames = create_falling_anomaly(frames, 60, 70)
    print("  - Added falling anomaly (frames 60-70)")
    
    # 4. Loitering anomaly (เฟรม 80-90)
    frames = create_loitering_anomaly(frames, 80, 90)
    print("  - Added loitering anomaly (frames 80-90)")
    
    # บันทึก synthetic dataset
    output_dir = 'data/synthetic_test'
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # บันทึกเป็นวิดีโอ
    create_video_from_frames(frames, f'{output_dir}/synthetic_anomalies.mp4', fps=10)
    
    # บันทึกเฟรมแยก
    for i, frame in enumerate(frames):
        cv2.imwrite(f'{output_dir}/frame_{i:04d}.jpg', frame)
    
    print(f"Synthetic dataset saved to {output_dir}/")
    print("Anomalies added:")
    print("  - Frames 20-30: Running (motion blur)")
    print("  - Frames 40-50: Vehicle (red rectangle)")
    print("  - Frames 60-70: Falling (blue rectangle)")
    print("  - Frames 80-90: Loitering (yellow rectangle)")
    
    return frames

if __name__ == "__main__":
    create_synthetic_dataset() 