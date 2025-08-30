import cv2
import numpy as np
import os

def create_falling_test_video():
    """
    สร้างวิดีโอทดสอบที่มีคนล้มจำลอง
    """
    print("Creating falling test video...")
    
    # สร้างโฟลเดอร์
    os.makedirs('data/falling_test', exist_ok=True)
    
    # กำหนดขนาดวิดีโอ
    width, height = 640, 480
    fps = 10
    duration = 10  # วินาที
    total_frames = fps * duration
    
    # สร้างวิดีโอ writer
    output_path = 'data/falling_test/falling_test.mp4'
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Creating {total_frames} frames...")
    
    for frame_num in range(total_frames):
        # สร้างเฟรมพื้นฐาน (พื้นหลัง)
        frame = np.ones((height, width, 3), dtype=np.uint8) * 100  # สีเทา
        
        # วาดพื้น
        cv2.rectangle(frame, (0, height-50), (width, height), (50, 50, 50), -1)
        
        # คำนวณตำแหน่งคนตามเวลา
        time_sec = frame_num / fps
        
        if time_sec < 3:
            # คนเดินปกติ (0-3 วินาที)
            x = int(100 + (time_sec * 50))  # เดินไปทางขวา
            y = height - 150
            draw_person(frame, x, y, 'walking')
            
        elif time_sec < 5:
            # คนเริ่มล้ม (3-5 วินาที)
            x = int(250 + (time_sec - 3) * 20)
            y = height - 150
            fall_progress = (time_sec - 3) / 2  # 0 to 1
            draw_person_falling(frame, x, y, fall_progress)
            
        elif time_sec < 7:
            # คนล้มแล้ว (5-7 วินาที)
            x = int(290 + (time_sec - 5) * 10)
            y = height - 100
            draw_person_fallen(frame, x, y)
            
        else:
            # คนลุกขึ้น (7-10 วินาที)
            x = int(310 + (time_sec - 7) * 30)
            y = height - 150
            get_up_progress = (time_sec - 7) / 3  # 0 to 1
            draw_person_getting_up(frame, x, y, get_up_progress)
        
        # เพิ่มข้อความ
        cv2.putText(frame, f"Time: {time_sec:.1f}s", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # เพิ่มคำแนะนำ
        if time_sec < 3:
            cv2.putText(frame, "Normal walking", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        elif time_sec < 5:
            cv2.putText(frame, "FALLING!", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        elif time_sec < 7:
            cv2.putText(frame, "FALLEN", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            cv2.putText(frame, "Getting up", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # บันทึกเฟรม
        out.write(frame)
        
        # Progress indicator
        if frame_num % 20 == 0:
            progress = (frame_num / total_frames) * 100
            print(f"Progress: {progress:.1f}%")
    
    out.release()
    print(f"✅ Falling test video created: {output_path}")
    
    return output_path

def draw_person(frame, x, y, state='standing'):
    """
    วาดคนในท่าต่างๆ
    """
    # สีคน
    color = (255, 255, 255)  # สีขาว
    
    if state == 'walking':
        # คนเดิน - วาดเป็น stick figure
        # หัว
        cv2.circle(frame, (x, y-40), 15, color, -1)
        
        # ลำตัว
        cv2.line(frame, (x, y-25), (x, y+10), color, 3)
        
        # แขน
        arm_swing = int(10 * np.sin(x * 0.1))  # แกว่งแขน
        cv2.line(frame, (x-15, y-15+arm_swing), (x+15, y-15-arm_swing), color, 3)
        
        # ขา
        leg_swing = int(8 * np.sin(x * 0.1 + 1.57))  # แกว่งขา
        cv2.line(frame, (x-10, y+10), (x-5, y+30+leg_swing), color, 3)
        cv2.line(frame, (x+10, y+10), (x+5, y+30-leg_swing), color, 3)

def draw_person_falling(frame, x, y, progress):
    """
    วาดคนกำลังล้ม
    """
    color = (0, 0, 255)  # สีแดง
    
    # คำนวณมุมการล้ม
    fall_angle = progress * 90  # 0 ถึง 90 องศา
    
    # หัว
    head_x = int(x + 15 * np.sin(np.radians(fall_angle)))
    head_y = int(y - 40 + 15 * (1 - np.cos(np.radians(fall_angle))))
    cv2.circle(frame, (head_x, head_y), 15, color, -1)
    
    # ลำตัว
    body_x = int(x + 20 * np.sin(np.radians(fall_angle)))
    body_y = int(y + 10 + 20 * (1 - np.cos(np.radians(fall_angle))))
    cv2.line(frame, (head_x, head_y+15), (body_x, body_y), color, 3)
    
    # แขน (พยายามยันพื้น)
    arm_x1 = int(x - 20 + 10 * np.sin(np.radians(fall_angle)))
    arm_y1 = int(y - 10 + 10 * (1 - np.cos(np.radians(fall_angle))))
    arm_x2 = int(x - 30 + 20 * np.sin(np.radians(fall_angle)))
    arm_y2 = int(y + 20 + 30 * (1 - np.cos(np.radians(fall_angle))))
    cv2.line(frame, (arm_x1, arm_y1), (arm_x2, arm_y2), color, 3)
    
    # ขา
    leg_x1 = int(x - 10 + 15 * np.sin(np.radians(fall_angle)))
    leg_y1 = int(y + 10 + 15 * (1 - np.cos(np.radians(fall_angle))))
    leg_x2 = int(x - 15 + 25 * np.sin(np.radians(fall_angle)))
    leg_y2 = int(y + 30 + 25 * (1 - np.cos(np.radians(fall_angle))))
    cv2.line(frame, (leg_x1, leg_y1), (leg_x2, leg_y2), color, 3)

def draw_person_fallen(frame, x, y):
    """
    วาดคนที่ล้มแล้ว
    """
    color = (0, 0, 255)  # สีแดง
    
    # หัว (นอนราบ)
    cv2.circle(frame, (x+20, y-20), 15, color, -1)
    
    # ลำตัว (นอนราบ)
    cv2.line(frame, (x+20, y-5), (x+40, y-5), color, 3)
    
    # แขน (กางออก)
    cv2.line(frame, (x+15, y-10), (x+5, y-15), color, 3)
    cv2.line(frame, (x+25, y-10), (x+35, y-15), color, 3)
    
    # ขา (กางออก)
    cv2.line(frame, (x+15, y), (x+5, y+10), color, 3)
    cv2.line(frame, (x+25, y), (x+35, y+10), color, 3)

def draw_person_getting_up(frame, x, y, progress):
    """
    วาดคนกำลังลุกขึ้น
    """
    color = (255, 255, 0)  # สีเหลือง
    
    # คำนวณมุมการลุกขึ้น
    get_up_angle = (1 - progress) * 90  # 90 ถึง 0 องศา
    
    # หัว
    head_x = int(x + 15 * np.sin(np.radians(get_up_angle)))
    head_y = int(y - 40 + 15 * (1 - np.cos(np.radians(get_up_angle))))
    cv2.circle(frame, (head_x, head_y), 15, color, -1)
    
    # ลำตัว
    body_x = int(x + 20 * np.sin(np.radians(get_up_angle)))
    body_y = int(y + 10 + 20 * (1 - np.cos(np.radians(get_up_angle))))
    cv2.line(frame, (head_x, head_y+15), (body_x, body_y), color, 3)
    
    # แขน (ยันพื้น)
    arm_x1 = int(x - 20 + 10 * np.sin(np.radians(get_up_angle)))
    arm_y1 = int(y - 10 + 10 * (1 - np.cos(np.radians(get_up_angle))))
    arm_x2 = int(x - 30 + 20 * np.sin(np.radians(get_up_angle)))
    arm_y2 = int(y + 20 + 30 * (1 - np.cos(np.radians(get_up_angle))))
    cv2.line(frame, (arm_x1, arm_y1), (arm_x2, arm_y2), color, 3)
    
    # ขา
    leg_x1 = int(x - 10 + 15 * np.sin(np.radians(get_up_angle)))
    leg_y1 = int(y + 10 + 15 * (1 - np.cos(np.radians(get_up_angle))))
    leg_x2 = int(x - 15 + 25 * np.sin(np.radians(get_up_angle)))
    leg_y2 = int(y + 30 + 25 * (1 - np.cos(np.radians(get_up_angle))))
    cv2.line(frame, (leg_x1, leg_y1), (leg_x2, leg_y2), color, 3)

def create_running_test_video():
    """
    สร้างวิดีโอทดสอบที่มีคนวิ่ง
    """
    print("Creating running test video...")
    
    # กำหนดขนาดวิดีโอ
    width, height = 640, 480
    fps = 10
    duration = 8  # วินาที
    total_frames = fps * duration
    
    # สร้างวิดีโอ writer
    output_path = 'data/falling_test/running_test.mp4'
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Creating {total_frames} frames...")
    
    for frame_num in range(total_frames):
        # สร้างเฟรมพื้นฐาน
        frame = np.ones((height, width, 3), dtype=np.uint8) * 100
        
        # วาดพื้น
        cv2.rectangle(frame, (0, height-50), (width, height), (50, 50, 50), -1)
        
        # คำนวณตำแหน่งคนวิ่ง
        time_sec = frame_num / fps
        x = int(50 + time_sec * 80)  # วิ่งเร็ว
        
        # วาดคนวิ่ง
        draw_person_running(frame, x, height - 150, frame_num)
        
        # เพิ่มข้อความ
        cv2.putText(frame, f"Time: {time_sec:.1f}s", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "RUNNING!", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # บันทึกเฟรม
        out.write(frame)
        
        if frame_num % 20 == 0:
            progress = (frame_num / total_frames) * 100
            print(f"Progress: {progress:.1f}%")
    
    out.release()
    print(f"✅ Running test video created: {output_path}")
    
    return output_path

def draw_person_running(frame, x, y, frame_num):
    """
    วาดคนวิ่ง
    """
    color = (0, 255, 0)  # สีเขียว
    
    # หัว
    cv2.circle(frame, (x, y-40), 15, color, -1)
    
    # ลำตัว (เอียงเล็กน้อย)
    lean_angle = 15
    lean_x = int(x + 5 * np.sin(np.radians(lean_angle)))
    cv2.line(frame, (x, y-25), (lean_x, y+10), color, 3)
    
    # แขน (แกว่งเร็ว)
    arm_swing = int(20 * np.sin(frame_num * 0.8))
    cv2.line(frame, (x-20, y-15+arm_swing), (x+20, y-15-arm_swing), color, 3)
    
    # ขา (แกว่งเร็ว)
    leg_swing = int(15 * np.sin(frame_num * 0.8 + 1.57))
    cv2.line(frame, (x-15, y+10), (x-10, y+35+leg_swing), color, 3)
    cv2.line(frame, (x+15, y+10), (x+10, y+35-leg_swing), color, 3)

def main():
    """
    สร้างวิดีโอทดสอบทั้งหมด
    """
    print("Creating Test Videos for Behavior Detection")
    print("=" * 50)
    
    # สร้างวิดีโอคนล้ม
    falling_video = create_falling_test_video()
    
    # สร้างวิดีโอคนวิ่ง
    running_video = create_running_test_video()
    
    print("\n" + "=" * 50)
    print("TEST VIDEOS CREATED")
    print("=" * 50)
    print(f"1. Falling test: {falling_video}")
    print(f"2. Running test: {running_video}")
    print("\nYou can now test behavior detection with these videos:")
    print(f"python3 src/integrated_detector.py --input {falling_video}")
    print(f"python3 src/integrated_detector.py --input {running_video}")

if __name__ == "__main__":
    main() 