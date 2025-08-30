import cv2
import os
import numpy as np

def extract_frames(video_path, output_dir, every_n=1):
    """
    ดึงเฟรมจากวิดีโอและบันทึกเป็นไฟล์ภาพ
    :param video_path: path ของไฟล์วิดีโอ
    :param output_dir: โฟลเดอร์สำหรับเก็บเฟรม
    :param every_n: ดึงทุกๆ n เฟรม
    """
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    count = 0
    saved = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if count % every_n == 0:
            cv2.imwrite(os.path.join(output_dir, f"frame_{saved:05d}.jpg"), frame)
            saved += 1
        count += 1
    cap.release()
    print(f"Extracted {saved} frames from {video_path}")

def load_frames_from_dir(dir_path, resize=(128, 128), max_frames=None):
    """
    โหลดเฟรมจากโฟลเดอร์และแปลงเป็น numpy array
    """
    frames = []
    files = sorted([f for f in os.listdir(dir_path) if f.endswith('.jpg') or f.endswith('.png')])
    for i, fname in enumerate(files):
        if max_frames and i >= max_frames:
            break
        img = cv2.imread(os.path.join(dir_path, fname))
        img = cv2.resize(img, resize)
        frames.append(img)
    return np.array(frames)

def load_ucsd_frames(data_dir, video_indices=None, max_frames_per_video=None, resize=(128, 128)):
    """
    โหลดเฟรมจาก UCSD dataset ที่มีโครงสร้างเป็นโฟลเดอร์ย่อย
    :param data_dir: โฟลเดอร์หลักของ dataset (frames_train หรือ frames_test)
    :param video_indices: รายการ index ของวิดีโอที่ต้องการ (None = ใช้ทั้งหมด)
    :param max_frames_per_video: จำนวนเฟรมสูงสุดต่อวิดีโอ (None = ใช้ทั้งหมด)
    :param resize: ขนาดภาพที่ต้องการ
    """
    all_frames = []
    video_dirs = sorted([d for d in os.listdir(data_dir) if d.startswith('video_')])
    
    if video_indices is not None:
        video_dirs = [video_dirs[i] for i in video_indices if i < len(video_dirs)]
    
    print(f"Loading {len(video_dirs)} videos from {data_dir}")
    
    for video_dir in video_dirs:
        video_path = os.path.join(data_dir, video_dir)
        frames = load_frames_from_dir(video_path, resize, max_frames_per_video)
        all_frames.extend(frames)
        print(f"  Loaded {len(frames)} frames from {video_dir}")
    
    return np.array(all_frames)

def create_video_from_frames(frames, output_path, fps=30):
    """
    สร้างวิดีโอจากเฟรม
    :param frames: numpy array ของเฟรม (N, H, W, C)
    :param output_path: path ของไฟล์วิดีโอที่จะสร้าง
    :param fps: frames per second
    """
    if len(frames) == 0:
        print("No frames to create video")
        return
    
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for frame in frames:
        out.write(frame)
    
    out.release()
    print(f"Video saved to {output_path}") 