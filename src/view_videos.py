import cv2
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--video_type', type=str, default='synthetic', 
                   choices=['synthetic', 'detection', 'comparison', 'slow_comparison', 'slow_spatial', 'all'],
                   help='Type of video to view')
parser.add_argument('--speed', type=float, default=1.0, 
                   help='Playback speed (0.1=slow, 1.0=normal, 2.0=fast)')
args = parser.parse_args()

def play_video(video_path, title="Video Player", speed=1.0):
    """
    เล่นวิดีโอด้วย OpenCV พร้อมควบคุมความเร็ว
    """
    if not os.path.exists(video_path):
        print(f"Video not found: {video_path}")
        return False
    
    print(f"Playing: {video_path}")
    print(f"Speed: {speed}x")
    print("Controls:")
    print("  - ESC: Exit")
    print("  - SPACE: Pause/Resume")
    print("  - LEFT/RIGHT arrows: Previous/Next frame")
    print("  - UP/DOWN arrows: Increase/Decrease speed")
    print("  - R: Reset speed to normal")
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error opening video: {video_path}")
        return False
    
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 800, 600)
    
    paused = False
    current_speed = speed
    
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("End of video")
                break
            
            cv2.imshow(title, frame)
        
        # คำนวณ delay ตามความเร็ว
        delay = int(30 / current_speed)  # 30ms base delay
        key = cv2.waitKey(delay)
        
        if key == 27:  # ESC
            break
        elif key == 32:  # SPACE
            paused = not paused
            print("Paused" if paused else "Resumed")
        elif key == 83:  # RIGHT arrow - Next frame
            ret, frame = cap.read()
            if ret:
                cv2.imshow(title, frame)
        elif key == 81:  # LEFT arrow - Previous frame
            # Go back one frame (not perfect but works)
            current_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
            if current_pos > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos - 2)
                ret, frame = cap.read()
                if ret:
                    cv2.imshow(title, frame)
        elif key == 82:  # UP arrow - Increase speed
            current_speed = min(current_speed * 1.5, 5.0)
            print(f"Speed: {current_speed:.1f}x")
        elif key == 84:  # DOWN arrow - Decrease speed
            current_speed = max(current_speed / 1.5, 0.1)
            print(f"Speed: {current_speed:.1f}x")
        elif key == ord('r') or key == ord('R'):  # Reset speed
            current_speed = 1.0
            print(f"Speed reset to: {current_speed}x")
    
    cap.release()
    cv2.destroyAllWindows()
    return True

def main():
    videos = {
        'synthetic': {
            'path': 'data/synthetic_test/synthetic_anomalies.mp4',
            'title': 'Synthetic Anomalies',
            'description': 'คลิปที่มี anomalies ชัดเจน (Running, Vehicle, Falling, Loitering)'
        },
        'detection': {
            'path': 'output/anomaly_detection_video_0_spatial.mp4',
            'title': 'Spatial Anomaly Detection',
            'description': 'ผลการตรวจจับ anomaly แบบ spatial detection'
        },
        'comparison': {
            'path': 'output/comparison_video_0.mp4',
            'title': 'Original vs Reconstructed',
            'description': 'เปรียบเทียบเฟรมต้นฉบับกับ reconstructed'
        },
        'slow_comparison': {
            'path': 'output/slow_comparison_video_0.mp4',
            'title': 'Slow Motion Comparison',
            'description': 'วิดีโอเปรียบเทียบแบบ slow motion (3.3x slower)'
        },
        'slow_spatial': {
            'path': 'output/slow_spatial_video_0.mp4',
            'title': 'Slow Motion Spatial Detection',
            'description': 'ผลการตรวจจับ spatial แบบ slow motion (4x slower)'
        }
    }
    
    if args.video_type == 'all':
        print("Available videos:")
        for key, info in videos.items():
            print(f"  - {key}: {info['description']}")
        print("\nUse --video_type <type> --speed <value> to play specific video")
        print("Speed examples:")
        print("  --speed 0.5  (slow motion)")
        print("  --speed 1.0  (normal speed)")
        print("  --speed 2.0  (fast forward)")
        print("\nSlow motion videos:")
        print("  --video_type slow_comparison  (3.3x slower)")
        print("  --video_type slow_spatial     (4x slower)")
        return
    
    if args.video_type in videos:
        video_info = videos[args.video_type]
        print(f"Playing {video_info['title']}")
        print(f"Description: {video_info['description']}")
        print()
        
        success = play_video(video_info['path'], video_info['title'], args.speed)
        
        if success:
            print(f"\nFinished playing {video_info['title']}")
        else:
            print(f"Failed to play {video_info['title']}")
    else:
        print(f"Unknown video type: {args.video_type}")
        print("Available types: synthetic, detection, comparison, slow_comparison, slow_spatial, all")

if __name__ == "__main__":
    main() 