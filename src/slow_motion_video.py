import cv2
import numpy as np
import argparse
import os
from pathlib import Path

def create_slow_motion_video(input_path, output_path, speed_factor=0.5, fps=None):
    """
    สร้างวิดีโอ slow motion
    
    Args:
        input_path: ไฟล์วิดีโอต้นฉบับ
        output_path: ไฟล์วิดีโอผลลัพธ์
        speed_factor: ปัจจัยความเร็ว (0.1 = 10x slower, 0.5 = 2x slower, 1.0 = normal)
        fps: FPS ใหม่ (ถ้าไม่ระบุจะใช้ fps เดิม * speed_factor)
    """
    print(f"Creating slow motion video...")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Speed factor: {speed_factor}x")
    
    # Open input video
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {input_path}")
        return False
    
    # Get video properties
    original_fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Calculate new FPS
    if fps is None:
        new_fps = int(original_fps * speed_factor)
    else:
        new_fps = fps
    
    print(f"Original FPS: {original_fps}")
    print(f"New FPS: {new_fps}")
    print(f"Resolution: {width}x{height}")
    print(f"Total frames: {total_frames}")
    print(f"Original duration: {total_frames/original_fps:.1f}s")
    print(f"New duration: {total_frames/new_fps:.1f}s")
    
    # Setup output video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, new_fps, (width, height))
    
    if not out.isOpened():
        print(f"❌ Cannot create output video: {output_path}")
        cap.release()
        return False
    
    # Process frames
    frame_count = 0
    print("\nProcessing frames...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Write frame
        out.write(frame)
        frame_count += 1
        
        # Progress indicator
        if frame_count % 100 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames})")
    
    # Cleanup
    cap.release()
    out.release()
    
    print(f"\n✅ Slow motion video created successfully!")
    print(f"Output: {output_path}")
    print(f"Frames processed: {frame_count}")
    print(f"Speed reduction: {1/speed_factor:.1f}x slower")
    
    return True

def create_frame_interpolation_slow_motion(input_path, output_path, speed_factor=0.5, interpolation_frames=2):
    """
    สร้าง slow motion ด้วย frame interpolation (คุณภาพดีกว่า)
    
    Args:
        input_path: ไฟล์วิดีโอต้นฉบับ
        output_path: ไฟล์วิดีโอผลลัพธ์
        speed_factor: ปัจจัยความเร็ว
        interpolation_frames: จำนวนเฟรมที่แทรกระหว่างเฟรมเดิม
    """
    print(f"Creating interpolated slow motion video...")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Speed factor: {speed_factor}x")
    print(f"Interpolation frames: {interpolation_frames}")
    
    # Open input video
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {input_path}")
        return False
    
    # Get video properties
    original_fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Calculate new FPS
    new_fps = int(original_fps * speed_factor)
    
    print(f"Original FPS: {original_fps}")
    print(f"New FPS: {new_fps}")
    print(f"Resolution: {width}x{height}")
    print(f"Total frames: {total_frames}")
    
    # Setup output video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, new_fps, (width, height))
    
    if not out.isOpened():
        print(f"❌ Cannot create output video: {output_path}")
        cap.release()
        return False
    
    # Read all frames first
    print("Reading all frames...")
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    
    cap.release()
    
    # Process frames with interpolation
    print("Creating interpolated frames...")
    output_frame_count = 0
    
    for i in range(len(frames) - 1):
        frame1 = frames[i]
        frame2 = frames[i + 1]
        
        # Write original frame
        out.write(frame1)
        output_frame_count += 1
        
        # Create interpolated frames
        for j in range(1, interpolation_frames + 1):
            alpha = j / (interpolation_frames + 1)
            interpolated_frame = cv2.addWeighted(frame1, 1 - alpha, frame2, alpha, 0)
            out.write(interpolated_frame)
            output_frame_count += 1
        
        # Progress indicator
        if i % 50 == 0:
            progress = (i / len(frames)) * 100
            print(f"Progress: {progress:.1f}% ({i}/{len(frames)})")
    
    # Write last frame
    if frames:
        out.write(frames[-1])
        output_frame_count += 1
    
    out.release()
    
    print(f"\n✅ Interpolated slow motion video created successfully!")
    print(f"Output: {output_path}")
    print(f"Original frames: {len(frames)}")
    print(f"Output frames: {output_frame_count}")
    print(f"Speed reduction: {1/speed_factor:.1f}x slower")
    
    return True

def batch_slow_motion(input_dir, output_dir, speed_factor=0.5, method='simple'):
    """
    สร้าง slow motion สำหรับหลายไฟล์
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all video files
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv']
    video_files = []
    
    for ext in video_extensions:
        video_files.extend(input_path.glob(f"*{ext}"))
        video_files.extend(input_path.glob(f"*{ext.upper()}"))
    
    if not video_files:
        print(f"❌ No video files found in {input_dir}")
        return
    
    print(f"Found {len(video_files)} video files")
    
    for video_file in video_files:
        output_file = output_path / f"slow_{video_file.name}"
        print(f"\nProcessing: {video_file.name}")
        
        if method == 'interpolation':
            success = create_frame_interpolation_slow_motion(
                str(video_file), str(output_file), speed_factor
            )
        else:
            success = create_slow_motion_video(
                str(video_file), str(output_file), speed_factor
            )
        
        if success:
            print(f"✅ Created: {output_file}")
        else:
            print(f"❌ Failed: {video_file.name}")

def main():
    parser = argparse.ArgumentParser(description='Create slow motion videos')
    parser.add_argument('--input', type=str, required=True, help='Input video file or directory')
    parser.add_argument('--output', type=str, required=True, help='Output video file or directory')
    parser.add_argument('--speed', type=float, default=0.5, help='Speed factor (0.1-1.0, lower = slower)')
    parser.add_argument('--fps', type=int, default=None, help='Target FPS (optional)')
    parser.add_argument('--method', type=str, default='simple', 
                       choices=['simple', 'interpolation'], help='Slow motion method')
    parser.add_argument('--interpolation_frames', type=int, default=2, 
                       help='Number of interpolated frames (for interpolation method)')
    
    args = parser.parse_args()
    
    print("Slow Motion Video Creator")
    print("=" * 30)
    
    # Check if input is file or directory
    input_path = Path(args.input)
    
    if input_path.is_file():
        # Single file
        if args.method == 'interpolation':
            success = create_frame_interpolation_slow_motion(
                args.input, args.output, args.speed, args.interpolation_frames
            )
        else:
            success = create_slow_motion_video(
                args.input, args.output, args.speed, args.fps
            )
        
        if success:
            print(f"\n🎉 Slow motion video created: {args.output}")
        else:
            print(f"\n❌ Failed to create slow motion video")
    
    elif input_path.is_dir():
        # Directory (batch processing)
        batch_slow_motion(args.input, args.output, args.speed, args.method)
        print(f"\n🎉 Batch processing completed!")
    
    else:
        print(f"❌ Input path not found: {args.input}")

if __name__ == "__main__":
    main() 