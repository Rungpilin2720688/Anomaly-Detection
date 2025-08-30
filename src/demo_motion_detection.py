import cv2
import numpy as np
from motion_anomaly_detector import MotionAnomalyDetector
from data_utils import load_ucsd_frames
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--test_dir', type=str, default='data/frames_test', help='Path to test frames directory')
parser.add_argument('--video_index', type=int, default=0, help='Index of test video to analyze')
parser.add_argument('--show_flow', action='store_true', help='Show optical flow visualization')
args = parser.parse_args()

# Load test data
print(f"Loading test video {args.video_index}...")
frames = load_ucsd_frames(
    args.test_dir,
    video_indices=[args.video_index],
    max_frames_per_video=100,  # ใช้ 100 เฟรมแรก
    resize=(256, 256)  # ใช้ขนาดใหญ่ขึ้นเพื่อการวิเคราะห์ที่ดีกว่า
)

if len(frames) < 2:
    print("Need at least 2 frames for motion analysis!")
    exit()

print(f"Loaded {len(frames)} frames")

# Initialize motion detector
motion_detector = MotionAnomalyDetector(history_length=30)

# Run motion analysis
print("Running motion-based anomaly detection...")
print("Press ESC to stop, SPACE to pause/resume")

results = []
processed_frames = []

for i in range(1, len(frames)):
    current_frame = frames[i]
    prev_frame = frames[i-1]
    
    # Detect motion anomalies
    anomalies = motion_detector.detect_anomalies(current_frame, prev_frame)
    
    # Get motion patterns for visualization
    if len(motion_detector.motion_history) > 0:
        motion_patterns = motion_detector.motion_history[-1]
    else:
        motion_patterns = {'speed': 0, 'motion_density': 0}
    
    # Draw results
    result_frame = motion_detector.draw_motion_analysis(current_frame, anomalies, motion_patterns)
    
    # Add frame info
    cv2.putText(result_frame, f"Frame {i+1}/{len(frames)}", 
               (10, result_frame.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    results.append(anomalies)
    processed_frames.append(result_frame)
    
    # Show optical flow if requested
    if args.show_flow and len(motion_detector.flow_history) > 0:
        flow = motion_detector.flow_history[-1]
        
        # Create flow visualization
        h, w = flow.shape[:2]
        flow_vis = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Draw flow vectors
        step = 16
        for y in range(0, h, step):
            for x in range(0, w, step):
                fx, fy = flow[y, x]
                if abs(fx) > 0.1 or abs(fy) > 0.1:
                    # Color based on magnitude
                    magnitude = np.sqrt(fx*fx + fy*fy)
                    color = (0, int(255 * magnitude), 255)
                    
                    # Draw arrow
                    end_x = int(x + fx * 5)
                    end_y = int(y + fy * 5)
                    cv2.arrowedLine(flow_vis, (x, y), (end_x, end_y), color, 1)
        
        # Show flow visualization
        cv2.imshow("Optical Flow", flow_vis)

# Show results
print("Showing motion detection results...")
cv2.namedWindow("Motion Anomaly Detection", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Motion Anomaly Detection", 800, 600)

paused = False
frame_idx = 0

while True:
    if not paused:
        cv2.imshow("Motion Anomaly Detection", processed_frames[frame_idx])
        
        # Show detection info
        if frame_idx < len(results):
            anomalies = results[frame_idx]
            if anomalies:
                print(f"Frame {frame_idx+1}: Detected {len(anomalies)} anomalies")
                for anomaly_type, info in anomalies.items():
                    print(f"  - {anomaly_type}: {info['confidence']:.2f}")
            else:
                print(f"Frame {frame_idx+1}: Normal motion")
        
        frame_idx = (frame_idx + 1) % len(processed_frames)
    
    key = cv2.waitKey(200)  # 200ms delay
    
    if key == 27:  # ESC
        break
    elif key == 32:  # SPACE
        paused = not paused
        print("Paused" if paused else "Resumed")
    elif key == ord('a'):  # Left arrow
        frame_idx = max(0, frame_idx - 2)
    elif key == ord('d'):  # Right arrow
        frame_idx = min(len(processed_frames) - 1, frame_idx + 2)

cv2.destroyAllWindows()

# Summary
total_anomalies = sum(len(r) for r in results)
anomaly_types = {}
for result in results:
    for anomaly_type in result.keys():
        anomaly_types[anomaly_type] = anomaly_types.get(anomaly_type, 0) + 1

print(f"\nMotion Detection Summary:")
print(f"Total frames analyzed: {len(results)}")
print(f"Frames with anomalies: {sum(1 for r in results if r)}")
print(f"Total anomaly detections: {total_anomalies}")

if anomaly_types:
    print(f"Anomaly types detected:")
    for anomaly_type, count in anomaly_types.items():
        print(f"  - {anomaly_type}: {count} times")
else:
    print("No motion anomalies detected - this might be normal pedestrian behavior!")

print("\nExpected anomalies in UCSD dataset:")
print("- Running (คนวิ่ง)")
print("- Cycling (คนขี่จักรยาน)")
print("- Vehicle (รถขับผ่าน)")
print("- Falling (คนล้ม)")
print("- Reverse walking (เดินย้อนทิศทาง)")

print("\nControls:")
print("- ESC: Exit")
print("- SPACE: Pause/Resume")
print("- A: Previous frame")
print("- D: Next frame")
if args.show_flow:
    print("- Optical flow visualization enabled") 