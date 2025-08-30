import torch
import numpy as np
import cv2
from improved_anomaly_detector import ImprovedAnomalyDetector
from data_utils import load_ucsd_frames
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--test_dir', type=str, default='data/frames_test', help='Path to test frames directory')
parser.add_argument('--train_dir', type=str, default='data/frames_train', help='Path to train frames directory')
parser.add_argument('--model_path', type=str, default='autoencoder_ucsd.pth', help='Path to trained model')
parser.add_argument('--video_index', type=int, default=0, help='Index of test video to analyze')
parser.add_argument('--sensitivity', type=float, default=1.5, help='Detection sensitivity (1.0=normal, 2.0=more sensitive)')
parser.add_argument('--method', type=str, default='adaptive', choices=['adaptive', 'zscore', 'percentile'], help='Detection method')
args = parser.parse_args()

# Load data
print(f"Loading training data for normal statistics...")
train_frames = load_ucsd_frames(
    args.train_dir,
    video_indices=[0, 1],  # ใช้ 2 วิดีโอแรกเป็น normal data
    max_frames_per_video=30,  # ใช้ 30 เฟรมต่อวิดีโอ
    resize=(128, 128)
)

print(f"Loading test video {args.video_index}...")
test_frames = load_ucsd_frames(
    args.test_dir,
    video_indices=[args.video_index],
    max_frames_per_video=50,  # ใช้ 50 เฟรมแรก
    resize=(128, 128)
)

if len(test_frames) == 0:
    print("No test frames found!")
    exit()

print(f"Loaded {len(train_frames)} training frames and {len(test_frames)} test frames")

# Initialize improved detector
device = 'cuda' if torch.cuda.is_available() else 'cpu'
detector = ImprovedAnomalyDetector(args.model_path, device)

# Compute normal statistics from training data
detector.compute_normal_statistics(train_frames)

# Run detection
print(f"Running {args.method} detection with sensitivity {args.sensitivity}...")
print("Press ESC to stop, SPACE to pause/resume")

results = []
processed_frames = []

for i, frame in enumerate(test_frames):
    # Detect anomalies
    detection_result = detector.detect_anomalies(
        frame, 
        method=args.method, 
        sensitivity=args.sensitivity
    )
    
    # Find anomaly regions
    bounding_boxes, heatmap, error_normalized = detector.find_anomaly_regions(
        detection_result['error_map']
    )
    
    # Draw results
    result_frame = detector.draw_results(frame, detection_result, bounding_boxes, heatmap)
    
    results.append(detection_result)
    processed_frames.append(result_frame)
    
    # Add frame number
    cv2.putText(result_frame, f"Frame {i+1}/{len(test_frames)}", 
               (10, result_frame.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

# Show results
print("Showing detection results...")
cv2.namedWindow("Improved Anomaly Detection", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Improved Anomaly Detection", 800, 600)

paused = False
frame_idx = 0

while True:
    if not paused:
        cv2.imshow("Improved Anomaly Detection", processed_frames[frame_idx])
        
        # Show detection info
        result = results[frame_idx]
        print(f"Frame {frame_idx+1}: Error={result['frame_error']:.4f}, "
              f"Anomaly={result['is_anomaly']}, Confidence={result['confidence']:.2f}")
        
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
anomaly_frames = [i for i, r in enumerate(results) if r['is_anomaly']]
print(f"\nDetection Summary:")
print(f"Total frames: {len(test_frames)}")
print(f"Anomaly frames: {len(anomaly_frames)}")
print(f"Anomaly percentage: {len(anomaly_frames)/len(test_frames)*100:.1f}%")
print(f"Method: {args.method}")
print(f"Sensitivity: {args.sensitivity}")

if len(anomaly_frames) > 0:
    print(f"Anomaly detected in frames: {[i+1 for i in anomaly_frames]}")
else:
    print("No anomalies detected - this might be normal behavior!")

print("\nControls:")
print("- ESC: Exit")
print("- SPACE: Pause/Resume")
print("- A: Previous frame")
print("- D: Next frame") 