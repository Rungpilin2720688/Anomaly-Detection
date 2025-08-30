import torch
import numpy as np
import cv2
from model import ConvAutoencoder
from data_utils import load_ucsd_frames, create_video_from_frames
from spatial_anomaly_detector import SpatialAnomalyDetector
import os
import argparse
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--test_dir', type=str, default='data/frames_test', help='Path to test frames directory')
parser.add_argument('--model_path', type=str, default='autoencoder_ucsd.pth', help='Path to trained model')
parser.add_argument('--video_index', type=int, default=0, help='Index of test video to analyze')
parser.add_argument('--output_dir', type=str, default='output', help='Output directory for results')
parser.add_argument('--show_video', action='store_true', help='Show real-time video detection')
parser.add_argument('--spatial_detection', action='store_true', help='Use spatial anomaly detection')
args = parser.parse_args()

# สร้างโฟลเดอร์ output
os.makedirs(args.output_dir, exist_ok=True)

# Load test data
print(f"Loading test video {args.video_index}...")
frames = load_ucsd_frames(
    args.test_dir,
    video_indices=[args.video_index],
    max_frames_per_video=100,  # ใช้ 100 เฟรมแรก
    resize=(128, 128)
)

if len(frames) == 0:
    print("No frames found!")
    exit()

print(f"Loaded {len(frames)} test frames")

# Initialize detector
device = 'cuda' if torch.cuda.is_available() else 'cpu'
if args.spatial_detection:
    detector = SpatialAnomalyDetector(args.model_path, device)
    print("Using spatial anomaly detection")
else:
    # Original frame-level detection
    model = ConvAutoencoder().to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    print("Using frame-level anomaly detection")

# Inference
print("Running inference...")
mse_loss = []
processed_frames = []

for i, frame in enumerate(frames):
    if args.spatial_detection:
        # Spatial anomaly detection
        error_map, heatmap, bounding_boxes = detector.detect_spatial_anomalies(frame)
        
        # Calculate frame-level score (average error)
        frame_score = np.mean(error_map)
        mse_loss.append(frame_score)
        
        # Draw anomaly regions
        processed_frame = detector.draw_anomaly_regions(frame, bounding_boxes, error_map, heatmap)
        processed_frames.append(processed_frame)
        
        # Add frame info
        cv2.putText(processed_frame, f"Frame {i+1}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(processed_frame, f"Score: {frame_score:.4f}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(processed_frame, f"Regions: {len(bounding_boxes)}", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
    else:
        # Original frame-level detection
        frame_processed = frame.astype(np.float32) / 255.0
        frame_tensor = torch.tensor(frame_processed).unsqueeze(0)
        frame_tensor = frame_tensor.permute(0, 3, 1, 2).to(device)
        
        with torch.no_grad():
            out = model(frame_tensor)
            loss = ((frame_tensor - out) ** 2).mean().cpu().numpy()
            mse_loss.append(loss)
            
            # Get reconstructed frame
            reconstructed = out.cpu().numpy()
            reconstructed = reconstructed.squeeze(0).transpose(1, 2, 0)
            reconstructed = (reconstructed * 255).astype(np.uint8)
            
            # Combine original and reconstructed
            combined = np.hstack([frame, reconstructed])
            processed_frames.append(combined)

mse_loss = np.array(mse_loss)

# หา threshold และ anomaly frames
threshold = np.percentile(mse_loss, 95)  # 95th percentile
anomaly_frames = np.where(mse_loss > threshold)[0]

# แสดงวิดีโอ real-time
if args.show_video:
    print("Showing real-time detection... Press ESC to stop")
    window_name = "Spatial Anomaly Detection" if args.spatial_detection else "Frame Anomaly Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 800, 400)
    
    for i, processed_frame in enumerate(processed_frames):
        # แสดงเฟรม
        cv2.imshow(window_name, processed_frame)
        
        # รอ 100ms หรือกด ESC เพื่อหยุด
        key = cv2.waitKey(100)
        if key == 27:  # ESC key
            break
    
    cv2.destroyAllWindows()
    print("Video display finished")

# Plot anomaly scores
plt.figure(figsize=(12, 6))
plt.plot(mse_loss, 'b-', linewidth=2)
detection_type = "Spatial" if args.spatial_detection else "Frame-level"
plt.title(f'{detection_type} Anomaly Score per Frame - Test Video {args.video_index}')
plt.xlabel('Frame')
plt.ylabel('Reconstruction Error (MSE)')
plt.grid(True, alpha=0.3)

plt.axhline(y=threshold, color='r', linestyle='--', label=f'Threshold (95th percentile): {threshold:.4f}')
plt.scatter(anomaly_frames, mse_loss[anomaly_frames], color='red', s=50, label=f'Anomaly frames: {len(anomaly_frames)}')
plt.legend()

plt.tight_layout()
detection_suffix = "_spatial" if args.spatial_detection else "_frame"
plt.savefig(os.path.join(args.output_dir, f'anomaly_scores_video_{args.video_index}{detection_suffix}.png'), dpi=150)
plt.show()

# บันทึกผลลัพธ์
print(f"Anomaly threshold: {threshold:.4f}")
print(f"Anomaly frames: {anomaly_frames}")
print(f"Total anomaly frames: {len(anomaly_frames)} out of {len(frames)}")

# สร้างวิดีโอผลลัพธ์
print("Creating output video...")
output_suffix = "_spatial" if args.spatial_detection else "_frame"
create_video_from_frames(
    processed_frames, 
    os.path.join(args.output_dir, f'anomaly_detection_video_{args.video_index}{output_suffix}.mp4'),
    fps=10
)

print(f"Results saved to {args.output_dir}/") 