import cv2
import numpy as np
import torch
import sys
import os
import argparse

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from improved_anomaly_detector import ImprovedAnomalyDetector

def test_video_anomaly_detection(video_path, model_path, output_path=None, sensitivity=1.5):
    """
    ทดสอบ anomaly detection กับวิดีโอ
    """
    print(f"Testing anomaly detection on: {video_path}")
    
    # Check if files exist
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        return
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print("Please train the model first using: python3 src/train.py")
        return
    
    # Initialize detector
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    try:
        detector = ImprovedAnomalyDetector(model_path, device)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video properties:")
    print(f"- FPS: {fps}")
    print(f"- Resolution: {width}x{height}")
    print(f"- Total frames: {total_frames}")
    print(f"- Duration: {total_frames/fps:.1f} seconds")
    
    # Setup output video if specified
    output_writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        output_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"Output video will be saved to: {output_path}")
    
    # Create window
    cv2.namedWindow('Video Anomaly Detection', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Video Anomaly Detection', 800, 600)
    
    print("\nControls:")
    print("- Press 'q' to quit")
    print("- Press 's' to save current frame")
    print("- Press 'p' to pause/resume")
    print("- Press '1-9' to adjust sensitivity")
    print("- Press 'r' to reset anomaly counter")
    
    frame_count = 0
    anomaly_frames = []
    sensitivity = sensitivity
    paused = False
    
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break
        
        # Create a copy for display
        display_frame = frame.copy()
        
        # Resize frame for model
        frame_resized = cv2.resize(frame, (128, 128))
        
        # Detect anomalies
        try:
            detection_result = detector.detect_anomalies(
                frame_resized, 
                method='adaptive', 
                sensitivity=sensitivity
            )
        except Exception as e:
            print(f"Detection error: {e}")
            continue
        
        # Draw results
        if detection_result['is_anomaly']:
            # Red border for anomaly
            cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1]-1, display_frame.shape[0]-1), (0, 0, 255), 3)
            
            # Anomaly text
            cv2.putText(display_frame, "ANOMALY DETECTED!", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Add timestamp
            timestamp = frame_count / fps
            cv2.putText(display_frame, f"Time: {timestamp:.1f}s", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            anomaly_frames.append(frame_count)
        else:
            # Green border for normal
            cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1]-1, display_frame.shape[0]-1), (0, 255, 0), 2)
            cv2.putText(display_frame, "NORMAL", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Add frame info
        info_y = display_frame.shape[0] - 20
        cv2.putText(display_frame, f"Frame: {frame_count}/{total_frames}", (10, info_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add error score
        error_y = info_y - 30
        cv2.putText(display_frame, f"Error: {detection_result['frame_error']:.4f}", (10, error_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add sensitivity info
        sensitivity_y = error_y - 30
        cv2.putText(display_frame, f"Sensitivity: {sensitivity}", (10, sensitivity_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add anomaly count
        anomaly_y = sensitivity_y - 30
        cv2.putText(display_frame, f"Anomalies: {len(anomaly_frames)}", (10, anomaly_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add anomaly percentage
        if frame_count > 0:
            anomaly_percent = len(anomaly_frames) / frame_count * 100
            percent_y = anomaly_y - 30
            cv2.putText(display_frame, f"Anomaly %: {anomaly_percent:.1f}%", (10, percent_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add pause indicator
        if paused:
            cv2.putText(display_frame, "PAUSED", (width//2 - 50, height//2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        # Show frame
        cv2.imshow('Video Anomaly Detection', display_frame)
        
        # Write to output video if specified
        if output_writer:
            output_writer.write(display_frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save current frame
            filename = f'anomaly_frame_{frame_count:06d}.jpg'
            cv2.imwrite(filename, display_frame)
            print(f"Saved: {filename}")
        elif key == ord('p'):
            # Pause/resume
            paused = not paused
            print(f"Video {'paused' if paused else 'resumed'}")
        elif key == ord('r'):
            # Reset anomaly counter
            anomaly_frames = []
            print("Anomaly counter reset")
        elif key in [ord(str(i)) for i in range(1, 10)]:
            # Adjust sensitivity (1-9)
            sensitivity = key - ord('0')
            print(f"Sensitivity set to: {sensitivity}")
        
        if not paused:
            frame_count += 1
    
    cap.release()
    if output_writer:
        output_writer.release()
    cv2.destroyAllWindows()
    
    # Print summary
    print("\n" + "=" * 50)
    print("DETECTION SUMMARY")
    print("=" * 50)
    print(f"Video: {video_path}")
    print(f"Total frames processed: {frame_count}")
    print(f"Anomaly frames detected: {len(anomaly_frames)}")
    if frame_count > 0:
        print(f"Anomaly percentage: {len(anomaly_frames)/frame_count*100:.1f}%")
    print(f"Final sensitivity: {sensitivity}")
    
    if anomaly_frames:
        print(f"Anomaly detected at frames: {anomaly_frames[:10]}{'...' if len(anomaly_frames) > 10 else ''}")
        print(f"Anomaly timestamps: {[f'{f/fps:.1f}s' for f in anomaly_frames[:10]]}{'...' if len(anomaly_frames) > 10 else ''}")

def main():
    parser = argparse.ArgumentParser(description='Test anomaly detection on video')
    parser.add_argument('--video', type=str, required=True, help='Input video path')
    parser.add_argument('--model', type=str, default='autoencoder_ucsd.pth', help='Model path')
    parser.add_argument('--output', type=str, default=None, help='Output video path')
    parser.add_argument('--sensitivity', type=float, default=1.5, help='Detection sensitivity')
    
    args = parser.parse_args()
    
    print("Video Anomaly Detection Test")
    print("=" * 30)
    
    test_video_anomaly_detection(
        video_path=args.video,
        model_path=args.model,
        output_path=args.output,
        sensitivity=args.sensitivity
    )

if __name__ == "__main__":
    main() 