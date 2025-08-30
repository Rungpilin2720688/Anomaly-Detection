
import cv2
import numpy as np
import torch
import sys
import os

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from improved_anomaly_detector import ImprovedAnomalyDetector

def avenue_demo():
    """
    Demo สำหรับ Avenue dataset
    """
    print("Avenue Dataset Demo")
    print("=" * 30)
    
    # Check if model exists
    model_path = 'autoencoder_ucsd.pth'
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        print("Please train the model first using: python3 src/train.py")
        return
    
    # Initialize detector
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    detector = ImprovedAnomalyDetector(model_path, device)
    
    # Test video path
    test_video = "data/avenue/test/01/frame_000000.jpg"
    
    if not os.path.exists(test_video):
        print(f"Test video not found: {test_video}")
        print("Please prepare Avenue dataset first")
        return
    
    print("Testing on Avenue dataset...")
    
    # Process test frames
    test_dir = "data/avenue/test"
    for video_dir in os.listdir(test_dir):
        video_path = os.path.join(test_dir, video_dir)
        if os.path.isdir(video_path):
            print(f"Processing {video_dir}...")
            
            frames = sorted([f for f in os.listdir(video_path) if f.endswith('.jpg')])
            
            for i, frame_file in enumerate(frames[:100]):  # Process first 100 frames
                frame_path = os.path.join(video_path, frame_file)
                frame = cv2.imread(frame_path)
                
                if frame is None:
                    continue
                
                # Resize frame
                frame_resized = cv2.resize(frame, (128, 128))
                
                # Detect anomalies
                result = detector.detect_anomalies(frame_resized, method='adaptive', sensitivity=1.5)
                
                if result['is_anomaly']:
                    print(f"Anomaly detected in {video_dir}/{frame_file} (Error: {result['frame_error']:.4f})")
                    
                    # Save anomaly frame
                    output_path = f"avenue_anomaly_{video_dir}_{frame_file}"
                    cv2.imwrite(output_path, frame)
                    print(f"Saved: {output_path}")

if __name__ == "__main__":
    avenue_demo()
