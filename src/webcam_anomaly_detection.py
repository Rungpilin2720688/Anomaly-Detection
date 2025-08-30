import cv2
import numpy as np
import torch
import sys
import os

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from improved_anomaly_detector import ImprovedAnomalyDetector

def webcam_anomaly_detection():
    """
    Real-time anomaly detection จาก webcam
    """
    print("Initializing webcam anomaly detection...")
    
    # Check if model exists
    model_path = 'autoencoder_ucsd.pth'
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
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
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Cannot open webcam")
        return
    
    # Set webcam properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("\nWebcam anomaly detection started!")
    print("Controls:")
    print("- Press 'q' to quit")
    print("- Press 's' to save current frame")
    print("- Press 'r' to reset anomaly counter")
    print("- Press 't' to toggle threshold display")
    print("- Press '1-9' to adjust sensitivity (1=low, 9=high)")
    
    frame_count = 0
    anomaly_frames = []
    sensitivity = 1.5
    show_threshold = False
    
    # Create window
    cv2.namedWindow('Real-time Anomaly Detection', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Real-time Anomaly Detection', 800, 600)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame")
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
            cv2.putText(display_frame, f"Time: {frame_count/30:.1f}s", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            anomaly_frames.append(frame_count)
        else:
            # Green border for normal
            cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1]-1, display_frame.shape[0]-1), (0, 255, 0), 2)
            cv2.putText(display_frame, "NORMAL", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Add frame info
        info_y = display_frame.shape[0] - 20
        cv2.putText(display_frame, f"Frame: {frame_count}", (10, info_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add error score
        error_y = info_y - 30
        cv2.putText(display_frame, f"Error: {detection_result['frame_error']:.4f}", (10, error_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add threshold info
        if show_threshold:
            threshold_y = error_y - 30
            cv2.putText(display_frame, f"Threshold: {detection_result.get('threshold', 'N/A')}", (10, threshold_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add sensitivity info
        sensitivity_y = error_y - 60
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
        
        # Show frame
        cv2.imshow('Real-time Anomaly Detection', display_frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save anomaly frame
            filename = f'anomaly_frame_{frame_count}.jpg'
            cv2.imwrite(filename, display_frame)
            print(f"Saved anomaly frame: {filename}")
        elif key == ord('r'):
            # Reset anomaly counter
            anomaly_frames = []
            print("Anomaly counter reset")
        elif key == ord('t'):
            # Toggle threshold display
            show_threshold = not show_threshold
            print(f"Threshold display: {'ON' if show_threshold else 'OFF'}")
        elif key in [ord(str(i)) for i in range(1, 10)]:
            # Adjust sensitivity (1-9)
            sensitivity = key - ord('0')  # Convert char to int
            print(f"Sensitivity set to: {sensitivity}")
        
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Print summary
    print("\n" + "=" * 50)
    print("DETECTION SUMMARY")
    print("=" * 50)
    print(f"Total frames processed: {frame_count}")
    print(f"Anomaly frames detected: {len(anomaly_frames)}")
    if frame_count > 0:
        print(f"Anomaly percentage: {len(anomaly_frames)/frame_count*100:.1f}%")
    print(f"Final sensitivity: {sensitivity}")
    
    if anomaly_frames:
        print(f"Anomaly detected at frames: {anomaly_frames[:10]}{'...' if len(anomaly_frames) > 10 else ''}")

def test_webcam():
    """
    ทดสอบการเชื่อมต่อ webcam
    """
    print("Testing webcam connection...")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open webcam")
        return False
    
    ret, frame = cap.read()
    if not ret:
        print("❌ Cannot read frame from webcam")
        cap.release()
        return False
    
    print("✅ Webcam is working!")
    print(f"Frame size: {frame.shape}")
    
    cap.release()
    return True

if __name__ == "__main__":
    print("Webcam Anomaly Detection")
    print("=" * 30)
    
    # Test webcam first
    if not test_webcam():
        print("Please check your webcam connection and try again.")
        sys.exit(1)
    
    # Start detection
    webcam_anomaly_detection() 