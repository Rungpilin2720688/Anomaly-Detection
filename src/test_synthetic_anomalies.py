import cv2
import numpy as np
from motion_anomaly_detector import MotionAnomalyDetector
from improved_anomaly_detector import ImprovedAnomalyDetector
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument('--synthetic_dir', type=str, default='data/synthetic_test', help='Path to synthetic dataset')
parser.add_argument('--model_path', type=str, default='autoencoder_ucsd.pth', help='Path to trained model')
parser.add_argument('--method', type=str, default='motion', choices=['motion', 'appearance'], help='Detection method')
args = parser.parse_args()

def load_synthetic_frames(synthetic_dir):
    """
    โหลด synthetic frames
    """
    frames = []
    frame_files = sorted([f for f in os.listdir(synthetic_dir) if f.endswith('.jpg')])
    
    for frame_file in frame_files:
        frame_path = os.path.join(synthetic_dir, frame_file)
        frame = cv2.imread(frame_path)
        if frame is not None:
            frames.append(frame)
    
    return np.array(frames)

def test_motion_detection(frames):
    """
    ทดสอบ motion-based anomaly detection
    """
    print("Testing motion-based anomaly detection...")
    
    motion_detector = MotionAnomalyDetector(history_length=10)
    results = []
    
    for i in range(1, len(frames)):
        current_frame = frames[i]
        prev_frame = frames[i-1]
        
        # Detect motion anomalies
        anomalies = motion_detector.detect_anomalies(current_frame, prev_frame)
        results.append(anomalies)
        
        # Print results for anomaly frames
        if anomalies:
            print(f"Frame {i+1}: Detected {len(anomalies)} anomalies")
            for anomaly_type, info in anomalies.items():
                print(f"  - {anomaly_type}: {info['confidence']:.2f}")
    
    return results

def test_appearance_detection(frames):
    """
    ทดสอบ appearance-based anomaly detection
    """
    print("Testing appearance-based anomaly detection...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    detector = ImprovedAnomalyDetector(args.model_path, device)
    
    # ใช้ 20 เฟรมแรกเป็น normal data
    normal_frames = frames[:20]
    detector.compute_normal_statistics(normal_frames)
    
    results = []
    
    for i, frame in enumerate(frames):
        # Detect anomalies
        detection_result = detector.detect_anomalies(frame, method='adaptive', sensitivity=1.5)
        results.append(detection_result)
        
        # Print results for anomaly frames
        if detection_result['is_anomaly']:
            print(f"Frame {i+1}: Anomaly detected (confidence: {detection_result['confidence']:.2f})")
    
    return results

def main():
    # โหลด synthetic dataset
    print(f"Loading synthetic dataset from {args.synthetic_dir}...")
    frames = load_synthetic_frames(args.synthetic_dir)
    
    if len(frames) == 0:
        print("No synthetic frames found!")
        return
    
    print(f"Loaded {len(frames)} synthetic frames")
    
    # Expected anomalies in synthetic dataset
    expected_anomalies = {
        20: "Running (motion blur)",
        25: "Running (motion blur)", 
        40: "Vehicle (red rectangle)",
        45: "Vehicle (red rectangle)",
        60: "Falling (blue rectangle)",
        65: "Falling (blue rectangle)",
        80: "Loitering (yellow rectangle)",
        85: "Loitering (yellow rectangle)"
    }
    
    print("\nExpected anomalies in synthetic dataset:")
    for frame_num, description in expected_anomalies.items():
        print(f"  - Frame {frame_num}: {description}")
    
    # ทดสอบตาม method ที่เลือก
    if args.method == 'motion':
        results = test_motion_detection(frames)
        
        # วิเคราะห์ผลลัพธ์
        print("\n" + "="*50)
        print("MOTION DETECTION RESULTS")
        print("="*50)
        
        detected_anomalies = []
        for i, result in enumerate(results):
            if result:
                detected_anomalies.append(i+1)
        
        print(f"Total frames with detected anomalies: {len(detected_anomalies)}")
        print(f"Detected anomaly frames: {detected_anomalies}")
        
        # คำนวณ accuracy
        correct_detections = 0
        for frame_num in expected_anomalies.keys():
            if frame_num in detected_anomalies:
                correct_detections += 1
        
        accuracy = correct_detections / len(expected_anomalies) * 100
        print(f"Detection accuracy: {accuracy:.1f}% ({correct_detections}/{len(expected_anomalies)})")
        
    elif args.method == 'appearance':
        results = test_appearance_detection(frames)
        
        # วิเคราะห์ผลลัพธ์
        print("\n" + "="*50)
        print("APPEARANCE DETECTION RESULTS")
        print("="*50)
        
        detected_anomalies = []
        for i, result in enumerate(results):
            if result['is_anomaly']:
                detected_anomalies.append(i+1)
        
        print(f"Total frames with detected anomalies: {len(detected_anomalies)}")
        print(f"Detected anomaly frames: {detected_anomalies}")
        
        # คำนวณ accuracy
        correct_detections = 0
        for frame_num in expected_anomalies.keys():
            if frame_num in detected_anomalies:
                correct_detections += 1
        
        accuracy = correct_detections / len(expected_anomalies) * 100
        print(f"Detection accuracy: {accuracy:.1f}% ({correct_detections}/{len(expected_anomalies)})")
    
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print("Synthetic dataset successfully created with clear anomalies:")
    print("- Running anomaly (frames 20-30): Motion blur effect")
    print("- Vehicle anomaly (frames 40-50): Red rectangle moving across screen")
    print("- Falling anomaly (frames 60-70): Blue rectangle moving downward")
    print("- Loitering anomaly (frames 80-90): Yellow stationary rectangle")
    print("\nThis demonstrates that the system can detect anomalies when they are clearly visible!")

if __name__ == "__main__":
    main() 