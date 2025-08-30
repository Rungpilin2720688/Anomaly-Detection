import torch
import torch.nn as nn
import numpy as np
import cv2
import sys
import os
from pathlib import Path

# Add enhancement modules to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'enhancement'))

from llnet import LLNet
from dehazenet import DehazeNet
from fsrnet import FSRNet

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("Warning: Ultralytics not available. Install with: pip install ultralytics")

class EnhancedYOLODetector:
    """
    Enhanced YOLO Detector ที่รวม enhancement models ทั้งหมด:
    - LLNet: Low-light enhancement
    - DehazeNet: Rain/haze removal
    - FSRNet: Super resolution
    - YOLOv8: Object detection
    """
    
    def __init__(self, yolo_model_path='yolov8n.pt', device='cpu', enhancement_mode='full'):
        """
        Initialize Enhanced YOLO Detector
        
        Args:
            yolo_model_path: Path to YOLO model
            device: Device to run on ('cpu' or 'cuda')
            enhancement_mode: 'full', 'light_only', 'rain_only', 'sr_only', or 'none'
        """
        self.device = device
        self.enhancement_mode = enhancement_mode
        
        print(f"Initializing Enhanced YOLO Detector on {device}")
        print(f"Enhancement mode: {enhancement_mode}")
        
        # Initialize enhancement models
        self.llnet = None
        self.dehazenet = None
        self.fsrnet = None
        
        if enhancement_mode in ['full', 'light_only']:
            self.llnet = LLNet().to(device)
            print("✅ LLNet initialized")
        
        if enhancement_mode in ['full', 'rain_only']:
            self.dehazenet = DehazeNet().to(device)
            print("✅ DehazeNet initialized")
        
        if enhancement_mode in ['full', 'sr_only']:
            self.fsrnet = FSRNet(scale_factor=2).to(device)
            print("✅ FSRNet initialized")
        
        # Initialize YOLO
        if YOLO_AVAILABLE:
            try:
                self.yolo = YOLO(yolo_model_path)
                self.yolo.to(device)
                print(f"✅ YOLO model loaded: {yolo_model_path}")
            except Exception as e:
                print(f"❌ Failed to load YOLO model: {e}")
                self.yolo = None
        else:
            print("❌ YOLO not available")
            self.yolo = None
        
        # Processing statistics
        self.stats = {
            'frames_processed': 0,
            'enhancement_time': 0,
            'detection_time': 0,
            'total_time': 0
        }
        
        # Enhancement parameters
        self.enhancement_params = {
            'llnet_brightness': 1.5,
            'dehazenet_intensity': 0.5,
            'fsrnet_scale': 2
        }
    
    def load_enhancement_models(self, model_dir='models/enhancement'):
        """
        Load pre-trained enhancement models
        """
        model_dir = Path(model_dir)
        
        if not model_dir.exists():
            print(f"⚠️ Model directory not found: {model_dir}")
            return False
        
        try:
            # Load LLNet
            if self.llnet and (model_dir / 'llnet.pth').exists():
                self.llnet.load_state_dict(torch.load(model_dir / 'llnet.pth', map_location=self.device))
                print("✅ LLNet weights loaded")
            
            # Load DehazeNet
            if self.dehazenet and (model_dir / 'dehazenet.pth').exists():
                self.dehazenet.load_state_dict(torch.load(model_dir / 'dehazenet.pth', map_location=self.device))
                print("✅ DehazeNet weights loaded")
            
            # Load FSRNet
            if self.fsrnet and (model_dir / 'fsrnet.pth').exists():
                self.fsrnet.load_state_dict(torch.load(model_dir / 'fsrnet.pth', map_location=self.device))
                print("✅ FSRNet weights loaded")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading enhancement models: {e}")
            return False
    
    def process_frame(self, frame, confidence=0.4, classes=None):
        """
        Process a single frame through the enhancement pipeline
        
        Args:
            frame: Input frame (numpy array)
            confidence: YOLO detection confidence threshold
            classes: List of classes to detect (None for all)
        
        Returns:
            Dictionary containing processed results
        """
        import time
        start_time = time.time()
        
        # Store original frame
        original = frame.copy()
        current_frame = frame.copy()
        
        # Step 1: Low-light enhancement
        if self.llnet and self.enhancement_mode in ['full', 'light_only']:
            try:
                enhanced = self.llnet.enhance_image(current_frame, self.device)
                current_frame = enhanced
                print("🔆 Low-light enhancement applied")
            except Exception as e:
                print(f"⚠️ LLNet error: {e}")
        
        # Step 2: Rain/haze removal
        if self.dehazenet and self.enhancement_mode in ['full', 'rain_only']:
            try:
                cleaned = self.dehazenet.dehaze_image(current_frame, self.device)
                current_frame = cleaned
                print("🌧️ Rain/haze removal applied")
            except Exception as e:
                print(f"⚠️ DehazeNet error: {e}")
        
        # Step 3: Super resolution
        if self.fsrnet and self.enhancement_mode in ['full', 'sr_only']:
            try:
                upscaled = self.fsrnet.upsample_image(current_frame, self.device)
                current_frame = upscaled
                print("📐 Super resolution applied")
            except Exception as e:
                print(f"⚠️ FSRNet error: {e}")
        
        enhancement_time = time.time() - start_time
        
        # Step 4: YOLO detection
        detections = []
        detection_time = 0
        
        if self.yolo:
            try:
                detection_start = time.time()
                results = self.yolo.predict(current_frame, conf=confidence, verbose=False)
                detection_time = time.time() - detection_start
                
                # Process detections
                for r in results:
                    if r.boxes is not None:
                        for box, score, cls in zip(r.boxes.xyxy.cpu().numpy(), 
                                                 r.boxes.conf.cpu().numpy(), 
                                                 r.boxes.cls.cpu().numpy()):
                            class_id = int(cls)
                            class_name = self.yolo.model.names[class_id] if hasattr(self.yolo.model, 'names') else f"class_{class_id}"
                            
                            if classes is None or class_name in classes:
                                x1, y1, x2, y2 = map(int, box)
                                detections.append({
                                    'bbox': (x1, y1, x2-x1, y2-y1),
                                    'conf': float(score),
                                    'class_id': class_id,
                                    'class_name': class_name
                                })
                
                print(f"🎯 YOLO detected {len(detections)} objects")
                
            except Exception as e:
                print(f"❌ YOLO detection error: {e}")
        
        total_time = time.time() - start_time
        
        # Update statistics
        self.stats['frames_processed'] += 1
        self.stats['enhancement_time'] += enhancement_time
        self.stats['detection_time'] += detection_time
        self.stats['total_time'] += total_time
        
        return {
            'original': original,
            'enhanced': current_frame,
            'detections': detections,
            'processing_time': {
                'enhancement': enhancement_time,
                'detection': detection_time,
                'total': total_time
            },
            'frame_info': {
                'original_shape': original.shape,
                'enhanced_shape': current_frame.shape,
                'enhancement_mode': self.enhancement_mode
            }
        }
    
    def process_video(self, input_path, output_path=None, confidence=0.4, classes=None, show_progress=True):
        """
        Process a video file through the enhancement pipeline
        
        Args:
            input_path: Path to input video
            output_path: Path to output video (optional)
            confidence: YOLO confidence threshold
            classes: Classes to detect
            show_progress: Show progress bar
        """
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"❌ Cannot open video: {input_path}")
            return False
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📹 Video info: {width}x{height}, {fps} FPS, {total_frames} frames")
        
        # Setup output video
        output_video = None
        if output_path:
            # Determine output dimensions based on enhancement mode
            if self.enhancement_mode in ['full', 'sr_only']:
                out_width, out_height = width * 2, height * 2
            else:
                out_width, out_height = width, height
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_video = cv2.VideoWriter(output_path, fourcc, fps, (out_width, out_height))
            
            if not output_video.isOpened():
                print(f"❌ Cannot create output video: {output_path}")
                return False
        
        # Process frames
        frame_count = 0
        results = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            if show_progress:
                print(f"\rProcessing frame {frame_count}/{total_frames} ({frame_count/total_frames*100:.1f}%)", end="")
            
            # Process frame
            result = self.process_frame(frame, confidence, classes)
            results.append(result)
            
            # Write to output video
            if output_video:
                # Create visualization
                vis_frame = self.create_visualization(result)
                output_video.write(vis_frame)
        
        if show_progress:
            print()  # New line after progress
        
        # Cleanup
        cap.release()
        if output_video:
            output_video.release()
        
        print(f"✅ Video processing completed: {frame_count} frames")
        print(f"📊 Average processing time: {self.stats['total_time']/frame_count:.3f}s per frame")
        
        return results
    
    def create_visualization(self, result):
        """
        Create visualization of detection results
        """
        frame = result['enhanced'].copy()
        detections = result['detections']
        
        # Draw bounding boxes
        for det in detections:
            x, y, w, h = det['bbox']
            conf = det['conf']
            class_name = det['class_name']
            
            # Draw box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name}: {conf:.2f}"
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Add processing info
        info_text = f"Mode: {result['frame_info']['enhancement_mode']}"
        cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        time_text = f"Time: {result['processing_time']['total']:.3f}s"
        cv2.putText(frame, time_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame
    
    def get_statistics(self):
        """
        Get processing statistics
        """
        if self.stats['frames_processed'] == 0:
            return self.stats
        
        avg_enhancement = self.stats['enhancement_time'] / self.stats['frames_processed']
        avg_detection = self.stats['detection_time'] / self.stats['frames_processed']
        avg_total = self.stats['total_time'] / self.stats['frames_processed']
        
        return {
            **self.stats,
            'average_enhancement_time': avg_enhancement,
            'average_detection_time': avg_detection,
            'average_total_time': avg_total,
            'fps': 1.0 / avg_total if avg_total > 0 else 0
        }
    
    def set_enhancement_parameters(self, **kwargs):
        """
        Set enhancement parameters
        """
        for key, value in kwargs.items():
            if key in self.enhancement_params:
                self.enhancement_params[key] = value
                print(f"✅ Set {key} = {value}")
            else:
                print(f"⚠️ Unknown parameter: {key}")

def test_enhanced_detector():
    """
    Test function สำหรับทดสอบ Enhanced YOLO Detector
    """
    print("Testing Enhanced YOLO Detector...")
    
    # Create detector
    detector = EnhancedYOLODetector(enhancement_mode='full')
    print(f"Detector created successfully")
    
    # Test with sample image
    height, width = 158, 238
    test_image = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    
    print(f"Test image shape: {test_image.shape}")
    
    # Process frame
    result = detector.process_frame(test_image)
    
    print(f"Processing completed")
    print(f"Original shape: {result['frame_info']['original_shape']}")
    print(f"Enhanced shape: {result['frame_info']['enhanced_shape']}")
    print(f"Detections: {len(result['detections'])}")
    print(f"Total time: {result['processing_time']['total']:.3f}s")
    
    # Get statistics
    stats = detector.get_statistics()
    print(f"Statistics: {stats}")
    
    print("✅ Enhanced YOLO Detector test completed successfully!")

if __name__ == "__main__":
    test_enhanced_detector() 