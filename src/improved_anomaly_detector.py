import torch
import torch.nn as nn
import numpy as np
import cv2
from model import ConvAutoencoder

class ImprovedAnomalyDetector:
    def __init__(self, model_path, device='cpu'):
        """
        Improved anomaly detector ที่ใช้เทคนิคที่ดีกว่า
        """
        self.device = device
        self.model = ConvAutoencoder().to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.eval()
        
        # เก็บ statistics ของ normal frames สำหรับเปรียบเทียบ
        self.normal_stats = None
    
    def compute_normal_statistics(self, normal_frames, percentile=90):
        """
        คำนวณ statistics ของ normal frames
        """
        print("Computing normal statistics...")
        errors = []
        
        for frame in normal_frames:
            frame_processed = frame.astype(np.float32) / 255.0
            frame_tensor = torch.tensor(frame_processed).unsqueeze(0)
            frame_tensor = frame_tensor.permute(0, 3, 1, 2).to(self.device)
            
            with torch.no_grad():
                reconstructed = self.model(frame_tensor)
                error = ((frame_tensor - reconstructed) ** 2).mean().cpu().numpy()
                errors.append(error)
        
        errors = np.array(errors)
        self.normal_stats = {
            'mean': np.mean(errors),
            'std': np.std(errors),
            'percentile_90': np.percentile(errors, percentile),
            'percentile_95': np.percentile(errors, 95),
            'percentile_99': np.percentile(errors, 99)
        }
        
        print(f"Normal stats - Mean: {self.normal_stats['mean']:.4f}, "
              f"Std: {self.normal_stats['std']:.4f}, "
              f"95th percentile: {self.normal_stats['percentile_95']:.4f}")
    
    def detect_anomalies(self, frame, method='adaptive', sensitivity=1.0):
        """
        ตรวจจับ anomaly ด้วยวิธีต่างๆ
        :param method: 'adaptive', 'percentile', 'zscore'
        :param sensitivity: 1.0 = normal, 2.0 = more sensitive
        """
        frame_processed = frame.astype(np.float32) / 255.0
        frame_tensor = torch.tensor(frame_processed).unsqueeze(0)
        frame_tensor = frame_tensor.permute(0, 3, 1, 2).to(self.device)
        
        with torch.no_grad():
            reconstructed = self.model(frame_tensor)
            
            # Pixel-wise error map
            error_map = ((frame_tensor - reconstructed) ** 2).squeeze(0)
            error_map = error_map.mean(dim=0).cpu().numpy()
            
            # Frame-level error
            frame_error = np.mean(error_map)
            
            # Determine threshold based on method
            if method == 'adaptive' and self.normal_stats is not None:
                # Adaptive threshold based on normal statistics
                threshold = self.normal_stats['percentile_95'] * sensitivity
                is_anomaly = frame_error > threshold
                confidence = min(1.0, frame_error / threshold)
                
            elif method == 'zscore' and self.normal_stats is not None:
                # Z-score based detection
                z_score = (frame_error - self.normal_stats['mean']) / self.normal_stats['std']
                threshold = 2.0 * sensitivity  # 2 standard deviations
                is_anomaly = abs(z_score) > threshold
                confidence = min(1.0, abs(z_score) / threshold)
                
            else:
                # Simple percentile method
                threshold = np.percentile(error_map, 98)  # 98th percentile
                is_anomaly = frame_error > threshold
                confidence = min(1.0, frame_error / threshold)
            
            return {
                'error_map': error_map,
                'frame_error': frame_error,
                'is_anomaly': is_anomaly,
                'confidence': confidence,
                'threshold': threshold,
                'reconstructed': reconstructed.cpu().numpy().squeeze(0).transpose(1, 2, 0)
            }
    
    def find_anomaly_regions(self, error_map, min_area=100, threshold_percentile=95):
        """
        หาบริเวณที่มี anomaly ในระดับ pixel
        """
        # Normalize error map
        error_normalized = (error_map - error_map.min()) / (error_map.max() - error_map.min() + 1e-8)
        
        # Create heatmap
        heatmap = cv2.applyColorMap((error_normalized * 255).astype(np.uint8), cv2.COLORMAP_JET)
        
        # Find regions above threshold
        threshold = np.percentile(error_map, threshold_percentile)
        anomaly_mask = error_map > threshold
        
        # Morphological operations to clean up noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        anomaly_mask = cv2.morphologyEx(anomaly_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        anomaly_mask = cv2.morphologyEx(anomaly_mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(anomaly_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        bounding_boxes = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                x, y, w, h = cv2.boundingRect(contour)
                # Calculate average error in this region
                region_error = np.mean(error_map[y:y+h, x:x+w])
                bounding_boxes.append((x, y, w, h, region_error))
        
        return bounding_boxes, heatmap, error_normalized
    
    def draw_results(self, frame, detection_result, bounding_boxes, heatmap):
        """
        วาดผลลัพธ์การตรวจจับ
        """
        result_frame = frame.copy()
        
        # Overlay heatmap
        heatmap_resized = cv2.resize(heatmap, (frame.shape[1], frame.shape[0]))
        alpha = 0.4
        result_frame = cv2.addWeighted(result_frame, 1-alpha, heatmap_resized, alpha, 0)
        
        # Draw bounding boxes
        for (x, y, w, h, region_error) in bounding_boxes:
            # Color based on error intensity
            if region_error > 0.8:
                color = (0, 0, 255)  # Red
                thickness = 3
            elif region_error > 0.6:
                color = (0, 165, 255)  # Orange
                thickness = 2
            else:
                color = (0, 255, 255)  # Yellow
                thickness = 1
            
            cv2.rectangle(result_frame, (x, y), (x+w, y+h), color, thickness)
            
            # Add text
            text = f"Error: {region_error:.3f}"
            cv2.putText(result_frame, text, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Add frame info
        info_text = f"Frame Error: {detection_result['frame_error']:.4f}"
        cv2.putText(result_frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if detection_result['is_anomaly']:
            cv2.putText(result_frame, "ANOMALY DETECTED!", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(result_frame, f"Confidence: {detection_result['confidence']:.2f}", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(result_frame, "Normal", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        return result_frame 