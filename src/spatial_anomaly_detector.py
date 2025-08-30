import torch
import torch.nn as nn
import numpy as np
import cv2
from model import ConvAutoencoder

class SpatialAnomalyDetector:
    def __init__(self, model, device='cpu'):
        """
        ตรวจจับ anomaly ในระดับ spatial (pixel/region)
        รับโมเดลที่โหลดมาแล้ว (object)
        """
        self.device = device
        self.model = model
        self.model.eval()
    
    def detect_spatial_anomalies(self, frame, threshold_percentile=95):
        """
        ตรวจจับ anomaly ในระดับ pixel และสร้าง heatmap
        :param frame: input frame (H, W, C)
        :param threshold_percentile: percentile สำหรับ threshold
        :return: anomaly_heatmap, bounding_boxes
        """
        # Preprocess frame
        frame_processed = frame.astype(np.float32) / 255.0
        frame_tensor = torch.tensor(frame_processed).unsqueeze(0)  # Add batch dimension
        frame_tensor = frame_tensor.permute(0, 3, 1, 2).to(self.device)  # (1, C, H, W)
        
        with torch.no_grad():
            # Get reconstruction
            reconstructed = self.model(frame_tensor)
            
            # Calculate pixel-wise reconstruction error
            error_map = ((frame_tensor - reconstructed) ** 2).squeeze(0)  # (C, H, W)
            error_map = error_map.mean(dim=0).cpu().numpy()  # (H, W)
            
            # Normalize error map
            error_map = (error_map - error_map.min()) / (error_map.max() - error_map.min() + 1e-8)
            
            # Create heatmap
            heatmap = cv2.applyColorMap((error_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
            
            # Find anomalous regions
            threshold = np.percentile(error_map, threshold_percentile)
            anomaly_mask = error_map > threshold
            
            # Find bounding boxes for anomalous regions
            bounding_boxes = self._find_bounding_boxes(anomaly_mask)
            
            return error_map, heatmap, bounding_boxes
    
    def _find_bounding_boxes(self, anomaly_mask, min_area=50):
        """
        หา bounding boxes จาก anomaly mask
        """
        # Convert to uint8 for contour detection
        mask_uint8 = (anomaly_mask * 255).astype(np.uint8)
        
        # Find contours
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        bounding_boxes = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:  # Filter small regions
                x, y, w, h = cv2.boundingRect(contour)
                bounding_boxes.append((x, y, w, h))
        
        return bounding_boxes
    
    def draw_anomaly_regions(self, frame, bounding_boxes, error_map, heatmap):
        """
        วาดกรอบและ heatmap บนเฟรม
        """
        result_frame = frame.copy()
        
        # Overlay heatmap with transparency
        heatmap_resized = cv2.resize(heatmap, (frame.shape[1], frame.shape[0]))
        alpha = 0.3
        result_frame = cv2.addWeighted(result_frame, 1-alpha, heatmap_resized, alpha, 0)
        
        # Draw bounding boxes
        for (x, y, w, h) in bounding_boxes:
            # Calculate average error in this region
            region_error = np.mean(error_map[y:y+h, x:x+w])
            
            # Color based on error intensity
            if region_error > 0.8:
                color = (0, 0, 255)  # Red for high anomaly
                thickness = 3
            elif region_error > 0.6:
                color = (0, 165, 255)  # Orange for medium anomaly
                thickness = 2
            else:
                color = (0, 255, 255)  # Yellow for low anomaly
                thickness = 1
            
            # Draw rectangle
            cv2.rectangle(result_frame, (x, y), (x+w, y+h), color, thickness)
            
            # Add text
            text = f"Anomaly: {region_error:.2f}"
            cv2.putText(result_frame, text, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return result_frame 