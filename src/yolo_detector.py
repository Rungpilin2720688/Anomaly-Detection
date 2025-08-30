from ultralytics import YOLO
import cv2
import numpy as np

class YOLODetector:
    def __init__(self, model_name='yolov8n.pt', device='cpu'):
        self.model = YOLO(model_name)
        self.device = device
        self.model.to(device)
        self.class_names = self.model.model.names if hasattr(self.model.model, 'names') else self.model.names

    def detect(self, frame, conf=0.4, classes=None):
        results = self.model.predict(frame, conf=conf, verbose=False, device=self.device)
        detections = []
        for r in results:
            for box, score, cls in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                class_id = int(cls)
                class_name = self.class_names[class_id]
                if (classes is None) or (class_name in classes):
                    x1, y1, x2, y2 = map(int, box)
                    detections.append({
                        'bbox': (x1, y1, x2-x1, y2-y1),
                        'conf': float(score),
                        'class_id': class_id,
                        'class_name': class_name
                    })
        return detections

    def draw_detections(self, frame, detections, alarm_classes=None):
        result = frame.copy()
        for det in detections:
            x, y, w, h = det['bbox']
            class_name = det['class_name']
            conf = det['conf']
            is_alarm = alarm_classes and class_name in alarm_classes
            # สีกรอบ
            color = (0,0,255) if is_alarm else (0,200,0)
            # วาดกรอบ (บางลง)
            cv2.rectangle(result, (x, y), (x+w, y+h), color, 1)
            # ข้อความ ALARM! (ถ้า anomaly)
            if is_alarm:
                self._draw_text_with_outline(result, 'ALARM!', (x+2, max(y-10, 20)), font_scale=0.8, color=(0,0,255))
            # label class (ด้านล่าง)
            label = f"{class_name} {conf:.2f}"
            if len(label) > 20:
                label = label[:17] + '...'
            self._draw_text_with_outline(result, label, (x+2, y+h+18), font_scale=0.6, color=color)
        return result

    def _draw_text_with_outline(self, img, text, pos, font_scale=0.7, color=(255,255,255), outline_color=(0,0,0), thickness=1):
        font = cv2.FONT_HERSHEY_SIMPLEX
        x, y = pos
        # ขอบดำรอบตัวอักษร
        cv2.putText(img, text, (x, y), font, font_scale, outline_color, thickness+2, cv2.LINE_AA)
        # ตัวอักษรจริง
        cv2.putText(img, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA) 