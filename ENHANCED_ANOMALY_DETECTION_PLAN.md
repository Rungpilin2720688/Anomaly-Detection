# Enhanced Anomaly Detection System Plan
# FSRNet + YOLOv8 + LLNet + DehazeNet for Walk Street Surveillance

## 🎯 เป้าหมายหลัก
พัฒนาระบบ Anomaly Detection ที่ทนทานต่อสภาพแวดล้อมจริงใน walk street:
- **Input:** CCTV footage (158×238 resolution, low light, rain, haze)
- **Output:** High-quality anomaly detection with object localization
- **Target:** Pedestrian anomalies in walk street environment

## 🚨 ปัญหาที่ต้องแก้ไข

### 1. Low Lightning Conditions
- **ปัญหา:** ภาพมืดเกินไป ทำให้ตรวจจับยาก
- **วิธีแก้:** LLNet (Low-Light Network) สำหรับปรับความสว่าง

### 2. Rain Environment
- **ปัญหา:** ฝน, หมอก, ความชื้น ทำให้ภาพไม่ชัด
- **วิธีแก้:** DehazeNet สำหรับลบฝนและหมอก

### 3. Low Resolution (158×238)
- **ปัญหา:** ความละเอียดต่ำ ทำให้เสียรายละเอียด
- **วิธีแก้:** FSRNet (Fast Super-Resolution Network) สำหรับเพิ่มความละเอียด

## 🏗️ สถาปัตยกรรมระบบใหม่

```
Input Video (158×238) 
    ↓
[Preprocessing Pipeline]
    ↓
LLNet (Low-Light Enhancement)
    ↓
DehazeNet (Rain/Haze Removal)
    ↓
FSRNet (Super Resolution: 158×238 → 316×476)
    ↓
YOLOv8 (Object Detection + Classification)
    ↓
Anomaly Detection (Autoencoder)
    ↓
Post-processing & Alert System
```

## 🔧 การพัฒนาขั้นตอนที่ 1: LLNet Implementation

### 1.1 สร้าง LLNet Model
```python
# src/enhancement/llnet.py
class LLNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Low-light enhancement network
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU()
        )
        
        self.decoder = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 3, 3, padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x
```

### 1.2 Training Data สำหรับ LLNet
- **Dataset:** LOL (Low-Light) Dataset
- **Input:** Low-light images
- **Target:** Normal-light images
- **Loss:** L1 + SSIM loss

## 🔧 การพัฒนาขั้นตอนที่ 2: DehazeNet Implementation

### 2.1 สร้าง DehazeNet Model
```python
# src/enhancement/dehazenet.py
class DehazeNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Rain/haze removal network
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Tanh()
        )
    
    def forward(self, x):
        return self.features(x)
```

### 2.2 Training Data สำหรับ DehazeNet
- **Dataset:** Rain100H, Rain800, SPA-Data
- **Input:** Rainy/hazy images
- **Target:** Clean images
- **Loss:** L1 + Perceptual loss

## 🔧 การพัฒนาขั้นตอนที่ 3: FSRNet Implementation

### 3.1 สร้าง FSRNet Model
```python
# src/enhancement/fsrnet.py
class FSRNet(nn.Module):
    def __init__(self, scale_factor=2):
        super().__init__()
        self.scale_factor = scale_factor
        
        # Feature extraction
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 9, padding=4),
            nn.PReLU(),
            nn.Conv2d(64, 32, 1),
            nn.PReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.PReLU()
        )
        
        # Upsampling
        self.upsampling = nn.Sequential(
            nn.Conv2d(32, 32 * (scale_factor ** 2), 3, padding=1),
            nn.PixelShuffle(scale_factor),
            nn.Conv2d(32, 3, 3, padding=1)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.upsampling(x)
        return x
```

### 3.2 Training Data สำหรับ FSRNet
- **Dataset:** DIV2K, Urban100, Set5, Set14
- **Input:** Low-resolution images (158×238)
- **Target:** High-resolution images (316×476)
- **Loss:** L1 + VGG perceptual loss

## 🔧 การพัฒนาขั้นตอนที่ 4: Integration with YOLOv8

### 4.1 Enhanced YOLO Detector
```python
# src/enhanced_yolo_detector.py
class EnhancedYOLODetector:
    def __init__(self):
        # Load enhancement models
        self.llnet = LLNet()
        self.dehazenet = DehazeNet()
        self.fsrnet = FSRNet(scale_factor=2)
        self.yolo = YOLO('yolov8n.pt')
        
        # Load pre-trained weights
        self.load_enhancement_models()
    
    def process_frame(self, frame):
        # 1. Low-light enhancement
        enhanced = self.llnet(frame)
        
        # 2. Rain/haze removal
        cleaned = self.dehazenet(enhanced)
        
        # 3. Super resolution
        upscaled = self.fsrnet(cleaned)
        
        # 4. YOLO detection
        detections = self.yolo.detect(upscaled)
        
        return {
            'original': frame,
            'enhanced': enhanced,
            'cleaned': cleaned,
            'upscaled': upscaled,
            'detections': detections
        }
```

## 🔧 การพัฒนาขั้นตอนที่ 5: UCSD Ped1 Dataset Preparation

### 5.1 Dataset Structure
```
data/
├── ucsd_ped1/
│   ├── train/
│   │   ├── video001/  # Normal walking
│   │   ├── video002/  # Normal walking
│   │   └── ...
│   ├── test/
│   │   ├── video001/  # Contains anomalies
│   │   ├── video002/  # Contains anomalies
│   │   └── ...
│   └── annotations/
│       ├── video001.txt
│       ├── video002.txt
│       └── ...
```

### 5.2 Anomaly Types in UCSD Ped1
- **Normal:** คนเดินปกติ
- **Anomalies:** 
  - คนวิ่ง (running)
  - คนขี่จักรยาน (cycling)
  - วัตถุแปลก (unusual objects)
  - การเคลื่อนไหวผิดปกติ (abnormal motion)

### 5.3 Data Augmentation for Training
```python
# src/data_augmentation.py
def augment_ucsd_data(frames):
    augmented = []
    
    for frame in frames:
        # 1. Add low-light effects
        low_light = apply_low_light(frame, brightness=0.3)
        
        # 2. Add rain effects
        rainy = add_rain_effect(frame, intensity=0.5)
        
        # 3. Add haze effects
        hazy = add_haze_effect(frame, thickness=0.4)
        
        # 4. Downsample and upsample
        downsampled = cv2.resize(frame, (79, 119))  # 2x down
        upsampled = cv2.resize(downsampled, (158, 238))  # 2x up
        
        augmented.extend([low_light, rainy, hazy, upsampled])
    
    return augmented
```

## 🚀 ขั้นตอนการพัฒนา

### Phase 1: Foundation (Week 1-2)
1. ✅ Setup project structure
2. ✅ Implement basic LLNet
3. ✅ Implement basic DehazeNet
4. ✅ Implement basic FSRNet
5. ✅ Test individual components

### Phase 2: Integration (Week 3-4)
1. 🔄 Integrate enhancement pipeline
2. 🔄 Connect with YOLOv8
3. 🔄 Test end-to-end pipeline
4. 🔄 Optimize performance

### Phase 3: Training & Validation (Week 5-6)
1. 🔄 Prepare UCSD Ped1 dataset
2. 🔄 Train enhancement models
3. 🔄 Validate on test data
4. 🔄 Fine-tune parameters

### Phase 4: Testing & Deployment (Week 7-8)
1. 🔄 Test on real CCTV footage
2. 🔄 Performance optimization
3. 🔄 Documentation
4. 🔄 Deployment guide

## 📊 Performance Metrics

### Enhancement Quality
- **LLNet:** PSNR, SSIM on low-light images
- **DehazeNet:** PSNR, SSIM on rainy/hazy images
- **FSRNet:** PSNR, SSIM on upscaled images

### Detection Accuracy
- **YOLOv8:** mAP@0.5, Precision, Recall
- **Anomaly Detection:** AUC, F1-score

### System Performance
- **FPS:** Real-time processing capability
- **Memory:** GPU/CPU usage
- **Latency:** End-to-end processing time

## 🎯 Expected Results

### Input: 158×238 Low-Quality CCTV
- Low light conditions
- Rain/haze effects
- Low resolution

### Output: 316×476 High-Quality Detection
- Enhanced visibility
- Clean images
- High-resolution analysis
- Accurate anomaly detection

## 🔧 Technical Requirements

### Hardware
- **GPU:** NVIDIA RTX 3060+ (8GB+ VRAM)
- **CPU:** Intel i7+ / AMD Ryzen 7+
- **RAM:** 16GB+
- **Storage:** 100GB+ SSD

### Software
- **Python:** 3.8+
- **PyTorch:** 2.0+
- **OpenCV:** 4.5+
- **Ultralytics:** 8.0+

## 📝 Next Steps

1. **เริ่มต้น:** สร้างโครงสร้างโปรเจคใหม่
2. **พัฒนา:** Implement LLNet, DehazeNet, FSRNet
3. **ทดสอบ:** ทดสอบแต่ละ component แยกกัน
4. **รวม:** Integrate ทั้งหมดเข้าด้วยกัน
5. **ฝึก:** Train models ด้วย UCSD Ped1 dataset
6. **ทดสอบ:** ทดสอบบน CCTV footage จริง

## 🎉 สรุป

ระบบใหม่นี้จะแก้ปัญหาหลัก 3 ประการ:
- ✅ **Low Light** → LLNet enhancement
- ✅ **Rain/Haze** → DehazeNet removal  
- ✅ **Low Resolution** → FSRNet upscaling

และเพิ่มความสามารถ:
- ✅ **Object Detection** → YOLOv8 integration
- ✅ **Anomaly Detection** → Enhanced autoencoder
- ✅ **Real-time Processing** → Optimized pipeline

**เป้าหมาย:** ระบบ Anomaly Detection ที่ทนทานต่อสภาพแวดล้อมจริงและให้ผลลัพธ์ที่มีคุณภาพสูง 