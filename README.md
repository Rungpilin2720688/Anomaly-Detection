# Anomaly-Aware AI Surveillance

ระบบตรวจจับพฤติกรรมผิดปกติในวิดีโอ CCTV ด้วย Deep Learning

## 🎯 คุณสมบัติหลัก

- **🔍 Anomaly Detection:** ตรวจจับพฤติกรรมผิดปกติด้วย Autoencoder
- **🎯 Spatial Detection:** ระบุตำแหน่ง anomalies แบบ pixel-level
- **🏃 Motion Detection:** ตรวจจับการเคลื่อนไหวผิดปกติ (วิ่ง, จักรยาน, ล้ม)
- **🎬 Slow Motion:** สร้างวิดีโอ slow motion สำหรับวิเคราะห์รายละเอียด
- **📊 Real-time Analysis:** วิเคราะห์แบบ real-time พร้อม visualization
- **🔄 Multiple Datasets:** รองรับ UCSD, Avenue, และ dataset อื่นๆ

## 🚀 การติดตั้ง

```bash
# Clone repository
git clone <repository-url>
cd Anomaly-Aware

# Install dependencies
pip install -r requirements.txt

# Train model (UCSD dataset)
python3 src/train.py --dataset ucsd --epochs 20

# หรือใช้ Avenue dataset
python3 src/train.py --dataset avenue --epochs 30
```

## 🎮 การใช้งาน

### 1. ฝึกโมเดล
```bash
# ใช้ UCSD dataset
python3 src/train.py --dataset ucsd --epochs 20 --max_frames 50

# ใช้ Avenue dataset
python3 src/train.py --dataset avenue --epochs 30 --max_frames 100

# ปรับ parameters
python3 src/train.py --dataset ucsd --epochs 50 --batch_size 32 --lr 0.001
```

### 2. ทดสอบกับวิดีโอ
```bash
# ทดสอบ anomaly detection
python3 src/test_with_video.py --video your_video.mp4 --sensitivity 2.0

# บันทึกผลลัพธ์
python3 src/test_with_video.py --video your_video.mp4 --output result.mp4 --sensitivity 1.5
```

### 3. สร้าง Slow Motion Videos
```bash
# สร้าง slow motion แบบง่าย
python3 src/slow_motion_video.py --input video.mp4 --output slow.mp4 --speed 0.3

# สร้าง slow motion คุณภาพดี
python3 src/slow_motion_video.py --input video.mp4 --output slow.mp4 --speed 0.2 --method interpolation --interpolation_frames 3

# สร้างหลายไฟล์
python3 src/slow_motion_video.py --input videos/ --output slow_videos/ --speed 0.25
```

### 4. ดูผลลัพธ์
```bash
# ดูรายการวิดีโอทั้งหมด
python3 src/view_videos.py --video_type all

# ดู slow motion videos
python3 src/view_videos.py --video_type slow_comparison
python3 src/view_videos.py --video_type slow_spatial

# ปรับความเร็วการเล่น
python3 src/view_videos.py --video_type comparison --speed 0.5
```

### 5. Real-time Detection (ถ้ามี webcam)
```bash
python3 src/webcam_anomaly_detection.py
```

## 📊 Dataset Support

### UCSD Dataset (เริ่มต้น)
- เหตุการณ์: คนวิ่ง, วัตถุแปลก
- ขนาด: ~1GB
- ความยาก: ง่าย

### Avenue Dataset (แนะนำ)
- เหตุการณ์: คนวิ่ง, จักรยาน, กระเป๋า, เดินย้อนทิศทาง
- ขนาด: ~3GB
- ความยาก: ปานกลาง

### ShanghaiTech Dataset
- เหตุการณ์: คนวิ่ง, จักรยาน, กระเป๋า
- ขนาด: ~2.7GB
- ความยาก: ปานกลาง

### UCF Crime Dataset
- เหตุการณ์: ชกต่อย, ขโมย, ทำลายทรัพย์สิน, ใช้ปืน
- ขนาด: ~2.3GB
- ความยาก: ยาก

## 🎬 Slow Motion Features

### วิดีโอที่สร้างแล้ว
- `output/slow_comparison_video_0.mp4` - 3.3x slower
- `output/slow_spatial_video_0.mp4` - 4x slower
- `output/slow_interpolated_video_0.mp4` - 5x slower (คุณภาพดี)

### วิธีการสร้าง
1. **Simple Method:** เร็ว, ไฟล์เล็ก
2. **Interpolation Method:** ช้า, คุณภาพดี

### การควบคุมการเล่น
- **ESC:** ออกจากวิดีโอ
- **SPACE:** หยุด/เล่นต่อ
- **LEFT/RIGHT:** เฟรมก่อนหน้า/ถัดไป
- **UP/DOWN:** เพิ่ม/ลดความเร็ว
- **R:** รีเซ็ตความเร็ว

## 🔧 การปรับแต่ง

### Sensitivity Levels
- **1-3:** ความไวต่ำ (น้อย false positive)
- **4-6:** ความไวปานกลาง
- **7-9:** ความไวสูง (จับ anomalies ได้มาก)

### Speed Factors
- **0.1:** 10x slower (ช้ามาก)
- **0.2:** 5x slower (ช้า)
- **0.3:** 3.3x slower (ปานกลาง)
- **0.5:** 2x slower (ช้าเล็กน้อย)

## 📁 โครงสร้างไฟล์

```
Anomaly-Aware/
├── src/
│   ├── train.py                    # ฝึกโมเดล
│   ├── test_with_video.py          # ทดสอบกับวิดีโอ
│   ├── slow_motion_video.py        # สร้าง slow motion
│   ├── view_videos.py              # ดูวิดีโอ
│   ├── webcam_anomaly_detection.py # Real-time detection
│   ├── download_avenue_dataset.py  # เตรียม Avenue dataset
│   └── ...
├── output/
│   ├── slow_comparison_video_0.mp4 # Slow motion comparison
│   ├── slow_spatial_video_0.mp4    # Slow motion spatial
│   ├── comparison_video_0.mp4      # Original comparison
│   └── ...
├── data/
│   ├── frames_train/               # UCSD training data
│   ├── frames_test/                # UCSD test data
│   └── avenue/                     # Avenue dataset
├── DATASET_GUIDE.md               # คู่มือเปลี่ยน dataset
├── SLOW_MOTION_GUIDE.md           # คู่มือ slow motion
└── requirements.txt               # Dependencies
```

## 🎯 ตัวอย่างการใช้งาน

### วิเคราะห์ Anomaly Detection
```bash
# สร้าง slow motion สำหรับการวิเคราะห์
python3 src/slow_motion_video.py --input output/anomaly_detection_video_0_spatial.mp4 --output analysis_slow.mp4 --speed 0.2 --method interpolation --interpolation_frames 3

# ดูผลลัพธ์
python3 src/view_videos.py --video_type slow_spatial --speed 0.5
```

### เปลี่ยน Dataset
```bash
# เตรียม Avenue dataset
python3 src/download_avenue_dataset.py

# ฝึกโมเดลใหม่
python3 src/train.py --dataset avenue --epochs 30

# ทดสอบ
python3 src/avenue_demo.py
```

### สร้าง Demo Video
```bash
# สร้าง demo แบบช้า
python3 src/slow_motion_video.py --input output/comparison_video_0.mp4 --output demo_slow.mp4 --speed 0.3 --method simple
```

## 🐛 การแก้ปัญหา

### ปัญหา: ไม่พบ anomalies
```bash
# ลด sensitivity
python3 src/test_with_video.py --video your_video.mp4 --sensitivity 1.0

# เพิ่ม epochs ในการฝึก
python3 src/train.py --dataset avenue --epochs 50
```

### ปัญหา: ไฟล์ slow motion ใหญ่เกินไป
```bash
# ใช้ simple method
python3 src/slow_motion_video.py --input video.mp4 --output slow.mp4 --speed 0.3 --method simple
```

### ปัญหา: Webcam ไม่ทำงาน
```bash
# ใช้การทดสอบกับวิดีโอแทน
python3 src/test_with_video.py --video your_video.mp4
```

## 📈 Performance

- **Training Time:** 5-15 นาที (ขึ้นกับ dataset และ epochs)
- **Inference Speed:** 10-30 FPS (ขึ้นกับ hardware)
- **Accuracy:** 70-90% (ขึ้นกับ dataset และ sensitivity)
- **Slow Motion Quality:** ดี-ดีมาก (ขึ้นกับ method)

## 🤝 การมีส่วนร่วม

1. Fork repository
2. สร้าง feature branch
3. Commit changes
4. Push to branch
5. สร้าง Pull Request

## 📄 License

MIT License - ดูรายละเอียดใน LICENSE file

## 🙏 Acknowledgments

- UCSD Anomaly Detection Dataset
- Avenue Dataset
- OpenCV และ PyTorch communities

---

**🎉 ตอนนี้คุณมีระบบ Anomaly Detection ที่ครบครันพร้อม Slow Motion Features แล้ว!** 