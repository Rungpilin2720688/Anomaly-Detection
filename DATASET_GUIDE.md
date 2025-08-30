# คู่มือการเปลี่ยน Dataset สำหรับ Anomaly Detection

## 🎯 เป้าหมาย
เปลี่ยนจาก UCSD Dataset ไปใช้ dataset อื่นที่มีเหตุการณ์ผิดปกติที่ชัดเจนกว่า

## 📊 Dataset ทางเลือก

### 1. 🚗 Avenue Dataset (แนะนำ)
**เหตุการณ์ผิดปกติ:**
- คนวิ่ง (running)
- คนขี่จักรยาน (cycling)
- คนลากกระเป๋า (pulling suitcase)
- คนเดินย้อนทิศทาง (walking in wrong direction)

**ลิงก์:** https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html

**ขนาด:** ~3GB

### 2. 🏫 ShanghaiTech Campus Dataset
**เหตุการณ์ผิดปกติ:**
- คนวิ่ง, คนขี่จักรยาน, คนลากกระเป๋า

**ลิงก์:** https://github.com/StevenLiuWen/ano_pred_cvpr2018

### 3. 🎬 UCF Crime Dataset
**เหตุการณ์ผิดปกติ:**
- การชกต่อย, การขโมย, การทำลายทรัพย์สิน, การใช้ปืน

**ลิงก์:** https://webpages.uncc.edu/cchen62/dataset.html

## 🚀 ขั้นตอนการเปลี่ยน Dataset

### ขั้นตอนที่ 1: ดาวน์โหลด Avenue Dataset
```bash
# 1. ไปที่เว็บไซต์
open https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html

# 2. ดาวน์โหลด Avenue_Dataset.zip

# 3. แตกไฟล์ใส่โฟลเดอร์ /Users/rungpilinanantathanavit/Documents/Avenue_Dataset
unzip Avenue_Dataset.zip -d /Users/rungpilinanantathanavit/Documents/
```

### ขั้นตอนที่ 2: เตรียมข้อมูล
```bash
# รัน script เตรียมข้อมูล (หรือใช้ path ใหม่)
python3 src/download_avenue_dataset.py --data_dir /Users/rungpilinanantathanavit/Documents/Avenue_Dataset
```

### ขั้นตอนที่ 3: ฝึกโมเดลใหม่
```bash
# ฝึกโมเดลด้วย Avenue dataset
python3 src/train.py --dataset avenue --epochs 30 --max_frames 100

# หรือใช้ UCSD dataset (เดิม)
python3 src/train.py --dataset ucsd --epochs 20 --max_frames 50
```

### ขั้นตอนที่ 4: ทดสอบ
```bash
# ทดสอบกับ Avenue dataset
python3 src/avenue_demo.py

# ทดสอบกับวิดีโอ
python3 src/test_with_video.py --video your_video.mp4 --sensitivity 2.0

# ทดสอบ real-time (ถ้ามี webcam)
python3 src/webcam_anomaly_detection.py
```

## 🎮 การทดสอบที่ใช้งานได้แล้ว

### 1. ทดสอบกับวิดีโอที่มีอยู่
```bash
# ทดสอบกับวิดีโอ comparison
python3 src/test_with_video.py --video output/comparison_video_0.mp4 --sensitivity 2.0

# ทดสอบกับวิดีโอ spatial detection
python3 src/test_with_video.py --video output/anomaly_detection_video_0_spatial.mp4 --sensitivity 1.5
```

### 2. ดูวิดีโอผลลัพธ์
```bash
# ดูวิดีโอที่มีอยู่
python3 src/view_videos.py

# เลือกวิดีโอ:
# - 1: Synthetic anomalies
# - 2: Spatial detection results  
# - 3: Comparison video
```

### 3. ปรับความไวในการตรวจจับ
- **1-3:** ความไวต่ำ (น้อย false positive)
- **4-6:** ความไวปานกลาง
- **7-9:** ความไวสูง (จับ anomalies ได้มาก)

## 🔧 การปรับแต่ง

### ปรับ Hyperparameters
```bash
# ฝึกโมเดลด้วย parameters ต่างๆ
python3 src/train.py --dataset avenue --epochs 50 --batch_size 32 --lr 0.001 --max_frames 200
```

### ปรับ Sensitivity
```bash
# ทดสอบด้วย sensitivity ต่างๆ
python3 src/test_with_video.py --video your_video.mp4 --sensitivity 1.0  # ต่ำ
python3 src/test_with_video.py --video your_video.mp4 --sensitivity 3.0  # สูง
```

## 📈 การเปรียบเทียบ Dataset

| Dataset | เหตุการณ์ผิดปกติ | ความชัดเจน | ขนาด | ความยาก |
|---------|------------------|------------|------|---------|
| UCSD | คนวิ่ง, วัตถุแปลก | ปานกลาง | ~1GB | ง่าย |
| Avenue | คนวิ่ง, จักรยาน, กระเป๋า | สูง | ~3GB | ปานกลาง |
| ShanghaiTech | คนวิ่ง, จักรยาน, กระเป๋า | สูง | ~2.7GB | ปานกลาง |
| UCF Crime | ชกต่อย, ขโมย, ใช้ปืน | สูงมาก | ~2.3GB | ยาก |

## 🎯 คำแนะนำ

### สำหรับการเริ่มต้น:
1. **ใช้ Avenue Dataset** - มี anomalies ชัดเจนและไม่ยากเกินไป
2. **ฝึกโมเดล 30 epochs** - ให้เวลาเรียนรู้มากขึ้น
3. **ใช้ sensitivity 2.0** - ความสมดุลระหว่าง precision และ recall

### สำหรับการใช้งานจริง:
1. **ใช้ UCF Crime Dataset** - เหมาะสำหรับ surveillance จริง
2. **ฝึกโมเดล 50+ epochs** - ให้เรียนรู้อย่างละเอียด
3. **ปรับ sensitivity ตามสภาพแวดล้อม**

## 🐛 การแก้ปัญหา

### ปัญหา: ไม่พบ anomalies
```bash
# ลองลด sensitivity
python3 src/test_with_video.py --video your_video.mp4 --sensitivity 1.0

# หรือเพิ่ม epochs ในการฝึก
python3 src/train.py --dataset avenue --epochs 50
```

### ปัญหา: False positives มาก
```bash
# ลองเพิ่ม sensitivity
python3 src/test_with_video.py --video your_video.mp4 --sensitivity 3.0

# หรือใช้ dataset ที่ดีกว่า
python3 src/train.py --dataset ucf_crime
```

### ปัญหา: Webcam ไม่ทำงาน
```bash
# ใช้การทดสอบกับวิดีโอแทน
python3 src/test_with_video.py --video your_video.mp4
```

## 📝 สรุป

ตอนนี้คุณมีเครื่องมือครบครันสำหรับ:
- ✅ เปลี่ยน dataset ได้
- ✅ ฝึกโมเดลใหม่ได้
- ✅ ทดสอบกับวิดีโอได้
- ✅ ปรับ sensitivity ได้
- ✅ ดูผลลัพธ์ได้

**ขั้นตอนต่อไป:** ดาวน์โหลด Avenue Dataset และทดสอบดูครับ! 