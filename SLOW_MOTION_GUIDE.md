# คู่มือการสร้าง Slow Motion Videos

## 🎯 เป้าหมาย
สร้างวิดีโอ slow motion เพื่อดูรายละเอียดของ anomalies และการตรวจจับได้ชัดเจนขึ้น

## 🎬 วิดีโอ Slow Motion ที่สร้างแล้ว

### 1. Slow Motion Comparison Video
- **ไฟล์:** `output/slow_comparison_video_0.mp4`
- **ความเร็ว:** 3.3x slower (จาก 10 FPS เป็น 3 FPS)
- **เนื้อหา:** เปรียบเทียบเฟรมต้นฉบับกับ reconstructed
- **วิธีดู:** `python3 src/view_videos.py --video_type slow_comparison`

### 2. Slow Motion Spatial Detection
- **ไฟล์:** `output/slow_spatial_video_0.mp4`
- **ความเร็ว:** 4x slower (จาก 10 FPS เป็น 2 FPS)
- **เนื้อหา:** ผลการตรวจจับ anomaly แบบ spatial detection
- **วิธีดู:** `python3 src/view_videos.py --video_type slow_spatial`

## 🛠️ การสร้าง Slow Motion Videos

### วิธีที่ 1: Simple Slow Motion (เร็ว)
```bash
# สร้าง slow motion แบบง่าย
python3 src/slow_motion_video.py --input your_video.mp4 --output slow_video.mp4 --speed 0.3

# ตัวอย่าง:
python3 src/slow_motion_video.py --input output/comparison_video_0.mp4 --output output/slow_comparison_video_0.mp4 --speed 0.3
```

### วิธีที่ 2: Interpolated Slow Motion (คุณภาพดี)
```bash
# สร้าง slow motion ด้วย frame interpolation
python3 src/slow_motion_video.py --input your_video.mp4 --output slow_video.mp4 --speed 0.2 --method interpolation --interpolation_frames 3

# ตัวอย่าง:
python3 src/slow_motion_video.py --input output/comparison_video_0.mp4 --output output/slow_interpolated_video_0.mp4 --speed 0.2 --method interpolation --interpolation_frames 3
```

### วิธีที่ 3: Batch Processing (หลายไฟล์)
```bash
# สร้าง slow motion สำหรับทุกไฟล์ในโฟลเดอร์
python3 src/slow_motion_video.py --input output/ --output slow_videos/ --speed 0.25 --method interpolation
```

## ⚙️ Parameters

### Speed Factor
- **0.1:** 10x slower (ช้ามาก)
- **0.2:** 5x slower (ช้า)
- **0.3:** 3.3x slower (ปานกลาง)
- **0.5:** 2x slower (ช้าเล็กน้อย)
- **1.0:** ความเร็วปกติ

### Method
- **simple:** เร็ว, ไฟล์เล็ก, คุณภาพปานกลาง
- **interpolation:** ช้า, ไฟล์ใหญ่, คุณภาพดี

### Interpolation Frames
- **1:** แทรก 1 เฟรมระหว่างเฟรมเดิม
- **2:** แทรก 2 เฟรม (แนะนำ)
- **3:** แทรก 3 เฟรม (คุณภาพดีมาก)

## 🎮 การดู Slow Motion Videos

### ดูวิดีโอที่มีอยู่
```bash
# ดูรายการวิดีโอทั้งหมด
python3 src/view_videos.py --video_type all

# ดู slow motion comparison
python3 src/view_videos.py --video_type slow_comparison

# ดู slow motion spatial detection
python3 src/view_videos.py --video_type slow_spatial
```

### ควบคุมการเล่น
- **ESC:** ออกจากวิดีโอ
- **SPACE:** หยุด/เล่นต่อ
- **LEFT/RIGHT arrows:** เฟรมก่อนหน้า/ถัดไป
- **UP/DOWN arrows:** เพิ่ม/ลดความเร็ว
- **R:** รีเซ็ตความเร็วเป็นปกติ

## 📊 การเปรียบเทียบ Methods

| Method | ความเร็ว | ไฟล์ขนาด | คุณภาพ | เหมาะสำหรับ |
|--------|----------|----------|--------|-------------|
| Simple | เร็ว | เล็ก | ปานกลาง | ทดสอบเร็ว |
| Interpolation | ช้า | ใหญ่ | ดี | ใช้งานจริง |

## 🎯 คำแนะนำ

### สำหรับการวิเคราะห์ Anomalies:
1. **ใช้ speed 0.2-0.3** - เห็นรายละเอียดได้ชัด
2. **ใช้ interpolation method** - คุณภาพดีกว่า
3. **ใช้ interpolation_frames 2-3** - ภาพนุ่มนวล

### สำหรับการนำเสนอ:
1. **ใช้ speed 0.3-0.5** - ไม่ช้าเกินไป
2. **ใช้ simple method** - ไฟล์ไม่ใหญ่เกินไป
3. **สร้างหลายเวอร์ชัน** - ให้เลือกดู

## 🔧 การปรับแต่งเพิ่มเติม

### กำหนด FPS เอง
```bash
# กำหนด FPS เป้าหมาย
python3 src/slow_motion_video.py --input video.mp4 --output slow.mp4 --fps 5
```

### สร้างหลายความเร็ว
```bash
# สร้างหลายเวอร์ชัน
python3 src/slow_motion_video.py --input video.mp4 --output slow_2x.mp4 --speed 0.5
python3 src/slow_motion_video.py --input video.mp4 --output slow_5x.mp4 --speed 0.2
python3 src/slow_motion_video.py --input video.mp4 --output slow_10x.mp4 --speed 0.1
```

## 📝 ตัวอย่างการใช้งาน

### วิเคราะห์ Anomaly Detection
```bash
# สร้าง slow motion สำหรับการวิเคราะห์
python3 src/slow_motion_video.py --input output/anomaly_detection_video_0_spatial.mp4 --output analysis_slow.mp4 --speed 0.2 --method interpolation --interpolation_frames 3

# ดูผลลัพธ์
python3 src/view_videos.py --video_type slow_spatial --speed 0.5
```

### สร้าง Demo Video
```bash
# สร้าง demo แบบช้า
python3 src/slow_motion_video.py --input output/comparison_video_0.mp4 --output demo_slow.mp4 --speed 0.3 --method simple

# สร้าง demo แบบช้ามาก
python3 src/slow_motion_video.py --input output/comparison_video_0.mp4 --output demo_very_slow.mp4 --speed 0.1 --method interpolation --interpolation_frames 5
```

## 🐛 การแก้ปัญหา

### ปัญหา: ไฟล์ใหญ่เกินไป
```bash
# ใช้ simple method แทน
python3 src/slow_motion_video.py --input video.mp4 --output slow.mp4 --speed 0.3 --method simple
```

### ปัญหา: ใช้เวลานานเกินไป
```bash
# ลด interpolation frames
python3 src/slow_motion_video.py --input video.mp4 --output slow.mp4 --speed 0.3 --method interpolation --interpolation_frames 1
```

### ปัญหา: ภาพไม่ชัด
```bash
# เพิ่ม interpolation frames
python3 src/slow_motion_video.py --input video.mp4 --output slow.mp4 --speed 0.3 --method interpolation --interpolation_frames 5
```

## 📈 สรุป

ตอนนี้คุณมีเครื่องมือครบครันสำหรับ:
- ✅ สร้าง slow motion videos
- ✅ เลือก method ที่เหมาะสม
- ✅ ปรับความเร็วได้
- ✅ ดูผลลัพธ์ได้
- ✅ ควบคุมการเล่นได้

**ขั้นตอนต่อไป:** ลองสร้าง slow motion videos ของคุณเองและดูรายละเอียด anomalies ได้ชัดเจนขึ้นครับ! 