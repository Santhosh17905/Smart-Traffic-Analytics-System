# 🚗  Smart Traffic Analytics System

## 📌 Overview

Smart Traffic Analytics System is a real-time AI-powered vehicle detection, tracking, counting, and traffic monitoring solution built using YOLOv8, ByteTrack, and OpenCV.

The system detects multiple vehicle types, assigns unique tracking IDs, estimates speed, monitors traffic density, captures vehicle snapshots, records analytics, and generates detailed logs for intelligent traffic management applications.

This project demonstrates industry-level Computer Vision concepts used in:

* Smart Cities
* Traffic Surveillance
* Highway Monitoring
* Toll Plaza Automation
* Intelligent Transportation Systems (ITS)
* Vehicle Analytics Platforms

---

# 🎯 Features

## Vehicle Detection

* Real-time vehicle detection
* Detects:

  * Car
  * Bus
  * Truck
  * Motorcycle

## Vehicle Tracking

* ByteTrack Multi-Object Tracking
* Persistent Vehicle IDs
* Vehicle movement tracking
* Centroid-based monitoring

## Vehicle Counting

* Line-crossing vehicle counting
* Unique vehicle counting
* Prevents duplicate counts

## Speed Estimation

* Real-time speed estimation
* Vehicle movement analysis
* Kilometer-per-hour calculation

## Traffic Analytics

* Live traffic monitoring
* Traffic density estimation
* Vehicle distribution statistics
* Congestion analysis

## Data Logging

* CSV-based event logging
* Vehicle records
* Timestamp tracking

## Screenshot Automation

* Automatic vehicle capture
* Evidence snapshots
* Traffic event documentation

## Video Recording

* Save processed video output
* Playback and review capability

## Heatmap Ready

* Vehicle density mapping
* Traffic hotspot visualization
* Congestion heatmap generation

## Dashboard

* Live vehicle count
* Vehicle type statistics
* Speed display
* Traffic monitoring panel

---

# 🧠 Technologies Used

| Technology | Purpose               |
| ---------- | --------------------- |
| Python     | Core Programming      |
| OpenCV     | Computer Vision       |
| YOLOv8     | Vehicle Detection     |
| ByteTrack  | Vehicle Tracking      |
| NumPy      | Numerical Processing  |
| Pandas     | Data Analytics        |
| SciPy      | Distance Calculations |

---

# 🏗 Project Architecture

```text
Video Input
      │
      ▼
YOLOv8 Detection
      │
      ▼
ByteTrack Tracking
      │
      ▼
Vehicle Classification
      │
      ├────────► Vehicle Counting
      │
      ├────────► Speed Estimation
      │
      ├────────► Screenshot Capture
      │
      ├────────► CSV Logging
      │
      └────────► Dashboard Analytics
      │
      ▼
Output Video
```

---

# 📂 Project Structure

```text
Day_19_Pro_Max_Smart_Traffic_System/
│
├── main.py
├── requirements.txt
├── README.md
├── yolov8n.pt
│
├── assets/
│   └── traffic.mp4
│
├── logs/
│   └── vehicle_log.csv
│
├── outputs/
│   ├── recordings/
│   │   └── output.mp4
│   │
│   ├── screenshots/
│   │   ├── vehicle_1.jpg
│   │   ├── vehicle_2.jpg
│   │   └── ...
│   │
│   └── main_webcam.py(additional)
│     
│
└── models/
```

---

# ⚙️ Installation

## Clone Repository

```bash
git clone https://github.com/santhosh17905
cd Day_19_Pro_Max_Smart_Traffic_System
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run Project

Using Webcam:

```python
VIDEO_SOURCE = 0
```

Run:

```bash
python main.py
```

---

Using Traffic Video:

Place video inside:

```text
assets/traffic.mp4
```

Change:

```python
VIDEO_SOURCE = "assets/traffic.mp4"
```

Run:

```bash
python main.py
```

---

# 📊 Output

The system provides:

### Detection

* Bounding Boxes
* Vehicle Labels

### Tracking

* Vehicle IDs
* Vehicle Trajectories

### Counting

* Total Vehicles

### Analytics

* Vehicle Statistics
* Traffic Density

### Recording

* Output Video

### Screenshots

* Captured Vehicle Images

### Logs

* CSV Reports

---

# 📈 Example CSV Log

```csv
Timestamp,Vehicle_ID,Vehicle_Type
2026-02-15 10:20:15,1,car
2026-02-15 10:20:18,2,bus
2026-02-15 10:20:21,3,truck
```

---

# 🔥 Future Enhancements

* Automatic Number Plate Recognition (ANPR)
* Vehicle Re-Identification
* Traffic Violation Detection
* Red Signal Jump Detection
* Wrong Way Driving Detection
* Accident Detection
* Cloud Dashboard
* Database Integration
* Web Application
* Mobile Monitoring App
* AI Traffic Prediction
* Real-Time Alert System

---

# 🎓 Learning Outcomes

After completing this project you will understand:

* Object Detection
* Multi-Object Tracking
* Vehicle Analytics
* Computer Vision Pipelines
* Traffic Monitoring Systems
* Deep Learning Applications
* Real-Time Video Processing
* Smart City Technologies

---

# 💼 Portfolio Value

This project demonstrates practical experience in:

* Artificial Intelligence
* Machine Learning
* Deep Learning
* Computer Vision
* Intelligent Transportation Systems
* Real-Time Analytics

Suitable for:

* AI Engineer
* ML Engineer
* Computer Vision Engineer
* Data Scientist
* Research Projects
* Final Year Projects

---

# 📜 License

This project is licensed under the MIT License.

---

# 👨‍💻 Author

Santhosh S

AI | Machine Learning | Deep Learning | Computer Vision Developer

If you found this project useful, consider giving it a ⭐ on GitHub.
