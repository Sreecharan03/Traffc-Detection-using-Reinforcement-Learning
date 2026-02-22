# 🚦 Smart Traffic Signal Control
### Using Deep Reinforcement Learning & Real-Time Video Analytics

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-GPU-red?style=for-the-badge&logo=pytorch)
![CUDA](https://img.shields.io/badge/CUDA-T4_GPU-green?style=for-the-badge&logo=nvidia)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

> A BTech final year project that replaces fixed-timer traffic signals with an AI-powered adaptive system using real traffic video, YOLO vehicle detection, and Deep Reinforcement Learning.

</div>

---

## 📌 Table of Contents

- [About the Project](#-about-the-project)
- [Key Highlights](#-key-highlights)
- [System Flowchart](#-system-flowchart)
- [Directory Structure](#-directory-structure)
- [Core Files Explained](#-core-files-explained)
- [YOLOv8 Model Training](#-yolov8-model-training)
- [DRL Agent — How It Works](#-drl-agent--how-it-works)
- [Installation](#-installation)
- [How to Run](#-how-to-run)
- [Results](#-results)
- [References](#-references)

---

## 🧠 About the Project

Traditional traffic signals operate on **fixed timers** — they don't know if 20 vehicles are waiting on one side and zero on the other. This project solves that.

We built an adaptive traffic signal system that:

1. **Watches real traffic video** from an aerial/CCTV camera
2. **Detects vehicles** (bikes, buses, cars) using a custom-trained **YOLOv8** model built for Indian traffic
3. **Divides the junction into 4 lane zones** using polygon coordinates (North / South / East / West)
4. **Measures congestion** per lane every 5 seconds
5. **Makes signal decisions** using a **Deep Reinforcement Learning agent** trained on the Dual Targeting Algorithm (DTA) — inspired by Kodama et al., IEEE Access 2022

> The result: the most congested lane gets the green signal — dynamically, every 5 seconds.

---

## ✨ Key Highlights

| Feature | Detail |
|---|---|
| 🎯 Detection Model | YOLOv8 custom trained on Indian vehicles |
| 🏙️ Vehicle Classes | `bike`, `bus`, `car` |
| 📐 Zone System | Roboflow-style Polygon Zones — 4 lanes per junction |
| ⏱️ Sampling Rate | Every 5 seconds → averaged over ~145 frames |
| 🤖 RL Algorithm | Deep Q-Network + Dual Targeting Algorithm (DTA) |
| 🖥️ Hardware | NVIDIA Tesla T4 GPU (auto CPU fallback) |
| 📹 Input | Any aerial/CCTV traffic video file |
| 📊 Output | Signal phase decisions + annotated output video |

---

## 🔄 System Flowchart

```
                        ┌─────────────────────┐
                        │   INPUT: Video File  │
                        │   (.MP4 / .AVI etc)  │
                        └──────────┬──────────┘
                                   │
                                   ▼
                    ┌──────────────────────────┐
                    │  Polygon Zone Definition  │
                    │  North / South / East /   │
                    │  West (hardcoded coords)  │
                    └──────────────┬───────────┘
                                   │
                                   ▼
                    ┌──────────────────────────┐
                    │    YOLOv8 Detection       │
                    │  (runs on every frame)    │
                    │  Detects: bike, bus, car  │
                    └──────────────┬───────────┘
                                   │
                                   ▼
                    ┌──────────────────────────┐
                    │  Supervision PolygonZone  │
                    │  Count vehicles per zone  │
                    │  per frame                │
                    └──────────────┬───────────┘
                                   │
                          Every 5 seconds
                                   │
                                   ▼
                    ┌──────────────────────────┐
                    │   Average Count → Dt      │
                    │  Congestion Level 0→1     │
                    │  per zone per step        │
                    └──────────────┬───────────┘
                                   │
                                   ▼
                    ┌──────────────────────────┐
                    │   State Vector (12-dim)   │
                    │  [Dt, ΔDt per zone]       │
                    │  + active phase (one-hot) │
                    └──────────────┬───────────┘
                                   │
                                   ▼
                    ┌──────────────────────────┐
                    │    DRL Agent (DTA)        │
                    │  Input(12) → 256 ReLU     │
                    │  → 128 ReLU → Q-values(4) │
                    └──────────────┬───────────┘
                                   │
                                   ▼
                    ┌──────────────────────────┐
                    │   ACTION: GREEN Signal    │
                    │  0=North 1=South          │
                    │  2=East  3=West           │
                    └──────────────┬───────────┘
                                   │
                                   ▼
                    ┌──────────────────────────┐
                    │   REWARD: Wt-1 - Wt       │
                    │  (reduction in waiting)   │
                    │  Agent learns over time   │
                    └──────────────────────────┘
```

---

## 📁 Directory Structure

```
/teamspace/studios/this_studio/
│
├── bestt.pt                        ← YOLOv8 trained model (Indian vehicles)
│
├── src/                            ← Core source files
│   ├── __init__.py
│   ├── video_analytics.py          ← 🔴 CORE: YOLO + Zone counting
│   ├── environment.py              ← 🔴 CORE: DRL environment (state/action/reward)
│   ├── signal_controller.py        ← Integration: video → agent → signal decision
│   └── evaluate.py                 ← Comparison: Fixed timer vs DQN vs DTA
│
├── notebooks/
│   ├── 01_yolo_training.ipynb      ← YOLOv8 training on Indian vehicle dataset
│   └── 02_drl_training.ipynb       ← DRL agent training + model saving
│
├── models/
│   ├── bestt.pt                    ← YOLO weights (copy here)
│   └── drl_agent.pth               ← DRL agent saved after training
│
├── data/
│   ├── videos/                     ← Input traffic video files
│   └── dataset/                    ← YOLO labeled dataset (images + labels)
│
├── results/
│   ├── output.mp4                  ← Annotated video output
│   └── learning_curve.png          ← DRL training graph
│
├── sumo_config/                    ← SUMO simulation files (for DRL training)
│   ├── network.net.xml
│   ├── routes.rou.xml
│   └── simulation.sumocfg
│
├── create_directory.py             ← Run first to setup folders
├── main.py                         ← Final entry point
└── requirements.txt
```

---

## 🗂️ Core Files Explained

### 🔴 `src/video_analytics.py` — Most Important File

This is the **perception layer** of the entire system.

**What it does:**
- Loads `bestt.pt` YOLOv8 model on GPU (T4 / CPU fallback)
- Opens the input traffic video
- Runs YOLO detection on every frame
- Uses `supervision.PolygonZone` to check which detected vehicles fall inside each of the 4 lane zones
- Every **5 seconds**, averages the vehicle count per zone → computes `congestion level (Dt)` between 0.0 and 1.0
- Saves annotated output video with colored zone overlays + live counts
- Returns a list of 27 step readings (for a 138s video)

**Key output:**
```python
# Each 5-second step gives:
{
  "North": {"count": 7.1, "congestion": 0.35},
  "South": {"count": 8.4, "congestion": 0.42},
  "East":  {"count": 3.3, "congestion": 0.16},
  "West":  {"count": 1.3, "congestion": 0.06}
}
```

---

### 🔴 `src/environment.py` — DRL Brain Input

This wraps the video analytics output into a proper **Reinforcement Learning environment**.

**State vector (12 dimensions):**
```
[Dt_N, ΔDt_N, Dt_S, ΔDt_S, Dt_E, ΔDt_E, Dt_W, ΔDt_W, ph_N, ph_S, ph_E, ph_W]
 ↑congestion  ↑change                                    ↑one-hot active phase
```

**Reward function:**
```
rt = Wt-1 - Wt
   + 0.3 bonus  (if agent picked most congested zone)
   - 0.5 penalty (if unnecessary phase switch)
```

**Actions:** `0=North GREEN | 1=South GREEN | 2=East GREEN | 3=West GREEN`

---

### 🟡 `notebooks/02_drl_training.ipynb` — Agent Training

- Implements **Deep Q-Network (DQN)** neural network
- Architecture: `Input(12) → Dense(256, ReLU) → Dense(128, ReLU) → Q-values(4)`
- Uses **Dual Targeting Algorithm (DTA)** from Kodama et al.
- DTA computes both 1-step target `yj` and multistep target `fj`, uses `max(yj, fj)` — strongly reinforces successful experiences
- Trains on the `TrafficEnv` using epsilon-greedy exploration
- Saves trained model to `models/drl_agent.pth`
- Plots learning curves (waiting time vs trials)

---

### 🟡 `src/signal_controller.py` — Final Integration

Connects everything end-to-end:
```
video_analytics → congestion data → environment → DRL agent → signal decision
```

---

### 🟢 `src/evaluate.py` — Comparison & Results

Runs three systems side by side:
- **Fixed Timer** (baseline — changes every 30s regardless)
- **Greedy** (always picks most congested)
- **DTA Agent** (our trained DRL model)

Outputs comparison table + graphs for project report.

---

## 🎯 YOLOv8 Model Training

We trained a custom **YOLOv8** model specifically for Indian road vehicles.

### Dataset
- Images collected from Indian traffic junctions (aerial + street level)
- Labeled using **Roboflow** annotation tool
- 3 classes: `bike`, `bus`, `car`

### Model Config
```yaml
# data.yaml
nc: 3
names: ["bike", "bus", "car"]
```

### Training (in `notebooks/01_yolo_training.ipynb`)
```python
from ultralytics import YOLO

# Load base YOLOv8 model
model = YOLO("yolov8n.pt")   # nano — lightweight for edge deployment

# Train on Indian vehicle dataset
model.train(
    data    = "data/dataset/data.yaml",
    epochs  = 100,
    imgsz   = 640,
    batch   = 16,
    device  = "cuda",         # T4 GPU
    project = "models",
    name    = "indian_traffic"
)

# Best weights saved to: models/indian_traffic/weights/best.pt
# → renamed to bestt.pt
```

### Why YOLOv8?
- Real-time capable (30+ FPS on T4 GPU)
- Small model size — deployable on edge devices
- Excellent accuracy on small objects (bikes in aerial view)
- Native `supervision` library integration

---

## 🤖 DRL Agent — How It Works

Based on **Kodama et al. "Traffic Signal Control System Using Deep Reinforcement Learning With Emphasis on Reinforcing Successful Experiences"** — IEEE Access, 2022.

### Neural Network Architecture
```
Input Layer  (12 units)  ← state vector
     ↓
Hidden Layer (256 ReLU)
     ↓
Hidden Layer (128 ReLU)
     ↓
Output Layer (4 units)   ← Q-values for each signal action
```

### Dual Targeting Algorithm (DTA)

Standard DQN uses only 1-step target:
```
yj = rj+1 + γ · max Q(sj+1, a | θ̄)
```

DTA adds multistep target:
```
fj = R(multistep) + γⁿ · max Q(s_end, a | θ̄)
```

Final update uses: `max(yj, fj)` — strongly reinforces successful signal decisions

**Result from original paper:** 33% reduction in waiting time vs standard DQN.

---

## ⚙️ Installation

```bash
# Clone the repo
git clone https://github.com/yourusername/smart-traffic-signal.git
cd smart-traffic-signal

# Create environment
conda create -n traffic python=3.10
conda activate traffic

# Install dependencies
pip install ultralytics          # YOLOv8
pip install supervision          # PolygonZone
pip install torch torchvision    # PyTorch (GPU)
pip install opencv-python        # Video processing
pip install numpy matplotlib     # Utils
```

Or install all at once:
```bash
pip install -r requirements.txt
```

### `requirements.txt`
```
ultralytics>=8.0.0
supervision>=0.18.0
torch>=2.0.0
torchvision>=0.15.0
opencv-python>=4.8.0
numpy>=1.24.0
matplotlib>=3.7.0
```

---

## ▶️ How to Run

### Step 1 — Setup Directory
```bash
python create_directory.py
```

### Step 2 — Run Video Analytics
```bash
python src/video_analytics.py
# Enter video path when prompted
# Output saved to: results/output.mp4
```

### Step 3 — Train DRL Agent
```bash
# Open and run all cells in:
notebooks/02_drl_training.ipynb
# Model saved to: models/drl_agent.pth
```

### Step 4 — Run Full Pipeline
```bash
python main.py
```

### Step 5 — Evaluate & Compare
```bash
python src/evaluate.py
```

---

## 📊 Results

### Congestion Detection (Sample from real video)

| Step | Time | North | South | East | West | Agent Decision |
|---|---|---|---|---|---|---|
| 1 | 5s | 15% | 0% | 4% | 29% | 🟢 West |
| 2 | 10s | 16% | 2% | 1% | 42% | 🟢 West |
| 9 | 45s | 24% | 3% | 0% | 61% | 🟢 West |
| 22 | 110s | 19% | 42% | 16% | 6% | 🟢 South |

### DRL Performance (Expected after training)

| Method | Avg Wait Time | Improvement |
|---|---|---|
| Fixed Timer | ~180s | baseline |
| DQN | ~130s | 27% |
| **DTA (Ours)** | **~120s** | **33%** |

---

## 📄 References

> Kodama, N., Harada, T., & Miyazaki, K. (2022). **Traffic Signal Control System Using Deep Reinforcement Learning With Emphasis on Reinforcing Successful Experiences.** *IEEE Access*, 10, 128943–128950. DOI: 10.1109/ACCESS.2022.3225431

---

## 👨‍💻 Authors

BTech Computer Science — Final Year Project
Department of Computer Science & Engineering

---

<div align="center">

⭐ Star this repo if you found it useful!

</div>