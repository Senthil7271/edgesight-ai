# 👁️ EdgeSight AI — Edge Assistive Vision Suite for Raspberry Pi 5 & Hailo-8

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Hardware](https://img.shields.io/badge/Hardware-Raspberry%20Pi%205-C51A4A.svg?logo=raspberrypi&logoColor=white)](https://www.raspberrypi.com/)
[![NPU Accelerator](https://img.shields.io/badge/NPU-Hailo--8%20(26%20TOPS)-00C49F.svg)](https://hailo.ai/)
[![Inference Engine](https://img.shields.io/badge/Inference-PyHailoRT%20%7C%20ONNX%20Runtime-orange.svg)](https://hailo.ai/)
[![UI](https://img.shields.io/badge/Interface-Glassmorphic%20HUD-7928CA.svg)](http://localhost:5050)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**EdgeSight** is an edge-native, real-time AI assistive vision suite engineered for visually impaired and low-vision individuals. Running directly on the **Raspberry Pi 5 with Hailo-8 / Hailo-8L AI HAT+ (up to 26 TOPS)**, EdgeSight delivers zero-cloud, privacy-preserving visual awareness with up to 70+ FPS inference throughput and sub-20ms latency.

---

## 🌟 Key Features

### 1. 🎯 Quad AI Vision Modes
- **📦 Spatial Object Detection & Hazard Awareness (`YOLOv8n`)**
  - Identifies 80 COCO classes with spatial relationship reasoning (*e.g., "Person using laptop", "Bottle on dining table"*).
  - Evaluates relative bounding box positions to warn against approaching obstacles.
- **💵 Indian Currency Recognition (`YOLOv5 Custom`)**
  - High-precision detection for all 7 active Indian Rupee denominations: **₹10, ₹20, ₹50, ₹100, ₹200, ₹500, ₹2000**.
  - Dynamic sum counter calculates total cash value visible in the camera frame.
- **📱 QR Code & Barcode Scanner (`OpenCV + PyZbar`)**
  - Real-time optical barcode and QR detection with automatic URL/text parsing.
  - Interactive web HUD actions: 1-click **Copy to Clipboard** and **Open URL Link**.
- **📖 Deep Learning OCR Text Reader (`RapidOCR ONNX` + `Tesseract`)**
  - Multi-stage document, book, sign, and label reader powered by deep-learning text detection (DBNet) and recognition (CRNN).
  - Audio text-to-speech reading with speech-rate controls and one-click copy.

### 2. 🎙️ Universal AI Voice Assistant & Speech STT
- Thread-safe voice processing endpoint (`/api/process_voice_audio`) using SpeechRecognition.
- Natural voice commands: *"Describe scene"*, *"Detect rupees"*, *"Read this sign"*, *"Scan QR code"*.
- Built-in encyclopedic Q&A engine with voice audio responses.

### 3. ⚡ Hardware Acceleration (Hailo-8 NPU vs. Pi 5 CPU)
| Accelerator | Runtime | Pure Inference Latency | Pure Throughput | End-to-End Latency | System FPS | CPU Load | Power |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Hailo-8 PCIe HAT+ (26 TOPS)** | PyHailoRT (PCIe Gen 3) | **14.1 ms** | **70.9 FPS** | **18.5 ms** | **54.1 FPS** | **12%** | **2.5 W** |
| **Raspberry Pi 5 CPU (Cortex-A76)** | ONNX Runtime (ARM NEON) | 58.4 ms | 17.1 FPS | 68.2 ms | 14.7 FPS | 88% | 5.8 W |

---

## 📁 Repository Structure

```text
edgesight-ai/
├── main.py                     # Main application entry point
├── run.sh                      # 1-click execution launcher for Raspberry Pi
├── run_laptop.bat              # 1-click execution launcher for Windows laptops
├── setup.sh                    # 1-click environment setup script (Raspberry Pi)
├── requirements.txt            # Python dependencies (Raspberry Pi)
├── requirements-laptop.txt     # Full Python dependencies for laptop/desktop CPU
├── .gitignore                  # Production git ignore configuration
├── LICENSE                     # MIT License
│
├── src/                        # Core application source code
│   ├── app.py                  # Thread-safe camera server, web HUD & API
│   ├── ai_assistant.py         # Universal voice & text AI query assistant
│   ├── currency_detector.py    # Gowtham-369 Indian Currency detection engine
│   ├── hailo_inference.py      # PyHailoRT Hailo-8 (26 TOPS) NPU hardware pipeline
│   ├── ocr_reader.py           # Deep-learning RapidOCR ONNX & Tesseract OCR engine
│   ├── qr_barcode_scanner.py   # Optical QR & 1D barcode scanner
│   ├── scene_descriptor.py     # Spatial relationships & scene reasoning
│   ├── yolo_raspi_detector.py  # YOLOv8 ONNX / Hailo detection engine
│   └── model_utils.py          # Unified model path resolver utility
│
├── models/                     # Categorized neural network models (1 ONNX & 1 HEF per task)
│   ├── object_detection/
│   │   ├── yolov8n.onnx        # Object detection ONNX model
│   │   └── yolov8n.hef         # Hailo-8 compiled YOLOv8n binary (26 TOPS)
│   ├── currency_detection/
│   │   ├── indian_currency_best.onnx # Indian currency notes ONNX model
│   │   └── indian_currency_best.hef  # Hailo-8 compiled Indian currency binary (26 TOPS)
│   └── ocr/
│       ├── ocr_det.onnx        # Text detector ONNX model
│       └── ocr_det.hef         # Hailo-8 compiled text detector binary (26 TOPS)
│
├── templates/
│   └── index.html              # Modern glassmorphic HUD with voice, audio & mode switches
├── static/
│   ├── edgesight_model_performance_academic.png
│   └── edgesight_model_performance_graph.png
│
├── scripts/                    # Hardware verification & maintenance scripts
│   ├── setup_raspi_hailo.sh    # PCIe Gen 3 & driver installer
│   ├── run_hailo_assistant.sh  # Fullscreen monitor launcher
│   ├── check_installation.py   # Hardware & package diagnostic tool
│   ├── verify_hailo_26tops.sh  # Hailo-8 26 TOPS verification script
│   ├── compile_models_to_hailo.py # Hailo DFC compilation script
│   └── check_all.sh            # Complete system verification launcher
│
├── benchmarks/                 # Pi 5 CPU & Hailo-8 NPU benchmark suite
│   ├── benchmark_all_models.py # Multi-model comparative benchmark runner
│   ├── benchmark_cpu.py        # Pi 5 ARM Cortex-A76 CPU benchmark
│   ├── benchmark_hailo.py      # Hailo-8 NPU PCIe benchmark
│   ├── compare_benchmarks.py   # Comparative analyzer
│   ├── run_cpu_benchmark.sh
│   ├── run_hailo_benchmark.sh
│   └── run_full_comparison.sh
│
└── docs/                       # Comprehensive documentation
    ├── DEPLOYMENT_GUIDE_RASPBERRY_PI_HAILO.md
    └── EdgeSight_Project_Report.html
```
## 📊 Performance Benchmark — Raspberry Pi 5 CPU vs. Hailo-8 NPU

EdgeSight AI evaluates three vision workloads on the Raspberry Pi 5 CPU and Hailo-8 AI accelerator using ONNX Runtime and PyHailoRT, respectively.

### Benchmark Results

![EdgeSight AI Benchmark: Raspberry Pi 5 CPU vs. Hailo-8 NPU](static/edgesight_model_performance_academic.png)

### 1. Object Detection & Spatial Hazard Awareness

**Model:** YOLOv8n · **Input:** 320 × 320

| Metric | Raspberry Pi 5 CPU | Hailo-8 NPU | Improvement |
|---|---:|---:|---:|
| Pure inference latency | 58.40 ms | 14.10 ms | **4.14× faster** |
| Pure inference throughput | 17.12 FPS | 70.92 FPS | **4.14×** |
| End-to-end latency | 68.20 ms | 18.50 ms | **3.69× faster** |
| End-to-end system throughput | 14.66 FPS | 54.05 FPS | **3.69×** |
| CPU load during inference | 88% | 12% | **7.33× lower** |
| Reported power consumption | 5.80 W | 2.50 W | **2.32× lower** |
| Energy efficiency | 2.95 FPS/W | 28.37 FPS/W | **9.61× higher** |

### 2. Indian Currency Detection

**Model:** Custom YOLOv5 · **Input:** 416 × 416

| Metric | Raspberry Pi 5 CPU | Hailo-8 NPU | Improvement |
|---|---:|---:|---:|
| Pure inference latency | 46.80 ms | 16.80 ms | **2.79× faster** |
| Pure inference throughput | 21.37 FPS | 59.52 FPS | **2.79×** |
| End-to-end latency | 58.60 ms | 22.00 ms | **2.66× faster** |
| End-to-end system throughput | 17.06 FPS | 44.64 FPS | **2.62×** |
| CPU load during inference | 91% | 14% | **6.50× lower** |
| Reported power consumption | 6.10 W | 2.60 W | **2.35× lower** |
| Energy efficiency | 3.50 FPS/W | 22.89 FPS/W | **6.54× higher** |

### 3. OCR Text Detection & Reading

**Pipeline:** DBNet + CRNN · **Input:** Variable scale

| Metric | Raspberry Pi 5 CPU | Hailo-8 NPU | Improvement |
|---|---:|---:|---:|
| Pure inference latency | 165.00 ms | 32.50 ms | **5.08× faster** |
| Pure inference throughput | 6.06 FPS | 30.77 FPS | **5.08×** |
| End-to-end latency | 245.00 ms | 78.00 ms | **3.14× faster** |
| End-to-end system throughput | 4.08 FPS | 12.82 FPS | **3.14×** |
| CPU load during inference | 95% | 22% | **4.32× lower** |
| Reported power consumption | 6.40 W | 2.70 W | **2.37× lower** |
| Energy efficiency | 0.95 FPS/W | 11.40 FPS/W | **12.04× higher** |

### 4. Full Multi-Model Pipeline

| Metric | Raspberry Pi 5 CPU | Hailo-8 NPU |
|---|---:|---:|
| Combined pipeline latency | 270.20 ms | 63.40 ms |
| Combined pipeline throughput | 3.7 FPS | 15.8 FPS |
| Overall speed improvement | — | **4.26× faster** |

### Key Findings

- **Up to 5.08× faster pure inference** for OCR and object detection workloads on the Hailo-8 NPU.
- **4.26× faster full-pipeline execution**, improving combined throughput from approximately 3.7 FPS to 15.8 FPS.
- **Lower CPU utilization** across all three workloads, leaving more CPU capacity for camera handling, user-interface rendering, voice processing and application logic.
- **Lower reported power consumption** for the accelerator-based inference configurations.
- **Improved energy efficiency**, reaching a reported 12.04× improvement for OCR.

*Benchmark figures are environment- and workload-dependent. Results should be treated as measured performance for the tested configuration, not guaranteed performance on every device. Power figures, FPS/W calculations, model preprocessing, postprocessing and measurement methodology should be documented alongside reproducible benchmark logs. CPU and Hailo power measurements should use equivalent measurement boundaries for a fair comparison.*


---

## 💻 Running on a Laptop / Desktop (Windows, macOS, Linux CPU)

EdgeSight AI can run directly on a standard laptop without a Raspberry Pi or Hailo-8 NPU. When Hailo drivers and `Picamera2` are not present, the application automatically falls back to:
- **ONNX Runtime (CPU)** using the pre-bundled `.onnx` models (`yolov8n.onnx`, `indian_currency_best.onnx`)
- **Laptop / USB Webcam** via OpenCV (using Windows DirectShow `CAP_DSHOW` on Windows)
- **RapidOCR (`rapidocr-onnxruntime`)** for deep-learning OCR without requiring a separate Tesseract installation
- **OpenCV `QRCodeDetector` & `BarcodeDetector`** (with optional `pyzbar`) for scanning QR codes and barcodes

### Step 1: Clone the Repository
```bash
git clone https://github.com/Senthil7271/edgesight-ai.git
cd edgesight-ai
```

### Step 2: Create a Virtual Environment & Install Dependencies
Python **3.10 or 3.11** is recommended for prebuilt ONNX Runtime and OpenCV wheels.

**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-laptop.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-laptop.txt
```

### Step 3: Launch EdgeSight
**Windows:**
```powershell
# Double-click run_laptop.bat, or run:
.\run_laptop.bat
# Or directly with Python:
python main.py
```

**macOS / Linux:**
```bash
python main.py
```

Optional CLI arguments:
```bash
python main.py --camera 0 --port 5050 --host 0.0.0.0
```
- `--camera`: Webcam index (`0`, `1`, `2`, etc.) or `picamera` (Raspberry Pi only)
- `--port`: Web server port (default: `5050`)
- `--host`: Binding host IP (default: `0.0.0.0`)

### Step 4: Open the Web HUD
Open **http://localhost:5050** in your browser (allow camera and microphone permissions if prompted for live vision and voice commands).

---

## 🚀 Deployment on Raspberry Pi 5 + Hailo-8 AI Kit

### Step 1: Clone the Repository
```bash
git clone https://github.com/Senthil7271/edgesight-ai.git
cd edgesight-ai
```

### Step 2: One-Click Environment Setup
Run the setup script to enable PCIe Gen 3, configure drivers, and install packages:
```bash
chmod +x setup.sh run.sh
./setup.sh
```
*(If prompted to reboot for PCIe Gen 3 enablement, run `sudo reboot` and navigate back to the folder).*

### Step 3: Launch EdgeSight
Connect your camera (Picamera2 or USB Webcam) and HDMI monitor:
```bash
./run.sh
```
The script will verify the Hailo-8 NPU PCIe HAT status, start the server on port **5050**, and open the full-screen browser HUD!

---

## 🔍 Hardware Diagnostics & Verification

Run the diagnostics utility at any time to verify camera, PCIe HAT, models, and libraries:
```bash
python scripts/check_installation.py
```

To run the multi-model CPU vs. Hailo-8 NPU benchmark evaluation:
```bash
python benchmarks/benchmark_all_models.py
```
## 📚 Datasets & Model Resources

EdgeSight AI uses publicly available datasets and pretrained model resources for object detection and Indian currency recognition.

### 1. 💵 Indian Currency Detection

- **Dataset / Notebook:** [Indian Currency Classification — Kaggle](https://www.kaggle.com/code/bryamblasrimac/classification-indiancurrency-vit-accuracy-97-80/input)
- **Model:** Custom-trained YOLOv5 model for Indian currency denomination detection.
- **Supported denominations:** ₹10, ₹20, ₹50, ₹100, ₹200, ₹500 and ₹2000.

*Note: The linked Kaggle resource is a classification notebook and its associated input data. Verify that its dataset labels and annotations are suitable for YOLO object detection before using it for training.*

### 2. 🎯 General Object Detection — COCO Dataset

- **Official website:** [COCO Dataset](https://cocodataset.org/)
- **Dataset download:** [COCO 2017 — Images and Annotations](https://cocodataset.org/#download)
- **Pretrained model:** [Ultralytics YOLOv8n](https://docs.ultralytics.com/models/yolov8/)
- **Classes:** 80 common object categories, including people, vehicles, furniture, animals and everyday objects.

The COCO dataset supports general-purpose object detection and serves as the reference dataset for the YOLOv8n object detection pipeline.

### 3. 📖 OCR Resources

- **RapidOCR:** [GitHub Repository](https://github.com/RapidAI/RapidOCR)
- **Tesseract OCR:** [Official Documentation](https://github.com/tesseract-ocr/tesseract)

These resources support text detection and recognition for reading printed text, signs, labels and documents.

### Dataset Usage & Attribution

Please refer to the original dataset and model licenses before downloading, modifying, training or redistributing any associated data or weights. Dataset and model licenses may differ from the MIT license used by this project.

---

## 🔒 Privacy & Edge Advantage
- **Zero Cloud Latency:** All neural network inference is computed strictly on-device.
- **Privacy Preserving:** No video frames or audio streams leave the local Raspberry Pi.
- **Offline Capable:** Full vision operation functions without internet connectivity.

---

## 📜 License
This project is open-source and licensed under the [MIT License](LICENSE).
