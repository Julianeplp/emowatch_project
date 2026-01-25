# Developer Guide

This guide provides instructions on how to set up, configure, and run the **EmoWatch** project.

## Prerequisites

- **Hardware:**
  - Raspberry Pi 4 (or equivalent Linux machine)
  - ESP32-CAM (for Data Acquisition)
  - ESP32-C3 (for Smartwatch)
  - Microphone (INMP441)
- **Software:**
  - Python 3.9+
  - `pip`
  - `virtualenv` (recommended)
  - System libraries: `portaudio19-dev` (for PyAudio)

## Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd EURECOM-S5-2028
    ```

2.  **Set up a virtual environment:**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install system dependencies (Debian/Ubuntu/Raspberry Pi OS):**
    ```bash
    sudo apt-get update
    sudo apt-get install portaudio19-dev libasound2-dev
    ```

4.  **Install Python requirements:**
    ```bash
    pip install -r requirements.txt
    ```

5.  **Download AI Models:**
    The project requires the Wav2Vec2 model to be downloaded locally. Run the initialization script:
    ```bash
    python tools/init_waw2vec_local.py
    ```

## Configuration

The project is configured via `config/config.yaml`. Key parameters include:

### Audio
- `mode`: Set to `"TCP"` for streaming from ESP32, or `"LOCAL"` for testing with a local microphone.
- `model_path`: Path to the trained emotion recognition model.

### Video
- `camera_index`: Set to `-1` for network stream (TCP), or `0` for local webcam.
- `emotion_recognition.dummy_mode`: Set to `true` to disable AI inference and use random values (useful for UI testing).

### Communication (BLE)
- `device_address`: MAC address of the Smartwatch (ESP32-C3).
- `service_uuid`: UUID of the BLE service running on the watch.

## Usage

### 1. Running the Main Application
**Option A: Automated Startup (Recommended)**
Run the helper script to automatically set up the Wi-Fi hotspot and start the app:
```bash
./start_project.sh
```

**Option B: Manual Startup**
To start the central processing unit (AI inference + BLE + Web Server) manually:

```bash
python main.py
```

The application will:
- Start the Web Server (default: `http://0.0.0.0:5000`)
- Connect to the Smartwatch via BLE
- Listen for incoming Audio/Video TCP streams (if configured and hotspot is active)

### 2. Web Dashboard
Access the dashboard at `http://<raspberry_pi_ip>:5000`.
- **View Stream:** See the live video feed with face detection overlay.
- **Status:** Monitor emotion predictions and system status.

## Troubleshooting

### BLE Connection Issues
- Ensure the Smartwatch is powered on and advertising.
- Check if the MAC address in `config.yaml` matches your device.

### Audio Input Error
- If you see `OSError: [Errno -9996] Invalid input device`, check your `portaudio` installation.
- Ensure the correct microphone index is selected if running locally.

### "Model not found"
- Verify that `models/` directory contains the required `.pth` and `.npy` files.
- Ensure `wav2vec2_emotion` folder exists if using the local Wav2Vec model.
