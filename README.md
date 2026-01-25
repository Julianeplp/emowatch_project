# Real-Time Multimodal Emotion Translator

**By EmoWatch (Group 1A)**

> An assistive technology device designed to help individuals with Autism Spectrum Disorder (ASD) recognize emotions in real-time.

## Overview

This project implements a wearable system that analyzes facial expressions and vocal intonations to provide immediate emotional feedback to the user. It consists of smart glasses for data acquisition, a central processing unit for AI inference, and a smartwatch for discreet feedback.

## Key Features

- **Multimodal Analysis:** Fuses Audio (Wav2Vec2) and Video (EfficientNet) data for robust emotion recognition.
- **Real-Time Feedback:** Low-latency processing ensures immediate updates on the smartwatch.
- **Hardware Agnostic:** Configurable to work with custom ESP32 modules or standard TCP/BLE devices.
- **Privacy-First:** Designed to operate locally without cloud dependency.

## Architecture

The system is composed of three main nodes:
1.  **Data Acquisition (DAQ):** Captures audio/video (ESP32-CAM + Microphone).
2.  **Processing Unit (Raspberry Pi):** Runs the Python application, AI models, and Web Server.
3.  **User Interface (Smartwatch):** Displays the detected emotion via BLE.

## Quick Start

For detailed installation, configuration, and usage instructions, please refer to the **[Developer Guide](doc/developer_guide.md)**.

### Basic Usage
1.  Install dependencies: `pip install -r requirements.txt`
2.  Download models: `python tools/init_waw2vec_local.py`
3.  Configure `config/config.yaml`
4.  Run the automated startup script: `./start_project.sh`

## Authors

- Antoine Danaels
- Thomas Doyen
- Juliane Phalippou
- Zide Yang

---
*Engineering Track Project S5 - EURECOM 2026*