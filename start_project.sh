#!/bin/bash

echo "[1/3] Setting up Wi-Fi Hotspot..."
# Ensure setup_hotspot.sh is executable
chmod +x setup_hotspot.sh
# Run hotspot setup (may require sudo)
if sudo ./setup_hotspot.sh; then
    echo "Hotspot configured successfully."
else
    echo "Error setting up hotspot. Please check permissions."
    exit 1
fi

# WAIT until IP is really assigned
echo "Waiting for hotspot IP..."
while ! ip addr show wlan0 | grep -q "192.168.4.1"; do
    sleep 0.5
done

echo "Hotspot ready"

echo "[2/3] Activating Virtual Environment..."
if [ -d "venv" ]; then
    source venv/bin/activate
else
    echo "Virtual environment 'venv' not found. Please run installation steps first."
    exit 1
fi

echo "[3/3] Starting EmoWatch Application..."
python3 main.py
