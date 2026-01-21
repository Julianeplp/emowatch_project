#!/bin/bash

# 1. Create the hotspot
nmcli device wifi hotspot ifname wlan0 ssid PI_WIFI password "motdepasse123"

# 2. Configure IP and disable IPv6 (improves stability)
nmcli connection modify Hotspot \
    ipv4.method shared \
    ipv4.addresses 192.168.4.1/24 \
    ipv6.method ignore

# 3. Restart the connection with a slight delay
nmcli connection down Hotspot
sleep 2
nmcli connection up Hotspot
