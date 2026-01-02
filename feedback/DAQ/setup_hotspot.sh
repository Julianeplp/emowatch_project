#!/bin/bash

nmcli device wifi hotspot ifname wlp6s0 ssid PI_WIFI password "motdepasse123"
nmcli connection modify Hotspot ipv4.method shared ipv4.addresses 192.168.4.1/24
nmcli connection down Hotspot
nmcli connection up Hotspot