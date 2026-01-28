# -*- coding: utf-8 -*-
"""
control_temp.py

This script continuously monitors CPU and GPU temperatures on a Linux system.
If either temperature exceeds a predefined safety threshold, the script logs the event
and triggers a safe system shutdown to prevent hardware damage from overheating.

Features:
- Monitors CPU temperature using `psutil`
- Monitors GPU temperature using `GPUtil` (for NVIDIA GPUs)
- Logs all temperature readings and warnings to a timestamped file in a `logs/` directory
- Automatically shuts down the system if temperature thresholds are breached

Usage:
    python control_temp.py

    (Can be run in parallel from another script using subprocess or multiprocessing.)

Logging:
- All temperature readings and shutdown warnings are saved in:
    logs/temperature_log_YYYYMMDD_HHMMSS.log

Requirements:
- Linux operating system
- Python packages: psutil, GPUtil
    Install with: pip install psutil gputil
- Sudo privileges or permissions to execute: shutdown -h now

Warning:
This script will immediately and forcefully shut down the system when overheating is detected.
Use with caution and test at safe threshold levels before deployment.
"""

import os
import time
import logging
import psutil
import subprocess
from datetime import datetime

try:
    import GPUtil
except ImportError:
    GPUtil = None

# -------- Configuration --------
CHECK_INTERVAL = 5  # seconds
CPU_THRESHOLD = 100  # °C
GPU_THRESHOLD = 100  # °C

# -------- Logging Setup --------
os.makedirs("logs", exist_ok=True)
log_file = os.path.join("logs", f"temperature_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

logging.basicConfig(
    filename=log_file,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

def get_cpu_temperature():
    try:
        temps = psutil.sensors_temperatures()
        for name in temps:
            for entry in temps[name]:
                if entry.current and entry.label.lower().startswith("core"):
                    return entry.current
        return None
    except Exception as e:
        logging.error(f"Error getting CPU temperature: {e}")
        return None

def get_gpu_temperature():
    try:
        if GPUtil:
            gpus = GPUtil.getGPUs()
            if gpus:
                return gpus[0].temperature
        return None
    except Exception as e:
        logging.error(f"Error getting GPU temperature: {e}")
        return None

def shutdown():
    logging.warning("Temperature threshold exceeded. Initiating shutdown.")
    subprocess.call(["shutdown", "-h", "now"])

def monitor():
    logging.info("Starting temperature monitor...")
    while True:
        cpu_temp = get_cpu_temperature()
        gpu_temp = get_gpu_temperature()

        temp_info = f"CPU Temp: {cpu_temp or 'N/A'} °C | GPU Temp: {gpu_temp or 'N/A'} °C"
        logging.info(temp_info)

        if (cpu_temp and cpu_temp > CPU_THRESHOLD) or (gpu_temp and gpu_temp > GPU_THRESHOLD):
            logging.warning(f"Threshold exceeded. CPU: {cpu_temp}, GPU: {gpu_temp}")
            shutdown()
            break

        time.sleep(CHECK_INTERVAL)

if __name__ == "__main__":
    monitor()
