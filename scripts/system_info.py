#!/usr/bin/env python3
"""
System Information Script for ML Code Customization

This script gathers comprehensive system information to help customize
machine learning code for optimal performance on your specific hardware.

Usage:
    python scripts/system_info.py

The output can be shared with ChatGPT or other AI assistants to get
customized configurations and optimizations for your system.
"""

import platform
import subprocess
import sys
import torch
import psutil
import json
from pathlib import Path

def get_cpu_info():
    """Get detailed CPU information"""
    try:
        # Get CPU info using platform
        cpu_info = {
            "processor": platform.processor(),
            "architecture": platform.architecture(),
            "machine": platform.machine(),
            "platform": platform.platform(),
        }
        
        # Try to get more detailed CPU info on macOS
        if platform.system() == "Darwin":
            try:
                result = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], 
                                      capture_output=True, text=True, timeout=5)
                if result.returncode == 0:
                    cpu_info["brand_string"] = result.stdout.strip()
                
                result = subprocess.run(['sysctl', '-n', 'hw.ncpu'], 
                                      capture_output=True, text=True, timeout=5)
                if result.returncode == 0:
                    cpu_info["logical_cores"] = int(result.stdout.strip())
                
                result = subprocess.run(['sysctl', '-n', 'hw.physicalcpu'], 
                                      capture_output=True, text=True, timeout=5)
                if result.returncode == 0:
                    cpu_info["physical_cores"] = int(result.stdout.strip())
            except:
                pass
        
        # Get CPU info from psutil
        cpu_info.update({
            "logical_cores_psutil": psutil.cpu_count(logical=True),
            "physical_cores_psutil": psutil.cpu_count(logical=False),
            "cpu_freq": psutil.cpu_freq()._asdict() if psutil.cpu_freq() else None,
            "cpu_percent": psutil.cpu_percent(interval=1),
        })
        
        return cpu_info
    except Exception as e:
        return {"error": str(e)}

def get_memory_info():
    """Get memory information"""
    try:
        memory = psutil.virtual_memory()
        swap = psutil.swap_memory()
        
        return {
            "total_ram_gb": round(memory.total / (1024**3), 2),
            "available_ram_gb": round(memory.available / (1024**3), 2),
            "used_ram_gb": round(memory.used / (1024**3), 2),
            "ram_percent": memory.percent,
            "total_swap_gb": round(swap.total / (1024**3), 2),
            "used_swap_gb": round(swap.used / (1024**3), 2),
        }
    except Exception as e:
        return {"error": str(e)}

def get_gpu_info():
    """Get GPU information"""
    gpu_info = {}
    
    # PyTorch GPU info
    gpu_info["torch_cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        gpu_info["cuda_device_count"] = torch.cuda.device_count()
        gpu_info["cuda_current_device"] = torch.cuda.current_device()
        gpu_info["cuda_device_name"] = torch.cuda.get_device_name(0)
        gpu_info["cuda_memory_allocated"] = torch.cuda.memory_allocated(0)
        gpu_info["cuda_memory_reserved"] = torch.cuda.memory_reserved(0)
    
    # MPS (Apple Silicon) info
    gpu_info["torch_mps_available"] = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    
    # Try to get GPU info from system
    try:
        if platform.system() == "Darwin":
            # Try to get GPU info on macOS
            result = subprocess.run(['system_profiler', 'SPDisplaysDataType', '-json'], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                gpu_data = json.loads(result.stdout)
                if 'SPDisplaysDataType' in gpu_data:
                    gpu_info["macos_gpu_info"] = gpu_data['SPDisplaysDataType']
    except:
        pass
    
    return gpu_info

def get_python_info():
    """Get Python and package information"""
    try:
        import numpy as np
        import pandas as pd
        import sklearn
        import matplotlib
        
        return {
            "python_version": sys.version,
            "python_executable": sys.executable,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "sklearn_version": sklearn.__version__,
            "matplotlib_version": matplotlib.__version__,
            "platform_python_version": platform.python_version(),
        }
    except Exception as e:
        return {"error": str(e)}

def get_disk_info():
    """Get disk space information"""
    try:
        disk_usage = psutil.disk_usage('/')
        return {
            "total_disk_gb": round(disk_usage.total / (1024**3), 2),
            "used_disk_gb": round(disk_usage.used / (1024**3), 2),
            "free_disk_gb": round(disk_usage.free / (1024**3), 2),
            "disk_percent": round((disk_usage.used / disk_usage.total) * 100, 2),
        }
    except Exception as e:
        return {"error": str(e)}

def get_system_performance():
    """Get basic system performance metrics"""
    try:
        return {
            "load_average": psutil.getloadavg() if hasattr(psutil, 'getloadavg') else None,
            "boot_time": psutil.boot_time(),
            "uptime_seconds": time.time() - psutil.boot_time(),
        }
    except Exception as e:
        return {"error": str(e)}

def main():
    """Main function to gather all system information"""
    import time
    
    print("🔍 Gathering System Information...")
    print("=" * 60)
    
    system_info = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hostname": platform.node(),
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "cpu": get_cpu_info(),
        "memory": get_memory_info(),
        "gpu": get_gpu_info(),
        "python": get_python_info(),
        "disk": get_disk_info(),
        "performance": get_system_performance(),
    }
    
    # Print formatted output
    print(f"🖥️  System: {system_info['system']} {system_info['release']}")
    print(f"🏠 Hostname: {system_info['hostname']}")
    print(f"⏰ Timestamp: {system_info['timestamp']}")
    print()
    
    # CPU Info
    print("🖥️  CPU Information:")
    cpu = system_info['cpu']
    if 'brand_string' in cpu:
        print(f"   Processor: {cpu['brand_string']}")
    print(f"   Architecture: {cpu['architecture'][0]} ({cpu['machine']})")
    print(f"   Logical Cores: {cpu.get('logical_cores', cpu.get('logical_cores_psutil', 'Unknown'))}")
    print(f"   Physical Cores: {cpu.get('physical_cores', cpu.get('physical_cores_psutil', 'Unknown'))}")
    if cpu.get('cpu_freq'):
        print(f"   CPU Frequency: {cpu['cpu_freq']['current']:.0f} MHz")
    print()
    
    # Memory Info
    print("💾 Memory Information:")
    mem = system_info['memory']
    print(f"   Total RAM: {mem['total_ram_gb']} GB")
    print(f"   Available RAM: {mem['available_ram_gb']} GB")
    print(f"   Used RAM: {mem['used_ram_gb']} GB ({mem['ram_percent']:.1f}%)")
    print()
    
    # GPU Info
    print("🎮 GPU Information:")
    gpu = system_info['gpu']
    print(f"   CUDA Available: {gpu['torch_cuda_available']}")
    print(f"   MPS Available: {gpu['torch_mps_available']}")
    if gpu['torch_cuda_available']:
        print(f"   CUDA Device: {gpu['cuda_device_name']}")
        print(f"   CUDA Devices: {gpu['cuda_device_count']}")
    print()
    
    # Python Info
    print("🐍 Python Environment:")
    py = system_info['python']
    print(f"   Python Version: {py['platform_python_version']}")
    print(f"   PyTorch Version: {py['torch_version']}")
    print(f"   NumPy Version: {py['numpy_version']}")
    print(f"   Pandas Version: {py['pandas_version']}")
    print(f"   Scikit-learn Version: {py['sklearn_version']}")
    print()
    
    # Disk Info
    print("💿 Disk Information:")
    disk = system_info['disk']
    print(f"   Total Disk: {disk['total_disk_gb']} GB")
    print(f"   Free Disk: {disk['free_disk_gb']} GB")
    print(f"   Used Disk: {disk['used_disk_gb']} GB ({disk['disk_percent']:.1f}%)")
    print()
    
    # Save to JSON file
    output_file = Path("results/system_info.json")
    output_file.parent.mkdir(exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(system_info, f, indent=2)
    
    print(f"💾 Detailed system info saved to: {output_file}")
    print()
    
    # Generate prompt for ChatGPT
    print("🤖 ChatGPT Prompt:")
    print("=" * 60)
    print("Copy the following prompt to ChatGPT for customized ML configurations:")
    print()
    
    prompt = f"""Please provide optimized machine learning configurations for my system:

SYSTEM SPECS:
- OS: {system_info['system']} {system_info['release']}
- CPU: {cpu.get('brand_string', cpu.get('processor', 'Unknown'))} ({cpu.get('logical_cores', cpu.get('logical_cores_psutil', 'Unknown'))} cores)
- RAM: {mem['total_ram_gb']} GB
- GPU: {'CUDA' if gpu['torch_cuda_available'] else 'MPS' if gpu['torch_mps_available'] else 'CPU only'}
- Python: {py['platform_python_version']}
- PyTorch: {py['torch_version']}

TASK: I'm working on a machine learning project with:
- Hotel booking classification dataset
- US Accidents severity prediction dataset
- Parts 1-4 including random optimization, ablation studies, regularization, and integrated approaches

Please provide:
1. Optimal batch sizes for each dataset
2. Recommended learning rates and optimization parameters
3. Memory-efficient configurations
4. Device-specific optimizations
5. Estimated training times and resource usage
6. Any system-specific recommendations

Current timing estimates show very long training times (500+ hours total), so I need optimizations to reduce this significantly."""
    
    print(prompt)
    print()
    print("=" * 60)
    print("✅ System information gathering complete!")

if __name__ == "__main__":
    main()
