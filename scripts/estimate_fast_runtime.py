#!/usr/bin/env python3
"""
Comprehensive runtime and file count estimation for all 4 parts of both datasets using fast method.

This script provides:
1. Time estimates for each part of both datasets using fast configurations
2. Expected number of result files that will be generated
3. Total runtime estimates formatted in hours and minutes
4. File structure overview

Usage:
    python scripts/estimate_fast_runtime.py

Preconditions:
    1. Fast config files exist (fast_hotel.yaml, fast_accidents.yaml)
    2. Time probe summary exists (results/time_probe_summary.json)
"""

import json
import yaml
import math
from pathlib import Path
from datetime import timedelta

def load_time_estimates():
    """Load existing time estimates from time_probe_summary.json"""
    try:
        with open("results/time_probe_summary.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        print("❌ Time probe summary not found. Run time_probe_all_parts.py first.")
        return None

def load_fast_configs():
    """Load fast configuration files"""
    configs = {}
    try:
        with open("configs/fast_hotel.yaml", "r") as f:
            configs["hotel"] = yaml.safe_load(f)
        with open("configs/fast_accidents.yaml", "r") as f:
            configs["accidents"] = yaml.safe_load(f)
        return configs
    except FileNotFoundError as e:
        print(f"❌ Fast config file not found: {e}")
        return None

def calculate_file_counts(configs):
    """Calculate expected number of files for each part"""
    file_counts = {}
    
    for dataset, cfg in configs.items():
        file_counts[dataset] = {
            "part1": {
                "files": ["rhc_history.json", "sa_history.json", "ga_history.json", "summary.json"],
                "count": 4
            },
            "part2": {
                "files": ["ablation_summary.json"],
                "count": 1
            },
            "part3": {
                "files": ["regularization_summary.json"],
                "count": 1
            },
            "part4": {
                "files": ["integrated_summary.json"],
                "count": 1
            }
        }
    
    return file_counts

def format_time(seconds):
    """Format seconds into hours and minutes"""
    if seconds < 60:
        return f"{seconds:.1f} seconds"
    
    minutes = seconds / 60.0
    if minutes < 60:
        return f"{minutes:.1f} minutes"
    
    hours = minutes / 60.0
    hours_int = int(hours)
    minutes_remainder = int((hours - hours_int) * 60)
    
    if hours_int == 0:
        return f"{minutes_remainder} minutes"
    elif minutes_remainder == 0:
        return f"{hours_int} hours"
    else:
        return f"{hours_int}h {minutes_remainder}m"

def print_dataset_summary(dataset_name, estimates, file_counts):
    """Print detailed summary for one dataset"""
    print(f"\n{'='*60}")
    print(f"📊 {dataset_name.upper()} DATASET SUMMARY")
    print(f"{'='*60}")
    
    print(f"🖥️  Device: {estimates['device']}")
    print(f"⚡ Grad step time: {estimates['sec_per_grad_step']:.6f}s")
    print(f"📊 Val pass time: {estimates['sec_per_val_pass']:.6f}s")
    print()
    
    total_files = 0
    total_seconds = 0
    
    for part in ["part1", "part2", "part3", "part4"]:
        part_name = part.replace("part", "Part ")
        seconds = estimates["est_seconds"][part]
        files = file_counts[dataset_name][part]["count"]
        
        print(f"🔬 {part_name}:")
        print(f"   ⏱️  Time: {format_time(seconds)}")
        print(f"   📁 Files: {files}")
        print(f"   📋 Files: {', '.join(file_counts[dataset_name][part]['files'])}")
        print()
        
        total_files += files
        total_seconds += seconds
    
    print(f"📈 {dataset_name.upper()} TOTALS:")
    print(f"   ⏱️  Total Time: {format_time(total_seconds)}")
    print(f"   📁 Total Files: {total_files}")
    
    return total_seconds, total_files

def print_file_structure():
    """Print expected file structure"""
    print(f"\n{'='*60}")
    print("📁 EXPECTED FILE STRUCTURE")
    print(f"{'='*60}")
    print("""
results/
├── hotel/
│   ├── part1/
│   │   ├── rhc_history.json          # Random Hill Climbing results
│   │   ├── sa_history.json           # Simulated Annealing results  
│   │   ├── ga_history.json           # Genetic Algorithm results
│   │   └── summary.json              # Part 1 summary
│   ├── part2/
│   │   └── ablation_summary.json     # Ablation study results
│   ├── part3/
│   │   └── regularization_summary.json  # Regularization results
│   └── part4/
│       └── integrated_summary.json   # Integrated approach results
├── accidents/
│   ├── part1/
│   │   ├── rhc_history.json          # Random Hill Climbing results
│   │   ├── sa_history.json           # Simulated Annealing results
│   │   ├── ga_history.json           # Genetic Algorithm results
│   │   └── summary.json              # Part 1 summary
│   ├── part2/
│   │   └── ablation_summary.json     # Ablation study results
│   ├── part3/
│   │   └── regularization_summary.json  # Regularization results
│   └── part4/
│       └── integrated_summary.json   # Integrated approach results
└── time_probe_summary.json           # Timing analysis results
""")

def main():
    print("🚀 FAST METHOD RUNTIME & FILE COUNT ESTIMATOR")
    print("=" * 60)
    
    # Load time estimates
    estimates = load_time_estimates()
    if not estimates:
        return
    
    # Load fast configs
    configs = load_fast_configs()
    if not configs:
        return
    
    # Calculate file counts
    file_counts = calculate_file_counts(configs)
    
    # Print summaries for each dataset
    hotel_time, hotel_files = print_dataset_summary("hotel", estimates["hotel"], file_counts)
    accidents_time, accidents_files = print_dataset_summary("accidents", estimates["accidents"], file_counts)
    
    # Print overall summary
    print(f"\n{'='*60}")
    print("🎯 OVERALL SUMMARY")
    print(f"{'='*60}")
    
    total_time = hotel_time + accidents_time
    total_files = hotel_files + accidents_files
    
    print(f"⏱️  TOTAL RUNTIME: {format_time(total_time)}")
    print(f"📁 TOTAL FILES: {total_files}")
    print()
    
    # Breakdown by part
    print("📊 BREAKDOWN BY PART:")
    for part in ["part1", "part2", "part3", "part4"]:
        part_name = part.replace("part", "Part ")
        hotel_sec = estimates["hotel"]["est_seconds"][part]
        acc_sec = estimates["accidents"]["est_seconds"][part]
        total_sec = hotel_sec + acc_sec
        
        print(f"   {part_name}: {format_time(total_sec)}")
    
    print()
    
    # Time distribution
    print("⏰ TIME DISTRIBUTION:")
    hotel_pct = (hotel_time / total_time) * 100
    acc_pct = (accidents_time / total_time) * 100
    print(f"   Hotel: {format_time(hotel_time)} ({hotel_pct:.1f}%)")
    print(f"   Accidents: {format_time(accidents_time)} ({acc_pct:.1f}%)")
    
    # File structure
    print_file_structure()
    
    # Recommendations
    print(f"\n{'='*60}")
    print("💡 RECOMMENDATIONS")
    print(f"{'='*60}")
    print("""
1. 🕐 Start with the longest parts first (Part 2) to maximize parallelization
2. 💾 Ensure sufficient disk space for result files (~50-100MB total)
3. 🔄 Consider running hotel and accidents datasets in parallel if resources allow
4. 📊 Monitor progress using scripts/progress_tracker.py
5. ⚡ Use fast configs to reduce runtime while maintaining experiment validity
""")
    
    # Save summary
    summary = {
        "total_runtime_seconds": total_time,
        "total_runtime_formatted": format_time(total_time),
        "total_files": total_files,
        "hotel": {
            "runtime_seconds": hotel_time,
            "runtime_formatted": format_time(hotel_time),
            "files": hotel_files
        },
        "accidents": {
            "runtime_seconds": accidents_time,
            "runtime_formatted": format_time(accidents_time),
            "files": accidents_files
        },
        "file_counts": file_counts
    }
    
    Path("results").mkdir(exist_ok=True, parents=True)
    with open("results/fast_runtime_estimate.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"💾 Summary saved to: results/fast_runtime_estimate.json")

if __name__ == "__main__":
    main()
