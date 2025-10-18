#!/usr/bin/env python3
"""
Fast Mode Runtime and File Count Estimator

This script calculates runtime estimates specifically for the FAST mode configurations,
which have much smaller budgets compared to the regular configurations.

Key differences in fast mode:
- Part 1: 2000-3000 function evaluations (vs 8000-12000 in regular)
- Part 2: 10,000 gradient budget (vs 50,000-80,000 in regular)  
- Part 3: Same regularization grids but smaller budgets
- Part 4: 10% RO budget ratio (vs higher in regular)

Usage:
    python scripts/estimate_fast_mode_runtime.py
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

def calculate_fast_counts(cfg):
    """Calculate exact compute counts for fast mode"""
    # Part 1: RO function evaluations
    func_evals = int(cfg["part1_ro"]["max_func_evals"])
    
    # Part 2: Ablation study counts
    p2 = cfg["part2_ablate"]
    lrs = p2["lrs"]
    moms = p2["momentums"] 
    b1s = p2["betas1"]
    b2s = p2["betas2"]
    seeds = p2.get("seeds", [1])
    
    runs_sgd = len(lrs) * len(seeds)
    runs_mom = len(lrs) * len(moms) * len(seeds)
    runs_nes = len(lrs) * len(moms) * len(seeds)
    runs_adm_variant = len(lrs) * len(b1s) * len(b2s) * len(seeds)
    runs_total = runs_sgd + runs_mom + runs_nes + 4 * runs_adm_variant
    
    grad_budget = int(p2["gradient_eval_budget"])
    val_every = int(cfg.get("val_every_steps", 100))
    val_passes_per_run = max(1, grad_budget // max(1, val_every))
    
    # Part 3: Regularization runs
    p3 = cfg["part3_reg"]
    runs_part3 = 1 + len(p3.get("l2_lambda_grid", [])) + len(p3.get("label_smoothing", [])) + len(p3.get("input_noise_std", [])) + 1
    grad_budget_p3 = grad_budget  # uses same budget
    val_passes_per_run_p3 = val_passes_per_run
    
    # Part 4: Integrated approach
    ro_budget = int(cfg["part1_ro"]["max_func_evals"] * float(cfg["part4"]["ro_budget_ratio"]))
    
    return {
        "part1": {"func_evals": func_evals},
        "part2": {
            "runs_total": runs_total,
            "grad_budget": grad_budget,
            "val_passes_per_run": val_passes_per_run
        },
        "part3": {
            "runs_total": runs_part3,
            "grad_budget": grad_budget_p3,
            "val_passes_per_run": val_passes_per_run_p3
        },
        "part4": {
            "grad_budget": grad_budget,
            "ro_func_evals": ro_budget
        }
    }

def calculate_file_counts():
    """Calculate expected number of files for each part"""
    return {
        "hotel": {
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
        },
        "accidents": {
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
    }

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

def estimate_fast_runtime(estimates, configs):
    """Calculate fast mode runtime estimates"""
    results = {}
    
    for dataset_name in ["hotel", "accidents"]:
        cfg = configs[dataset_name]
        meas = estimates[dataset_name]
        counts = calculate_fast_counts(cfg)
        
        # Calculate batches per validation
        batch_size = cfg.get("batch_size", 1024)
        batches_per_val = meas["batches_per_val"]
        val_rows = batches_per_val * batch_size
        
        # Part 1: RO function evaluations
        p1_sec = counts["part1"]["func_evals"] * meas["sec_per_val_pass"]
        
        # Part 2: Ablation study
        p2_grad_steps = counts["part2"]["runs_total"] * counts["part2"]["grad_budget"]
        p2_val_passes = counts["part2"]["runs_total"] * counts["part2"]["val_passes_per_run"]
        p2_sec = p2_grad_steps * meas["sec_per_grad_step"] + p2_val_passes * meas["sec_per_val_pass"]
        
        # Part 3: Regularization
        p3_grad_steps = counts["part3"]["runs_total"] * counts["part3"]["grad_budget"]
        p3_val_passes = counts["part3"]["runs_total"] * counts["part3"]["val_passes_per_run"]
        p3_sec = p3_grad_steps * meas["sec_per_grad_step"] + p3_val_passes * meas["sec_per_val_pass"]
        
        # Part 4: Integrated approach
        p4_grad_steps = counts["part4"]["grad_budget"]
        p4_val_passes = counts["part4"]["ro_func_evals"]
        p4_sec = p4_grad_steps * meas["sec_per_grad_step"] + p4_val_passes * meas["sec_per_val_pass"]
        
        results[dataset_name] = {
            "device": meas["device"],
            "sec_per_grad_step": meas["sec_per_grad_step"],
            "sec_per_val_pass": meas["sec_per_val_pass"],
            "batch_size": batch_size,
            "val_rows": val_rows,
            "counts": counts,
            "est_seconds": {
                "part1": p1_sec,
                "part2": p2_sec,
                "part3": p3_sec,
                "part4": p4_sec
            },
            "est_minutes": {
                "part1": p1_sec / 60.0,
                "part2": p2_sec / 60.0,
                "part3": p3_sec / 60.0,
                "part4": p4_sec / 60.0
            }
        }
    
    return results

def print_dataset_summary(dataset_name, estimates, file_counts):
    """Print detailed summary for one dataset"""
    print(f"\n{'='*60}")
    print(f"📊 {dataset_name.upper()} DATASET - FAST MODE")
    print(f"{'='*60}")
    
    print(f"🖥️  Device: {estimates['device']}")
    print(f"⚡ Grad step time: {estimates['sec_per_grad_step']:.6f}s")
    print(f"📊 Val pass time: {estimates['sec_per_val_pass']:.6f}s")
    print(f"📦 Batch size: {estimates['batch_size']}")
    print(f"📊 Val rows: {estimates['val_rows']}")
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
        
        # Show key parameters
        counts = estimates["counts"][part]
        if part == "part1":
            print(f"   🔢 Function evals: {counts['func_evals']}")
        elif part == "part2":
            print(f"   🔢 Total runs: {counts['runs_total']}")
            print(f"   🔢 Grad budget per run: {counts['grad_budget']}")
        elif part == "part3":
            print(f"   🔢 Total runs: {counts['runs_total']}")
            print(f"   🔢 Grad budget per run: {counts['grad_budget']}")
        elif part == "part4":
            print(f"   🔢 Grad steps: {counts['grad_budget']}")
            print(f"   🔢 RO evals: {counts['ro_func_evals']}")
        print()
        
        total_files += files
        total_seconds += seconds
    
    print(f"📈 {dataset_name.upper()} TOTALS:")
    print(f"   ⏱️  Total Time: {format_time(total_seconds)}")
    print(f"   📁 Total Files: {total_files}")
    
    return total_seconds, total_files

def print_fast_mode_comparison():
    """Print comparison between fast mode and regular mode"""
    print(f"\n{'='*60}")
    print("⚡ FAST MODE vs REGULAR MODE COMPARISON")
    print(f"{'='*60}")
    print("""
Key differences in FAST mode:
┌─────────────────┬─────────────┬─────────────────┐
│ Parameter       │ Fast Mode   │ Regular Mode    │
├─────────────────┼─────────────┼─────────────────┤
│ Part 1 evals    │ 2K-3K       │ 8K-12K          │
│ Part 2 budget   │ 10K         │ 50K-80K         │
│ Part 2 seeds    │ 1-2         │ 1               │
│ Part 4 RO ratio │ 10%         │ 10%             │
└─────────────────┴─────────────┴─────────────────┘

Fast mode reduces runtime by ~80-90% while maintaining
experiment validity for development and testing.
""")

def main():
    print("⚡ FAST MODE RUNTIME & FILE COUNT ESTIMATOR")
    print("=" * 60)
    
    # Load time estimates
    estimates = load_time_estimates()
    if not estimates:
        return
    
    # Load fast configs
    configs = load_fast_configs()
    if not configs:
        return
    
    # Calculate fast mode estimates
    fast_estimates = estimate_fast_runtime(estimates, configs)
    file_counts = calculate_file_counts()
    
    # Print summaries for each dataset
    hotel_time, hotel_files = print_dataset_summary("hotel", fast_estimates["hotel"], file_counts)
    accidents_time, accidents_files = print_dataset_summary("accidents", fast_estimates["accidents"], file_counts)
    
    # Print overall summary
    print(f"\n{'='*60}")
    print("🎯 FAST MODE OVERALL SUMMARY")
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
        hotel_sec = fast_estimates["hotel"]["est_seconds"][part]
        acc_sec = fast_estimates["accidents"]["est_seconds"][part]
        total_sec = hotel_sec + acc_sec
        
        print(f"   {part_name}: {format_time(total_sec)}")
    
    print()
    
    # Time distribution
    print("⏰ TIME DISTRIBUTION:")
    hotel_pct = (hotel_time / total_time) * 100
    acc_pct = (accidents_time / total_time) * 100
    print(f"   Hotel: {format_time(hotel_time)} ({hotel_pct:.1f}%)")
    print(f"   Accidents: {format_time(accidents_time)} ({acc_pct:.1f}%)")
    
    # Fast mode comparison
    print_fast_mode_comparison()
    
    # Recommendations
    print(f"\n{'='*60}")
    print("💡 FAST MODE RECOMMENDATIONS")
    print(f"{'='*60}")
    print("""
1. 🚀 Perfect for development and testing - much faster than regular mode
2. 🔄 Can run both datasets in parallel easily with fast mode
3. 📊 Still provides meaningful results for algorithm comparison
4. ⚡ Ideal for quick iterations and debugging
5. 🎯 Use regular mode for final results and paper submission
""")
    
    # Save summary
    summary = {
        "mode": "fast",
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
        "file_counts": file_counts,
        "fast_estimates": fast_estimates
    }
    
    Path("results").mkdir(exist_ok=True, parents=True)
    with open("results/fast_mode_runtime_estimate.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"💾 Fast mode summary saved to: results/fast_mode_runtime_estimate.json")

if __name__ == "__main__":
    main()
