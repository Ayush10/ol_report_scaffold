#!/usr/bin/env python3
"""
Ultra Mode Complete Runner
Runs all 4 parts for both hotel and accidents datasets in ultra mode
"""

import subprocess
import time
from pathlib import Path

def run_ultra_experiment(dataset, config_file):
    """Run all 4 parts for a dataset in ultra mode"""
    print(f"\n{'='*60}")
    print(f"🚀 STARTING ULTRA MODE EXPERIMENTS FOR {dataset.upper()}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    # Run each part
    parts = [
        ("Part 1", f"scripts/run_ultra_part1.py --cfg {config_file}"),
        ("Part 2", f"scripts/run_ultra_part2.py --cfg {config_file}"),
        ("Part 3", f"scripts/run_ultra_part3.py --cfg {config_file}"),
        ("Part 4", f"scripts/run_ultra_part4.py --cfg {config_file}")
    ]
    
    for part_name, cmd in parts:
        print(f"\n🔬 Running {part_name}...")
        print(f"📜 Command: {cmd}")
        
        try:
            result = subprocess.run(
                f"source olreport/bin/activate && {cmd}",
                shell=True,
                capture_output=True,
                text=True
            )
            
            if result.returncode == 0:
                print(f"✅ {part_name} completed successfully!")
                if result.stdout:
                    print(f"📤 Output: {result.stdout.strip()}")
            else:
                print(f"❌ {part_name} failed!")
                print(f"📤 Error: {result.stderr}")
                return False
                
        except Exception as e:
            print(f"❌ {part_name} failed with exception: {e}")
            return False
    
    elapsed_time = time.time() - start_time
    print(f"\n🎉 ULTRA MODE COMPLETED FOR {dataset.upper()}")
    print(f"⏱️  Total time: {elapsed_time/60:.1f} minutes")
    
    return True

def check_results(dataset):
    """Check that all expected files were created"""
    print(f"\n📁 Checking results for {dataset}...")
    
    expected_files = {
        "part1": ["rhc_history.json", "sa_history.json", "ga_history.json", "summary.json"],
        "part2": ["ablation_summary.json"],
        "part3": ["regularization_summary_ultra.json"],
        "part4": ["integrated_summary.json"]
    }
    
    all_good = True
    for part, files in expected_files.items():
        part_dir = Path(f"results/ultra/{dataset}/{part}")
        if not part_dir.exists():
            print(f"❌ Missing directory: {part_dir}")
            all_good = False
            continue
            
        for file in files:
            file_path = part_dir / file
            if file_path.exists():
                print(f"✅ {file_path}")
            else:
                print(f"❌ Missing file: {file_path}")
                all_good = False
    
    return all_good

def main():
    print("🚀 ULTRA MODE COMPLETE EXPERIMENT RUNNER")
    print("=" * 60)
    
    # Check that ultra directories exist
    ultra_dir = Path("results/ultra")
    if not ultra_dir.exists():
        print("❌ Ultra results directory not found. Creating...")
        ultra_dir.mkdir(parents=True, exist_ok=True)
        for dataset in ["hotel", "accidents"]:
            for part in ["part1", "part2", "part3", "part4"]:
                (ultra_dir / dataset / part).mkdir(parents=True, exist_ok=True)
    
    # Run experiments
    experiments = [
        ("hotel", "configs/ultra_hotel.yaml"),
        ("accidents", "configs/ultra_accidents.yaml")
    ]
    
    total_start_time = time.time()
    success_count = 0
    
    for dataset, config_file in experiments:
        if run_ultra_experiment(dataset, config_file):
            if check_results(dataset):
                print(f"✅ {dataset.upper()} experiments completed successfully!")
                success_count += 1
            else:
                print(f"⚠️  {dataset.upper()} experiments completed but some files missing")
        else:
            print(f"❌ {dataset.upper()} experiments failed!")
    
    total_elapsed = time.time() - total_start_time
    
    print(f"\n{'='*60}")
    print("🎯 ULTRA MODE SUMMARY")
    print(f"{'='*60}")
    print(f"✅ Successful datasets: {success_count}/2")
    print(f"⏱️  Total runtime: {total_elapsed/60:.1f} minutes")
    print(f"📁 Results saved to: results/ultra/")
    
    if success_count == 2:
        print("\n🎉 ALL ULTRA MODE EXPERIMENTS COMPLETED SUCCESSFULLY!")
    else:
        print(f"\n⚠️  {2-success_count} dataset(s) had issues. Check logs above.")

if __name__ == "__main__":
    main()
