#!/usr/bin/env python3
"""
Real-time progress tracker for hotel fast mode experiments
Shows completion status, time remaining, files created, and what's remaining
"""

import os
import json
import time
import subprocess
import threading
from pathlib import Path
from datetime import datetime, timedelta

class ProgressTracker:
    def __init__(self, results_dir="results/hotel"):
        self.results_dir = Path(results_dir)
        self.start_time = time.time()
        self.parts = {
            "part1": {
                "name": "Random Optimization Algorithms",
                "script": "run_part1_ro.py",
                "config": "fast_hotel.yaml",
                "expected_files": ["rhc_history.json", "sa_history.json", "ga_history.json", "summary.json"],
                "status": "pending",
                "start_time": None,
                "end_time": None,
                "files_created": []
            },
            "part2": {
                "name": "Ablation Study",
                "script": "run_part2_ablate.py", 
                "config": "fast_hotel.yaml",
                "expected_files": ["ablation_summary.json"],
                "status": "pending",
                "start_time": None,
                "end_time": None,
                "files_created": []
            },
            "part3": {
                "name": "Regularization",
                "script": "run_part3_regularization.py",
                "config": "fast_hotel.yaml", 
                "expected_files": ["regularization_summary.json"],
                "status": "pending",
                "start_time": None,
                "end_time": None,
                "files_created": []
            },
            "part4": {
                "name": "Integrated Fixed",
                "script": "run_part4_integrated_fixed.py",
                "config": "fast_hotel.yaml",
                "expected_files": ["integrated_summary.json"],
                "status": "pending", 
                "start_time": None,
                "end_time": None,
                "files_created": []
            }
        }
        
    def check_existing_results(self):
        """Check what results already exist"""
        for part_name, part_info in self.parts.items():
            part_dir = self.results_dir / part_name
            if part_dir.exists():
                existing_files = list(part_dir.glob("*.json"))
                part_info["files_created"] = [f.name for f in existing_files]
                if all(f in part_info["files_created"] for f in part_info["expected_files"]):
                    part_info["status"] = "completed"
                    part_info["end_time"] = time.time()
                elif part_info["files_created"]:
                    part_info["status"] = "partial"
                else:
                    part_info["status"] = "pending"
            else:
                part_info["status"] = "pending"
                
    def update_progress(self, part_name, status, files_created=None):
        """Update progress for a specific part"""
        if part_name in self.parts:
            self.parts[part_name]["status"] = status
            if status == "running":
                self.parts[part_name]["start_time"] = time.time()
            elif status == "completed":
                self.parts[part_name]["end_time"] = time.time()
            if files_created:
                self.parts[part_name]["files_created"] = files_created
                
    def get_completion_stats(self):
        """Get overall completion statistics"""
        total_parts = len(self.parts)
        completed_parts = sum(1 for p in self.parts.values() if p["status"] == "completed")
        running_parts = sum(1 for p in self.parts.values() if p["status"] == "running")
        partial_parts = sum(1 for p in self.parts.values() if p["status"] == "partial")
        pending_parts = sum(1 for p in self.parts.values() if p["status"] == "pending")
        
        return {
            "total": total_parts,
            "completed": completed_parts,
            "running": running_parts,
            "partial": partial_parts,
            "pending": pending_parts,
            "completion_percent": (completed_parts / total_parts) * 100
        }
        
    def estimate_time_remaining(self):
        """Estimate time remaining based on completed parts"""
        completed_times = []
        for part in self.parts.values():
            if part["status"] == "completed" and part["start_time"] and part["end_time"]:
                completed_times.append(part["end_time"] - part["start_time"])
                
        if not completed_times:
            return "Unknown (no completed parts yet)"
            
        avg_time = sum(completed_times) / len(completed_times)
        remaining_parts = sum(1 for p in self.parts.values() if p["status"] in ["pending", "partial"])
        
        if remaining_parts == 0:
            return "All parts completed!"
            
        estimated_remaining = avg_time * remaining_parts
        return str(timedelta(seconds=int(estimated_remaining)))
        
    def print_status(self):
        """Print current status"""
        os.system('clear' if os.name == 'posix' else 'cls')
        
        print("=" * 80)
        print("🏨 HOTEL FAST MODE EXPERIMENT PROGRESS TRACKER")
        print("=" * 80)
        print(f"📅 Started: {datetime.fromtimestamp(self.start_time).strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"⏱️  Elapsed: {str(timedelta(seconds=int(time.time() - self.start_time)))}")
        print()
        
        stats = self.get_completion_stats()
        print(f"📊 OVERALL PROGRESS: {stats['completed']}/{stats['total']} parts completed ({stats['completion_percent']:.1f}%)")
        print(f"⏳ Estimated time remaining: {self.estimate_time_remaining()}")
        print()
        
        for part_name, part_info in self.parts.items():
            status_emoji = {
                "completed": "✅",
                "running": "🔄", 
                "partial": "⚠️",
                "pending": "⏳",
                "failed": "❌"
            }
            
            print(f"{status_emoji[part_info['status']]} {part_name.upper()}: {part_info['name']}")
            
            if part_info["status"] == "running" and part_info["start_time"]:
                elapsed = time.time() - part_info["start_time"]
                print(f"   ⏱️  Running for: {str(timedelta(seconds=int(elapsed)))}")
                
            if part_info["files_created"]:
                print(f"   📁 Files created: {', '.join(part_info['files_created'])}")
                
            missing_files = [f for f in part_info["expected_files"] if f not in part_info["files_created"]]
            if missing_files:
                print(f"   📋 Remaining files: {', '.join(missing_files)}")
                
            print()
            
    def run_part(self, part_name):
        """Run a specific part with progress tracking"""
        if part_name not in self.parts:
            print(f"Unknown part: {part_name}")
            return
            
        part_info = self.parts[part_name]
        script_path = f"scripts/{part_info['script']}"
        config_path = f"configs/{part_info['config']}"
        
        print(f"🚀 Starting {part_name.upper()}: {part_info['name']}")
        print(f"📜 Script: {script_path}")
        print(f"⚙️  Config: {config_path}")
        print()
        
        self.update_progress(part_name, "running")
        
        try:
            # Run the script
            cmd = f"source olreport/bin/activate && python {script_path} --cfg {config_path}"
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            
            if result.returncode == 0:
                # Check what files were created
                part_dir = self.results_dir / part_name
                if part_dir.exists():
                    created_files = list(part_dir.glob("*.json"))
                    self.update_progress(part_name, "completed", [f.name for f in created_files])
                    print(f"✅ {part_name.upper()} completed successfully!")
                    print(f"📁 Created files: {', '.join([f.name for f in created_files])}")
                else:
                    self.update_progress(part_name, "partial")
                    print(f"⚠️  {part_name.upper()} finished but no output directory found")
            else:
                print(f"❌ {part_name.upper()} failed!")
                print(f"Error: {result.stderr}")
                self.update_progress(part_name, "failed")
                
        except Exception as e:
            print(f"❌ {part_name.upper()} failed with exception: {e}")
            self.update_progress(part_name, "failed")
            
    def run_all_parts(self):
        """Run all parts sequentially with progress tracking"""
        self.check_existing_results()
        
        for part_name in ["part1", "part2", "part3", "part4"]:
            if self.parts[part_name]["status"] == "completed":
                print(f"⏭️  Skipping {part_name.upper()} (already completed)")
                continue
                
            self.print_status()
            self.run_part(part_name)
            self.print_status()
            
            if part_name != "part4":  # Don't wait after the last part
                input("\nPress Enter to continue to next part...")
                
        print("\n🎉 ALL PARTS COMPLETED!")
        self.print_status()

if __name__ == "__main__":
    tracker = ProgressTracker()
    tracker.run_all_parts()
