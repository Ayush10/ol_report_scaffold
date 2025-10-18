#!/usr/bin/env python3
"""
Assignment Completion Analysis
Analyzes remaining work for Fast and Standard modes
"""

import json
from pathlib import Path

def analyze_remaining_work():
    """Analyze what's missing and estimate completion times"""
    
    # Load runtime estimates
    with open("results/fast_mode_runtime_estimate.json", "r") as f:
        fast_estimates = json.load(f)
    
    with open("results/ultra_mode_runtime_estimate.json", "r") as f:
        ultra_estimates = json.load(f)
    
    # Check current status
    results_dir = Path("results")
    
    analysis = {
        "current_status": {
            "ultra_mode": "✅ COMPLETE (36 files)",
            "fast_mode": "⚠️ PARTIAL (some files exist)",
            "standard_mode": "❌ NOT STARTED"
        },
        "missing_files_analysis": {
            "fast_mode": {
                "hotel": {
                    "part1": "✅ COMPLETE (4/4 files)",
                    "part2": "⚠️ PARTIAL (1/9 files - missing ablation_summary.json + 8 heatmaps)",
                    "part3": "✅ COMPLETE (1/1 files)",
                    "part4": "❌ MISSING (0/1 files)"
                },
                "accidents": {
                    "part1": "✅ COMPLETE (4/4 files)", 
                    "part2": "❌ MISSING (0/9 files)",
                    "part3": "❌ MISSING (0/1 files)",
                    "part4": "❌ MISSING (0/1 files)"
                }
            },
            "standard_mode": {
                "hotel": {
                    "part1": "❌ MISSING (0/5 files - includes part1_progress.png)",
                    "part2": "❌ MISSING (0/9 files)",
                    "part3": "❌ MISSING (0/1 files)",
                    "part4": "❌ MISSING (0/1 files)"
                },
                "accidents": {
                    "part1": "❌ MISSING (0/5 files)",
                    "part2": "❌ MISSING (0/9 files)",
                    "part3": "❌ MISSING (0/1 files)",
                    "part4": "❌ MISSING (0/1 files)"
                }
            }
        },
        "completion_estimates": {
            "fast_mode": {
                "description": "Laptop-friendly mode with reduced complexity",
                "total_time": "15h 8m",
                "hotel_time": "7h 8m",
                "accidents_time": "8h 0m",
                "remaining_work": {
                    "hotel": {
                        "part2_ablation": "6.4 hours (missing ablation + heatmaps)",
                        "part4_integrated": "3.8 minutes",
                        "total": "6.4 hours"
                    },
                    "accidents": {
                        "part2_ablation": "5.8 hours",
                        "part3_regularization": "55 minutes", 
                        "part4_integrated": "11 minutes",
                        "total": "6.8 hours"
                    }
                },
                "easiest_parts": [
                    "Part 4 (Integrated Recipe) - ~15 minutes total",
                    "Part 3 (Regularization) - ~1.5 hours total", 
                    "Part 1 (Randomized Optimization) - Already complete"
                ],
                "hardest_parts": [
                    "Part 2 (Optimizer Ablations) - ~12 hours total - Most time consuming due to grid search"
                ]
            },
            "standard_mode": {
                "description": "Full complexity mode with comprehensive experiments",
                "estimated_time": "40-60 hours (based on config complexity)",
                "hotel_estimated": "20-30 hours",
                "accidents_estimated": "20-30 hours",
                "remaining_work": {
                    "hotel": {
                        "part1_ro": "~2-3 hours (8000 func evals vs 2000 fast)",
                        "part2_ablation": "~15-20 hours (larger grid search)",
                        "part3_regularization": "~3-4 hours (more regularization options)",
                        "part4_integrated": "~1-2 hours (more trials)",
                        "total": "~21-29 hours"
                    },
                    "accidents": {
                        "part1_ro": "~3-4 hours",
                        "part2_ablation": "~15-20 hours", 
                        "part3_regularization": "~3-4 hours",
                        "part4_integrated": "~1-2 hours",
                        "total": "~22-30 hours"
                    }
                },
                "easiest_parts": [
                    "Part 4 (Integrated Recipe) - ~2-4 hours total",
                    "Part 1 (Randomized Optimization) - ~5-7 hours total"
                ],
                "hardest_parts": [
                    "Part 2 (Optimizer Ablations) - ~30-40 hours total - Massive grid search",
                    "Part 3 (Regularization) - ~6-8 hours total - Many regularization combinations"
                ]
            }
        },
        "recommendations": {
            "if_time_constrained": {
                "priority": "Fast Mode",
                "reason": "15 hours vs 40-60 hours for standard",
                "remaining_time": "~13 hours",
                "strategy": "Complete missing Part 2 ablations + Part 4 for accidents"
            },
            "if_quality_focused": {
                "priority": "Standard Mode", 
                "reason": "More comprehensive experiments, better for report",
                "remaining_time": "40-60 hours",
                "strategy": "Run overnight/weekend batches"
            },
            "hybrid_approach": {
                "priority": "Complete Fast Mode first, then Standard if time permits",
                "reason": "Fast mode provides assignment compliance, standard provides depth",
                "remaining_time": "13 hours for fast + 40-60 hours for standard"
            }
        },
        "file_generation_difficulty": {
            "easiest": [
                "Part 1 progress plots (part1_progress.png) - Just visualization",
                "Part 4 integrated summaries - Single runs",
                "Part 3 regularization summaries - Fewer combinations"
            ],
            "moderate": [
                "Part 2 ablation summaries - Grid search but manageable",
                "Part 1 randomized optimization - Multiple algorithms"
            ],
            "hardest": [
                "Part 2 heatmap visualizations - Requires ablation data first",
                "Part 2 stability files - Additional training runs",
                "Standard mode Part 2 - Massive grid search"
            ]
        }
    }
    
    return analysis

def print_analysis():
    """Print formatted analysis"""
    analysis = analyze_remaining_work()
    
    print("🎯 ASSIGNMENT COMPLETION ANALYSIS")
    print("=" * 50)
    
    print("\n📊 CURRENT STATUS:")
    for mode, status in analysis["current_status"].items():
        print(f"  {mode.replace('_', ' ').title()}: {status}")
    
    print("\n⏱️ COMPLETION ESTIMATES:")
    
    print("\n🚀 FAST MODE (Recommended for time-constrained):")
    fast = analysis["completion_estimates"]["fast_mode"]
    print(f"  Total Time: {fast['total_time']}")
    print(f"  Remaining Work:")
    print(f"    Hotel: {fast['remaining_work']['hotel']['total']}")
    print(f"    Accidents: {fast['remaining_work']['accidents']['total']}")
    print(f"  Easiest Parts: {', '.join(fast['easiest_parts'])}")
    print(f"  Hardest Parts: {', '.join(fast['hardest_parts'])}")
    
    print("\n🏆 STANDARD MODE (Full quality):")
    std = analysis["completion_estimates"]["standard_mode"]
    print(f"  Estimated Time: {std['estimated_time']}")
    print(f"  Remaining Work:")
    print(f"    Hotel: {std['remaining_work']['hotel']['total']}")
    print(f"    Accidents: {std['remaining_work']['accidents']['total']}")
    print(f"  Easiest Parts: {', '.join(std['easiest_parts'])}")
    print(f"  Hardest Parts: {', '.join(std['hardest_parts'])}")
    
    print("\n💡 RECOMMENDATIONS:")
    recs = analysis["recommendations"]
    print(f"  Time Constrained: {recs['if_time_constrained']['priority']} ({recs['if_time_constrained']['remaining_time']})")
    print(f"  Quality Focused: {recs['if_quality_focused']['priority']} ({recs['if_quality_focused']['remaining_time']})")
    print(f"  Hybrid Approach: {recs['hybrid_approach']['priority']}")
    
    print("\n🎯 FILE GENERATION DIFFICULTY:")
    diff = analysis["file_generation_difficulty"]
    print(f"  Easiest: {', '.join(diff['easiest'])}")
    print(f"  Moderate: {', '.join(diff['moderate'])}")
    print(f"  Hardest: {', '.join(diff['hardest'])}")

if __name__ == "__main__":
    print_analysis()
