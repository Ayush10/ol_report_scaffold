#!/usr/bin/env python3
"""
Generate frontier visualization for Part 4 results
Shows performance vs compute trade-offs
"""

import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

def create_frontier_plot(dataset, part4_dir):
    """Create a frontier plot showing performance vs compute trade-offs"""
    
    # Read the integrated summary
    summary_path = part4_dir / "integrated_summary.json"
    if not summary_path.exists():
        print(f"❌ No integrated_summary.json found in {part4_dir}")
        return False
    
    with open(summary_path, "r") as f:
        data = json.load(f)
    
    # Extract data
    ro_func_evals = data["ro_func_evals"]
    best_ro_val = data["best_ro_val"]
    test_acc = data["test_metrics"]["acc"]
    best_method = data["best_ro_method"]
    
    # Create the plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Validation Loss vs Function Evaluations
    ax1.scatter(ro_func_evals, best_ro_val, s=100, c='red', alpha=0.7, label=f'Best: {best_method}')
    ax1.set_xlabel('RO Function Evaluations')
    ax1.set_ylabel('Best Validation Loss')
    ax1.set_title(f'{dataset.title()} Dataset - Validation Loss Frontier')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Add annotation
    ax1.annotate(f'{best_method.upper()}\nLoss: {best_ro_val:.6f}', 
                xy=(ro_func_evals, best_ro_val),
                xytext=(10, 10), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    # Plot 2: Test Accuracy vs Function Evaluations  
    ax2.scatter(ro_func_evals, test_acc, s=100, c='blue', alpha=0.7, label=f'Best: {best_method}')
    ax2.set_xlabel('RO Function Evaluations')
    ax2.set_ylabel('Test Accuracy')
    ax2.set_title(f'{dataset.title()} Dataset - Accuracy Frontier')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Add annotation
    ax2.annotate(f'{best_method.upper()}\nAcc: {test_acc:.4f}', 
                xy=(ro_func_evals, test_acc),
                xytext=(10, 10), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    plt.tight_layout()
    
    # Save the plot
    frontier_path = part4_dir / "frontier.png"
    plt.savefig(frontier_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Generated frontier plot: {frontier_path}")
    return True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hotel", "accidents"])
    ap.add_argument("--mode", default="ultra", choices=["ultra", "fast", "standard"])
    args = ap.parse_args()
    
    # Determine output directory
    if args.mode == "ultra":
        part4_dir = Path(f"results/ultra/{args.dataset}/part4")
    elif args.mode == "fast":
        part4_dir = Path(f"results/fast/{args.dataset}/part4")
    else:
        part4_dir = Path(f"results/{args.dataset}/part4")
    
    print(f"🎯 Generating frontier plot for {args.dataset} dataset ({args.mode} mode)")
    print(f"📁 Looking in: {part4_dir}")
    
    if create_frontier_plot(args.dataset, part4_dir):
        print(f"✅ Successfully generated frontier.png for {args.dataset} ({args.mode})")
    else:
        print(f"❌ Failed to generate frontier.png for {args.dataset} ({args.mode})")

if __name__ == "__main__":
    main()
