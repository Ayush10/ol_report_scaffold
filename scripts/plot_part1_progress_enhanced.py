#!/usr/bin/env python3
"""
Generate Part 1 progress visualization for different modes
Shows optimization convergence for RHC, SA, and GA algorithms
"""

import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

def create_part1_progress_plot(dataset, mode="standard"):
    """Create Part 1 progress plot showing optimization convergence"""
    
    # Determine base directory based on mode
    if mode == "ultra":
        base = Path(f"results/ultra/{dataset}/part1")
    elif mode == "fast":
        base = Path(f"results/fast/{dataset}/part1")
    else:
        base = Path(f"results/{dataset}/part1")
    
    print(f"🎯 Generating Part 1 progress plot for {dataset} dataset ({mode} mode)")
    print(f"📁 Looking in: {base}")
    
    # Check if directory exists
    if not base.exists():
        print(f"❌ Directory {base} does not exist")
        return False
    
    # Load history files
    histories = []
    for name in ["rhc", "sa", "ga"]:
        p = base / f"{name}_history.json"
        if not p.exists():
            print(f"❌ Missing {name}_history.json in {base}")
            return False
        
        with open(p, "r") as f:
            hist = json.load(f)
        histories.append((name, hist))
    
    # Create the plot
    plt.figure(figsize=(10, 6))
    colors = {'rhc': 'red', 'sa': 'blue', 'ga': 'green'}
    
    for name, h in histories:
        plt.plot(h["iters"], h["best_so_far"], 
                label=name.upper(), 
                color=colors[name], 
                linewidth=2, 
                alpha=0.8)
    
    plt.xlabel("Function evaluations", fontsize=12)
    plt.ylabel("Best-so-far validation loss", fontsize=12)
    plt.title(f"{dataset.title()} Dataset - Part 1 Optimization Progress ({mode.title()} Mode)", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save the plot
    out = base / "part1_progress.png"
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Generated Part 1 progress plot: {out}")
    return True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hotel", "accidents"])
    ap.add_argument("--mode", default="standard", choices=["ultra", "fast", "standard"])
    args = ap.parse_args()
    
    if create_part1_progress_plot(args.dataset, args.mode):
        print(f"✅ Successfully generated part1_progress.png for {args.dataset} ({args.mode})")
    else:
        print(f"❌ Failed to generate part1_progress.png for {args.dataset} ({args.mode})")

if __name__ == "__main__":
    main()

