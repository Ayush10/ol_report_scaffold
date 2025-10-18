#!/usr/bin/env python3
"""
Ultra Mode Part 3 Runner
Runs Regularization Study with ultra-fast settings
"""

import argparse, yaml, json
from pathlib import Path
from olreport.utils.seed import set_all_seeds
from olreport.utils.device import get_device
from olreport.data.loaders import load_dataset
from olreport.trainers.regularization import run_regularization_sweeps

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.cfg, "r"))
    set_all_seeds(cfg.get("seed", 1337))
    device = get_device(cfg.get("device", "auto"))
    bundle = load_dataset(cfg)
    
    # Ultra mode output directory
    outdir = Path(f"results/ultra/{cfg['dataset']}/part3"); outdir.mkdir(parents=True, exist_ok=True)
    
    print(f"🚀 Running ULTRA Part 3 for {cfg['dataset']} dataset")
    print(f"📁 Output directory: {outdir}")
    print(f"🔢 Gradient budget: {cfg['part2_ablate']['gradient_eval_budget']}")
    print(f"🖥️  Device: {device}")
    print()

    summary = run_regularization_sweeps(cfg, bundle, device)
    with open(outdir / "regularization_summary_ultra.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"✅ ULTRA Part 3 completed for {cfg['dataset']}")
    print(f"📁 Files saved to: {outdir}")

if __name__ == "__main__":
    main()
