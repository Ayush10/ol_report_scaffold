#!/usr/bin/env python3
"""
Ultra Mode Part 4 Runner
Runs Integrated Approach with ultra-fast settings
"""

import argparse, yaml, json, torch
from pathlib import Path
from olreport.utils.seed import set_all_seeds
from olreport.utils.device import get_device
from olreport.data.loaders import load_dataset
from olreport.trainers.regularization import train_best_combo_then_checkpoint
from olreport.ro.objective import ValidationObjective
from olreport.models.factory import vector_from_last_k, apply_vector_to_last_k, count_last_k_params, build_model
from olreport.ro.algorithms import run_rhc, run_sa, run_ga
from olreport.utils.metrics import compute_metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.cfg, "r"))
    set_all_seeds(cfg.get("seed", 1337))
    device = get_device(cfg.get("device", "auto"))
    bundle = load_dataset(cfg)
    
    # Ultra mode output directory
    outdir = Path(f"results/ultra/{cfg['dataset']}/part4"); outdir.mkdir(parents=True, exist_ok=True)
    
    print(f"🚀 Running ULTRA Part 4 for {cfg['dataset']} dataset")
    print(f"📁 Output directory: {outdir}")
    print(f"🔢 Gradient budget: {cfg['part2_ablate']['gradient_eval_budget']}")
    print(f"🔢 RO budget ratio: {cfg['part4']['ro_budget_ratio']}")
    print(f"🖥️  Device: {device}")
    print()

    model, adam_hparams = train_best_combo_then_checkpoint(cfg, bundle, device, outdir)
    k = cfg["part1_ro"]["last_k_layers"]
    pcount = count_last_k_params(model, k)
    if pcount > 50000:
        raise SystemExit(f"Last {k} layers have {pcount} trainables which exceeds the cap")

    init_vec = vector_from_last_k(model, k)
    obj = ValidationObjective(model=model, data=bundle, device=device, task=cfg["task"], last_k_layers=k)
    max_evals = int(cfg["part1_ro"]["max_func_evals"] * cfg["part4"]["ro_budget_ratio"])

    rhc = run_rhc(obj, init_vec, cfg["part1_ro"], max_evals)
    sa = run_sa(obj, init_vec, cfg["part1_ro"], max_evals)
    ga = run_ga(obj, init_vec, cfg["part1_ro"], max_evals)

    best_name, best_hist = min([("rhc", rhc), ("sa", sa), ("ga", ga)], key=lambda kv: kv[1]["best_val"])
    apply_vector_to_last_k(model, k, torch.tensor(best_hist["best_vector"], dtype=torch.float32))
    with torch.no_grad():
        X_test_device = {"num": bundle["X_test"]["num"].to(device), "cat": bundle["X_test"]["cat"].to(device)}
        logits = model(X_test_device)
    metrics = compute_metrics(cfg["task"], logits.cpu(), bundle["y_test"])

    with open(outdir / "integrated_summary.json", "w") as f:
        json.dump({
            "adam_hparams": adam_hparams,
            "best_ro_method": best_name,
            "best_ro_val": best_hist["best_val"],
            "test_metrics": metrics,
            "ro_func_evals": max_evals
        }, f, indent=2)
    
    print(f"✅ ULTRA Part 4 completed for {cfg['dataset']}")
    print(f"🏆 Best RO method: {best_name}")
    print(f"📊 Best RO validation score: {best_hist['best_val']:.6f}")
    print(f"📁 Files saved to: {outdir}")

if __name__ == "__main__":
    main()
