#!/usr/bin/env python3
"""
Time probe for both datasets and all 4 parts.

Usage examples
  python scripts/time_probe_all_parts.py --hotel_cfg configs/hotel_classification.yaml --acc_cfg configs/accidents_severity.yaml

Preconditions
  1. You have already prepared splits for both datasets with scripts/prepare_splits.py
  2. US Accidents config points at the 1M sample CSV
  3. Your virtual environment has torch, pandas, pyyaml installed

What it does
  For each dataset, it measures:
    - seconds per gradient step using a single Adam step
    - seconds per full validation pass
  Then it computes exact compute counts for Parts 1 to 4 from your config
  and prints estimated seconds and minutes.
"""

import argparse, math, time, yaml, sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset

# Depend on the scaffold modules
from olreport.data.loaders import load_dataset
from olreport.models.factory import build_model

def pick_device(cfg_device_pref: str):
    # honor explicit cpu or cuda or mps in cfg, else auto
    if cfg_device_pref == "cpu":
        return torch.device("cpu")
    if cfg_device_pref == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg_device_pref == "mps":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    # auto
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def sec_per_grad_and_val(cfg):
    bundle = load_dataset(cfg)
    device = pick_device(cfg.get("device", "auto"))
    model = build_model(cfg, bundle).to(device)
    model.train()
    bs = int(cfg.get("batch_size", 1024))

    train = TensorDataset(bundle["X_train"]["num"], bundle["X_train"]["cat"], bundle["y_train"])
    val   = TensorDataset(bundle["X_val"]["num"],   bundle["X_val"]["cat"],   bundle["y_val"])
    dl_tr = DataLoader(train, batch_size=bs, shuffle=True,  num_workers=0)
    dl_va = DataLoader(val,   batch_size=bs, shuffle=False, num_workers=0)

    crit_bin = torch.nn.BCEWithLogitsLoss()
    crit_mc  = torch.nn.CrossEntropyLoss()
    crit_reg = torch.nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # warm up few steps
    for i,(n,c,y) in enumerate(dl_tr):
        n,c,y = n.to(device), c.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        out = model({"num": n, "cat": c})
        if cfg["task"] == "classification":
            loss = crit_bin(out.view(-1,1), y.float().view(-1,1)) if (out.dim()==1 or out.shape[1]==1) else crit_mc(out, y)
        else:
            loss = crit_reg(out.view(-1), y.view(-1))
        loss.backward(); opt.step()
        if i >= 5: break

    # one grad step
    n,c,y = next(iter(dl_tr))
    n,c,y = n.to(device), c.to(device), y.to(device)
    if device.type == "cuda": torch.cuda.synchronize()
    if device.type == "mps" and hasattr(torch, "mps"): torch.mps.synchronize()
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    out = model({"num": n, "cat": c})
    if cfg["task"] == "classification":
        loss = torch.nn.BCEWithLogitsLoss()(out.view(-1,1), y.float().view(-1,1)) if (out.dim()==1 or out.shape[1]==1) else torch.nn.CrossEntropyLoss()(out, y)
    else:
        loss = torch.nn.MSELoss()(out.view(-1), y.view(-1))
    loss.backward(); opt.step()
    if device.type == "cuda": torch.cuda.synchronize()
    if device.type == "mps" and hasattr(torch, "mps"): torch.mps.synchronize()
    sec_per_grad = time.time() - t0

    # one full validation
    model.eval()
    if device.type == "cuda": torch.cuda.synchronize()
    if device.type == "mps" and hasattr(torch, "mps"): torch.mps.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for n,c,y in dl_va:
            n,c = n.to(device), c.to(device)
            _ = model({"num": n, "cat": c})
    if device.type == "cuda": torch.cuda.synchronize()
    if device.type == "mps" and hasattr(torch, "mps"): torch.mps.synchronize()
    sec_per_val = time.time() - t0

    return {
        "device": str(device),
        "val_rows": len(bundle["y_val"]),
        "batch_size": bs,
        "sec_per_grad": sec_per_grad,
        "sec_per_val": sec_per_val,
    }

def compute_counts(cfg):
    # Part 1
    func_evals = int(cfg["part1_ro"]["max_func_evals"])
    val_rows = None  # filled by caller
    bs = int(cfg.get("batch_size", 1024))

    # Part 2
    p2 = cfg["part2_ablate"]
    lrs = p2["lrs"]; moms = p2["momentums"]; b1s = p2["betas1"]; b2s = p2["betas2"]; seeds = p2.get("seeds", [1])
    runs_sgd = len(lrs) * len(seeds)
    runs_mom = len(lrs) * len(moms) * len(seeds)
    runs_nes = len(lrs) * len(moms) * len(seeds)
    runs_adm_variant = len(lrs) * len(b1s) * len(b2s) * len(seeds)
    runs_total = runs_sgd + runs_mom + runs_nes + 4 * runs_adm_variant
    grad_budget = int(p2["gradient_eval_budget"])
    val_every = int(cfg.get("val_every_steps", 100))
    val_passes_per_run = max(1, grad_budget // max(1, val_every))

    # Part 3 runs: baseline plus each grid plus one combo
    p3 = cfg["part3_reg"]
    runs_part3 = 1 + len(p3.get("l2_lambda_grid", [])) + len(p3.get("label_smoothing", [])) + len(p3.get("input_noise_std", [])) + 1
    grad_budget_p3 = grad_budget  # uses same budget by design
    val_passes_per_run_p3 = val_passes_per_run

    # Part 4: one more training run at grad_budget plus RO evals
    ro_budget = int(cfg["part1_ro"]["max_func_evals"] * float(cfg["part4"]["ro_budget_ratio"]))

    return {
        "part1": {"func_evals": func_evals, "batch_size": bs},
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

def estimate_for_dataset(cfg_path, name):
    cfg = yaml.safe_load(open(cfg_path, "r"))
    meas = sec_per_grad_and_val(cfg)
    counts = compute_counts(cfg)
    batches_per_val = math.ceil(meas["val_rows"] / meas["batch_size"])

    # Part 1
    p1_batches = counts["part1"]["func_evals"] * batches_per_val
    p1_sec = counts["part1"]["func_evals"] * meas["sec_per_val"]

    # Part 2
    p2_grad_steps = counts["part2"]["runs_total"] * counts["part2"]["grad_budget"]
    p2_val_passes = counts["part2"]["runs_total"] * counts["part2"]["val_passes_per_run"]
    p2_sec = p2_grad_steps * meas["sec_per_grad"] + p2_val_passes * meas["sec_per_val"]

    # Part 3
    p3_grad_steps = counts["part3"]["runs_total"] * counts["part3"]["grad_budget"]
    p3_val_passes = counts["part3"]["runs_total"] * counts["part3"]["val_passes_per_run"]
    p3_sec = p3_grad_steps * meas["sec_per_grad"] + p3_val_passes * meas["sec_per_val"]

    # Part 4
    p4_grad_steps = counts["part4"]["grad_budget"]
    p4_val_passes = counts["part4"]["ro_func_evals"]
    p4_sec = p4_grad_steps * meas["sec_per_grad"] + p4_val_passes * meas["sec_per_val"]

    summary = {
        "dataset": name,
        "device": meas["device"],
        "sec_per_grad_step": round(meas["sec_per_grad"], 6),
        "sec_per_val_pass": round(meas["sec_per_val"], 6),
        "batches_per_val": batches_per_val,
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
    return summary

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hotel_cfg", default="configs/hotel_classification.yaml")
    ap.add_argument("--acc_cfg", default="configs/accidents_severity.yaml")
    args = ap.parse_args()

    hotel = estimate_for_dataset(args.hotel_cfg, "hotel")
    acc   = estimate_for_dataset(args.acc_cfg, "accidents")

    def fmt(s):
        return f"{s/60.0:.2f} min  or  {s/3600.0:.2f} hr"

    print("Device hotel:", hotel["device"])
    print("Device accidents:", acc["device"])
    print()
    print("Hotel estimated times")
    print("  Part 1", fmt(hotel["est_seconds"]["part1"]))
    print("  Part 2", fmt(hotel["est_seconds"]["part2"]))
    print("  Part 3", fmt(hotel["est_seconds"]["part3"]))
    print("  Part 4", fmt(hotel["est_seconds"]["part4"]))
    print()
    print("Accidents estimated times")
    print("  Part 1", fmt(acc["est_seconds"]["part1"]))
    print("  Part 2", fmt(acc["est_seconds"]["part2"]))
    print("  Part 3", fmt(acc["est_seconds"]["part3"]))
    print("  Part 4", fmt(acc["est_seconds"]["part4"]))
    print()
    total_sec = sum(hotel["est_seconds"].values()) + sum(acc["est_seconds"].values())
    print("All parts both datasets total", fmt(total_sec))

    # also save a JSON summary next to config folders
    out = {
        "hotel": hotel,
        "accidents": acc,
    }
    Path("results").mkdir(exist_ok=True, parents=True)
    with open("results/time_probe_summary.json", "w") as f:
        import json; json.dump(out, f, indent=2)

if __name__ == "__main__":
    main()
