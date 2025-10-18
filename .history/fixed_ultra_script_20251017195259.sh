#!/bin/bash

# Fixed Ultra Mode Script for Part 2 Analysis
# This script properly uses the local virtual environment and ultra mode

set -e  # Exit on any error

echo "=== Starting Ultra Mode Part 2 Analysis ==="

# 1) Activate local virtual environment and set PYTHONPATH
echo "Activating virtual environment and setting PYTHONPATH..."
source olreport/bin/activate
export PYTHONPATH=src
echo "✓ Virtual environment activated"
echo "✓ PYTHONPATH set to: $PYTHONPATH"

# 2) Set Ultra configs to validate frequently enough (<= budget)
echo "Updating validation frequency in ultra configs..."
sed -i '' 's/val_every_steps: *200/val_every_steps: 50/' configs/ultra_hotel.yaml
sed -i '' 's/val_every_steps: *200/val_every_steps: 50/' configs/ultra_accidents.yaml
echo "✓ Validation frequency updated to 50 steps"

# 3) Re-run Part 2 Ultra only (both datasets)
echo "Running Part 2 ablation for ultra hotel dataset..."
python scripts/run_part2_ablate.py --cfg configs/ultra_hotel.yaml --mode ultra

echo "Running Part 2 ablation for ultra accidents dataset..."
python scripts/run_part2_ablate.py --cfg configs/ultra_accidents.yaml --mode ultra

# 4) (Re)generate the Adam heatmaps from the updated ablation summaries
echo "Generating Adam heatmaps..."
python - <<'PY'
import json, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path

def heatmaps(dataset):
    p = Path(f"results/ultra/{dataset}/part2/ablation_summary.json")
    if not p.exists():
        print(f"Warning: {p} does not exist, skipping heatmap generation for {dataset}")
        return
        
    runs = json.loads(p.read_text()).get("runs",[])
    if not runs:
        print(f"Warning: No runs found in {p}, skipping heatmap generation for {dataset}")
        return
        
    df = pd.json_normalize(runs)
    if "hparams.lr" in df.columns: df["lr"]=df["hparams.lr"]
    if "hparams.beta1" in df.columns: df["beta1"]=df["hparams.beta1"].fillna(0.0)
    if "hparams.beta2" in df.columns: df["beta2"]=df["hparams.beta2"].fillna(0.0)
    outdir = p.parent
    d = df[df["opt"]=="adam"].copy()
    
    if d.empty:
        print(f"Warning: No Adam runs found for {dataset}, skipping heatmap generation")
        return
        
    agg = d.groupby(["lr","beta1","beta2"], as_index=False)["best_val"].median()
    
    # lr vs beta1
    pvt = agg.pivot_table(index="beta1",columns="lr",values="best_val",aggfunc="min")
    plt.figure(); plt.imshow(pvt.values,aspect="auto")
    plt.xticks(range(len(pvt.columns)), [str(x) for x in pvt.columns], rotation=45)
    plt.yticks(range(len(pvt.index)), [str(x) for x in pvt.index]); plt.colorbar(label="val loss")
    plt.title(f"{dataset} adam lr vs beta1"); plt.tight_layout()
    plt.savefig(outdir/"heatmap_adam_lr_beta1.png", dpi=200); plt.close()
    
    # lr vs beta2
    pvt = agg.pivot_table(index="beta2",columns="lr",values="best_val",aggfunc="min")
    plt.figure(); plt.imshow(pvt.values,aspect="auto")
    plt.xticks(range(len(pvt.columns)), [str(x) for x in pvt.columns], rotation=45)
    plt.yticks(range(len(pvt.index)), [str(x) for x in pvt.index]); plt.colorbar(label="val loss")
    plt.title(f"{dataset} adam lr vs beta2"); plt.tight_layout()
    plt.savefig(outdir/"heatmap_adam_lr_beta2.png", dpi=200); plt.close()
    
    print(f"✓ Generated heatmaps for {dataset}")

for ds in ["hotel","accidents"]:
    heatmaps(ds)
print("✓ Part-2 Ultra heatmaps updated.")
PY

# 5) Optional: tiny 3-seed stability re-run (Adam, SGD): keeps Ultra rules & makes stability plots
echo "Running stability analysis for ultra hotel dataset..."
python scripts/run_part2_stability_fast.py --cfg configs/ultra_hotel.yaml --seeds 1 2 3 --budget 300 --mode ultra

echo "Running stability analysis for ultra accidents dataset..."
python scripts/run_part2_stability_fast.py --cfg configs/ultra_accidents.yaml --seeds 1 2 3 --budget 300 --mode ultra

echo "Generating stability plots..."
python scripts/plot_part2_stability_fast.py --dataset hotel --mode ultra
python scripts/plot_part2_stability_fast.py --dataset accidents --mode ultra

# 6) Print LaTeX rows for your Part-2 tables (reads the updated ablation_summary.json)
echo "Generating LaTeX table rows..."
python - <<'PY'
import yaml, json
from pathlib import Path

def primary(ds, metrics):
    if ds=="hotel":
        for k in ["f1","acc","auroc","prauc"]:
            if k in metrics: return k, metrics[k]
    else:
        for k in ["f1_macro","acc","auroc_ovr"]:
            if k in metrics: return k, metrics[k]
    return ("", list(metrics.values())[0] if metrics else None)

def best_rows(ds):
    abl = Path(f"results/ultra/{ds}/part2/ablation_summary.json")
    if not abl.exists():
        print(f"Warning: {abl} does not exist, skipping LaTeX generation for {ds}")
        return
        
    runs = json.loads(abl.read_text()).get("runs",[])
    if not runs:
        print(f"Warning: No runs found in {abl}, skipping LaTeX generation for {ds}")
        return
        
    by = {}
    for r in runs: by.setdefault(r["opt"],[]).append(r)
    order = ["sgd","momentum","nesterov","adam","adam_nobias","adam_beta1_zero","adamw"]
    
    for opt in order:
        lst = by.get(opt,[])
        if not lst: 
            print(f"{opt} & -- & -- & >\\,budget & -- \\\\")
            continue
        lst2 = [r for r in lst if r.get("best_val") not in [None, float('inf')]]
        if not lst2: 
            print(f"{opt} & -- & -- & >\\,budget & {lst[0].get('grad_evals','--')} \\\\")
            continue
        rmin = min(lst2, key=lambda r: r["best_val"])
        mkey,mval = primary(ds, rmin.get("test_metrics",{}))
        opt_escaped = opt.replace('_','\\_')
        print(f"{opt_escaped} & {rmin['best_val']:.3f} & {mval:.3f} & >\\,budget? & {rmin.get('grad_evals','--')} \\\\")

print("% ---- LaTeX rows for Part 2 (Hotel) ----")
best_rows("hotel")
print("% ---- LaTeX rows for Part 2 (Accidents) ----")
best_rows("accidents")
PY

echo "=== Ultra Mode Part 2 Analysis Complete ==="
