
import argparse, json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["hotel","accidents"])
ap.add_argument("--mode", default="regular", choices=["regular", "ultra"], help="Mode: regular or ultra")
args = ap.parse_args()

mode_prefix = "ultra/" if args.mode == "ultra" else ""
p = Path(f"results/{mode_prefix}{args.dataset}/part2/ablation_summary.json")
runs = json.loads(p.read_text())["runs"]
df = pd.json_normalize(runs)

# Filter Adam variants
adam_variants = ["adam","adam_nobias","adam_beta1_zero","adamw"]
for var in adam_variants:
    d = df[df["opt"]==var].copy()
    if d.empty:
        continue
    # aggregate by median best_val across seeds
    d["lr"] = d["hparams.lr"]
    d["beta1"] = d["hparams.beta1"].fillna(0.0)
    d["beta2"] = d["hparams.beta2"].fillna(0.0)
    agg = d.groupby(["lr","beta1","beta2"], as_index=False)["best_val"].median()

    # Heatmap over (lr, beta1)
    pivot1 = agg.pivot_table(index="beta1", columns="lr", values="best_val", aggfunc="min")
    plt.figure()
    plt.imshow(pivot1.values, aspect="auto")
    plt.xticks(range(len(pivot1.columns)), [str(x) for x in pivot1.columns], rotation=45)
    plt.yticks(range(len(pivot1.index)), [str(x) for x in pivot1.index])
    plt.colorbar(label="val loss (lower better)")
    plt.title(f"{args.dataset} {var} heatmap (lr vs beta1)")
    plt.tight_layout()
    out1 = Path(f"results/{mode_prefix}{args.dataset}/part2/heatmap_{var}_lr_beta1.png")
    plt.savefig(out1, dpi=200)

    # Heatmap over (lr, beta2)
    pivot2 = agg.pivot_table(index="beta2", columns="lr", values="best_val", aggfunc="min")
    plt.figure()
    plt.imshow(pivot2.values, aspect="auto")
    plt.xticks(range(len(pivot2.columns)), [str(x) for x in pivot2.columns], rotation=45)
    plt.yticks(range(len(pivot2.index)), [str(x) for x in pivot2.index])
    plt.colorbar(label="val loss (lower better)")
    plt.title(f"{args.dataset} {var} heatmap (lr vs beta2)")
    plt.tight_layout()
    out2 = Path(f"results/{mode_prefix}{args.dataset}/part2/heatmap_{var}_lr_beta2.png")
    plt.savefig(out2, dpi=200)
    print("Saved", out1, out2)
