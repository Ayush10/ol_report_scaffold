
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["hotel","accidents"])
ap.add_argument("--mode", default="regular", choices=["regular", "ultra"], help="Mode: regular or ultra")
args = ap.parse_args()

mode_prefix = "ultra/" if args.mode == "ultra" else ""
p = Path(f"results/{mode_prefix}{args.dataset}/part2/stability_fast.json")
data = json.loads(p.read_text())

for opt, seeds in data.items():
    # Collect aligned steps across seeds by interpolation
    # Simplify: assume same step checkpoints across seeds as we logged every val_every_steps
    steps = None
    vals = []
    for s, traj in seeds.items():
        st = [t["step"] for t in traj]; vl = [t["val_loss"] for t in traj]
        if steps is None:
            steps = st
        vals.append(vl)
    arr = np.array(vals)  # shape: n_seeds x n_points
    med = np.median(arr, axis=0)
    q1 = np.percentile(arr, 25, axis=0)
    q3 = np.percentile(arr, 75, axis=0)
    plt.figure()
    plt.plot(steps, med, label=f"{opt} median")
    plt.fill_between(steps, q1, q3, alpha=0.3, label="IQR")
    plt.xlabel("steps")
    plt.ylabel("validation loss")
    plt.legend()
    plt.tight_layout()
    out = Path(f"results/{mode_prefix}{args.dataset}/part2/stability_{opt}_fast.png")
    plt.savefig(out, dpi=200)
    print("Saved", out)
