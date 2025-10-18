
import argparse, json
from pathlib import Path
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["hotel","accidents"])
args = ap.parse_args()

base = Path(f"results/{args.dataset}/part1")
histories = []
for name in ["rhc","sa","ga"]:
    p = base / f"{name}_history.json"
    with open(p, "r") as f:
        hist = json.load(f)
    histories.append((name, hist))

plt.figure()
for name, h in histories:
    plt.plot(h["iters"], h["best_so_far"], label=name)
plt.xlabel("Function evaluations")
plt.ylabel("Best-so-far validation loss")
plt.legend()
plt.tight_layout()
out = base / "part1_progress.png"
plt.savefig(out, dpi=200)
print("Saved", out)
