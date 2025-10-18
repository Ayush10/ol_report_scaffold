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
    outdir = Path(f"results/{cfg['dataset']}/part3"); outdir.mkdir(parents=True, exist_ok=True)

    summary = run_regularization_sweeps(cfg, bundle, device)
    with open(outdir / "regularization_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Part 3 done")

if __name__ == "__main__":
    main()
