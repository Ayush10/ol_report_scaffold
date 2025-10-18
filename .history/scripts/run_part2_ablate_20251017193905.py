import argparse, yaml, json
from pathlib import Path
from olreport.utils.seed import set_all_seeds
from olreport.utils.device import get_device
from olreport.data.loaders import load_dataset
from olreport.trainers.ablation import run_all_ablation

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--mode", default="regular", choices=["regular", "ultra"], help="Mode: regular or ultra")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.cfg, "r"))
    set_all_seeds(cfg.get("seed", 1337))
    device = get_device(cfg.get("device", "auto"))
    bundle = load_dataset(cfg)
    
    # Use ultra mode directory structure
    if args.mode == "ultra":
        outdir = Path(f"results/ultra/{cfg['dataset']}/part2")
    else:
        outdir = Path(f"results/{cfg['dataset']}/part2")
    outdir.mkdir(parents=True, exist_ok=True)

    summary = run_all_ablation(cfg, bundle, device)
    with open(outdir / "ablation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Part 2 done ({args.mode} mode)")

if __name__ == "__main__":
    main()
