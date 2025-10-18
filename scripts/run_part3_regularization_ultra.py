import argparse, yaml, json, copy
from pathlib import Path
from olreport.utils.seed import set_all_seeds
from olreport.utils.device import get_device
from olreport.data.loaders import load_dataset
from olreport.trainers.regularization import train_eval

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.cfg, "r"))
    set_all_seeds(cfg.get("seed", 1337))
    device = get_device(cfg.get("device", "auto"))
    bundle = load_dataset(cfg)
    outdir = Path(f"results/{cfg['dataset']}/part3"); outdir.mkdir(parents=True, exist_ok=True)

    adam_hparams = {
        "lr": float(cfg["part2_ablate"]["lrs"][0]),
        "beta1": float(cfg["part2_ablate"]["betas1"][0]),
        "beta2": float(cfg["part2_ablate"]["betas2"][0]),
        "eps": 1e-8
    }
    budget = int(cfg["part2_ablate"]["gradient_eval_budget"])

    base_cfg = copy.deepcopy(cfg); base_cfg["model"]["dropout"] = 0.0
    _, base = train_eval(base_cfg, bundle, device, adam_hparams, {"l2_lambda": 0.0, "label_smoothing": 0.0, "input_noise_std": 0.0}, budget)

    # L2
    l2_best = {"name": "l2_0.0", "res": base}
    for lam in cfg["part3_reg"]["l2_lambda_grid"]:
        _, res = train_eval(base_cfg, bundle, device, adam_hparams, {"l2_lambda": float(lam)}, budget)
        if res["best_val"] < l2_best["res"]["best_val"]:
            l2_best = {"name": f"l2_{lam}", "res": res, "regs": {"l2_lambda": float(lam)}}

    # Label smoothing
    ls_best = {"name":"labelsmooth_0.0", "res": base}
    for eps in cfg["part3_reg"]["label_smoothing"]:
        _, res = train_eval(base_cfg, bundle, device, adam_hparams, {"label_smoothing": float(eps)}, budget)
        if res["best_val"] < ls_best["res"]["best_val"]:
            ls_best = {"name": f"labelsmooth_{eps}", "res": res, "regs": {"label_smoothing": float(eps)}}

    # Dropout override
    do_best = {"name":"dropout_0.0", "res": base}
    for rate in cfg["part3_reg"]["dropout"]["rates"]:
        drop_cfg = copy.deepcopy(cfg); drop_cfg["model"]["dropout"] = float(rate)
        _, res = train_eval(drop_cfg, bundle, device, adam_hparams, {"l2_lambda": 0.0}, budget)
        if res["best_val"] < do_best["res"]["best_val"]:
            do_best = {"name": f"dropout_{rate}", "res": res, "regs": {"dropout": float(rate)}}

    # Input noise
    in_best = {"name":"noise_0.0", "res": base}
    for std in cfg["part3_reg"]["input_noise_std"]:
        _, res = train_eval(base_cfg, bundle, device, adam_hparams, {"input_noise_std": float(std)}, budget)
        if res["best_val"] < in_best["res"]["best_val"]:
            in_best = {"name": f"noise_{std}", "res": res, "regs": {"input_noise_std": float(std)}}

    # Best single
    best_single = min([l2_best, ls_best, do_best, in_best], key=lambda x: x["res"]["best_val"])

    # Best combo: L2 + winner if not L2
    combo_regs = {"l2_lambda": float(cfg["part3_reg"]["l2_lambda_grid"][-1])}
    combo_cfg = base_cfg
    if best_single["name"].startswith("labelsmooth"):
        combo_regs["label_smoothing"] = float(best_single["name"].split("_")[1])
    elif best_single["name"].startswith("dropout"):
        combo_cfg = copy.deepcopy(cfg); combo_cfg["model"]["dropout"] = float(best_single["name"].split("_")[1])
    elif best_single["name"].startswith("noise"):
        combo_regs["input_noise_std"] = float(best_single["name"].split("_")[1])

    _, combo_res = train_eval(combo_cfg, bundle, device, adam_hparams, combo_regs, budget)

    out = {
        "adam_hparams": adam_hparams,
        "baseline": base,
        "best_single": {"name": best_single["name"], "res": best_single["res"]},
        "best_combo": {"regs": combo_regs, "res": combo_res}
    }
    with open(outdir/"regularization_summary_ultra.json","w") as f:
        json.dump(out, f, indent=2)
    print("Wrote", outdir/"regularization_summary_ultra.json")

if __name__ == "__main__":
    main()
