import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from ..models.factory import build_model
from ..optim.adam_nobias import AdamNoBias
from ..utils.metrics import compute_metrics
def make_loaders(bundle, batch_size, num_workers=0):
    def to_ds(X, y): return TensorDataset(X["num"], X["cat"], y)
    train = to_ds(bundle["X_train"], bundle["y_train"]); val = to_ds(bundle["X_val"], bundle["y_val"]); test = to_ds(bundle["X_test"], bundle["y_test"])
    return (DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers),
            DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=num_workers),
            DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers))
def forward_model(model, num, cat): return model({"num": num, "cat": cat})
def train_one(cfg, bundle, device, opt_kind, hparams, eval_budget, threshold):
    model = build_model(cfg, bundle).to(device); task = cfg["task"]; batch_size = cfg.get("batch_size", 1024)
    dl_train, dl_val, dl_test = make_loaders(bundle, batch_size, cfg.get("num_workers", 0))
    if opt_kind == "sgd":
        optim = torch.optim.SGD(model.parameters(), lr=hparams["lr"])
    elif opt_kind == "momentum":
        optim = torch.optim.SGD(model.parameters(), lr=hparams["lr"], momentum=hparams["momentum"])
    elif opt_kind == "nesterov":
        optim = torch.optim.SGD(model.parameters(), lr=hparams["lr"], momentum=hparams["momentum"], nesterov=True)
    elif opt_kind == "adam":
        optim = torch.optim.Adam(model.parameters(), lr=hparams["lr"], betas=(hparams["beta1"], hparams["beta2"]), eps=1e-8)
    elif opt_kind == "adam_nobias":
        optim = AdamNoBias(model.parameters(), lr=hparams["lr"], betas=(hparams["beta1"], hparams["beta2"]), eps=1e-8)
    elif opt_kind == "adam_beta1_zero":
        optim = torch.optim.Adam(model.parameters(), lr=hparams["lr"], betas=(0.0, hparams["beta2"]), eps=1e-8)
    elif opt_kind == "adamw":
        optim = torch.optim.AdamW(model.parameters(), lr=hparams["lr"], betas=(hparams["beta1"], hparams["beta2"]), eps=1e-8)
    else:
        raise ValueError("Unknown optimizer " + opt_kind)
    if task == "classification":
        criterion_bin = nn.BCEWithLogitsLoss(); criterion_mc = nn.CrossEntropyLoss()
    else:
        criterion_reg = nn.MSELoss()
    best_val = float("inf"); grad_evals = 0; step = 0
    while grad_evals < eval_budget:
        for num, cat, y in dl_train:
            num, cat, y = num.to(device), cat.to(device), y.to(device)
            optim.zero_grad(set_to_none=True)
            logits = forward_model(model, num, cat)
            if task == "classification":
                if logits.dim() == 1 or logits.shape[1] == 1: loss = criterion_bin(logits.view(-1,1), y.float().view(-1,1))
                else: loss = criterion_mc(logits, y)
            else:
                loss = criterion_reg(logits.view(-1), y.view(-1))
            loss.backward(); optim.step(); grad_evals += 1; step += 1
            if step % max(1, int(cfg.get("val_every_steps", 100))) == 0:
                model.eval(); vs = 0.0; vc = 0
                with torch.no_grad():
                    for n2, c2, y2 in dl_val:
                        n2, c2, y2 = n2.to(device), c2.to(device), y2.to(device)
                        o2 = forward_model(model, n2, c2)
                        if task == "classification":
                            vloss = criterion_bin(o2.view(-1,1), y2.float().view(-1,1)) if (o2.dim()==1 or o2.shape[1]==1) else criterion_mc(o2, y2)
                        else:
                            vloss = criterion_reg(o2.view(-1), y2.view(-1))
                        vs += float(vloss.item()); vc += 1
                vmean = vs / max(1, vc); best_val = min(best_val, vmean); model.train()
            if grad_evals >= eval_budget: break
        if grad_evals >= eval_budget: break
    model.eval(); preds = []; ys = []
    with torch.no_grad():
        for n3, c3, y3 in dl_test:
            n3, c3 = n3.to(device), c3.to(device)
            preds.append(forward_model(model, n3, c3).cpu()); ys.append(y3)
    logits = torch.cat(preds, dim=0); ytest = torch.cat(ys, dim=0)
    return {"best_val": best_val, "test_metrics": compute_metrics(task, logits, ytest), "grad_evals": grad_evals}
def run_all_ablation(cfg, bundle, device):
    budget = int(cfg["part2_ablate"]["gradient_eval_budget"]); seeds = cfg["part2_ablate"].get("seeds", [1,2,3])
    lr_grid = cfg["part2_ablate"]["lrs"]; mom_grid = cfg["part2_ablate"]["momentums"]; b1_grid = cfg["part2_ablate"]["betas1"]; b2_grid = cfg["part2_ablate"]["betas2"]
    results = {"runs": []}
    for opt in ["sgd", "momentum", "nesterov", "adam", "adam_nobias", "adam_beta1_zero", "adamw"]:
        if opt in ["sgd", "momentum", "nesterov"]:
            for lr in lr_grid:
                moms = [0.0] if opt=="sgd" else mom_grid
                for m in moms:
                    for seed in seeds:
                        torch.manual_seed(seed)
                        out = train_one(cfg, bundle, device, opt, {"lr": float(lr), "momentum": float(m)}, budget, float(cfg["threshold_val_loss"]))
                        results["runs"].append({"opt": opt, "hparams": {"lr": float(lr), "momentum": float(m)}, "seed": seed, **out})
        else:
            for lr in lr_grid:
                for b1 in b1_grid:
                    for b2 in b2_grid:
                        for seed in seeds:
                            torch.manual_seed(seed)
                            out = train_one(cfg, bundle, device, opt, {"lr": float(lr), "beta1": float(b1), "beta2": float(b2)}, budget, float(cfg["threshold_val_loss"]))
                            results["runs"].append({"opt": opt, "hparams": {"lr": float(lr), "beta1": float(b1), "beta2": float(b2)}, "seed": seed, **out})
    return results
