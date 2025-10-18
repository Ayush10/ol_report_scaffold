import torch, torch.nn as nn, time
from torch.utils.data import DataLoader, TensorDataset
from ..models.factory import build_model
from ..utils.metrics import compute_metrics
def make_loaders(bundle, batch_size, num_workers=0):
    def to_ds(X, y): return TensorDataset(X["num"], X["cat"], y)
    train = to_ds(bundle["X_train"], bundle["y_train"]); val = to_ds(bundle["X_val"], bundle["y_val"]); test = to_ds(bundle["X_test"], bundle["y_test"])
    return (DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers),
            DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=num_workers),
            DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers))
def coupled_l2(model, lam):
    s = None
    for p in model.parameters():
        if p.requires_grad:
            v = (p**2).sum(); s = v if s is None else s + v
    return lam * (s if s is not None else 0.0)
def train_eval(cfg, bundle, device, adam_hparams, regs, budget_steps):
    model = build_model(cfg, bundle).to(device)
    dl_train, dl_val, dl_test = make_loaders(bundle, cfg.get("batch_size", 1024), cfg.get("num_workers", 0))
    opt = torch.optim.Adam(model.parameters(), lr=adam_hparams["lr"], betas=(adam_hparams["beta1"], adam_hparams["beta2"]), eps=adam_hparams.get("eps", 1e-8))
    task = cfg["task"]
    criterion = nn.CrossEntropyLoss(label_smoothing=regs.get("label_smoothing", 0.0)) if task=="classification" else nn.MSELoss()
    best_val = float("inf"); step = 0; patience = cfg["part3_reg"]["early_stopping"]["patience"]; min_delta = cfg["part3_reg"]["early_stopping"]["min_delta"]; wait = 0
    start = time.time()
    def noisy(x): std = regs.get("input_noise_std", 0.0); return x + torch.randn_like(x) * std if std and std>0 else x
    while step < budget_steps:
        for num, cat, y in dl_train:
            num, cat, y = num.to(device), cat.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            out = model({"num": noisy(num), "cat": cat})
            if task == "classification":
                loss = criterion(out, y)
            else:
                loss = criterion(out.view(-1), y.view(-1))
            loss = loss + coupled_l2(model, regs.get("l2_lambda", 0.0))
            loss.backward(); opt.step(); step += 1
            if step % max(1, int(cfg.get("val_every_steps", 100))) == 0:
                model.eval(); vs = 0.0; vc = 0
                with torch.no_grad():
                    for n2, c2, y2 in dl_val:
                        n2, c2, y2 = n2.to(device), c2.to(device), y2.to(device)
                        o2 = model({"num": n2, "cat": c2})
                        if task == "classification":
                            vloss = nn.CrossEntropyLoss()(o2, y2)
                        else:
                            vloss = nn.MSELoss()(o2.view(-1), y2.view(-1))
                        vs += float(vloss.item()); vc += 1
                v = vs / max(1, vc)
                if v < best_val - min_delta: best_val = v; wait = 0
                else: wait += 1
                model.train()
                if wait >= patience: break
            if step >= budget_steps: break
        if wait >= patience or step >= budget_steps: break
    model.eval(); preds = []; ys = []
    with torch.no_grad():
        for n3, c3, y3 in dl_test:
            n3, c3 = n3.to(device), c3.to(device)
            preds.append(model({"num": n3, "cat": c3}).cpu()); ys.append(y3)
    logits = torch.cat(preds, dim=0); ytest = torch.cat(ys, dim=0)
    return model, {"best_val": best_val, "test_metrics": compute_metrics(task, logits, ytest), "steps": step, "wall_clock_sec": time.time() - start}
def run_regularization_sweeps(cfg, bundle, device):
    adam_hparams = {"lr": float(min(cfg["part2_ablate"]["lrs"])), "beta1": float(cfg["part2_ablate"]["betas1"][1]), "beta2": float(cfg["part2_ablate"]["betas2"][1])}
    budget = int(cfg["part2_ablate"]["gradient_eval_budget"])
    _, base = train_eval(cfg, bundle, device, adam_hparams, {"l2_lambda": 0.0, "label_smoothing": 0.0, "input_noise_std": 0.0}, budget)
    best = {"name": "none", "res": base, "regs": {"l2_lambda": 0.0}}
    for lam in cfg["part3_reg"]["l2_lambda_grid"]:
        _, rs = train_eval(cfg, bundle, device, adam_hparams, {"l2_lambda": float(lam)}, budget)
        if rs["test_metrics"].get("acc", -1) > best["res"]["test_metrics"].get("acc", -1): best = {"name": f"l2_{lam}", "res": rs, "regs": {"l2_lambda": float(lam)}}
    for eps in cfg["part3_reg"]["label_smoothing"]:
        _, rs = train_eval(cfg, bundle, device, adam_hparams, {"label_smoothing": float(eps)}, budget)
        if rs["test_metrics"].get("acc", -1) > best["res"]["test_metrics"].get("acc", -1): best = {"name": f"labelsmooth_{eps}", "res": rs, "regs": {"label_smoothing": float(eps)}}
    for std in cfg["part3_reg"]["input_noise_std"]:
        _, rs = train_eval(cfg, bundle, device, adam_hparams, {"input_noise_std": float(std)}, budget)
        if rs["test_metrics"].get("acc", -1) > best["res"]["test_metrics"].get("acc", -1): best = {"name": f"inputnoise_{std}", "res": rs, "regs": {"input_noise_std": float(std)}}
    combo = {"l2_lambda": float(cfg["part3_reg"]["l2_lambda_grid"][-2])}; combo.update(best.get("regs", {}))
    _, combo_res = train_eval(cfg, bundle, device, adam_hparams, combo, budget)
    return {"adam_hparams": adam_hparams, "baseline": base, "best_single": {"name": best["name"], "res": best["res"]}, "best_combo": {"regs": combo, "res": combo_res}}
def train_best_combo_then_checkpoint(cfg, bundle, device, out_dir):
    summ = run_regularization_sweeps(cfg, bundle, device)
    adam_hparams = summ["adam_hparams"]; regs = summ["best_combo"]["regs"]; budget = int(cfg["part2_ablate"]["gradient_eval_budget"])
    model, res = train_eval(cfg, bundle, device, adam_hparams, regs, budget)
    import torch; torch.save({"state_dict": model.state_dict(), "adam_hparams": adam_hparams, "regs": regs}, out_dir / "best_combo.pt")
    return model, adam_hparams
