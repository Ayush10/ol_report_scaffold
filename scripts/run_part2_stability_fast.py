
import argparse, yaml, json, time
from pathlib import Path
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from olreport.data.loaders import load_dataset
from olreport.models.factory import build_model
from olreport.utils.device import get_device

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", required=True)
ap.add_argument("--opts", nargs="+", default=["sgd","adam"])
ap.add_argument("--seeds", nargs="+", type=int, default=[1,2,3])
ap.add_argument("--budget", type=int, default=3000)
ap.add_argument("--mode", default="regular", choices=["regular", "ultra"], help="Mode: regular or ultra")
args = ap.parse_args()

cfg = yaml.safe_load(open(args.cfg, "r"))
bundle = load_dataset(cfg)
device = get_device(cfg.get("device","auto"))

def make_loaders(bs):
    train = TensorDataset(bundle["X_train"]["num"], bundle["X_train"]["cat"], bundle["y_train"])
    val   = TensorDataset(bundle["X_val"]["num"],   bundle["X_val"]["cat"],   bundle["y_val"])
    return DataLoader(train, batch_size=bs, shuffle=True, num_workers=0), DataLoader(val, batch_size=bs, shuffle=False, num_workers=0)

def do_one(opt_kind, seed, budget):
    torch.manual_seed(seed)
    model = build_model(cfg, bundle).to(device)
    dl_tr, dl_val = make_loaders(cfg.get("batch_size", 1024))
    if opt_kind == "sgd":
        optim = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    elif opt_kind == "adam":
        optim = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999))
    else:
        raise SystemExit("Unsupported opt for stability-fast")
    crit_bin = nn.BCEWithLogitsLoss(); crit_mc = nn.CrossEntropyLoss(); task = cfg["task"]
    traj = []
    steps = 0
    while steps < budget:
        for n,c,y in dl_tr:
            n,c,y = n.to(device), c.to(device), y.to(device)
            optim.zero_grad(set_to_none=True)
            out = model({"num": n, "cat": c})
            if task=="classification":
                loss = crit_bin(out.view(-1,1), y.float().view(-1,1)) if (out.dim()==1 or out.shape[1]==1) else crit_mc(out, y)
            else:
                loss = nn.MSELoss()(out.view(-1), y.view(-1))
            loss.backward(); optim.step(); steps += 1
            if steps % max(1, int(cfg.get("val_every_steps", 100))) == 0:
                # val
                model.eval()
                vs=0.0; vc=0
                with torch.no_grad():
                    for n2,c2,y2 in dl_val:
                        n2,c2,y2 = n2.to(device), c2.to(device), y2.to(device)
                        o2 = model({"num": n2, "cat": c2})
                        if task=="classification":
                            vloss = crit_bin(o2.view(-1,1), y2.float().view(-1,1)) if (o2.dim()==1 or o2.shape[1]==1) else crit_mc(o2, y2)
                        else:
                            vloss = nn.MSELoss()(o2.view(-1), y2.view(-1))
                        vs += float(vloss.item()); vc += 1
                traj.append({"step": steps, "val_loss": vs/max(1,vc)}); model.train()
            if steps >= budget: break
        if steps >= budget: break
    return traj

outdir = Path(f"results/{args.mode}/{cfg['dataset']}/part2" if args.mode == "ultra" else f"results/{cfg['dataset']}/part2"); outdir.mkdir(parents=True, exist_ok=True)
log = {}
for opt in args.opts:
    log[opt] = {}
    for s in args.seeds:
        log[opt][str(s)] = do_one(opt, s, args.budget)

with open(outdir/"stability_fast.json","w") as f:
    json.dump(log, f, indent=2)
print("Wrote", outdir/"stability_fast.json")
