import argparse, time, yaml, math, torch
from torch.utils.data import DataLoader, TensorDataset
from olreport.data.loaders import load_dataset
from olreport.models.factory import build_model

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", required=True)
args = ap.parse_args()

cfg = yaml.safe_load(open(args.cfg, "r"))
bundle = load_dataset(cfg)

# pick MPS if available
if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = build_model(cfg, bundle).to(device)
model.train()

batch_size = cfg.get("batch_size", 1024)
val_every = int(cfg.get("val_every_steps", 100))

train = TensorDataset(bundle["X_train"]["num"], bundle["X_train"]["cat"], bundle["y_train"])
val   = TensorDataset(bundle["X_val"]["num"],   bundle["X_val"]["cat"],   bundle["y_val"])
dl_train = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0)
dl_val   = DataLoader(val,   batch_size=batch_size, shuffle=False, num_workers=0)

crit_bin = torch.nn.BCEWithLogitsLoss()
crit_mc  = torch.nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

# warmup a few steps
for i, (n, c, y) in enumerate(dl_train):
    n, c, y = n.to(device), c.to(device), y.to(device)
    opt.zero_grad(set_to_none=True)
    logits = model({"num": n, "cat": c})
    if logits.dim()==1 or logits.shape[1]==1:
        loss = crit_bin(logits.view(-1,1), y.float().view(-1,1))
    else:
        loss = crit_mc(logits, y)
    loss.backward(); opt.step()
    if i >= 10: break

# measure one grad step
n, c, y = next(iter(dl_train))
n, c, y = n.to(device), c.to(device), y.to(device)
if device.type == "cuda": torch.cuda.synchronize()
t0 = time.time()
opt.zero_grad(set_to_none=True)
logits = model({"num": n, "cat": c})
if logits.dim()==1 or logits.shape[1]==1:
    loss = crit_bin(logits.view(-1,1), y.float().view(-1,1))
else:
    loss = crit_mc(logits, y)
loss.backward(); opt.step()
if device.type == "cuda": torch.cuda.synchronize()
sec_per_grad = time.time() - t0

# measure one full validation pass
model.eval()
if device.type == "cuda": torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    for n, c, y in dl_val:
        n, c = n.to(device), c.to(device)
        _ = model({"num": n, "cat": c})
if device.type == "cuda": torch.cuda.synchronize()
sec_per_val = time.time() - t0
model.train()

# counts for Part 3
budget = int(cfg["part2_ablate"]["gradient_eval_budget"])
l2_len   = len(cfg["part3_reg"]["l2_lambda_grid"])
ls_len   = len(cfg["part3_reg"]["label_smoothing"])
noise_len= len(cfg["part3_reg"]["input_noise_std"])
runs_part3 = 1 + l2_len + ls_len + noise_len + 1  # baseline plus grids plus combo
val_passes_per_run = max(1, budget // max(1, val_every))
part3_grad_steps = runs_part3 * budget
part3_val_passes = runs_part3 * val_passes_per_run

# counts for Part 4
ro_budget_ratio = float(cfg["part4"]["ro_budget_ratio"])
ro_func_evals = int(cfg["part1_ro"]["max_func_evals"] * ro_budget_ratio)
batches_per_val = math.ceil(len(bundle["y_val"]) / batch_size)
part4_grad_steps = budget   # train best combo once
part4_val_passes = ro_func_evals   # each RO eval is one val pass

# print results
print(f"Device: {device}")
print(f"Sec per grad step: {sec_per_grad:.6f}")
print(f"Sec per full validation: {sec_per_val:.6f}")
print(f"Part 3 runs: {runs_part3}")
print(f"Part 3 total grad steps: {part3_grad_steps}")
print(f"Part 3 total validation passes: {part3_val_passes}")
print(f"Part 4 grad steps: {part4_grad_steps}")
print(f"Part 4 RO function evals: {ro_func_evals}")
print(f"Estimated seconds Part 3: {part3_grad_steps * sec_per_grad + part3_val_passes * sec_per_val:.1f}")
print(f"Estimated seconds Part 4: {part4_grad_steps * sec_per_grad + part4_val_passes * sec_per_val:.1f}")
