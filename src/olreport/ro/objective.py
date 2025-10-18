import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from ..models.factory import apply_vector_to_last_k
class ValidationObjective:
    def __init__(self, model, data, device, task, l2_lambda=0.0, last_k_layers=2):
        self.model = model; self.data = data; self.device = device; self.task = task; self.last_k_layers = last_k_layers
        ds = TensorDataset(data["X_val"]["num"], data["X_val"]["cat"], data["y_val"])
        self.val_loader = DataLoader(ds, batch_size=4096, shuffle=False); self.func_evals = 0
    @torch.no_grad()
    def evaluate(self, vec):
        apply_vector_to_last_k(self.model, self.last_k_layers, vec); self.model.eval()
        loss = 0.0; c = 0
        for num, cat, y in self.val_loader:
            num, cat, y = num.to(self.device), cat.to(self.device), y.to(self.device)
            logits = self.model({"num": num, "cat": cat})
            if self.task == "classification":
                if logits.dim()==1 or logits.shape[1]==1: l = nn.BCEWithLogitsLoss()(logits.view(-1,1), y.float().view(-1,1))
                else: l = nn.CrossEntropyLoss()(logits, y)
            else:
                l = nn.MSELoss()(logits.view(-1), y.view(-1))
            loss += float(l.item()); c += 1
        self.func_evals += 1
        return loss / max(1, c)
