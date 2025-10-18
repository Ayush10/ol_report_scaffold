import numpy as np, torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score, mean_absolute_error, mean_squared_error, r2_score
def compute_metrics(task, logits, y_true):
    if task == "classification":
        if logits.dim() == 1 or logits.shape[1] == 1:
            probs = torch.sigmoid(logits.view(-1)).numpy(); y = y_true.numpy()
            y_pred = (probs >= 0.5).astype("int64"); acc = float(accuracy_score(y, y_pred)); f1 = float(f1_score(y, y_pred))
            try: auroc = float(roc_auc_score(y, probs))
            except Exception: auroc = float("nan")
            try: prauc = float(average_precision_score(y, probs))
            except Exception: prauc = float("nan")
            return {"acc": acc, "f1": f1, "auroc": auroc, "prauc": prauc}
        else:
            probs = torch.softmax(logits, dim=1).numpy(); y = y_true.numpy(); y_pred = probs.argmax(axis=1)
            acc = float(accuracy_score(y, y_pred)); f1m = float(f1_score(y, y_pred, average="macro"))
            try: auroc = float(roc_auc_score(y, probs, multi_class="ovr"))
            except Exception: auroc = float("nan")
            return {"acc": acc, "f1_macro": f1m, "auroc_ovr": auroc}
    else:
        y = y_true.numpy().astype("float64"); preds = logits.view(-1).detach().numpy().astype("float64")
        mae = float(mean_absolute_error(y, preds)); mse = float(mean_squared_error(y, preds)); r2 = float(r2_score(y, preds))
        return {"mae": mae, "mse": mse, "r2": r2}
