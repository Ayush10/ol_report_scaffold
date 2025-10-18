import torch.nn as nn
from .mlp_tabular import TabularNet
def build_model(cfg, bundle):
    m = cfg["model"]
    if m["name"] == "TabularNet":
        return TabularNet(
            numeric_dim=bundle["numeric_dim"],
            cat_cardinalities=[m.get("cat_bucket_sizes", 64)] * len(bundle["categorical_cols"]),
            hidden_sizes=m.get("hidden_sizes", [256, 128]),
            activation=m.get("activation", "relu"),
            dropout=m.get("dropout", 0.0),
            num_classes=m.get("num_classes", bundle.get("num_classes"))
        )
    raise ValueError("Unknown model " + m["name"])
def _linear_layers(model: nn.Module): return [m for m in model.modules() if isinstance(m, nn.Linear)]
def last_k_param_tensors(model: nn.Module, k: int):
    layers = _linear_layers(model); 
    if len(layers) < k: k = len(layers)
    params = []
    for layer in layers[-k:]:
        params.append(layer.weight)
        if layer.bias is not None: params.append(layer.bias)
    return params
def count_last_k_params(model: nn.Module, k: int): return sum(p.numel() for p in last_k_param_tensors(model, k))
def vector_from_last_k(model: nn.Module, k: int):
    import torch; vecs = [p.detach().cpu().view(-1) for p in last_k_param_tensors(model, k)]
    return torch.cat(vecs).clone() if vecs else torch.tensor([], dtype=torch.float32)
def apply_vector_to_last_k(model: nn.Module, k: int, vec):
    import torch
    with torch.no_grad():
        off = 0
        for p in last_k_param_tensors(model, k):
            n = p.numel(); p.copy_(vec[off:off+n].view_as(p)); off += n
    return model
