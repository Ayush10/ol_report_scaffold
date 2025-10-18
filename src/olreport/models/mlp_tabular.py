import torch.nn as nn, torch
def _act(name): return {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}.get(name, nn.ReLU)()
class TabularNet(nn.Module):
    def __init__(self, numeric_dim, cat_cardinalities, hidden_sizes, activation="relu", dropout=0.0, num_classes=None):
        super().__init__()
        self.numeric_dim = int(numeric_dim)
        self.embs = nn.ModuleList([nn.Embedding(int(c), max(4, int(min(16, c//4)))) for c in (cat_cardinalities or [])])
        in_dim = self.numeric_dim + sum(e.embedding_dim for e in self.embs)
        layers = []; prev = in_dim
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), _act(activation)]
            if dropout and dropout > 0: layers.append(nn.Dropout(dropout))
            prev = h
        self.feat = nn.Sequential(*layers) if layers else nn.Identity()
        self.head = nn.Linear(prev, 1 if not num_classes or num_classes==1 else num_classes)
    def forward(self, X):
        num, cat = X["num"], X["cat"]
        if cat.shape[1] > 0 and len(self.embs) == cat.shape[1]:
            embs = [emb(cat[:, i]) for i, emb in enumerate(self.embs)]
            feat = torch.cat([num] + embs, dim=1) if embs else num
        else:
            feat = num
        z = self.feat(feat); return self.head(z)
