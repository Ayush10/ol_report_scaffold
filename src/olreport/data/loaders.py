import json, pandas as pd, numpy as np, torch
from .transforms import fit_numeric_stats, apply_numeric_stats, HashedCategoricalMapper
def load_dataset(cfg):
    csv_path = cfg["csv_path"]; splits = json.load(open(cfg["splits_path"], "r")); df = pd.read_csv(csv_path)
    target = cfg["target"]; task = cfg["task"]
    all_cols = list(df.columns); all_cols.remove(target)
    user_num = cfg["model"].get("numeric_cols"); user_cat = cfg["model"].get("categorical_cols")
    if not user_num:
        numeric_cols = [c for c in all_cols if pd.api.types.is_numeric_dtype(df[c])]
    else:
        numeric_cols = user_num
    if not user_cat:
        categorical_cols = [c for c in all_cols if df[c].dtype == "object" or str(df[c].dtype).startswith("category")]
        categorical_cols = [c for c in categorical_cols if df[c].nunique(dropna=False) <= 256]
    else:
        categorical_cols = user_cat
    idx = splits["indices"]; df_train = df.iloc[idx["train"]]; df_val = df.iloc[idx["val"]]; df_test = df.iloc[idx["test"]]
    num_stats = fit_numeric_stats(df_train, numeric_cols); bucket = int(cfg["model"].get("cat_bucket_sizes", 64))
    cat_mapper = HashedCategoricalMapper(categorical_cols, buckets=bucket, seed=splits["seed"])
    def make_X(df_part):
        num = apply_numeric_stats(df_part, numeric_cols, num_stats).astype("float32")
        if categorical_cols:
            cats = np.stack([cat_mapper.transform_col(df_part[c]) for c in categorical_cols], axis=1).astype("int64")
        else:
            cats = np.zeros((len(df_part), 0), dtype="int64")
        return {"num": torch.tensor(num), "cat": torch.tensor(cats)}
    X_train = make_X(df_train); X_val = make_X(df_val); X_test = make_X(df_test)
    if task == "classification":
        y_train = torch.tensor(df_train[target].astype("category").cat.codes.to_numpy(), dtype=torch.long)
        y_val = torch.tensor(df_val[target].astype("category").cat.codes.to_numpy(), dtype=torch.long)
        y_test = torch.tensor(df_test[target].astype("category").cat.codes.to_numpy(), dtype=torch.long)
        num_classes = int(max(y_train.max().item(), y_val.max().item(), y_test.max().item()) + 1)
    else:
        y_train = torch.tensor(df_train[target].to_numpy(dtype="float32")); y_val = torch.tensor(df_val[target].to_numpy(dtype="float32")); y_test = torch.tensor(df_test[target].to_numpy(dtype="float32"))
        num_classes = None
    return {"X_train": X_train, "y_train": y_train, "X_val": X_val, "y_val": y_val, "X_test": X_test, "y_test": y_test,
            "numeric_dim": len(numeric_cols), "categorical_cols": categorical_cols, "cat_bucket_sizes": [bucket for _ in categorical_cols],
            "num_classes": num_classes, "splits": splits}
