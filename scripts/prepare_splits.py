import argparse, os, json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hotel", "accidents"])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--task", required=True, choices=["classification", "regression"])
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--val_size", type=float, default=0.1)
    ap.add_argument("--test_size", type=float, default=0.2)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    if args.task == "classification":
        stratify = df[args.target].astype("category").cat.codes
    else:
        stratify = None

    idx_all = np.arange(len(df))
    idx_trainval, idx_test = train_test_split(
        idx_all, test_size=args.test_size, random_state=args.seed,
        stratify=stratify if stratify is not None else None
    )

    if args.task == "classification":
        strat_tv = stratify.iloc[idx_trainval]
    else:
        strat_tv = None

    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=args.val_size/(1.0 - args.test_size), random_state=args.seed,
        stratify=strat_tv if strat_tv is not None else None
    )

    splits = {
        "seed": args.seed,
        "dataset": args.dataset,
        "csv": os.path.abspath(args.csv),
        "target": args.target,
        "task": args.task,
        "indices": {
            "train": sorted([int(i) for i in idx_train]),
            "val": sorted([int(i) for i in idx_val]),
            "test": sorted([int(i) for i in idx_test]),
        }
    }

    Path("data/splits").mkdir(parents=True, exist_ok=True)
    outp = f"data/splits/{args.dataset}_splits.json"
    with open(outp, "w") as f:
        json.dump(splits, f, indent=2)
    print("Wrote splits to", outp)

if __name__ == "__main__":
    main()
