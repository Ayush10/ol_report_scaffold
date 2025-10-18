#!/usr/bin/env python3
"""
Stream-sample exactly N rows from US_Accidents_March23.csv while guaranteeing coverage of every year.
Two passes:
  Pass 1: count rows per year (using Start_Time string's first 4 chars).
  Pass 2: single-pass selection per year with probability k_remaining / N_remaining to hit exact allocation.
Outputs:
  - Sampled CSV at --output
  - JSON allocation file next to output
  - CSV summaries of original and sampled year counts
Usage:
  python scripts/sample_us_accidents_one_million.py \
      --input data/raw/US_Accidents_March23.csv \
      --output data/raw/US_Accidents_1M_sample.csv \
      --target_rows 1000000 --seed 1337 --chunksize 250000
"""
import argparse, os, json, math
import numpy as np
import pandas as pd

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to US_Accidents_March23.csv")
    ap.add_argument("--output", required=True, help="Path to write sampled CSV")
    ap.add_argument("--target_rows", type=int, default=1000000)
    ap.add_argument("--date_col", default="Start_Time", help="Datetime-like column holding the start time")
    ap.add_argument("--chunksize", type=int, default=250000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--engine", default="c", choices=["c","python"], help="pandas CSV engine")
    return ap.parse_args()

def pass1_counts(path, date_col, chunksize, engine):
    counts = {}; total = 0
    for chunk in pd.read_csv(path, usecols=[date_col], dtype={date_col:str}, chunksize=chunksize, engine=engine, on_bad_lines="skip"):
        years = chunk[date_col].astype(str).str.slice(0,4)
        years = years.where(years.str.match(r"^\d{4}$"), other=None)
        vc = years.value_counts(dropna=True)
        for y, c in vc.items():
            counts[y] = counts.get(y, 0) + int(c)
        total += int(vc.sum())
    years_sorted = sorted([y for y in counts.keys() if y is not None])
    return counts, total, years_sorted

def allocate(counts, total, K):
    if total < K:
        raise SystemExit(f"Only {total} rows with valid years; cannot sample {K}. Reduce --target_rows.")
    years = sorted(counts.keys())
    exact = {y: counts[y] * K / total for y in years}
    base = {y: int(math.floor(exact[y])) for y in years}
    # ensure at least 1 per year present
    for y in years:
        if counts[y] > 0 and base[y] == 0:
            base[y] = 1
    s = sum(base.values())
    # largest remainder method
    if s < K:
        rem = K - s
        fracs = sorted(years, key=lambda y: (exact[y] - math.floor(exact[y])), reverse=True)
        i = 0
        while rem > 0:
            y = fracs[i % len(fracs)]
            if base[y] < counts[y]:
                base[y] += 1; rem -= 1
            i += 1
    elif s > K:
        rem = s - K
        fracs = sorted(years, key=lambda y: (exact[y] - math.floor(exact[y])), reverse=False)
        i = 0
        while rem > 0:
            y = fracs[i % len(fracs)]
            if base[y] > 1:
                base[y] -= 1; rem -= 1
            i += 1
    assert sum(base.values()) == K, "Allocation mismatch"
    for y in years:
        if base[y] > counts[y]:
            base[y] = counts[y]
    return base

def pass2_sample(input_path, output_path, date_col, chunksize, engine, alloc, counts, seed):
    rng = np.random.default_rng(seed)
    processed = {y: 0 for y in counts.keys()}
    selected = {y: 0 for y in counts.keys()}
    # write header
    pd.read_csv(input_path, nrows=0, engine=engine).to_csv(output_path, index=False)
    for chunk in pd.read_csv(input_path, chunksize=chunksize, engine=engine, on_bad_lines="skip"):
        years = chunk[date_col].astype(str).str.slice(0,4)
        mask = np.zeros(len(chunk), dtype=bool)
        for i, y in enumerate(years):
            if not isinstance(y, str) or len(y)!=4 or not y.isdigit():
                continue
            if y not in alloc or counts[y]==0:
                continue
            n_left = counts[y] - processed[y]
            need = alloc[y] - selected[y]
            if need <= 0:
                processed[y] += 1
                continue
            if rng.random() < (need / n_left):
                mask[i] = True
                selected[y] += 1
            processed[y] += 1
        if mask.any():
            chunk.loc[mask].to_csv(output_path, mode="a", header=False, index=False)
    if sum(selected.values()) != sum(alloc.values()):
        raise SystemExit(f"Selected {sum(selected.values())} != allocated {sum(alloc.values())}")
    return selected

def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    counts, total, years = pass1_counts(args.input, args.date_col, args.chunksize, args.engine)
    if not years:
        raise SystemExit("No valid year values parsed. Check --date_col or input format.")
    alloc = allocate(counts, total, args.target_rows)
    with open(os.path.splitext(args.output)[0] + "_allocation.json", "w") as f:
        json.dump({"counts": counts, "total": total, "alloc": alloc}, f, indent=2)
    selected = pass2_sample(args.input, args.output, args.date_col, args.chunksize, args.engine, alloc, counts, args.seed)
    # year summaries
    y0 = pd.Series(counts).rename("original_count")
    y1 = pd.Series(selected).rename("sampled_count")
    yr = pd.concat([y0, y1], axis=1).fillna(0).astype(int).sort_index()
    yr.to_csv(os.path.splitext(args.output)[0] + "_year_counts.csv")
    print("Done:", args.output)

if __name__ == "__main__":
    main()
