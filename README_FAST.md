# FAST Run Mode (Laptop-friendly)

This mode adds minimal configs and wrappers to produce assignment-compliant outputs in under ~1 hour on an Apple M1 Max, while preserving fairness and compute accounting.

## Hotel (run this first)
python scripts/run_fast_hotel.py

## US Accidents (1M sample)
- Ensure `data/raw/US_Accidents_1M_sample.csv` exists (see README for sampling script)
python scripts/run_fast_accidents.py

## What is trimmed
- Part 1: function evals reduced but RHC/SA/GA remain; same layers under the ~50k cap
- Part 2: two to three LRs, 1 momentum choice, two betas per axis, 1–2 seeds; 10k gradient steps per run
- Part 3: standard Adam using winners from Part 2; small grids for L2, label smoothing, input noise
- Part 4: RO fine-tune at 10% of Part 1 budget

Use `scripts/time_probe_all_parts.py` to price runtime on your machine before running.
