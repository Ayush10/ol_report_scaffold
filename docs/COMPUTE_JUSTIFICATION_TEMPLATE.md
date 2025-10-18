# Compute Justification (Laptop Constraints)

Hardware
- Apple M1 Pro / M1 Max, 32 GB RAM, device=mps
- Single-machine environment; no access to multi-GPU cluster

Observed limits
- Training memory pressure above batch sizes > 2048 on US Accidents 1M
- Wall-clock per gradient step measured by scripts/time_probe_all_parts.py

Mitigations applied
- Reduced optimizer grids and seeds in Part 2, two-stage screen then head-to-head
- Smaller RO function-eval budgets in Part 1 while keeping algorithms identical (RHC/SA/GA)
- Fixed Adam hyperparameters in Part 3 from Part 2 winners; ran limited regularizer grid
- Kept identical budgets across head-to-head comparisons and reported true eval counts and wall-clock
- Used mps device for acceleration and num_workers=0 to avoid overhead

Justification for <80% rows on large dataset (if needed)
- Use the included `scripts/sample_us_accidents_one_million.py` to ensure >= 1,000,000 rows (>= 15% typical release)
- If unable to reach 80% due to RAM, document exact RAM usage, batch size caps, and any chunking attempts

Reproducibility
- Seeds, splits, exact commands, and environment versions included in DOCSTRING and logs
