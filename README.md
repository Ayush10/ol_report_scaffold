# OL Report Scaffold

This repository provides a minimal, reproducible scaffold to run the experiments required for the CS7641 Optimization and Uncertainty in Learning report.

## Quick start

1. Create a Python 3.10 or 3.11 environment, then install requirements:

```
pip install -r requirements.txt
```

2. Place datasets as CSV files:

- Hotel Booking Demand: `data/raw/hotel_bookings.csv`
- US Accidents (full): `data/raw/US_Accidents_March23.csv`

3. Create fixed splits and cached preprocessing for each dataset. Examples below use classification targets you can change in configs.

```
python scripts/prepare_splits.py --dataset hotel --csv data/raw/hotel_bookings.csv --target is_canceled --task classification --seed 1337
python scripts/prepare_splits.py --dataset accidents --csv data/raw/US_Accidents_1M_sample.csv --target Severity --task classification --seed 1337
```

4. Part 1 Randomized optimization on last layers

```
python scripts/run_part1_ro.py --cfg configs/hotel_classification.yaml
python scripts/run_part1_ro.py --cfg configs/accidents_severity.yaml
```

5. Part 2 Optimizer ablations

```
python scripts/run_part2_ablate.py --cfg configs/hotel_classification.yaml
python scripts/run_part2_ablate.py --cfg configs/accidents_severity.yaml
```

6. Part 3 Regularization on standard Adam

```
python scripts/run_part3_regularization.py --cfg configs/hotel_classification.yaml
python scripts/run_part3_regularization.py --cfg configs/accidents_severity.yaml
```

7. Optional Part 4 integrated best

```
python scripts/run_part4_integrated.py --cfg configs/hotel_classification.yaml
python scripts/run_part4_integrated.py --cfg configs/accidents_severity.yaml
```

Artifacts and logs are written under `results/<dataset>/<part>/...` including JSON logs and PNG figures you can drop into your LaTeX report.

---

## US Accidents 1M sampler (all years covered)

Create a 1,000,000-row sample from `US_Accidents_March23.csv` covering **all** years proportionally.

```
python scripts/sample_us_accidents_one_million.py   --input data/raw/US_Accidents_March23.csv   --output data/raw/US_Accidents_1M_sample.csv   --target_rows 1000000   --date_col Start_Time   --chunksize 250000   --seed 1337
```

Outputs:
- `data/raw/US_Accidents_1M_sample.csv` sampled rows
- `data/raw/US_Accidents_1M_sample_allocation.json` per-year allocation
- `data/raw/US_Accidents_1M_sample_year_counts.csv` original vs sampled counts per year
