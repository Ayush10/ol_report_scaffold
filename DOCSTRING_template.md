# DOCSTRING YourGTUsername

Read only Overleaf link: <paste here>

Final commit hash: <paste your final commit SHA here>

Exact run instructions

1. Create environment and install requirements

    pip install -r requirements.txt

2. Prepare deterministic splits for both datasets

    python scripts/prepare_splits.py --dataset hotel --csv data/raw/hotel_bookings.csv --target is_canceled --task classification --seed 1337
    python scripts/prepare_splits.py --dataset accidents --csv data/raw/US_Accidents_1M_sample.csv --target Severity --task classification --seed 1337

3. Part 1 RO

    python scripts/run_part1_ro.py --cfg configs/hotel_classification.yaml
    python scripts/run_part1_ro.py --cfg configs/accidents_severity.yaml

4. Part 2 ablations

    python scripts/run_part2_ablate.py --cfg configs/hotel_classification.yaml
    python scripts/run_part2_ablate.py --cfg configs/accidents_severity.yaml

5. Part 3 regularization

    python scripts/run_part3_regularization.py --cfg configs/hotel_classification.yaml
    python scripts/run_part3_regularization.py --cfg configs/accidents_severity.yaml

6. Part 4 integrated best

    python scripts/run_part4_integrated.py --cfg configs/hotel_classification.yaml
    python scripts/run_part4_integrated.py --cfg configs/accidents_severity.yaml

Random seeds: 1337 by default and logged in splits files.
