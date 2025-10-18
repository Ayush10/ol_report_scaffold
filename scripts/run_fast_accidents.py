import subprocess, sys
cmds = [
    ["python", "scripts/run_part1_ro.py", "--cfg", "configs/fast_accidents.yaml"],
    ["python", "scripts/run_part2_ablate.py", "--cfg", "configs/fast_accidents.yaml"],
    ["python", "scripts/run_part3_regularization.py", "--cfg", "configs/fast_accidents.yaml"],
    ["python", "scripts/run_part4_integrated_fixed.py", "--cfg", "configs/fast_accidents.yaml"],
]
for c in cmds:
    print(">>", " ".join(c))
    rc = subprocess.call(c)
    if rc != 0:
        sys.exit(rc)
print("FAST Accidents run complete")
