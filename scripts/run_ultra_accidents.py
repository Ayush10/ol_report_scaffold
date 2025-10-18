import subprocess, sys
cmds = [
    ["python", "scripts/run_part1_ro.py", "--cfg", "configs/ultra_accidents.yaml"],
    ["python", "scripts/run_part2_ablate.py", "--cfg", "configs/ultra_accidents.yaml"],
    ["python", "scripts/run_part3_regularization_ultra.py", "--cfg", "configs/ultra_accidents.yaml"],
    ["python", "scripts/run_part4_integrated_fixed.py", "--cfg", "configs/ultra_accidents.yaml"],
]
for c in cmds:
    print(">>", " ".join(c))
    rc = subprocess.call(c)
    if rc != 0:
        sys.exit(rc)
print("ULTRA Accidents run complete")
