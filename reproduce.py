"""Run the JAD A phases against the versioned project inputs."""

import argparse
from pathlib import Path
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--public-dir", required=True, type=Path)
    options = parser.parse_args()
    root = Path(__file__).resolve().parent
    data_root = options.data_root.resolve()
    public_dir = options.public_dir.resolve()
    if not data_root.is_dir():
        parser.error(f"Input directory does not exist: {data_root}")
    if not (public_dir / "GSE118553_full.gz").is_file():
        parser.error(f"Place GSE118553_full.gz in {public_dir}")
    stage2 = root / "02_screening_and_ranking"
    stage3 = root / "03_cross_region_validation"
    stage4 = root / "04_network_and_external_validation"
    for stage in (stage2, stage3, stage4):
        if (stage / "results").exists():
            parser.error(f"Use a fresh copy of the release. Existing output: {stage / 'results'}")

    env = os.environ.copy()
    env.update(JAD_DATA=str(data_root), JAD_PUBLIC=str(public_dir), JAD_OUT="results")
    commands = [
        [stage2 / "rebuild.py", "--root", data_root, "--out", stage2 / "results"],
        [stage3 / "phase3.py", "--root", data_root, "--out", stage3 / "results"],
        *[[stage4 / name] for name in (
            "network.py", "external.py", "correct_gse.py", "sensitivity.py",
            "screen.py", "check_118553.py", "plot.py",
        )],
    ]
    for command in commands:
        print(f"Running {command[0].name}", flush=True)
        subprocess.run([sys.executable, "-B", *map(str, command)], cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
