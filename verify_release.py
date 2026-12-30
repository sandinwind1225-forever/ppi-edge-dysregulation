"""Verify the JAD A release files and headline result counts."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read_table(name):
    with (ROOT / "results" / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def ranked_edges(rows):
    return [(int(row["rank_main"]), row["source"], row["target"]) for row in rows]


def main():
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, path = line.split("  ", 1)
        with (ROOT / path).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise SystemExit(f"Checksum mismatch: {path}")
    primary = read_table("Table_S2_Primary_candidates.csv")
    top = read_table("Table_S1_Top_100.csv")
    table1 = read_table("Table_1_Tier_1.csv")
    tier1 = [row for row in top if row["tier"] == "1"]
    if ranked_edges(top) != ranked_edges(primary[:100]) or ranked_edges(tier1) != ranked_edges(table1):
        raise SystemExit("Candidate and Tier 1 identifiers do not agree.")
    if len(primary) != 1231 or Counter(row["tier"] for row in top) != {
        "1": 24, "2": 36, "3": 32, "4": 8,
    }:
        raise SystemExit("Unexpected candidate or tier counts.")
    if sum(row["all_three_ci_exclude_zero"].lower() == "true" for row in tier1) != 9:
        raise SystemExit("Unexpected Tier 1 interval count.")
    gates = json.loads((ROOT / "results/analysis_checks/gates.json").read_text(encoding="utf-8"))
    if tuple(gates[key] for key in ("main", "without_g1", "without_g2", "without_g3")) != (
        1231, 1241, 2609, 1373,
    ):
        raise SystemExit("Unexpected gate omission counts.")
    print("Verified release checksums, 1,231 candidates, tiers 24/36/32/8, and nine Tier 1 interval flags.")


if __name__ == "__main__":
    main()
