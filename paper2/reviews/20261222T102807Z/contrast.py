"""Reconstruct the difference in split contrasts from pooled macro F1."""
import csv
from statistics import mean
from src.paired_deltas import differences


def calculate():
    with open("results/paper2/probe/scores.csv") as f:
        rows = list(differences(list(csv.DictReader(f))))
    index = {(d["model"], d["contrast"]): d for d in rows}
    for (model, split), values in sorted(index.items()):
        if model == "majority":
            continue
        gaps = [values[k] - index["majority", split][k]
                for k in ("seed_42", "seed_43", "seed_44")]
        assert min(gaps) > 0
        yield model, split, [round(x, 6) for x in (*gaps, mean(gaps), min(gaps), max(gaps))]


if __name__ == "__main__":
    for result in calculate():
        print(*result)
