"""Independently reconstruct the first checkpoint from its upstream aggregates."""
import csv
import hashlib
import itertools
import json
from decimal import Decimal
from pathlib import Path

RECEIPT = Path("reviews/20261222T102807Z")
SOURCE = Path("results/paper2/probe/scores.csv")
EVIDENCE = json.loads((RECEIPT / "evidence.json").read_text())
REPORT = EVIDENCE["results"]["excess"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_review_chain():
    assert EVIDENCE["input_manifest_sha256"] == digest(Path("BASELINE.sha256"))
    assert REPORT["source"] == str(SOURCE)
    assert REPORT["sha256"] == digest(SOURCE)
    assert EVIDENCE["outputs"]["contrast.py"] == digest(RECEIPT / "contrast.py")
    manifest = (RECEIPT / "SHA256SUMS").read_text().splitlines()
    listed = {line.split()[1]: line.split()[0] for line in manifest}
    assert len(listed) == len(manifest) == 5
    assert set(listed) == {"claims.csv", "evidence.json", "contrast.py", "qa.txt", "CHECKPOINT.md"}
    for name, expected in listed.items():
        assert digest(RECEIPT / name) == expected


def test_excess_drop():
    with SOURCE.open() as f:
        rows = list(csv.DictReader(f))
    y = {(int(r["seed"]), r["scheme"], r["model"]): Decimal(r["macro_f1"]) for r in rows}
    seeds = [42, 43, 44]
    assert len(rows) == len(y) == 27
    assert REPORT["seed"] == seeds
    assert REPORT["order"] == ["mean", "minimum", "maximum"]
    assert set(REPORT["effect"]) == {"family", "connected"}
    for split, probe in itertools.product(["family", "connected"], ["nearest", "ridge"]):
        assert set(REPORT["effect"][split]) == {"nearest", "ridge"}
        # Difference of model advantages within split, then across splits.
        def advantage(seed, partition):
            return y[seed, partition, probe] - y[seed, partition, "majority"]
        gaps = [advantage(seed, "row") - advantage(seed, split) for seed in seeds]
        expected = [sum(gaps) / len(gaps), min(gaps), max(gaps)]
        recorded = [Decimal(str(x)) for x in REPORT["effect"][split][probe]]
        assert [round(x, 6) for x in expected] == recorded
        assert min(gaps) > 0


def test_control_and_signs():
    with Path("results/paper2/conditional_check.csv").open() as f:
        scores = list(csv.DictReader(f))
    assert set(r["target"] for r in scores if float(r["gain_vs_conditional"]) > 0) == {
        "Mek", "Akt", "PKA", "PKC"}
    assert set(r["target"] for r in scores if float(r["gain_vs_marginal"]) > 0) == {"PIP2"}
    with Path("results/paper2/probe/overlap.csv").open() as f:
        rows = list(csv.DictReader(f))
    for split in ("family", "connected"):
        item = [r for r in rows if r["scheme"] == split]
        assert len(item) == 3
        assert all(int(r["rows_family_seen"]) == 0 for r in item)
        assert all((int(r["rows_exact_seen"]) == 0) == (split == "connected") for r in item)
