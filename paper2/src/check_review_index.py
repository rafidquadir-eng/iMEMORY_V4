"""Verify a final Paper 2 index. This is not a privacy or scientific review."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
IDS = {f"WP{i:02}" for i in range(1, 12)}
FINAL = {"reproduced", "complete", "partial", "blocked", "failed", "deferred"}
HEADER = ["wp", "status", "scope", "checkpoint", "remaining"]
REQUIRED = {"qa.txt", "evidence.json", "claims.csv", "CHECKPOINT.md"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def path_check(root, name):
    parts = name.split("/")
    require(all(part not in ("", ".", "..") and "\\" not in part for part in parts),
            "Unsafe path")
    p = root
    for part in parts:
        p = p / part
        require(not p.is_symlink(), "Symlinks are not allowed")
    require(p.is_file() and p.stat().st_size, "Missing or empty file")
    return p


def verify_dir(folder):
    sums = path_check(folder, "SHA256SUMS")
    expected = {}
    for line in sums.read_text().splitlines():
        value, sep, name = line.partition("  ")
        require(sep and re.fullmatch(r"[a-f0-9]{64}", value), "Invalid SHA256SUMS")
        require(name not in expected and name != "SHA256SUMS", "Duplicate or self hash")
        file = path_check(folder, name)
        require(hashlib.sha256(file.read_bytes()).hexdigest() == value, "Digest mismatch")
        expected[name] = value
    actual = set()
    for path in folder.rglob("*"):
        require(not path.is_symlink(), "Unexpected link")
        if path.is_file() and path != sums:
            actual.add(path.relative_to(folder).as_posix())
    require(REQUIRED <= actual and set(expected) == actual, "Incomplete manifest")
    evidence = json.loads((folder / "evidence.json").read_text())
    require(isinstance(evidence, dict) and evidence, "Empty evidence")
    with (folder / "claims.csv").open(newline="") as f:
        claims = csv.DictReader(f)
        require({"claim", "evidence", "verdict"} <= set(claims.fieldnames or ()),
                "Missing claims fields")
        require(any(r.get("claim") and r.get("verdict") for r in claims),
                "Document at least a scope or limitation verdict")


def verify_index(root, name):
    require(re.fullmatch(r"reviews/[0-9]{8}T[0-9]{6}Z/INDEX\.csv", name),
            "Expected reviews/<UTC-run-id>/INDEX.csv")
    index = path_check(root, name)
    board = json.loads((root / "TASK_BOARD.json").read_text())
    require(board.get("final_review") == name, "Task board must link the final index")
    tasks = [r for r in board["next_session"] if r["id"] != "00"]
    by_id = {"WP"+r["id"]: r for r in tasks}
    require(len(tasks) == 11 and set(by_id) == IDS, "Task board coverage")
    with index.open(newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == HEADER, "Index header mismatch")
        rows = list(reader)
    require(len(rows) == 11 and {r["wp"] for r in rows} == IDS, "Expected WP01-WP11 once each")
    dirs = {index.parent}
    for row in rows:
        require(None not in row and all((v or "").strip() for v in row.values()),
                "Fill every field, use none for no remaining work")
        status = row["status"]
        task = by_id[row["wp"]]
        require(status in FINAL and status == task["status"], "Status mismatch or unfinished row")
        if status not in ("complete", "reproduced"):
            require(row["remaining"].strip().lower() not in {"none", "n/a", "-", "unknown"},
                    "Give a reason and next action for unresolved work")
        report = row["checkpoint"]
        require(re.fullmatch(r"reviews/[0-9]{8}T[0-9]{6}Z/CHECKPOINT\.md", report)
                and task.get("review") == report, "Invalid or mismatched checkpoint")
        dirs.add(path_check(root, report).parent)
    for folder in sorted(dirs):
        verify_dir(folder)
    return len(dirs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", help="Path relative to paper2")
    count = verify_index(ROOT, parser.parse_args().index)
    print(f"WP01-WP11 accounted for in {count} verified checkpoint directories.")
