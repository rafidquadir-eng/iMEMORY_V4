"""Synthetic fixtures only. Nothing here populates a real research checkpoint."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import pytest
from src.check_review_index import HEADER, verify_index
from src import replay_wp

DIR = "reviews/20260101T000000Z"
INDEX = DIR + "/INDEX.csv"


def create_index(root):
    d = root / DIR
    d.mkdir(parents=True)
    tasks = [{"id":f"{n:02}", "status":"partial", "review": DIR + "/CHECKPOINT.md"}
             for n in range(1,12)]
    (root / "TASK_BOARD.json").write_text(json.dumps({"final_review":INDEX, "next_session":tasks}))
    (d / "evidence.json").write_text('{"scope":"synthetic test"}')
    (d / "qa.txt").write_text("fixture")
    (d / "CHECKPOINT.md").write_text("Synthetic fixture")
    (d / "claims.csv").write_text("claim,evidence,verdict\nfixture,evidence.json,test\n")
    with (d / "INDEX.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for t in tasks:
            w.writerow(["WP"+t["id"],t["status"],"synthetic",t["review"],"test unfinished"])
    (d / "SHA256SUMS").write_text("".join(
        f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(d.iterdir())))
    return d


def test_index_accepts_honest_partial_status(tmp_path):
    create_index(tmp_path)
    assert verify_index(tmp_path, INDEX) == 1


@pytest.mark.parametrize("fault", ["tamper","missing","extra","duplicate","running","escape","symlink"])
def test_index_rejects_defects(tmp_path, fault):
    d = create_index(tmp_path)
    f = d / "INDEX.csv"
    if fault == "tamper":
        (d / "qa.txt").write_text("different")
    elif fault == "missing":
        (d / "claims.csv").unlink()
    elif fault == "extra":
        (d / "extra.txt").write_text("x")
    elif fault == "duplicate":
        f.write_text(f.read_text().replace("WP10","WP11"))
    elif fault == "running":
        f.write_text(f.read_text().replace("partial","running"))
    elif fault == "escape":
        f.write_text(f.read_text().replace("reviews/", "../"))
    elif fault == "symlink":
        (d / "link").symlink_to(d / "qa.txt")
    with pytest.raises(ValueError):
        verify_index(tmp_path, INDEX)


def test_replay_requires_new_output(tmp_path):
    for wp in ("02","03"):
        with pytest.raises(ValueError, match="Missing"):
            replay_wp.compare(wp, tmp_path)


def test_replay_detects_drift(tmp_path):
    for name in replay_wp.EXPECT["02"]:
        dst = tmp_path / name
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes((replay_wp.ROOT / name).read_bytes())
    assert all(r["comparison"] == "exact" for r in replay_wp.compare("02", tmp_path).values())
    probe = tmp_path / "results/paper2/probe"
    settings = json.loads((probe / "setup.json").read_text())
    settings["python"] = "example"
    (probe / "setup.json").write_text(json.dumps(settings))
    (probe / "scores.csv").write_text("changed\n")
    output = replay_wp.compare("02",tmp_path)
    assert output["results/paper2/probe/setup.json"]["comparison"] == "versions_only"
    assert output["results/paper2/probe/scores.csv"]["comparison"] == "different"
