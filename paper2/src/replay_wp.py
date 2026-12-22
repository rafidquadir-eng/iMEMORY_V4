"""Run one public benchmark in a new private directory without copying results."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "02": ("v4_probe", "v4_probe_qc", "family_null", "paired_deltas"),
    "03": ("sachs_source", "p2_graph", "p2_intervention", "conditional_check", "pairedbench"),
}
EXPECT = {
    "02": ["results/paper2/probe/" + f for f in (
        "folds.csv", "overlap.csv", "scores.csv", "summary.csv", "qc.json",
        "family_null.csv", "paired_deltas.csv", "setup.json")],
    "03": ["results/paper2/" + f for f in (
        "gsp_edges.csv", "gsp_summary.csv", "dci.csv", "intervention.csv",
        "conditional_check.csv", "paired/benchmark.csv")] + [
        "data_public/sachs/" + f for f in ("edges.csv", "edges_full.csv", "manifest.json")],
}
CACHE = ("bnlearn.html", "sachs-dag-from-the-paper-1.svg",
         "sachs.data.txt", "sachs.interventional.txt")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(wp, work):
    output = {}
    for name in EXPECT[wp]:
        target = work / name
        if not target.is_file() or target.is_symlink():
            raise ValueError("Missing regular output " + name)
        ref = ROOT / name
        if digest(target) == digest(ref):
            status = "exact"
        elif name.endswith("/setup.json"):
            left, right = (json.loads(f.read_text()) for f in (ref, target))
            for key in ("python", "numpy", "pandas", "sklearn"):
                left.pop(key, None)
                right.pop(key, None)
            status = "versions_only" if left == right else "different"
        else:
            status = "different"
        output[name] = {"comparison": status, "sha256": digest(target)}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wp", choices=TASKS)
    parser.add_argument("out", type=Path, help="New path outside all Git repositories")
    parser.add_argument("--v4-git", type=Path)
    parser.add_argument("--sachs-cache", type=Path)
    parser.add_argument("--fetch-sachs", action="store_true")
    args = parser.parse_args()
    wp = args.wp
    if wp == "02" and (not args.v4_git or args.sachs_cache or args.fetch_sachs):
        parser.error("02 needs --v4-git only")
    if wp == "03" and (args.v4_git or bool(args.sachs_cache) == args.fetch_sachs):
        parser.error("03 needs exactly one of --sachs-cache and --fetch-sachs")
    work = args.out.resolve()
    if work.is_relative_to(ROOT.parent) or any((p / ".git").exists() for p in work.parents):
        parser.error("Choose a destination outside the Git checkout")
    os.umask(0o077)
    work.mkdir(mode=0o700, parents=False, exist_ok=False)
    env = dict(os.environ, PYTHONHASHSEED="42", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               PYTHONOPTIMIZE="0", GIT_TERMINAL_PROMPT="0")
    env.pop("PYTHONPATH", None)
    subprocess.run(["sha256sum", "--quiet", "-c", "BASELINE.sha256"], cwd=ROOT, check=True)
    (work / "src").mkdir()
    for name in TASKS[wp]:
        shutil.copyfile(ROOT / "src" / (name + ".py"), work / "src" / (name + ".py"))
    if args.sachs_cache:
        dest = work / "data_public/sachs"
        dest.mkdir(parents=True)
        for name in CACHE:
            shutil.copyfile(args.sachs_cache / name, dest / name)
    receipt = {"wp": wp, "python": platform.python_version(), "steps": [],
               "status": "incomplete", "baseline": digest(ROOT / "BASELINE.sha256")}
    try:
        for name in TASKS[wp]:
            command = [sys.executable, "src/" + name + ".py"]
            if name in ("v4_probe", "v4_probe_qc", "family_null"):
                command.append(str(args.v4_git.resolve()))
            start = time.monotonic()
            with (work / (name + ".log")).open("xb") as stream:
                result = subprocess.run(command, cwd=work, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT)
            receipt["steps"].append({"script": name, "exit": result.returncode,
                                     "seconds": round(time.monotonic() - start, 3)})
            if result.returncode:
                raise SystemExit(name + " failed. Inspect the private log locally.")
        receipt["outputs"] = compare(wp, work)
        states = {r["comparison"] for r in receipt["outputs"].values()}
        receipt["status"] = "exact" if states == {"exact"} else "review_required"
    finally:
        (work / "replay.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("WP" + wp, receipt["status"])
    if receipt["status"] != "exact":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
