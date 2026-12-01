"""
Copy results_v3/ into an EvoSynth-Bench release folder (Zenodo 10.5281/zenodo.23645119, v3.0.0).

    py -3.14 tools/export_bench_release.py OUT_DIR [--src results_v3]

Writes OUT_DIR/results/v3/ with the same layout as results_v3/ and checks the copy:
- model.pkl files (refitted final models, 3.2 GB) are left out; every run can be re-run from its
  manifest.json;
- absolute paths to the local repository are replaced by "." in every text file, so no machine
  path or user name is published;
- the copy is then scanned: no "Users" path may remain and the run counts must match the source.
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_SUFFIXES = {".pkl"}
TEXT_SUFFIXES = {".json", ".jsonl", ".log", ".md", ".txt", ".csv"}
SEP = r"(?:\\\\|\\|/)"     # JSON-escaped backslash, backslash or slash


def root_pattern(root: Path) -> re.Pattern:
    parts = [re.escape(p) for p in root.parts[1:]]           # drop the drive anchor
    drive = re.escape(root.drive.rstrip(":"))
    return re.compile(drive + ":" + SEP + SEP.join(parts), re.IGNORECASE)


def export(src: Path, out: Path) -> dict:
    pat = root_pattern(ROOT)
    dest = out / "results" / "v3"
    if dest.exists():
        shutil.rmtree(dest)
    n = {"files": 0, "skipped": 0, "scrubbed": 0, "bytes": 0}
    for f in sorted(src.rglob("*")):
        if not f.is_file() or "__pycache__" in f.parts:
            continue
        if f.suffix in SKIP_SUFFIXES:
            n["skipped"] += 1
            continue
        target = dest / f.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix in TEXT_SUFFIXES:
            text = f.read_text(encoding="utf-8", errors="surrogateescape")
            new = pat.sub(".", text)
            n["scrubbed"] += new != text
            target.write_text(new, encoding="utf-8", errors="surrogateescape", newline="")
        else:
            shutil.copy2(f, target)
        n["files"] += 1
        n["bytes"] += target.stat().st_size
    write_decision_rules(dest)
    return n


RULES_SECTIONS = ("## Confirmation run", "## Compute replication")
REPO = "https://github.com/paarthureddy/EvoSynth/blob/main/"


def write_decision_rules(dest: Path):
    """The two decision rules fixed before running (plans/paper-notes.md is not in the release)."""
    notes = (ROOT / "plans" / "paper-notes.md").read_text(encoding="utf-8")
    keep, on = [], False
    for line in notes.splitlines():
        if line.startswith("#"):
            on = line.startswith(RULES_SECTIONS)
        if line.startswith("---"):
            on = False
        if on:
            keep.append(line)
    head = ("# Decision rules fixed before running\n\n"
            "Copied from `plans/paper-notes.md` in the EvoSynth repository. Each rule was written down\n"
            "before the runs it judges; the outcome was added afterwards.\n\n")
    (dest / "DECISION_RULES.md").write_text(head + "\n".join(keep).strip() + "\n", encoding="utf-8")
    for md in (p for p in dest.rglob("*.md") if p.name != "DECISION_RULES.md"):  # point the references at the copy / the repo
        text = md.read_text(encoding="utf-8")
        new = (text.replace("`../plans/paper-notes.md`", "`DECISION_RULES.md`")
                   .replace("`plans/paper-notes.md`", "`DECISION_RULES.md`")
                   .replace("`plans/todo-implementation-plan.md`", "the EvoSynth repository's plan"))
        if new != text:
            md.write_text(new, encoding="utf-8", newline="")


def check(src: Path, out: Path) -> list:
    dest = out / "results" / "v3"
    problems = []
    leak = re.compile(r"[A-Za-z]:(?:\\\\|\\|/)Users", re.IGNORECASE)
    for f in dest.rglob("*"):
        if f.is_file():
            data = f.read_bytes()
            if leak.search(data.decode("utf-8", errors="ignore")):
                problems.append(f"local path left in {f.relative_to(out)}")
    for name in ("manifest.json", "result.json"):
        a, b = len(list(src.rglob(name))), len(list(dest.rglob(name)))
        if a != b:
            problems.append(f"{name}: {a} in source, {b} in copy")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--src", type=Path, default=ROOT / "results_v3")
    a = ap.parse_args()
    n = export(a.src, a.out)
    print(f"copied {n['files']} files ({n['bytes'] / 1e6:.1f} MB), paths replaced in {n['scrubbed']}, "
          f"left out {n['skipped']} model.pkl")
    problems = check(a.src, a.out)
    for p in problems:
        print("PROBLEM:", p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
