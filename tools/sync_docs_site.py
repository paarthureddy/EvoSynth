"""
Copy the documentation pages from docs/ (the master copy) into the website repository.

    py -3.14 tools/sync_docs_site.py [SITE_DIR] [--dry-run]

SITE_DIR defaults to evosynth-docs/ (a clone of EVOSYNTH-2027/evosynth-docs, which deploys to
GitHub Pages on every push). The tool
- mirrors every page folder and index.md (pages that no longer exist in docs/ are removed);
- copies the figures the pages use from docs/public/ (the website keeps its own logo);
- writes the website's .vitepress/config.mts from docs/.vitepress/config.mts, replacing the base
  path and the logo;
- replaces the hero image in index.md with the website's logo.
The website's theme (.vitepress/theme/), README, workflow and package files are left alone.
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PAGE_DIRS = ["guide", "concepts", "algorithms", "results", "reference", "dashboard", "developer", "research"]
FIGURES = ["arch_v3.png", "bench_cd.png", "bench_anytime.png"]
CONFIG_SWAPS = [
    ('base: "/EvoSynth/"', 'base: "/evosynth-docs/"'),
    ('href: "/EvoSynth/logo.png"', 'href: "/evosynth-docs/evo.png"'),
    ('logo: "/logo.png"', 'logo: "/evo.png"'),
]
INDEX_SWAPS = [("    src: /logo.png", "    src: /evo.png")]


def swap(text, pairs, name):
    for old, new in pairs:
        if old not in text:
            raise SystemExit(f"{name}: expected text not found: {old!r}")
        text = text.replace(old, new)
    return text


def sync(site, dry=False):
    actions = []
    for d in PAGE_DIRS:
        src, dst = DOCS / d, site / d
        wanted = {p.relative_to(src) for p in src.rglob("*.md")}
        if dst.exists():
            for p in dst.rglob("*.md"):
                if p.relative_to(dst) not in wanted:
                    actions.append(("remove", p))
        for rel in sorted(wanted):
            actions.append(("copy", src / rel, dst / rel))
    for f in FIGURES:
        actions.append(("copy", DOCS / "public" / f, site / "public" / f))
    cfg = swap((DOCS / ".vitepress" / "config.mts").read_text(encoding="utf-8"), CONFIG_SWAPS, "config.mts")
    idx = swap((DOCS / "index.md").read_text(encoding="utf-8"), INDEX_SWAPS, "index.md")
    actions.append(("write", site / ".vitepress" / "config.mts", cfg))
    actions.append(("write", site / "index.md", idx))

    for a in actions:
        if a[0] == "remove":
            print("remove", a[1].relative_to(site))
            if not dry:
                a[1].unlink()
        elif a[0] == "copy":
            if not dry:
                a[2].parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(a[1], a[2])
        else:
            if not dry:
                a[1].write_text(a[2], encoding="utf-8")
    n = sum(a[0] == "copy" for a in actions)
    print(f"{'would copy' if dry else 'copied'} {n} files; config and index written for base /evosynth-docs/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", nargs="?", type=Path, default=ROOT / "evosynth-docs")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not (a.site / ".vitepress").exists():
        raise SystemExit(f"{a.site} is not a VitePress site")
    sync(a.site, a.dry_run)


if __name__ == "__main__":
    main()
