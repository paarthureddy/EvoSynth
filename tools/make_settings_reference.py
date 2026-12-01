"""
Generate docs/reference/settings.md from the comments in settings/*.toml.

    py -3.14 tools/make_settings_reference.py [OUT]

Every setting in settings/ carries a comment block (what it controls / "Used in:" / "Range:"),
either above the key or at the end of its line. This tool turns them into one table per section,
so the documentation never drifts from the files. Re-run it after changing a setting.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / "settings"
OUT = ROOT / "docs" / "reference" / "settings.md"

ORDER = ["run", "engine", "optimizers", "search_spaces", "evaluation", "datasets", "benchmarks",
         "experiments", "telemetry"]
KEY = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*$")
SECTION = re.compile(r"^\[([^\]]+)\]\s*(#.*)?$")
PHASE = re.compile(r"\s*\((?:Phase|to-do plan)[^)]*\)|,\s*(?:Phase|to-do plan) [0-9A-Za-z.]+(?=\))|,?\s*(?:Phase|to-do plan) [0-9A-Za-z.]+(?: / )?:?", re.IGNORECASE)
USED = re.compile(r"Used in:.*$")


def split_value(raw):
    """Value and inline comment (a # outside quotes and brackets starts the comment)."""
    depth, quote = 0, None
    for i, ch in enumerate(raw):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        elif ch == "#" and depth == 0:
            return raw[:i].strip(), raw[i + 1:].strip()
    return raw.strip(), ""


def describe(lines):
    """Description and range from a comment block; 'Used in' lines are dropped."""
    text, rng, skip = [], "", False
    for ln in lines:
        s = ln.strip()
        if s.startswith("Used in:"):
            skip = True
            continue
        if s.startswith("Range:"):
            rng = s[len("Range:"):].strip()
            skip = False
            continue
        if skip and (ln.startswith("        ") or s.endswith(",") or "→" in s):
            continue
        skip = False
        s = USED.sub("", s).strip()
        if s and not set(s) <= set("-=") and not s.startswith("Example"):
            text.append(s)
    desc = PHASE.sub("", " ".join(text)).strip()
    desc = re.sub(r"\s+", " ", desc)
    if "Range:" in desc:
        desc, _, r = desc.partition("Range:")
        rng = rng or r.strip()
    return desc.strip(), rng.strip(" ;")


def esc(s):
    """Escape text for VitePress: angle brackets would be read as HTML tags, {{ as Vue templates."""
    return str(s).replace("<", "&lt;").replace(">", "&gt;").replace("{{", "{ {")


def cell(s):
    return esc(s).replace("|", "\\|").replace("\n", " ")


def parse(path):
    sections, current, block = [], None, []
    lines = path.read_text(encoding="utf-8").splitlines()
    header = []
    inline_open = False
    for raw in lines:
        s = raw.strip()
        m = SECTION.match(s)
        if m:
            current = {"name": m.group(1), "keys": [], "intro": []}
            sections.append(current)
            block = []
            continue
        if s.startswith("#"):
            body = s.lstrip("#").rstrip()
            body = body[1:] if body.startswith(" ") else body
            if inline_open and current is not None and current["keys"]:
                k, v, d, r = current["keys"][-1]
                current["keys"][-1] = (k, v, (d + " " + body.strip()).strip(), r)
                continue
            if current is None:
                header.append(body)
            elif not current["keys"] and not block and body.strip() and not set(body.strip()) <= set("-="):
                current["intro"].append(body)
            else:
                block.append(body)
            continue
        inline_open = False
        if not s:
            if current is not None and not current["keys"] and block:
                current["intro"] += block
            block = [] if current is None or current["keys"] or not block else block
            continue
        m = KEY.match(s)
        if m and current is not None:
            value, inline = split_value(m.group(2))
            desc, rng = describe(block + ([inline] if inline else []))
            if not desc and current["keys"]:
                desc = f"See `{current['keys'][-1][0]}` above."
            desc = desc[:1].upper() + desc[1:]
            current["keys"].append((m.group(1), value, desc, rng))
            block = []
            inline_open = bool(inline)
    return sections


def intro_text(lines):
    out = []
    for ln in lines:
        s = ln.strip()
        if not s or ln.startswith("  ") or set(s) <= set("-=") or s.startswith("Used in") or ("→" in s and "read in" not in s) or s.startswith(("checkpoint_interval", "run_", "src/")):
            continue
        out.append(s)
    return PHASE.sub("", " ".join(out)).strip()


def main(out=OUT):
    files = sorted(SETTINGS.glob("*.toml"), key=lambda p: ORDER.index(p.stem) if p.stem in ORDER else 99)
    md = ["# Settings Reference", "",
          "Every setting in the `settings/` folder, generated from the comments in the files by "
          "`tools/make_settings_reference.py`. How values are chosen and overridden is explained in "
          "[Configuration](/guide/configuration). Override any of them for one run with "
          "`--set section.key=value`.", ""]
    toc = []
    body = []
    for f in files:
        secs = parse(f)
        if not secs:
            continue
        toc.append(f"- [`{f.name}`](#{f.stem.replace('_', '-')})")
        body += [f"## `{f.name}` {{#{f.stem.replace('_', '-')}}}", ""]
        for sec in secs:
            body += [f"### `[{sec['name']}]`", ""]
            intro = intro_text(sec["intro"])
            if intro:
                body += [esc(intro), ""]
            if not sec["keys"]:
                continue
            body += ["| Setting | Default | Description | Range |", "|---|---|---|---|"]
            for key, value, desc, rng in sec["keys"]:
                body.append(f"| `{key}` | `{cell(value)}` | {cell(PHASE.sub('', desc))} | {cell(rng)} |")
            body.append("")
    md += ["Files:", ""] + toc + [""] + body
    Path(out).write_text("\n".join(md).rstrip() + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else OUT)
