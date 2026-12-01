"""
Build handbook/08b-results-v3.md (the v3 results for the guide). Every number in its tables is read
from results_v3/ (and from results/ for the v2 runs reused under the same protocol); the prose is in
handbook/templates/08b-results-v3.src.md, with <!-- TABLE X --> markers where the tables go.

    .venv/Scripts/python tools/make_results_v3_chapter.py      (from the repository root)
    cd handbook/htmlbuild && npm run build                     (the single-page HTML handbook)
"""
import csv
import glob
import json
import re

TEMPLATE = "handbook/templates/08b-results-v3.src.md"
OUT = "handbook/08b-results-v3.md"
NAMES = {
    "evosynth": ("EvoSynth default (islands)", "EvoSynth"),
    "evosynth__shared": ("EvoSynth shared population", "EvoSynth"),
    "evosynth__rank": ("EvoSynth rank-normalised reward", "EvoSynth"),
    "evosynth__cost": ("EvoSynth cost-aware reward", "EvoSynth"),
    "de": ("DE alone", "EvoSynth's own optimizer, alone"),
    "pso": ("PSO alone", "EvoSynth's own optimizer, alone"),
    "ga": ("GA alone", "EvoSynth's own optimizer, alone"),
    "cmaes": ("CMA-ES alone", "EvoSynth's own optimizer, alone"),
    "optuna_tpe": ("Optuna TPE", "external tuner"),
    "random": ("Random Search", "external tuner"),
    "ng_ngopt": ("Nevergrad NGOpt (typed)", "external tuner"),
    "ng_ngopt__array": ("Nevergrad NGOpt (array)", "external tuner"),
    "ng_de": ("Nevergrad DE (typed)", "external tuner"),
    "ng_de__array": ("Nevergrad DE (array)", "external tuner"),
    "ng_pso": ("Nevergrad PSO (typed)", "external tuner"),
    "ng_pso__array": ("Nevergrad PSO (array)", "external tuner"),
    "ng_cma": ("Nevergrad CMA (typed)", "external tuner"),
    "ng_cma__array": ("Nevergrad CMA (array)", "external tuner"),
}


def inv(wtl):
    w, t, l = wtl.split("/")
    return f"{l}/{t}/{w}"


def f(x, nd=2):
    return f"{float(x):,.{nd}f}"


def bold(s, cond):
    return f"**{s}**" if cond else s


out = []
# ------------------------------------------------------------------ benchmark table
rows = list(csv.DictReader(open("results_v3/summary/bench_table.csv", encoding="utf-8")))
dflt = next(r for r in rows if r["method"] == "evosynth")
SHORT_KIND = {"EvoSynth": "EvoSynth", "EvoSynth's own optimizer, alone": "one optimizer alone",
              "external tuner": "external"}
best_rank = min(float(r["mean_rank"]) for r in rows)


def lowest(col, cands, as_int=False):
    """Best (lowest) value of a column among the rows; used to bold the winner of each speed column."""
    vals = [float(r[col]) for r in cands if r[col] not in ("", None)]
    return min(vals) if vals else None


# Table A1: accuracy and statistics (one row per method, ranked)
out.append("<!-- TABLE A -->")
out.append("| # | Method | Kind | Mean rank ↓ | Test acc. (%) ↑ | Normalised ↑ | Overtuning ↓ | EvoSynth default vs it: W/T/L | Holm p | vs best single optimizer per task: W/T/L |")
out.append("| ---: | --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |")
for i, r in enumerate(rows, 1):
    m = r["method"]
    name, kind = NAMES[m]
    evo = m.startswith("evosynth")
    if m == "evosynth":
        wtl, p = "—", "—"
    elif evo:
        wtl, p = inv(dflt[f"{m}_wtl"]), dflt[f"{m}_p_holm"]
    else:
        wtl, p = r["evosynth_wtl"], r["evosynth_p_holm"]
    sig = p not in ("—", "") and float(p) < 0.05
    out.append(" | ".join([
        f"| {i}", bold(name, evo), SHORT_KIND[kind], bold(f(r["mean_rank"]), float(r["mean_rank"]) == best_rank),
        f(r["mean_test"]), f(r["mean_normalised"], 3), f(r["overtuning_mean"], 3),
        wtl, bold(p if p in ("—", "") else f(p, 3), sig), r["vs_best_isolated_wtl"]]) + " |")

# Table A1b: evaluations and compute (same row order); the lowest value of each column in bold,
# among methods that reached the target in at least half of the 60 runs
out.append("<!-- TABLE AS -->")
out.append("| # | Method | Easy: runs reached | Easy: evaluations ↓ | Easy: compute (s) ↓ | Hard: runs reached | Hard: evaluations ↓ | Hard: compute (s) ↓ | Total compute per run (s) ↓ |")
out.append("| ---: | --- | :---: | ---: | ---: | :---: | ---: | ---: | ---: |")
half = lambda r, col: int(r[col].split("/")[0]) >= 30
easy_ok = [r for r in rows if half(r, "target_reached")]
hard_ok = [r for r in rows if half(r, "hard_reached")]
mins = {c: lowest(c, easy_ok) for c in ("evals_to_target_median", "cost_to_target_median")}
mins.update({c: lowest(c, hard_ok) for c in ("evals_to_hard_median", "cost_to_hard_median")})
mins["total_cost_mean"] = lowest("total_cost_mean", hard_ok)
for i, r in enumerate(rows, 1):
    m = r["method"]
    name, _ = NAMES[m]

    def cell(col, nd=0, ok=True):
        return bold(f(r[col], nd), ok and float(r[col]) == mins[col])
    out.append(" | ".join([
        f"| {i}", bold(name, m.startswith("evosynth")),
        r["target_reached"], cell("evals_to_target_median", 0, half(r, "target_reached")),
        cell("cost_to_target_median", 0, half(r, "target_reached")),
        r["hard_reached"], cell("evals_to_hard_median", 0, half(r, "hard_reached")),
        cell("cost_to_hard_median", 0, half(r, "hard_reached")),
        cell("total_cost_mean", 0, half(r, "hard_reached"))]) + " |")

# ------------------------------------------------------------------ real-data table
KIND = {"search_full": ("EvoSynth default (islands)", "EvoSynth"),
        "cost": ("EvoSynth cost-aware reward", "EvoSynth"),
        "shared": ("EvoSynth shared population", "EvoSynth"),
        "nofe": ("EvoSynth without feature engineering", "EvoSynth (ablation)"),
        "cost_seq": ("EvoSynth cost-aware, 1 worker", "EvoSynth"),
        "optuna_tpe": ("Optuna TPE", "external tuner"),
        "random_search": ("Random Search", "external tuner"),
        "ng_ngopt": ("Nevergrad NGOpt", "external tuner"),
        "flaml": ("FLAML", "AutoML system"),
        "defaults": ("Untuned defaults", "no tuning")}
ORDER = list(KIND)
DS = [("covertype", "accuracy", "Covertype"), ("adult", "ROC AUC", "Adult"),
      ("poker_hand", "accuracy", "Poker Hand"), ("higgs", "ROC AUC", "HIGGS")]


def load(ds, m):
    for root in ("results_v3", "results"):
        for exp in ("search", "baselines"):
            g = glob.glob(f"{root}/{exp}/{ds}/{m}/seed_42/result.json")
            if g:
                return json.load(open(g[0], encoding="utf-8")), root
    return None, None


out.append("<!-- TABLE B -->")
for ds, metric, label in DS:
    recs = []
    for m in ORDER:
        d, root = load(ds, m)
        if d is None:
            continue
        if m == "defaults":
            # one row per model family, from the per-family results
            fam = d.get("per_model") or d.get("models") or {}
            if isinstance(fam, dict) and fam:
                for k, v in fam.items():
                    t = v.get("test_score") if isinstance(v, dict) else v
                    inf = v.get("inference", {}) if isinstance(v, dict) else {}
                    recs.append((t, f"Untuned {k}", "no tuning", None, k, "none", "—", "—",
                                 inf.get("single_row_ms"), inf.get("model_mb"), root))
                continue
        if "refit" in d:
            t, inf, mt, fe = d["refit"]["test_score"], d["refit"].get("inference", {}), d["refit"]["model_type"], d["refit"]["fe_strategy"]
        else:
            t, inf, mt, fe = d.get("test_score"), d.get("inference") or {}, d.get("model_type"), d.get("fe_strategy")
        man = json.load(open(glob.glob(f"{root}/*/{ds}/{m}/seed_42/manifest.json")[0], encoding="utf-8"))
        s = man.get("settings", {})
        workers = "1"
        if m in KIND and KIND[m][1].startswith("EvoSynth"):
            w = s.get("run", {}).get("max_workers", 0)
            workers = "8" if w in (0, None) else str(w)
        if m == "flaml":
            workers = "FLAML's own"
        recs.append((t, KIND[m][0], KIND[m][1], d.get("selected_cv_score"), mt, fe or "none",
                     f(d["search_seconds"], 0) if d.get("search_seconds") else "—", workers,
                     inf.get("single_row_ms"), inf.get("model_mb"), root))
    best = max(r[0] for r in recs if r[0] is not None)
    out.append(f"\n#### {label} — {metric}\n")
    out.append("| Method | Kind | Test (%) ↑ | CV (%) | Selected model | Search time (s) | Threads | ms / row ↓ | MB ↓ |")
    out.append("| --- | --- | ---: | ---: | --- | ---: | :---: | ---: | ---: |")
    for r in sorted(recs, key=lambda r: -(r[0] or 0)):
        t, name, kind, cv, mt, fe, secs, workers, ms, mb, root = r
        model = str(mt) if fe in ("none", None) else f"{mt} + {fe}"
        out.append(" | ".join([
            "| " + bold(name, kind.startswith("EvoSynth")) + ("†" if root == "results" else ""),
            kind, bold(f(t), t == best), f(cv) if cv is not None else "—", model, secs, workers,
            f(ms, 2) if ms is not None else "—", f(mb, 1) if mb is not None else "—"]) + " |")

# ------------------------------------------------------------------ ablation + confirmation
out.append("<!-- TABLE C -->")
W = {"fitness": 0.30, "speed": 0.25, "efficiency": 0.15, "diversity": 0.15, "trend": 0.15}


def meaning(v):
    if v.startswith("w_"):
        _, k, d = v.split("_")
        return f"composite weight of {k} x{1.5 if d == 'up' else 0.5} (default {W[k]}), other weights rescaled to sum to 1"
    if v.startswith("c_"):
        return f"UCB1 exploration constant c = {v[2:]} (default 0.1)"
    if v.startswith("swap_"):
        return f"swap margin {v[5:]} (default 0.10): how far a Tier 1 optimizer must lead before it replaces a Tier 2 one"
    return {"tier_random": "random tier split instead of stratified (islands get a uniform random share)",
            "tier_elite": "v1 elite tier split (best members to Tier 1, GA gets the best)",
            "sel_raw": "final pick = best search score, no confirmation",
            "sel_confirm_in_budget": "confirmation evaluations taken from the 500 budget, not added to it",
            "cost": "bandit reward = composite score per unit of training cost",
            "cost_tier_random": "cost-aware reward and random tier split together"}[v]


out.append("| Study | Change | What the change does | Compared with | Accuracy change (points) | W/T/L (12 tasks) | Holm p | Overtuning change (points) | Total compute, pooled (%) | Total compute per task: ratio (cheaper/dearer tasks, p) |")
out.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for study, path in (("Confirmation (seeds 5–9)", "results_v3/confirm/summary/bench_ablation.csv"),
                    ("Ablation (seeds 0–2)", "results_v3/ablation/summary/bench_ablation.csv")):
    rs = sorted(csv.DictReader(open(path, encoding="utf-8")), key=lambda r: -float(r["delta_test_mean"]))
    for r in rs:
        base = "EvoSynth default" if r["against"] == "evosynth" else "Random Search default"
        sig = float(r["p_holm"]) < 0.05
        out.append(" | ".join([f"| {study}", f"`{r['variant'].split('__', 1)[1]}`", meaning(r['variant'].split('__', 1)[1]), base,
                               f"{float(r['delta_test_mean']):+.2f}", r["wtl"], bold(f(r["p_holm"], 3), sig),
                               f"{float(r['delta_overtuning']):+.3f}", f"{float(r['delta_total_cost_pct']):+.1f}",
                               r.get("cost_ratio_tasks", "")]) + " |")
TABLES = "\n".join(out) + "\n"

# ------------------------------------------------------------------ per-task table
rows = list(csv.DictReader(open("results_v3/summary/bench_per_task.csv", encoding="utf-8")))
meths = [m[:-5] for m in rows[0] if m.endswith("_mean")]
show = ["evosynth", "evosynth__shared", "evosynth__cost", "evosynth__rank", "de", "pso", "optuna_tpe", "random", "ng_ngopt"]
DIMS = {"super": "39-D", "xgboost": "15-D", "ranger": "9-D"}
HEAD = {"evosynth": "Evo default", "evosynth__shared": "Evo shared", "evosynth__cost": "Evo cost",
        "evosynth__rank": "Evo rank", "de": "DE alone", "pso": "PSO alone", "optuna_tpe": "Optuna",
        "random": "Random", "ng_ngopt": "NGOpt"}
SMALL = '<br><span class="sd">± {:.2f}</span>'
out = ["<!-- TABLE A2 -->",
       "| Task | Easy / hard target | " + " | ".join(HEAD[m] for m in show) + " | Best of all 18 |",
       "| --- | ---: | " + " | ".join("---:" for _ in show) + " | --- |"]
for r in rows:
    best_m = max(meths, key=lambda m: float(r[m + "_mean"]))
    cells = []
    for m in show:
        v = f"{float(r[m + '_mean']):.2f}"
        cells.append((f"**{v}**" if m == best_m else v) + SMALL.format(float(r[m + "_std"])))
    kind = r["task"].split("_")[0]
    out.append(f"| {r['task']}<br><span class=\"sd\">{DIMS[kind]}</span> | {float(r['target']):.2f}<br>{float(r['hard_target']):.2f} | "
               + " | ".join(cells) + f" | {NAMES[best_m][0]}<br>{float(r[best_m + '_mean']):.2f} |")
TABLES += "\n".join(out) + "\n"

# ------------------------------------------------------------------ fair wall-clock timing (one evaluation thread each)
TIMED = [("cost_seq", "EvoSynth cost-aware, 1 worker"), ("optuna_tpe", "Optuna TPE"),
         ("random_search", "Random Search"), ("ng_ngopt", "Nevergrad NGOpt")]
out = ["<!-- TABLE T -->",
       "| Dataset | " + " | ".join(f"{label}: time (s) / test (%)" for _, label in TIMED) + " | EvoSynth's place (of 4) ↓ |",
       "| --- | " + " | ".join("---:" for _ in TIMED) + " | :---: |"]
totals = {m: 0.0 for m, _ in TIMED}
places = []
for ds, metric, label in DS:
    vals = {}
    for m, _ in TIMED:
        d, _root = load(ds, m)
        if d is None or not d.get("search_seconds"):
            break
        t = d["refit"]["test_score"] if "refit" in d else d["test_score"]
        vals[m] = (float(d["search_seconds"]), t)
    if len(vals) < len(TIMED):
        continue                                   # the 1-worker run is not there yet
    order = sorted(vals, key=lambda m: vals[m][0])
    place = order.index("cost_seq") + 1
    places.append(place)
    for m in vals:
        totals[m] += vals[m][0]
    out.append(f"| {label} ({metric}) | " + " | ".join(
        bold(f"{vals[m][0]:,.0f}", m == order[0]) + f" / {vals[m][1]:.2f}" for m, _ in TIMED) + f" | {place} |")
if places:
    best_total = min(totals.values())
    out.append("| **All four datasets** | " + " | ".join(
        bold(f"{totals[m]:,.0f}", totals[m] == best_total) for m, _ in TIMED)
        + f" | mean {sum(places) / len(places):.2f} |")
TABLES += "\n".join(out) + "\n"

# ------------------------------------------------------------------ compute and score per task (both seed sets)
from scipy.stats import wilcoxon

KVARIANTS = [("evosynth__cost", "EvoSynth cost-aware"), ("evosynth", "EvoSynth default")]
KREFS = ["de", "pso", "cmaes", "ga", "optuna_tpe", "random", "ng_ngopt"]
out = ["<!-- TABLE K -->",
       "| EvoSynth variant | Seeds | Against | Total compute: ratio ↓ | Tasks less / more | p | p (Holm) "
       "| ERT easy: ratio ↓ | ERT hard: ratio ↓ | Score difference (points) ↑ | Score W/T/L | p |",
       "| --- | --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |"]
for var, vlabel in KVARIANTS:
    for seeds, root in (("0–4", "results_v3/summary"), ("5–9", "results_v3/confirm/summary")):
        comp = {(r["measure"], r["against"]): r for r in csv.DictReader(open(f"{root}/bench_compute.csv", encoding="utf-8"))
                if r["evosynth"] == var}
        pt = list(csv.DictReader(open(f"{root}/bench_per_task.csv", encoding="utf-8")))
        for ref in KREFS + (["evosynth"] if var != "evosynth" else []):
            if ("total_cost", ref) not in comp:
                continue
            tc, ee, eh = comp[("total_cost", ref)], comp[("ert_cost_easy", ref)], comp[("ert_cost_hard", ref)]
            a = [float(r[var + "_mean"]) for r in pt]
            b = [float(r[ref + "_mean"]) for r in pt]
            d = [x - y for x, y in zip(a, b)]
            ps = wilcoxon(a, b).pvalue if any(abs(x) > 0 for x in d) else 1.0
            wtl = f"{sum(x > 0.05 for x in d)}/{sum(abs(x) <= 0.05 for x in d)}/{sum(x < -0.05 for x in d)}"
            p_c = float(tc["p"]) if tc["p"] not in ("", "-") else None
            out.append(" | ".join([
                f"| {vlabel}", seeds, NAMES[ref][0] if ref in NAMES else ref,
                bold(f"{float(tc['ratio_geomean']):.2f}", p_c is not None and p_c < 0.05),
                f"{tc['better']} / {tc['worse']}", f(tc["p"], 3) if p_c is not None else "–",
                f(tc["p_holm"], 3) if tc["p_holm"] not in ("", "-") else "–",
                f(ee["ratio_geomean"]), f(eh["ratio_geomean"]),
                f"{sum(d) / len(d):+.2f}", wtl, f(ps, 3)]) + " |")
TABLES += "\n".join(out) + "\n"

# ------------------------------------------------------------------ fill the chapter template
blocks = dict(re.findall(r"<!-- (TABLE \w+) -->\n(.*?)(?=<!-- TABLE|\Z)", TABLES, re.S))
chapter = open(TEMPLATE, encoding="utf-8").read()
for key, block in blocks.items():
    assert f"<!-- {key} -->" in chapter, key
    chapter = chapter.replace(f"<!-- {key} -->", block.strip())
open(OUT, "w", encoding="utf-8").write(chapter)
print("wrote", OUT, "with", sorted(blocks))
