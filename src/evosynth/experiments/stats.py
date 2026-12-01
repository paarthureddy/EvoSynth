"""
Statistics over many benchmark tasks (to-do plan Phase 2, N7). Called by `evosynth summary`
when <results-dir>/bench/ exists; everything is computed from the runs' result.json files.

Per (task, method) the seed mean of the selected configuration's test score is the unit of
comparison ("method" = run-folder name, e.g. evosynth, evosynth__rank, random). Outputs in
<results-dir>/summary/:

  bench_table.md / .csv      per method: mean rank, mean normalised score, overtuning, evaluations
                             and cost to reach the target, win/tie/loss and Wilcoxon p (Holm) of every
                             EvoSynth variant against every other method
  bench_per_task.md / .csv   seed mean ± std of the selected test score per task and method
  bench_tests.md             Friedman test, critical difference (Nemenyi), the single-best /
                             virtual-best gap closed, and how each quantity is defined
  bench_cd.png               critical-difference diagram
  bench_anytime.png / .csv   normalised incumbent test score vs evaluations (median and IQR over
                             task × seed)
  bench_compute.md / .csv    compute compared per task: ERT to the easy and hard targets (compute and
                             evaluations) and total compute per run, as the geometric-mean ratio of every
                             EvoSynth variant to every other method, tasks better / worse, Wilcoxon p (Holm)

Definitions
  normalised score   per task: (score − lo) / (hi − lo), lo / hi = the worst / best method's seed mean
  target             per task: Random Search's mean final test score (if it ran; else the median method)
  hard target        per task: the median over all methods of their mean final test score (a level
                     half of the methods do not reach on average)
  evals / cost to target   first evaluation at which the incumbent's test score reaches the target,
                     and the summed evaluation cost (YAHPO: predicted training seconds) up to then;
                     medians over the runs that reach it; runs that never reach it are counted as
                     "not reached" (the reached column). These medians pool all tasks and leave out
                     failed runs, so tasks with expensive models dominate them: descriptive only.
                     Compare methods with the per-task ERT in bench_compute.md
  ERT                expected running time (COCO's aRT), per task and method: (compute, or evaluations,
                     spent by all seeds until the target, counting a run that never reaches it with
                     its whole budget) / (number of seeds that reached it); infinite if none did
  ratio (compute)    per task, EvoSynth variant ÷ other method (< 1 = EvoSynth needs less), aggregated
                     as the geometric mean over the tasks where both are finite; better / worse count
                     all tasks (a finite ERT beats an infinite one); p: Wilcoxon signed-rank on the
                     log ratios, Holm-corrected per EvoSynth variant and measure
  confirm gain       mean over runs of (test score of the configuration the selection strategy picked −
                     test score of the raw best search score): > 0 means confirming helped
  gap closed         (EvoSynth − single best) / (virtual best − single best) on mean normalised scores,
                     portfolio = the isolated ga, pso, de, cmaes runs; 0 = no better than the one best
                     fixed algorithm, 1 = as good as picking the best algorithm per task (an oracle).
                     Reported only when virtual best − single best >= MIN_GAP (0.05): below that the
                     portfolio has too little complementarity and the ratio divides by ~0
  vs best isolated   per task, win/tie/loss of a method against the best of the four isolated
                     algorithms on that task (the per-task oracle), in score points
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PORTFOLIO = ("ga", "pso", "de", "cmaes")
TIE = 0.05            # score points: seed means closer than this count as a tie in win/tie/loss
MAX_REFS = 6         # with more EvoSynth variants than this (ablations), only "evosynth" is a W/T/L reference
MIN_GAP = 0.05        # normalised units: smallest virtual-best − single-best gap for which gap closed is reported


def load_bench(root):
    """{(task, method): [result dicts over seeds]} for completed bench runs under root/bench."""
    runs = defaultdict(list)
    for manifest in sorted(Path(root, "bench").glob("*/*/seed_*/manifest.json")):
        try:
            if json.loads(manifest.read_text(encoding="utf-8")).get("status") != "completed":
                continue
            r = json.loads((manifest.parent / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        r["_seed"] = int(manifest.parent.name.split("_", 1)[1])
        runs[(manifest.parent.parent.parent.name, manifest.parent.parent.name)].append(r)
    return runs


def _matrix(runs):
    """tasks, methods (with runs on every task), score matrix [task, method] of seed means."""
    tasks = sorted({t for t, _ in runs})
    methods = sorted({m for _, m in runs})
    methods = [m for m in methods if all((t, m) in runs for t in tasks)]
    M = np.array([[np.mean([r["selected_test"] for r in runs[(t, m)]]) for m in methods] for t in tasks])
    return tasks, methods, M


def _ranks(M):
    from scipy.stats import rankdata
    return np.array([rankdata(-row) for row in M])           # 1 = best, average ranks for ties


def _holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for i, idx in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - i) * pvals[idx]))
        adj[idx] = running
    return adj


def _target(runs, task, methods_on_task):
    if (task, "random") in runs:
        return float(np.mean([r["selected_test"] for r in runs[(task, "random")]]))
    return float(np.median([np.mean([r["selected_test"] for r in runs[(task, m)]]) for m in methods_on_task]))


def _hard_target(runs, task, methods_on_task):
    return float(np.median([np.mean([r["selected_test"] for r in runs[(task, m)]]) for m in methods_on_task]))


def _style(methods):
    """A distinct colour (tab20) and line style per method; EvoSynth variants solid and thick."""
    import matplotlib
    cmap = matplotlib.colormaps["tab20"]
    out, others = {}, 0
    evo = [m for m in methods if m.startswith("evosynth")]
    for m in methods:
        if m in evo:
            out[m] = {"color": cmap(2 * evo.index(m)), "ls": "-", "lw": 2.4}
        else:
            dark_first = [i for i in range(2 * len(evo), 20, 2)] + [i for i in range(1, 20, 2)]
            out[m] = {"color": cmap(dark_first[others % len(dark_first)]), "ls": ("--", ":", "-.")[others % 3],
                      "lw": 1.5}
            others += 1
    return out


def _to_target(run, target):
    for ev, _, test, cost in run["incumbents"]:
        if test >= target:
            return ev, cost
    return None, None


def _incumbent_curve(run, budget):
    """Incumbent test score after each evaluation 1..budget."""
    curve, k, inc = np.empty(budget), 0, run["incumbents"]
    current = inc[0][2]
    for e in range(1, budget + 1):
        while k < len(inc) and inc[k][0] <= e:
            current = inc[k][2]
            k += 1
        curve[e - 1] = current
    return curve


def _cd_plot(path, methods, avg_ranks, cd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = np.argsort(avg_ranks)
    k = len(methods)
    fig, ax = plt.subplots(figsize=(9, 1.2 + 0.32 * k))
    lo, hi = 1, k
    ax.set_xlim(lo - 0.3, hi + 0.3)
    ax.set_ylim(-(k + 2), 2)
    ax.hlines(0, lo, hi, color="black", lw=1)
    for r in range(lo, hi + 1):
        ax.vlines(r, -0.1, 0.1, color="black", lw=1)
        ax.text(r, 0.35, str(r), ha="center", fontsize=9)
    ax.hlines(1.3, lo, lo + cd, color="black", lw=2)
    ax.text(lo + cd / 2, 1.5, f"CD = {cd:.2f}", ha="center", fontsize=9)
    for i, idx in enumerate(order):
        y = -(i + 1) * 0.8
        ax.vlines(avg_ranks[idx], y, 0, color="gray", lw=0.8)
        ax.hlines(y, avg_ranks[idx], hi + 0.2 if i >= k / 2 else lo - 0.2, color="gray", lw=0.8)
        ax.text(hi + 0.25 if i >= k / 2 else lo - 0.25, y, f"{methods[idx]} ({avg_ranks[idx]:.2f})",
                ha="left" if i >= k / 2 else "right", va="center", fontsize=9)
    sr = avg_ranks[order]                                     # cliques: groups within CD of each other
    cliques, last_end = [], -1
    for i in range(k):
        j = i
        while j + 1 < k and sr[j + 1] - sr[i] < cd:
            j += 1
        if j > i and j > last_end:
            cliques.append((sr[i], sr[j]))
            last_end = j
    for c, (a, b) in enumerate(cliques):
        ax.hlines(-0.25 - 0.18 * c, a - 0.03, b + 0.03, color="black", lw=3)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _anytime(out, runs, tasks, methods):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    budget = min(r["budget"] for rs in runs.values() for r in rs)
    hi = {t: max(r["best_test_evaluated"] for m in methods for r in runs[(t, m)]) for t in tasks}
    lo = {t: float(np.median([_incumbent_curve(r, budget)[min(39, budget - 1)]
                              for m in methods for r in runs[(t, m)]])) for t in tasks}
    curves = {}
    for m in methods:
        rows = [(_incumbent_curve(r, budget) - lo[t]) / max(hi[t] - lo[t], 1e-9) for t in tasks for r in runs[(t, m)]]
        curves[m] = np.percentile(np.array(rows), [25, 50, 75], axis=0)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    style = _style(methods)
    for m in methods:
        q25, q50, q75 = curves[m]
        x = np.arange(1, budget + 1)
        st = style[m]
        ax.plot(x, q50, label=m, color=st["color"], ls=st["ls"], lw=st["lw"])
        if m.startswith("evosynth"):
            ax.fill_between(x, q25, q75, color=st["color"], alpha=0.08)
    ax.set_xlabel("evaluations")
    ax.set_ylabel("normalised incumbent test score (median, IQR)")
    ax.set_ylim(-0.2, 1.05)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "bench_anytime.png", dpi=150)
    plt.close(fig)
    with open(out / "bench_anytime.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["eval"] + [f"{m}_{q}" for m in methods for q in ("q25", "median", "q75")])
        for e in range(budget):
            w.writerow([e + 1] + [round(float(curves[m][q][e]), 4) for m in methods for q in range(3)])


def build_bench_stats(root, out):
    """Write the bench tables and figures into out/; returns the number of method rows (0 = no runs)."""
    from scipy.stats import friedmanchisquare, studentized_range, wilcoxon

    runs = load_bench(root)
    if not runs:
        return 0
    tasks, methods, M = _matrix(runs)
    if len(methods) < 2:
        return 0
    k, n = len(methods), len(tasks)
    R = _ranks(M)
    avg_rank = R.mean(axis=0)
    span = M.max(axis=1, keepdims=True) - M.min(axis=1, keepdims=True)
    norm = (M - M.min(axis=1, keepdims=True)) / np.where(span > 0, span, 1.0)

    targets = {t: _target(runs, t, methods) for t in tasks}
    hard = {t: _hard_target(runs, t, methods) for t in tasks}
    refs = [m for m in methods if m.startswith("evosynth")]
    if len(refs) > MAX_REFS:                                   # an ablation folder: compare with the default only
        refs = [m for m in refs if m == "evosynth"]
    port = [m for m in PORTFOLIO if m in methods]
    oracle = M[:, [methods.index(m) for m in port]].max(axis=1) if port else None

    rows = []
    for j, m in enumerate(methods):
        rs = [r for t in tasks for r in runs[(t, m)]]
        reached = [_to_target(r, targets[t]) for t in tasks for r in runs[(t, m)]]
        ev = [e for e, _ in reached if e is not None]
        cost = [c for e, c in reached if e is not None]
        reached_h = [_to_target(r, hard[t]) for t in tasks for r in runs[(t, m)]]
        ev_h = [e for e, _ in reached_h if e is not None]
        cost_h = [c for e, c in reached_h if e is not None]
        row = {"method": m, "mean_rank": round(float(avg_rank[j]), 3),
               "mean_normalised": round(float(norm[:, j].mean()), 4),
               "mean_test": round(float(M[:, j].mean()), 3), "runs": len(rs),
               "overtuning_mean": round(float(np.mean([r["overtuning"] for r in rs])), 4),
               "overtuned_share": round(float(np.mean([r["overtuning"] > 0 for r in rs])), 3),
               "confirm_gain_mean": (round(float(np.mean([r["selected_test"] - r["raw_selected_test"] for r in rs
                                                         if "raw_selected_test" in r])), 4)
                                     if any("raw_selected_test" in r for r in rs) else "-"),
               "target_reached": f"{len(ev)}/{len(reached)}",
               "evals_to_target_median": int(np.median(ev)) if ev else "-",
               "cost_to_target_median": round(float(np.median(cost)), 1) if cost else "-",
               "hard_reached": f"{len(ev_h)}/{len(reached_h)}",
               "evals_to_hard_median": int(np.median(ev_h)) if ev_h else "-",
               "cost_to_hard_median": round(float(np.median(cost_h)), 1) if cost_h else "-",
               "total_cost_mean": round(float(np.mean([r["total_cost"] for r in rs])), 1)}
        if oracle is not None:
            d = M[:, j] - oracle
            row["vs_best_isolated_wtl"] = (f"{int((d > TIE).sum())}/{int((abs(d) <= TIE).sum())}/"
                                           f"{int((d < -TIE).sum())}")
        for ref in refs:
            if ref == m:
                continue
            i = methods.index(ref)
            d = M[:, i] - M[:, j]
            row[f"{ref}_wtl"] = f"{int((d > TIE).sum())}/{int((abs(d) <= TIE).sum())}/{int((d < -TIE).sum())}"
            try:
                row[f"{ref}_p"] = float(wilcoxon(M[:, i], M[:, j]).pvalue) if np.any(d != 0) else 1.0
            except ValueError:
                row[f"{ref}_p"] = 1.0
        rows.append(row)
    for ref in refs:                                           # Holm correction per reference method
        idx = [i for i, r in enumerate(rows) if f"{ref}_p" in r]
        adj = _holm(np.array([rows[i][f"{ref}_p"] for i in idx]))
        for i, p in zip(idx, adj):
            rows[i][f"{ref}_p_holm"] = round(float(p), 4)
            rows[i][f"{ref}_p"] = round(rows[i][f"{ref}_p"], 4)
    rows.sort(key=lambda r: r["mean_rank"])

    header = ["method", "mean_rank", "mean_normalised", "mean_test", "runs", "overtuning_mean", "overtuned_share",
              "confirm_gain_mean",
              "target_reached", "evals_to_target_median", "cost_to_target_median",
              "hard_reached", "evals_to_hard_median", "cost_to_hard_median", "total_cost_mean"]
    if oracle is not None:
        header.append("vs_best_isolated_wtl")
    for ref in refs:
        header += [f"{ref}_wtl", f"{ref}_p", f"{ref}_p_holm"]
    with open(out / "bench_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([r.get(h, "") for h in header])
    with open(out / "bench_table.md", "w", encoding="utf-8") as f:
        f.write(f"# Surrogate benchmark: {n} tasks, {k} methods\n\nGenerated by `evosynth summary` from "
                "bench/*/*/seed_*/result.json. Unit: seed mean of the selected configuration's noise-free test "
                f"score per task. Win/tie/loss: tie = within {TIE} points. p: Wilcoxon signed-rank over tasks, "
                "Holm-corrected per EvoSynth variant. Definitions: bench_tests.md.\n\n")
        f.write("| " + " | ".join(header) + " |\n|" + "|".join(" --- " for _ in header) + "|\n")
        for r in rows:
            f.write("| " + " | ".join(str(r.get(h, "")) for h in header) + " |\n")

    with open(out / "bench_per_task.csv", "w", newline="", encoding="utf-8") as f, \
            open(out / "bench_per_task.md", "w", encoding="utf-8") as fm:
        w = csv.writer(f)
        w.writerow(["task"] + [x for m in methods for x in (f"{m}_mean", f"{m}_std")] + ["target", "hard_target"])
        fm.write("# Selected test score per task (seed mean ± std; best per task in bold)\n\n")
        fm.write("| task | " + " | ".join(methods) + " | target | hard target |\n|"
                 + "|".join(" --- " for _ in range(k + 3)) + "|\n")
        for ti, t in enumerate(tasks):
            vals = [[r["selected_test"] for r in runs[(t, m)]] for m in methods]
            w.writerow([t] + [x for v in vals for x in (round(np.mean(v), 3), round(np.std(v, ddof=1), 3)
                                                         if len(v) > 1 else 0.0)]
                      + [round(targets[t], 3), round(hard[t], 3)])
            best = int(np.argmax(M[ti]))
            cells = [(f"**{np.mean(v):.2f}**" if j == best else f"{np.mean(v):.2f}")
                     + (f" ± {np.std(v, ddof=1):.2f}" if len(v) > 1 else "") for j, v in enumerate(vals)]
            fm.write(f"| {t} | " + " | ".join(cells) + f" | {targets[t]:.2f} | {hard[t]:.2f} |\n")

    lines = [f"# Tests over {n} tasks and {k} methods\n"]
    if k >= 3 and n >= 2:
        stat, p = friedmanchisquare(*[M[:, j] for j in range(k)])
        lines.append(f"Friedman test on the seed-mean scores: chi² = {stat:.3f}, p = {p:.4g}.\n")
    q = float(studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2))
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
    lines.append(f"Nemenyi critical difference (alpha 0.05): CD = {cd:.3f} average-rank units "
                 f"(q = {q:.3f}); see bench_cd.png.\n")
    if len(port) >= 2:
        P = norm[:, [methods.index(m) for m in port]]
        sbs = port[int(np.argmax(P.mean(axis=0)))]
        sbs_score, vbs_score = float(P.mean(axis=0).max()), float(P.max(axis=1).mean())
        lines.append(f"Portfolio {port}: single best = **{sbs}** (mean normalised {sbs_score:.3f}); "
                     f"virtual best (best of them per task) = {vbs_score:.3f}.\n")
        if vbs_score - sbs_score >= MIN_GAP:
            for m in methods:
                if m.startswith("evosynth") or m.startswith("ng_"):
                    s_m = float(norm[:, methods.index(m)].mean())
                    gap = (s_m - sbs_score) / (vbs_score - sbs_score)
                    lines.append(f"- gap closed by {m}: **{gap:.3f}** (mean normalised {s_m:.3f})")
        else:
            lines.append(f"Gap closed is not reported: virtual best − single best = {vbs_score - sbs_score:.3f} "
                         f"< {MIN_GAP} (the portfolio's algorithms are not complementary enough on these tasks for "
                         "the ratio to be meaningful). See vs_best_isolated_wtl in bench_table.md instead.")
        lines.append("")
    lines.append("Targets per task (Random Search's mean final test score): "
                 + ", ".join(f"{t} {targets[t]:.2f}" for t in tasks) + "\n")
    lines.append("Hard targets per task (median over methods of the mean final test score): "
                 + ", ".join(f"{t} {hard[t]:.2f}" for t in tasks) + "\n")
    lines.append(__doc__[__doc__.index("Definitions"):])
    (out / "bench_tests.md").write_text("\n".join(lines), encoding="utf-8")

    build_compute_table(runs, tasks, methods, targets, hard, refs, out)
    if any("__" in m for m in methods):
        build_ablation_table(runs, tasks, methods, hard, out)
    _cd_plot(out / "bench_cd.png", methods, avg_rank, cd)
    _anytime(out, runs, tasks, methods)
    return len(rows)


def ert(rs, target, unit="cost"):
    """Expected running time of the runs rs to target: spent / successes (inf if no run reaches it)."""
    spent, ok = 0.0, 0
    for r in rs:
        ev, c = _to_target(r, target)
        if ev is None:
            spent += r["total_cost"] if unit == "cost" else r.get("evals_used", r.get("budget", 0))
        else:
            spent += c if unit == "cost" else ev
            ok += 1
    return spent / ok if ok else float("inf")


def compare_per_task(a, b):
    """Per-task values a (EvoSynth variant) vs b (other method), lower = better, inf allowed.

    Returns geometric-mean ratio a/b over tasks where both are finite, tasks better / worse, n finite,
    and the two-sided Wilcoxon p on the log ratios (None if fewer than 5 finite pairs)."""
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    fin = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    lr = np.log(a[fin] / b[fin])
    better, worse = int((a < b).sum()), int((a > b).sum())
    if len(lr) == 0:
        return float("nan"), better, worse, 0, None
    p = None
    if len(lr) >= 5:
        p = float(wilcoxon(lr).pvalue) if np.any(lr != 0) else 1.0
    return float(np.exp(lr.mean())), better, worse, int(fin.sum()), p


COMPUTE_MEASURES = (
    ("total_cost", "Total compute per run (seed mean)"),
    ("ert_cost_easy", "ERT in compute to the easy target"),
    ("ert_cost_hard", "ERT in compute to the hard target"),
    ("ert_evals_easy", "ERT in evaluations to the easy target"),
    ("ert_evals_hard", "ERT in evaluations to the hard target"),
)


def build_compute_table(runs, tasks, methods, targets, hard, refs, out):
    """bench_compute.md / .csv: compute of every EvoSynth variant against every other method, per task."""
    def values(m, measure):
        if measure == "total_cost":
            return [float(np.mean([r["total_cost"] for r in runs[(t, m)]])) for t in tasks]
        _, unit, level = measure.split("_")
        tg = targets if level == "easy" else hard
        return [ert(runs[(t, m)], tg[t], unit) for t in tasks]

    vals = {(m, key): values(m, key) for m in methods for key, _ in COMPUTE_MEASURES}
    rows = []
    for key, _ in COMPUTE_MEASURES:
        for e in refs:
            block = []
            for m in methods:
                if m == e:
                    continue
                g, b, w, n, p = compare_per_task(vals[(e, key)], vals[(m, key)])
                block.append({"measure": key, "evosynth": e, "against": m, "ratio_geomean": g,
                              "better": b, "worse": w, "n_finite": n, "p": p})
            idx = [i for i, r in enumerate(block) if r["p"] is not None]
            for i, q in zip(idx, _holm(np.array([block[i]["p"] for i in idx])) if idx else []):
                block[i]["p_holm"] = float(q)
            rows += block

    def fmt(x, nd=3):
        return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"

    header = ["measure", "evosynth", "against", "ratio_geomean", "better", "worse", "n_finite", "p", "p_holm"]
    with open(out / "bench_compute.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([fmt(r.get(h), 4) if h in ("ratio_geomean", "p", "p_holm") else r.get(h, "")
                        for h in header])
    with open(out / "bench_compute.md", "w", encoding="utf-8") as f:
        f.write(f"# Compute per task: EvoSynth against every method ({len(tasks)} tasks)\n\n"
                "Generated by `evosynth summary`. Each cell: geometric-mean ratio EvoSynth variant ÷ method over "
                "the tasks (< 1 = EvoSynth needs less), tasks where EvoSynth needs less / more, and the "
                "Holm-corrected Wilcoxon p (bold if < 0.05). Definitions of ERT and the targets: "
                "bench_tests.md.\n")
        for key, title in COMPUTE_MEASURES:
            f.write(f"\n## {title}\n\n")
            reach = {m: sum(np.isfinite(v) for v in vals[(m, key)]) for m in methods}
            f.write("| method | tasks reached | " + " | ".join(refs) + " |\n|"
                    + "|".join(" --- " for _ in range(len(refs) + 2)) + "|\n")
            for m in methods:
                cells = []
                for e in refs:
                    r = next((x for x in rows if x["measure"] == key and x["evosynth"] == e and x["against"] == m),
                             None)
                    if r is None:
                        cells.append("")
                        continue
                    ph = r.get("p_holm")
                    pt = fmt(ph) if ph is not None else "-"
                    if ph is not None and ph < 0.05:
                        pt = f"**{pt}**"
                    cells.append(f"{fmt(r['ratio_geomean'], 2)} ({r['better']}/{r['worse']}) p {pt}")
                f.write(f"| {m} | {reach[m]}/{len(tasks)} | " + " | ".join(cells) + " |\n")
    return len(rows)


def build_ablation_table(runs, tasks, methods, hard, out):
    """bench_ablation.md / .csv: every <method>__<variant> against its own <method> (same tasks, seeds).

    Paired per task on seed means: mean change of the selected test score (points), win/tie/loss over
    tasks, Wilcoxon p over tasks (Holm over all variants of the same method), and the change of mean
    overtuning, mean total cost (%) and median evaluations to the hard target.
    """
    from scipy.stats import wilcoxon

    def seedmean(t, m, key):
        return float(np.mean([r[key] for r in runs[(t, m)]]))

    def _cost_ratio_cell(m, base):
        g, b, w, _, p = compare_per_task([seedmean(t, m, "total_cost") for t in tasks],
                                         [seedmean(t, base, "total_cost") for t in tasks])
        return f"{g:.3f} ({b}/{w}, p {p:.3f})" if p is not None else f"{g:.3f} ({b}/{w})"

    rows = []
    for m in methods:
        if "__" not in m:
            continue
        base = m.split("__", 1)[0]
        if base not in methods:
            continue
        a = np.array([seedmean(t, m, "selected_test") for t in tasks])
        b = np.array([seedmean(t, base, "selected_test") for t in tasks])
        d = a - b
        try:
            p = float(wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
        except ValueError:
            p = 1.0
        def ev_hard(mm):
            e = [_to_target(r, hard[t])[0] for t in tasks for r in runs[(t, mm)]]
            e = [x for x in e if x is not None]
            return (np.median(e) if e else np.nan), len(e)
        eh_m, n_m = ev_hard(m)
        eh_b, n_b = ev_hard(base)
        cost_m = np.mean([r["total_cost"] for t in tasks for r in runs[(t, m)]])
        cost_b = np.mean([r["total_cost"] for t in tasks for r in runs[(t, base)]])
        rows.append({"variant": m, "against": base, "delta_test_mean": round(float(d.mean()), 4),
                     "wtl": f"{int((d > TIE).sum())}/{int((abs(d) <= TIE).sum())}/{int((d < -TIE).sum())}",
                     "p": p,
                     "delta_overtuning": round(float(np.mean([seedmean(t, m, "overtuning") - seedmean(t, base, "overtuning")
                                                              for t in tasks])), 4),
                     "delta_total_cost_pct": round(float(100 * (cost_m / cost_b - 1)), 1) if cost_b > 0 else "-",
                     "cost_ratio_tasks": _cost_ratio_cell(m, base),
                     "evals_to_hard": f"{eh_m:.0f} ({n_m}) vs {eh_b:.0f} ({n_b})"})
    for base in {r["against"] for r in rows}:
        idx = [i for i, r in enumerate(rows) if r["against"] == base]
        for i, q in zip(idx, _holm(np.array([rows[i]["p"] for i in idx]))):
            rows[i]["p_holm"] = round(float(q), 4)
            rows[i]["p"] = round(rows[i]["p"], 4)
    rows.sort(key=lambda r: (r["against"], -r["delta_test_mean"]))
    header = ["variant", "against", "delta_test_mean", "wtl", "p", "p_holm", "delta_overtuning",
              "delta_total_cost_pct", "cost_ratio_tasks", "evals_to_hard"]
    with open(out / "bench_ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([r.get(h, "") for h in header])
    with open(out / "bench_ablation.md", "w", encoding="utf-8") as f:
        f.write(f"# Ablations: each variant against its own default ({len(tasks)} tasks)\n\n"
                "Paired per task on seed means. delta_test_mean: mean change of the selected test score in "
                f"points (> 0 = the variant is better); W/T/L over tasks, tie within {TIE} points; p: Wilcoxon "
                "over tasks, Holm-corrected over the variants of the same method; delta_overtuning: change of "
                "mean overtuning (< 0 = less); delta_total_cost_pct: change of the total evaluation cost pooled over "
                "tasks (dominated by the expensive tasks); cost_ratio_tasks: per-task geometric-mean ratio of total "
                "cost, variant ÷ default (< 1 = cheaper), tasks cheaper / dearer, Wilcoxon p on the log ratios; "
                "evals_to_hard: median evaluations to the hard target (runs reaching it) for variant vs default.\n\n")
        f.write("| " + " | ".join(header) + " |\n|" + "|".join(" --- " for _ in header) + "|\n")
        for r in rows:
            f.write("| " + " | ".join(str(r.get(h, "")) for h in header) + " |\n")
    return len(rows)
