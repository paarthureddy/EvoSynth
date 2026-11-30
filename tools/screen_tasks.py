"""
Screen the surrogate benchmark tasks for saturation (to-do plan Phase 5 checkpoint, fix 1).

The pilot showed that xgboost_1493 cannot separate methods: almost every method scores 100.00.
The rule below was fixed BEFORE screening:

    Sample N_RANDOM = 5000 random latent vectors per task (the same decoder every method uses) and
    take the noise-free surrogate scores. A task is TRIVIAL if at least 1 % of them lie within
    0.1 score points of the best of the sample: Random Search with 500 evaluations would then
    reach near-optimal with probability 1 - 0.99^500 > 99 %, so the task cannot rank methods.

Original suite (settings/benchmarks.toml): for scenario index s (super 0, xgboost 1, ranger 2),
numpy default_rng(s).choice(sorted ids, n, replace=False), ids already chosen excluded.
Replacements: for the same scenario, default_rng(100 + s).permutation(the remaining ids, sorted),
taken in that order, skipping trivial ones, until the scenario has its n tasks again.

Writes results_v3/calibration/task_screen.json and prints the TOML lines for [benchmarks.tasks].
Run with the project's .venv:  .venv/Scripts/python tools/screen_tasks.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evosynth.config import load_config, set_settings          # noqa: E402
from evosynth.paths import RESULTS_V3_DIR, assert_writable     # noqa: E402

N_RANDOM = 5000
WITHIN = 0.1             # score points
TRIVIAL_FRACTION = 0.01
SCENARIOS = (("rbv2_super", "super", 6), ("rbv2_xgboost", "xgboost", 3), ("rbv2_ranger", "ranger", 3))


def screen(scenario, instance, settings):
    from evosynth.benchmarks.yahpo import YahpoProblem
    from evosynth.core.decoding import decode_vector_to_dict
    p = YahpoProblem(f"screen_{instance}", scenario, instance, seed=0, settings=settings)
    rng = np.random.default_rng(12345)
    d = len(list(p.space.keys()))
    scores = np.array([p.test_score(decode_vector_to_dict(rng.random(d), p.space)) for _ in range(N_RANDOM)])
    best = float(scores.max())
    frac = float(np.mean(scores >= best - WITHIN))
    return {"scenario": scenario, "instance": str(instance), "random_best": round(best, 4),
            "random_median": round(float(np.median(scores)), 4),
            "random_p90": round(float(np.quantile(scores, 0.9)), 4),
            "frac_within_0.1": round(frac, 5), "trivial": frac >= TRIVIAL_FRACTION}


def main():
    settings = load_config()
    set_settings(settings)
    from evosynth.benchmarks.yahpo import _benchmark
    current = {name: (spec[0], str(spec[1])) for name, spec in settings.benchmarks.tasks.to_dict().items()}
    chosen = {inst for _, inst in current.values()}
    report, final = {}, {}
    for s, (scenario, short, n) in enumerate(SCENARIOS):
        mine = [inst for sc, inst in current.values() if sc == scenario]
        keep = []
        for inst in mine:
            r = screen(scenario, inst, settings)
            report[f"{short}_{inst}"] = {**r, "origin": "original"}
            print(f"{short}_{inst:>6}  best {r['random_best']:7.3f}  median {r['random_median']:7.3f}  "
                  f"within 0.1: {100 * r['frac_within_0.1']:6.2f}%  {'TRIVIAL' if r['trivial'] else 'ok'}")
            if not r["trivial"]:
                keep.append(inst)
        all_ids = sorted(_benchmark(scenario, mine[0]).instances, key=int)
        pool = [i for i in all_ids if i not in chosen]
        for inst in np.random.default_rng(100 + s).permutation(pool).tolist():
            if len(keep) >= n:
                break
            r = screen(scenario, inst, settings)
            chosen.add(inst)
            report[f"{short}_{inst}"] = {**r, "origin": "replacement"}
            print(f"{short}_{inst:>6}  best {r['random_best']:7.3f}  median {r['random_median']:7.3f}  "
                  f"within 0.1: {100 * r['frac_within_0.1']:6.2f}%  {'TRIVIAL' if r['trivial'] else 'ok'}  (replacement)")
            if not r["trivial"]:
                keep.append(inst)
        for inst in sorted(keep, key=int):
            final[f"{short}_{inst}"] = [scenario, inst]
    out = RESULTS_V3_DIR / "calibration"
    assert_writable(RESULTS_V3_DIR)
    out.mkdir(parents=True, exist_ok=True)
    rule = {"n_random": N_RANDOM, "within": WITHIN, "trivial_fraction": TRIVIAL_FRACTION,
            "replacement": "default_rng(100 + scenario index).permutation(remaining sorted ids)"}
    (out / "task_screen.json").write_text(json.dumps({"rule": rule, "tasks": report, "suite": final}, indent=2),
                                          encoding="utf-8")
    print("\n[benchmarks.tasks]")
    for name, (sc, inst) in final.items():
        print(f'{name} = ["{sc}", "{inst}"]')


if __name__ == "__main__":
    main()
