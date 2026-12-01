#!/usr/bin/env python
# Experiments of the four hypotheses (ATM-SESAR, group 6). Uses geneticATC.py.
# Authors: Max Bertran, Gerard Artó, Mateu Palomar
#
# Use:   python experiments.py              all (budget study and H1 to H4, about 15 minutes)
#        python experiments.py H1           only one of: budget, H1, H2, H3, H4
#        python experiments.py H1 10        a quick test with 10 runs instead of 100
#
# WHY A MEDIUM BUDGET (population x generations) TO COMPARE CONFIGURATIONS
# To see differences the percentage of solved runs must be far from 0 % and from 100 %.
#   - CASE0 uses 20x20: with 200x200 every selection law solves all the runs.
#   - CASE6 is much harder and uses 100x100: with 20x20 it is almost never solved.
# "python experiments.py budget" reproduces this. The large budgets are only used to
# get the final solutions (common conditions, 1 minute).

import csv
import os
import sys
import time

sys.dont_write_bytecode = True
import geneticATC as g

RUNS = 100                      # runs per setting, seeds 1 to RUNS
CASES = ["CASE6", "CASE0"]
BUDGET = {"CASE6": (100, 100), "CASE0": (20, 20)}      # (population, generations)

# values of every setting unless the experiment changes them
DEFAULTS = {"selection": "jungle", "time_weight": 0, "w_speed": 0.1, "w_heading": 0.3}


def settings(experiment, case):
    """List of (name, changed parameters) of one experiment on one case."""
    if experiment == "budget":
        sizes = [(20, 20), (200, 200)] if case == "CASE0" else [(20, 20), (100, 100)]
        return [("{0}x{1} {2}".format(p, gen, sel),
                 {"population_size": p, "limit": gen, "selection": sel})
                for p, gen in sizes for sel in ["jungle", "king", "lottery"]]
    if experiment == "H1":
        return [(sel, {"selection": sel}) for sel in ["jungle", "king", "lottery"]]
    if experiment == "H2":      # same budget, from large to small population
        sizes = ([(200, 50), (100, 100), (50, 200)] if case == "CASE6"
                 else [(100, 10), (50, 20), (20, 50)])
        return [("{0}x{1}".format(p, gen), {"population_size": p, "limit": gen})
                for p, gen in sizes]
    if experiment == "H3":
        return [("without time", {}), ("with time", {"time_weight": 5})]
    if experiment == "H4":
        return [("speed first", {}), ("equal weights", {"w_speed": 0.2, "w_heading": 0.2})]
    sys.exit("Unknown experiment: " + experiment)


done = {}                       # settings already run (several experiments share them)


def run_setting(case, changes):
    """RUNS runs of the genetic algorithm with these parameters. Returns one row per run."""
    parameters = dict(DEFAULTS, population_size=BUDGET[case][0], limit=BUDGET[case][1])
    parameters.update(changes)
    key = (case, tuple(sorted(parameters.items())))
    if key not in done:
        for name, value in parameters.items():
            setattr(g, name, value)
        rows = []
        for seed in range(1, RUNS + 1):
            start = time.time()
            solution = g.run_ga(seed)
            seconds = time.time() - start
            N, M, T, cost = g.evaluate(solution)
            rows.append({"seed": seed, "N": N, "M": M,
                         "heading_changes": sum(1 for dv, dh in g.decode(solution) if dh != 0),
                         "F": round(g.A * 2 ** N + g.B * M + g.B * cost, 3),
                         "common_F": g.A * 2 ** N + g.B * M,
                         "seconds": round(seconds, 3),
                         "chromosome": "".join(format(x, "03b") for x in solution)})
        done[key] = rows
    return done[key]


def summary(rows):
    solved = [r for r in rows if r["N"] == 0]
    return {"solved_%": 100.0 * len(solved) / len(rows),
            "mean_N": sum(r["N"] for r in rows) / len(rows),
            "best_F": min(r["F"] for r in rows),
            "heading_changes": (sum(r["heading_changes"] for r in solved) / len(solved)
                                if solved else None),
            "seconds_per_run": sum(r["seconds"] for r in rows) / len(rows)}


def verdict(experiment, table):
    """Applies the 'confirmed if' rule written in the presentation (both cases)."""
    checks = []
    for case in CASES:
        r = table[case]
        if experiment == "H1":
            ok = r["jungle"]["solved_%"] - r["king"]["solved_%"] >= 15
        elif experiment == "H2":
            names = list(r)      # first = largest population, last = smallest
            ok = r[names[0]]["solved_%"] - r[names[-1]]["solved_%"] >= 15
        elif experiment == "H3":
            ok = r["with time"]["solved_%"] - r["without time"]["solved_%"] >= 15
        else:
            first, equal = r["speed first"], r["equal weights"]
            if first["heading_changes"] is None or equal["heading_changes"] is None:
                print("  {0}: no solved runs, H4 cannot be decided".format(case))
                return
            ok = (equal["heading_changes"] - first["heading_changes"] >= 0.5
                  and abs(first["solved_%"] - equal["solved_%"]) <= 15)
        print("  {0}: condition {1}".format(case, "met" if ok else "NOT met"))
        checks.append(ok)
    print("  => {0} {1}".format(experiment, "CONFIRMED" if all(checks) else "REFUTED"))


def save(filename, rows):
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    chosen = sys.argv[1] if len(sys.argv) > 1 else "all"
    if len(sys.argv) > 2:
        RUNS = int(sys.argv[2])
    experiments = ["budget", "H1", "H2", "H3", "H4"] if chosen == "all" else [chosen]
    os.makedirs("results", exist_ok=True)

    for experiment in experiments:
        table, all_runs, all_summaries = {}, [], []
        print("\n===== {0} ({1} runs per setting) =====".format(experiment, RUNS))
        for case in CASES:
            g.load_case(case)
            table[case] = {}
            for name, changes in settings(experiment, case):
                rows = run_setting(case, changes)
                s = summary(rows)
                table[case][name] = s
                all_runs += [dict(case=case, setting=name, **r) for r in rows]
                all_summaries.append(dict(case=case, setting=name,
                                          **{k: (round(v, 3) if v is not None else "")
                                             for k, v in s.items()}))
                heading = s["heading_changes"]
                print("  {0} {1:18s} solved {2:5.1f} %   mean N {3:.2f}   best F {4:7.3f}   "
                      "heading changes {5}   {6:.2f} s/run".format(
                          case, name, s["solved_%"], s["mean_N"], s["best_F"],
                          "-" if heading is None else format(heading, ".2f"),
                          s["seconds_per_run"]), flush=True)
        if experiment != "budget" and RUNS == 100:
            verdict(experiment, table)
        # quick tests are saved apart so that they do not overwrite the real results
        suffix = "" if RUNS == 100 else "_test{0}".format(RUNS)
        save("results/{0}_runs{1}.csv".format(experiment, suffix), all_runs)
        save("results/{0}_summary{1}.csv".format(experiment, suffix), all_summaries)
