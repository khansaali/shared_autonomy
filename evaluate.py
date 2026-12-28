"""Compare the three modes on identical trials with a simulated noisy user."""
import argparse
import csv
import numpy as np
import sim
from sim import OBJECTS, MODES, run_trial

def options():
    p = argparse.ArgumentParser()
    add = lambda name, default, text: p.add_argument(
        name, type=type(default), default=default, help=f"{text} (default {default})")
    add("--trials", 20, "trials per object")
    add("--pull", 6.0, "maximum surprise pull [N]")
    add("--intent-mean", 6.0, "mean user grip command [N]")
    add("--intent-std", 4.0, "spread of user command [N]")
    add("--mass-scale", 1.0, "multiplier on object masses")
    add("--alpha", sim.ALPHA, "assistance share, 0 to 1")
    add("--slip-on", sim.SLIP_ON, "slip ratio that adds force")
    add("--slip-rate", sim.SLIP_RATE, "extra force rate [N/s]")
    add("--friction", sim.MU, "pad friction coefficient")
    add("--out", "results.csv", "output file")
    return p.parse_args()

def main():
    a = options()
    sim.ALPHA, sim.SLIP_ON, sim.SLIP_RATE, sim.MU = a.alpha, a.slip_on, a.slip_rate, a.friction
    settings = {("max_pull" if k == "pull" else k): v for k, v in vars(a).items() if k != "out"}
    rows = []
    for name, (_, _, _, (lo, hi), _) in OBJECTS.items():
        for i in range(a.trials):
            rng = np.random.default_rng(i)
            mass = float(rng.uniform(lo, hi)) * a.mass_scale
            intent = float(np.clip(rng.normal(a.intent_mean, a.intent_std), 1.0, 20.0))  # imprecise user
            pull = float(rng.uniform(0.0, a.pull))
            for mode in MODES:
                result = run_trial(name, mode, mass, lambda t: intent, seed=i, pull=pull)
                rows.append({**result, **settings})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"{'mode':14}{'success':>9}{'dropped':>9}{'crushed':>9}{'peak N':>8}")
    for mode in MODES:
        r = [x for x in rows if x["mode"] == mode]
        pct = lambda k: 100 * np.mean([x[k] for x in r])
        print(f"{mode:14}{pct('success'):8.0f}%{100 - pct('lifted'):8.0f}%"
              f"{pct('crushed'):8.0f}%{np.mean([x['peak_force'] for x in r]):8.1f}")
    wrong = sum(x["mode"] != "manual" and x["seen"] != x["object"] for x in rows)
    print("vision misclassifications:", wrong)

if __name__ == "__main__":
    main()
