"""Train a slip detector on simulated touch data and compare it with the threshold."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import sim
from sim import OBJECTS, run_trial

NOISE, DELAY = 0.3, 10   # sensor noise [N], delay [time steps of 2 ms]

def features(w):
    n, t = w[:, 0], w[:, 1]
    r = t / (sim.MU * np.maximum(n, 0.5))
    half = len(w) // 2
    return [n.mean(), n.std(), t.mean(), t.std(), r.mean(), r.max(),
            r[half:].mean() - r[:half].mean()]

def threshold(w):
    n, t = w[-1]
    return n > 0.5 and t / (sim.MU * n) > sim.SLIP_ON

def draw(name, rng):
    lo, hi = OBJECTS[name][3]
    return float(rng.uniform(lo, hi)), float(rng.uniform(0, 6))

def collect(seeds):
    """Fixed-grip trials, many too weak on purpose, so that slip happens."""
    log = []
    for name in OBJECTS:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            mass, pull = draw(name, rng)
            grip = float(rng.uniform(1.0, 9.0))
            run_trial(name, "manual", mass, lambda t: grip, seed=seed, pull=pull,
                      noise=NOISE, delay=DELAY, log=log)
    x = np.array([features(w) for w, _, _ in log])
    y = np.array([s for _, s, _ in log])
    return x, y, [w for w, _, _ in log]

def main():
    x, y, _ = collect(range(100, 160))
    model = RandomForestClassifier(n_estimators=30, max_depth=8, random_state=0,
                                   class_weight="balanced").fit(x, y)
    xt, yt, windows = collect(range(500, 520))       # unseen trials
    print(f"test samples: {len(yt)}, of which slipping: {yt.sum()}")
    predictions = {"threshold": np.array([threshold(w) for w in windows]),
                   "learned": model.predict(xt)}
    print(f"{'detector':11}{'detected':>10}{'false alarms':>14}")
    for k, p in predictions.items():
        print(f"{k:11}{100 * p[yt].mean():9.0f}%{100 * p[~yt].mean():13.1f}%")

    learned = lambda w: bool(model.predict([features(w)])[0])
    print("\nclosed-loop success on unseen trials")
    for label, det in (("threshold", None), ("learned", learned)):
        wins, peaks = [], []
        for name in OBJECTS:
            for seed in range(20):
                rng = np.random.default_rng(seed)
                mass, pull = draw(name, rng)
                intent = float(np.clip(rng.normal(6, 4), 1, 20))
                r = run_trial(name, "vision_touch", mass, lambda t: intent, seed=seed,
                              pull=pull, detector=det, noise=NOISE, delay=DELAY)
                wins.append(r["success"])
                peaks.append(r["peak_force"])
        print(f"{label:11}{100 * np.mean(wins):9.0f}%   mean peak {np.mean(peaks):.1f} N")

if __name__ == "__main__":
    main()
