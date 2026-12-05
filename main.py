#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games under 25k visits most likely to
pass 100k visits within 30 days. Stdlib only, deterministic, no network.

Model: logistic regression on 17 per-game features (recent level, spike-robust
growth slope, growth ratio, spike/fade shape, favorites ratio, session length,
age, level-vs-visits-needed), fitted on the 12 public practice snapshots.
Week gate: when the platform as a whole is drifting down (total daily visits
falling and established games falling and median game slope negative), no game
plausibly breaks out, so the answer is the empty list.
"""
import json
import math
import os
import sys

# Fitted weights (feature order below): w, mean, sd; b is the intercept.
FEATS = ("ll3", "slope", "slope7", "grow", "spike", "fade", "fav", "logsess",
         "logage", "old", "young", "levneed", "ll3_slope", "slope2",
         "ylevel", "cons", "l3med")
W = (0.5066, 0.05, 0.1514, 0.7795, -0.5109, 0.148, 0.3008, 0.3054, 0.0831,
     -0.3996, -0.097, 0.4803, 0.6689, -0.1035, 0.0311, -0.2518, -0.2122)
MU = (4.7502, 0.0051, 0.002, 0.191, 0.6511, -0.0227, 0.0525, 2.4599, 3.6517,
      0.3751, 0.0955, -3.3246, 0.034, 0.0074, 0.5515, 0.4557, 0.1741)
SD = (1.5602, 0.0856, 0.1085, 0.8177, 0.7472, 0.2462, 0.0298, 0.6201, 1.4809,
      0.4841, 0.2939, 1.6328, 0.4864, 0.0175, 1.7281, 0.1939, 0.6094)
B = -4.7087
THRESH = 0.25  # only picks at least this likely to break out


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def ts_slope(ys):
    """Theil-Sen slope of log daily visits: median pairwise slope."""
    n = len(ys)
    if n < 2:
        return 0.0
    sl = []
    for i in range(n):
        yi = ys[i]
        for j in range(i + 1, n):
            sl.append((ys[j] - yi) / (j - i))
    return median(sl)


def trim_spikes(act):
    """Replace one-day spike values (far above the series median) with it."""
    med = median(act)
    out = []
    for i, v in enumerate(act):
        others = act[:i] + act[i + 1:]
        if v > 4 * max(1.0, med) and v > 3 * max(1.0, median(others)):
            out.append(med)
        else:
            out.append(v)
    return out


def log_slope(totals):
    """Least-squares slope of log daily totals over the 14 days."""
    n = len(totals)
    xs = list(range(n))
    ys = [math.log(t + 1) for t in totals]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def features(g):
    d = g["daily_visits"]
    n = len(d)
    age = g.get("days_since_release", n) or 1
    m = min(age, n)
    act = d[n - m:] if m > 0 else list(d)
    la = [float(v) for v in act]
    logs = [math.log(v + 1) for v in la]
    slope = ts_slope([math.log(v + 1) for v in trim_spikes(act)])
    slope7 = ts_slope([math.log(v + 1) for v in trim_spikes(act[-7:])])
    last3 = sum(la[-3:]) / len(la[-3:]) if la else 0.0
    first3 = sum(la[:3]) / len(la[:3]) if la else 0.0
    med = median(la)
    mxd = max(la) if la else 0.0
    last = la[-1] if la else 0.0
    need = 100000 - g["visits"]
    ll3 = math.log(last3 + 1)
    sl = clip(slope, -0.3, 0.4)
    cons = (sum(1 for i in range(1, len(act)) if act[i] > act[i - 1])
            / max(1, len(act) - 1))
    return {
        "ll3": ll3,
        "slope": sl,
        "slope7": clip(slope7, -0.3, 0.4),
        "grow": clip(math.log((last3 + 1) / (first3 + 1)), -2, 3),
        "spike": clip(math.log((mxd + 1) / (med + 1)), 0, 3),
        "fade": clip(math.log((last + 1) / (last3 + 1)), -2, 2),
        "fav": g["favorites"] / max(1, g["visits"]),
        "logsess": math.log(max(0.5, g.get("avg_session_min", 10))),
        "logage": math.log(age + 1),
        "old": 1.0 if age >= 60 else 0.0,
        "young": 1.0 if age <= 3 else 0.0,
        "levneed": math.log((last3 * 30 + 1) / max(1, need)),
        "ll3_slope": ll3 * sl,
        "slope2": sl * sl,
        "ylevel": math.log(last + 1) if age <= 3 else 0.0,
        "cons": cons,
        "l3med": math.log((last3 + 1) / (med + 1)),
    }


def score(f):
    z = B
    for name, w, mu, sd in zip(FEATS, W, MU, SD):
        z += w * (f[name] - mu) / sd
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        in_dir = "/input"
        names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
        in_path = os.path.join(in_dir, names[0])
        out_dir = "/output"
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, names[0][:-3] + ".out")
    with open(in_path, encoding="utf-8") as fh:
        snap = json.load(fh)
    games = snap["games"]
    n = len(games[0]["daily_visits"]) if games else 14

    # Week gate: platform-wide drift. Totals over all games and over the
    # established games (25k+ visits), plus the median eligible game's slope.
    totals = [sum(g["daily_visits"][i] for g in games) for i in range(n)]
    est = [g for g in games if g["visits"] >= 25000]
    etot = [sum(g["daily_visits"][i] for g in est) for i in range(n)] if est else totals
    drift = log_slope(totals)
    drift_est = log_slope(etot)
    slopes = []
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        f = features(g)
        d = g["daily_visits"]
        m = min(g.get("days_since_release", len(d)) or 1, len(d))
        act = d[len(d) - m:]
        slopes.append(ts_slope([math.log(v + 1) for v in act]))
        scored.append((score(f), g["id"]))
    med_slope = median(slopes) if slopes else 0.0
    if drift < 0.006 and drift_est < -0.002 and med_slope < -0.01:
        ranked = []
    else:
        scored.sort(key=lambda t: (-t[0], t[1]))
        ranked = [gid for p, gid in scored if p >= THRESH][:10]
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main(sys.argv)
