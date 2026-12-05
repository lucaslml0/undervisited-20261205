# undervisited-20261205

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/lucaslml0/undervisited-20261205/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/lucaslml0/undervisited-20261205/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Undervisited Radar — rank the Roblox games under 25,000 visits most likely to pass 100,000 visits within 30 days.

`main.py` (Python 3, stdlib only, no network, deterministic) reads one snapshot from `/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`. For local testing it also accepts `main.py <input> <output>`.

## How it works

- **Features per eligible game:** recent daily-visit level, spike-robust (Theil–Sen) growth slope over the 14 days, growth ratio, spike/fade shape, favorites ratio, session length, age, and level vs. visits still needed to reach 100k.
- **Model:** logistic regression on those features, fitted on the 12 public practice snapshots; picks are games with predicted breakout probability ≥ 0.25, likeliest first, at most 10.
- **Week gate:** when the platform as a whole is drifting down (falling total daily visits, falling established games, negative median game slope), no game plausibly breaks out, so the answer is the empty list — this is what catches the no-breakout weeks.

## Practice results (kit checker, bar 0.4)

| case | score | case | score |
| --- | --- | --- | --- |
| ex1 | 1.00 | p07 | 0.72 |
| p01 | 0.00 | p08 | 0.87 |
| p02 | 0.49 | p09 | 0.86 |
| p03 | 0.77 | p10 | 1.00 |
| p04 | 0.43 | p11 | 1.00 |
| p05 | 0.44 | p12 | 1.00 |
| p06 | 0.55 | | |

12 of 13 pass. Runtime is ~0.06 s per case (cap 2 s).

<sub>Entered on [make.fun](https://make.fun/?ref=w8dfntsk&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
