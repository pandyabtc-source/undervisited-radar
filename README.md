# Undervisited Radar

Ranks small games (visits < 25,000) by their probability of breaking out
past 100,000 total visits within 30 days of the snapshot.

## Method

For each eligible game, 12 features are built from its daily-visit
series and catalogue stats:

- log-linear slope, fitted level at the last day, and quadratic
  curvature of the daily visits (points with zero visits skipped);
- log of current visits, favourite rate (favorites / visits), average
  session length, log of days since release;
- interactions of slope with favourite rate and session length, and the
  log of the mean of the last 3 daily-visit counts.

A fixed ordinary-least-squares model (coefficients hard-coded in
`main.py`, fitted offline on the 12 public practice snapshots) predicts
the log of the game's next-30-day visit increment. The prediction is
turned into a breakout probability with a normal residual model
(σ ≈ 0.771):

    P = Φ( (μ − log1p(100000 − visits)) / σ )

Games are ranked by P descending (ties broken by ascending id, so the
output is fully deterministic).

## How many picks

The scoring rule punishes extra wrong picks, and weeks with no breakout
only reward an empty list, so the number of picks follows the
platform-wide drift — total daily visits of the last 3 days divided by
the first 3 days, summed over all games in the snapshot:

| drift          | picks |
| -------------- | ----- |
| < 1.08         | 0 (empty list) |
| 1.08 – 1.28    | 4 |
| 1.28 – 1.42    | 7 |
| ≥ 1.42         | 10 |

If at most 2 games are eligible, all of them are returned.

## Notes

Pure Python 3 standard library, no randomness, no clock, no network:
the same input always produces byte-identical output, and each snapshot
runs in well under the 2-second cap.
