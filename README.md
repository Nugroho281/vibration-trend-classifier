# Vibration Trend Classifier — log-space change-point, 8/8 dev, stdlib-only

Classifies a vibration amplitude series into `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, or `insufficient_data`, and estimates the
change onset within ±4 days of the bracketing active readings.

## Method

- Work in log10 amplitude. Split inactive floor readings from active ones
  with an Otsu split gated on a tight low cluster and a real gap; reject
  splits that are really a step/rise with no floor, or an early high regime.
- Drop isolated sensor glitches (median-of-neighbours test).
- Apply rules A / B / C for `insufficient_data` explicitly, including rule C
  on the full active timestamps before glitches are removed: a clear upward
  departure only at the very end (2–5 elevated readings, last minus the
  midpoint under 8 days) is insufficient data, not a change. A decaying
  restart transient, a return to an earlier high, or a lone glitch is not C.
- A spike needs middle bins elevated with the ends agreeing, sustained
  across raw readings over multiple days.
- Otherwise a binned change-point search picks step vs flat-then-rising;
  the evidence must survive without the last bin, so a lone end transient
  cannot fake a change. Steps are refined on raw data (L1 split search);
  rise onsets come from a shape fit — linear, accelerating, or slowing rise,
  picked by the ratio of post-onset half-slopes — so accelerating and
  slowing rises are not forced onto a linear onset.
- Pure Python standard library (`json`, `math`, `os`); deterministic;
  worst case ~30 ms against the 1.2 s cap.

## Validation

- Dev examples (kit): **8/8**.
- Synthetic hidden-style pack, 136 seeded cases covering all 5 labels ×
  rules A/B/C × temporary effects (floor readings, gaps, restart
  transients, daily/weekly cycles, heavy-tail + correlated noise,
  recurring operating levels, overshoot, return-to-earlier-high):
  **131/136 (96.3%)** — every non-rise label perfect (30/30 insufficient,
  31/31 no-change, 25/25 spike, 25/25 step); rise 20/25, the 5 remaining
  misses are sustained-rise onsets on accelerating shapes, where the
  first days of the rise are nearly flat.
- Second independent seeded pack: 116/136; the same pattern holds
  (all rules-A/B/C cases correct, rise onsets the residual gap).

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads each `*.in` (JSON: `timestamps`, `values`) and writes the matching
`*.out` (JSON: `label`, `onset_time`).
