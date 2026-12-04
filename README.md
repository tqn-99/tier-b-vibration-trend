# tier-b-vibration-trend

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/tqn-99/tier-b-vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/tqn-99/tier-b-vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Vibration trend classification and onset estimation for make.fun's
"Vibration Trend Classification and Onset Estimation" bounty ($20, 1 paid).

`main.py` (Python 3 standard library only) reads one JSON line
`{"timestamps": [...], "values": [...]}` from a `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line
`{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`).

## Approach

All work is done in log10 space, where the vibration amplitudes,
floor readings, cycles and level shifts are all multiplicative.

1. **Inactive floor detection.** Floor readings form a tight low
   cluster separated from the active level by a wide gap. Found by
   scanning the sorted log-values for the first wide gap (≥ 0.30)
   whose lower side is a tight cluster, with a histogram
   peak/valley fallback for series where a few intermediate readings
   bridge the gap. Floor readings are excluded from the active set
   (they still count as inactive time, never as signal).
2. **Rules A and B (insufficient_data).** Fewer than 15 active
   readings, or an active span under 14 days, is insufficient data
   regardless of shape.
3. **Departure search (two phases).** Phase 1 finds candidate
   departures at a noise-level threshold (3σ from the MAD of
   successive differences): 3 consecutive elevated readings and at
   least 7 of the next 10 elevated, so lone glitches and brief
   restart transients are ignored. Phase 2 validates each candidate
   against the pre-candidate envelope (90th percentile of the
   readings before it, after dropping a gap-separated transient
   cluster, +3%): a genuine departure keeps three consecutive
   5-reading blocks above the envelope, while a high phase of a
   recurring operating level returns below it inside those blocks.
   A short genuine spike is confirmed instead by two passing blocks
   plus a peak at least 1.5× the envelope.
4. **Rule C (insufficient_data).** A clear upward departure only at
   the very end with 2–5 elevated readings, ending less than 7 days
   after the midpoint between the last pre-departure reading and the
   first elevated tail reading, is insufficient data.
5. **Shape.** With the post-onset level, peak and end level (window
   medians in log space): recovered toward baseline ⇒
   `spike_recovery`; still climbing from the early-post level to the
   end ⇒ `sustained_rise`; otherwise `step_stable`. Onset is the
   midpoint between the last reading at/below the envelope before
   the confirmed run and the run's first reading, so it can fall in
   a gap.
6. **Confirmation.** A change needs ≥ 6 active readings strictly
   before onset spanning ≥ 10 days and ≥ 7 at/after onset spanning
   ≥ 14 days; otherwise it falls back to rule C / `no_change`.

## Verification

- Official dev examples (kit `examples/`), scored with the kit's own
  checker (`examples/reference/checker/main.ts`): **8/8 cases pass**
  (dev-1 sustained_rise, dev-2 no_change, dev-3 insufficient_data,
  dev-4 step_stable, dev-5 no_change, dev-6 step_stable, dev-7
  spike_recovery, dev-8 no_change), including exact onset times.
- Synthetic stress suite (70 generated series covering all five
  labels, floor/gap/glitch/transient/cycle effects, rules A/B/C):
  52/70, with the misses concentrated in deliberately ambiguous
  combinations (e.g. a 1.25× step inside a 1.4× operating cycle).
- Runtime: ~0.14 s for a 30,000-reading case (cap is 1.2 s per case).
