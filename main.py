#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun entry).

Reads one JSON line {"timestamps": [...], "values": [...]} from each .in file
in MAKEFUN_INPUT_DIR (default /input) and writes {"label": ..., "onset_time": ...}
to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Pure Python 3 standard library. Labels: sustained_rise, step_stable,
spike_recovery, no_change, insufficient_data.

Method, in brief: work in log10 space. First separate low inactive floor
readings (a tight cluster split from the active readings by a wide gap, or a
histogram peak). Then apply the three insufficient-data rules (too few active
readings, too short an active span, or a departure only in the last few
readings). Otherwise look for a sustained departure from the baseline: a
candidate needs three consecutive elevated readings with most of the next ten
elevated, and it must stay above the pre-candidate envelope (95th percentile
of what came before) for three blocks of five. The onset is the midpoint
between the last pre-run reading at/below the envelope and the run's first
reading. The post-onset shape decides sustained_rise vs step_stable vs
spike_recovery.
"""
import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def med(values):
    """Median of a list of numbers (0.0 for an empty list)."""
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return 0.0
    half = count // 2
    if count % 2:
        return ordered[half]
    return 0.5 * (ordered[half - 1] + ordered[half])


def _split_ok(logs, times, threshold, gap):
    """Whether a low/high split at threshold is a real inactive floor.

    A genuine floor is either time-interleaved with the active readings
    (floor blocks sit among active readings, before and after), or the
    jump is far larger than any plausible step (>= 0.70 in log10: the
    dev examples show floor gaps 0.73-1.95 and steps 0.09-0.57).
    A clean time-prefix/suffix split with a modest gap is a pre-change
    baseline, not a floor: splitting there would delete the baseline
    and hide a step entirely.
    """
    if times is None:
        return True
    below_t = sorted(t for t, y in zip(times, logs) if y < threshold)
    above_t = sorted(t for t, y in zip(times, logs) if y >= threshold)
    if not below_t or not above_t:
        return False
    # Time ranges overlap (quantiles, so a stray glitch cannot fake it):
    # floor blocks sit among active readings, while a pre-change baseline
    # occupies a strict time-prefix and the post-change level a suffix.
    if len(below_t) >= 3 and len(above_t) >= 3:
        b10 = below_t[len(below_t) // 10]
        b90 = below_t[(9 * len(below_t)) // 10]
        a10 = above_t[len(above_t) // 10]
        a90 = above_t[(9 * len(above_t)) // 10]
        if a10 < b90 and a90 > b10:
            return True
    return gap >= 0.70


def floor_level(logs, times=None):
    """Log10 threshold separating low inactive floor readings from active ones.

    Walks the sorted log-values upward from the minimum and splits at the
    first wide gap (>= 0.30). The readings below the gap count as a floor
    when they form a tight cluster (their 25-75 percentile range is at most
    0.35 in log10: a floor is one low level with small noise, while the
    early part of a rise spans a wide range) and enough readings sit above
    the gap. When only a couple of readings sit above the gap they could
    be glitches rather than a real active level, so then the gap must be
    at least 1.0 in log10.
    """
    ordered = sorted(logs)
    total = len(ordered)
    if total < 8:
        return None
    for idx in range(total - 1):
        gap = ordered[idx + 1] - ordered[idx]
        if gap < 0.30:
            continue
        cluster = ordered[:idx + 1]
        if len(cluster) < 2:
            continue
        low_q = cluster[max(0, len(cluster) // 4)]
        high_q = cluster[min(len(cluster) - 1, (3 * len(cluster)) // 4)]
        if high_q - low_q > 0.35:
            continue
        above = total - (idx + 1)
        if above < 3 and gap < 1.0:
            continue
        thr = 0.5 * (ordered[idx] + ordered[idx + 1])
        if not _split_ok(logs, times, thr, gap):
            continue
        return thr
    return _hist_floor(logs, times)


def _hist_floor(logs, times=None):
    """Histogram fallback for floor_level.

    Used when the sorted values bridge the floor/active gap with a few
    intermediate readings, so no wide sorted gap exists. The floor is the
    lowest prominent peak of the log-value histogram, separated from the
    next peak by at least 0.5 in log10 with a nearly empty valley between
    them. A rising series also forms peaks, but its values flow
    continuously through the gap, so the valley is populated and no floor
    is found.
    """
    total = len(logs)
    lo, hi = min(logs), max(logs)
    if hi - lo < 0.45:
        return None
    width = 0.15
    bins = int((hi - lo) / width) + 1
    if bins < 3 or bins > 400:
        return None
    hist = [0] * bins
    for value in logs:
        slot = int((value - lo) / width)
        if slot >= bins:
            slot = bins - 1
        hist[slot] += 1
    min_peak = max(3, int(0.03 * total))
    peaks = []
    for slot in range(bins):
        left = hist[slot - 1] if slot > 0 else 0
        right = hist[slot + 1] if slot < bins - 1 else 0
        if hist[slot] >= min_peak and hist[slot] >= left and hist[slot] >= right:
            peaks.append(slot)
    if len(peaks) < 2:
        return None
    first = peaks[0]
    second = None
    for peak in peaks[1:]:
        if (peak - first) * width >= 0.50:
            second = peak
            break
    if second is None:
        return None
    valley = min(hist[first:second + 1])
    if valley > 0.15 * min(hist[first], hist[second]):
        return None
    valley_slot = min(range(first, second + 1), key=lambda j: hist[j])
    threshold = lo + (valley_slot + 0.5) * width
    above = sum(1 for value in logs if value > threshold)
    if above < 5 and (second - first) * width < 1.0:
        return None
    if not _split_ok(logs, times, threshold, (second - first) * width):
        return None
    return threshold


def classify(times, values):
    total = len(times)
    logs = [math.log10(v) if v > 0 else -9.0 for v in values]
    floor = floor_level(logs, times)
    if floor is None:
        active = list(range(total))
    else:
        active = [i for i in range(total) if logs[i] >= floor]
    # Rule A: fewer than 15 active readings -> insufficient.
    if len(active) < 15:
        return "insufficient_data", None
    at = [times[i] for i in active]
    ay = [logs[i] for i in active]
    # Rule B: active span under 14 days -> insufficient.
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    count = len(active)

    # Robust noise scale from successive differences of active log values.
    steps = [ay[i + 1] - ay[i] for i in range(count - 1)]
    med_step = med(steps)
    mad = med([abs(d - med_step) for d in steps])
    sigma = 1.4826 * mad / math.sqrt(2.0) if mad > 0 else 0.01
    # Low departure threshold (noise level only). Recurring operating levels
    # cycle well above this, so candidates found with it are re-validated
    # against an adaptive envelope in the second phase.
    thr = max(0.06, 3.0 * sigma)
    rise_thr = 0.12

    # Baseline: median of the first quarter of active readings, after
    # dropping its top quartile so a short restart transient at the very
    # start cannot inflate it.
    k0 = max(7, count // 4)
    first_q = sorted(ay[:k0])
    base = med(first_q[:max(1, (3 * len(first_q)) // 4)])

    def elevated(i, level):
        return ay[i] > level

    # Phase 1: candidate departures at the low threshold. A candidate
    # starts with 3 consecutive elevated readings and at least 7 of the
    # next 10 elevated (a lone glitch or a brief restart transient is not).
    def find_candidate(start):
        i = start
        while i < count:
            if elevated(i, base + thr):
                window = ay[i:i + 10]
                hits = sum(1 for y in window if y > base + thr)
                run3 = (i + 2 < count and elevated(i + 1, base + thr)
                        and elevated(i + 2, base + thr))
                if run3 and hits >= 7:
                    return i
                if hits < 7:
                    j = i
                    while j < count and elevated(j, base + thr):
                        j += 1
                    i = j
                else:
                    i += 1
            else:
                i += 1
        return None

    # Envelope of the readings before a candidate: the 95th percentile
    # after dropping a small cluster of extreme values separated from the
    # rest by a clear gap (a restart transient), so the transient cannot
    # inflate the envelope.
    def envelope(pre_sorted):
        s = list(pre_sorted)
        n = len(s)
        if n >= 10:
            top = max(2, n // 7)  # look only at the top ~15%
            best_gap = 0.0
            best_k = None
            for k in range(n - top, n - 1):
                g = s[k + 1] - s[k]
                if g > best_gap:
                    best_gap = g
                    best_k = k
            if best_k is not None and best_gap > 0.05 \
                    and (n - 1 - best_k) <= max(2, n // 10):
                s = s[:best_k + 1]
        return s[min(len(s) - 1, (90 * len(s)) // 100)]

    # Phase 2: validate a candidate against the pre-candidate envelope.
    # The envelope is the 95th percentile of the readings before the
    # candidate after dropping their top 5% (so a restart transient cannot
    # inflate it), raised by 3%. A genuine departure keeps at least 15
    # readings above the envelope (three consecutive blocks of 5, judged
    # by each block's second-smallest reading so one glitch cannot break
    # a block); a high phase of a recurring operating level returns below
    # the envelope inside those blocks. A short genuine spike is
    # confirmed instead by two passing blocks plus a peak at least 1.5x
    # the envelope. Returns (run_start, resume_index) or (None, resume).
    def validate(cand):
        pre = sorted(ay[:cand])
        if len(pre) >= 10:
            env = envelope(pre)
            thr_hi = max(base + thr, env + math.log10(1.03))
        else:
            env = base
            thr_hi = base + thr
        j = cand
        while j < count and ay[j] <= thr_hi:
            j += 1
        if j >= count:
            return None, count
        passed = 0
        k = j
        fail_at = None
        while passed < 3 and k < count:
            chunk = ay[k:min(k + 5, count)]
            if len(chunk) < 2:
                break
            ordered_chunk = sorted(chunk)
            ok = ordered_chunk[1] > thr_hi
            if ok:
                passed += 1
                k += len(chunk)
            else:
                fail_at = k
                break
        if passed >= 3:
            return j, None
        if passed >= 2 and max(ay[j:j + 10]) > env + math.log10(1.5):
            return j, None
        return None, (fail_at + 5 if fail_at is not None else k + 1)

    onset_idx = None
    start = 0
    while True:
        cand = find_candidate(start)
        if cand is None:
            break
        run_start, resume = validate(cand)
        if run_start is not None:
            onset_idx = run_start
            break
        if resume is None or resume <= start:
            break
        start = resume

    if onset_idx is None:
        # No sustained departure: a tail-only departure may still be
        # rule C (insufficient_data).
        return _tail_rule(at, ay, base, thr, None)

    # Onset: midpoint between the last reading at/below the envelope
    # before the confirmed run and the run's first reading.
    pre_run = sorted(ay[:onset_idx])
    if len(pre_run) >= 10:
        env = envelope(pre_run)
        thr_hi = max(base + thr, env + math.log10(1.03))
    else:
        thr_hi = base + thr
    j = onset_idx - 1
    while j >= 0 and elevated(j, thr_hi):
        j -= 1
    if j >= 0:
        onset = 0.5 * (at[j] + at[onset_idx])
    else:
        onset = at[onset_idx]
    pre = [k for k in range(onset_idx) if at[k] < onset]
    post = [k for k in range(onset_idx, count)]
    if len(pre) < 6 or (pre and at[pre[-1]] - at[pre[0]] < 10.0):
        # Departure too early to confirm; if it is a tail-only departure
        # with 2-5 elevated readings it is rule C, else no change.
        return _tail_rule(at, ay, base, thr, onset_idx)
    if len(post) < 7 or at[post[-1]] - at[post[0]] < 14.0:
        return _tail_rule(at, ay, base, thr, onset_idx)

    # Shape of the post-onset region (window medians, log space).
    # Early-post level: median of first 7 post readings (after any ramp
    # settles, use readings 3..10); end level: median of last 7 readings.
    post_y = ay[onset_idx:]
    early = med(post_y[3:10]) if len(post_y) > 10 else med(post_y[:7])
    end = med(post_y[-7:])
    peak = max(med(post_y[j:j + 7]) for j in range(0, max(1, len(post_y) - 6)))
    # Mid levels for rise detection: 25% and 75% regions of post.
    q = len(post_y) // 4
    mid25 = med(post_y[q:q + 7]) if len(post_y) > 14 else early
    mid75 = med(post_y[3 * q:3 * q + 7]) if len(post_y) > 14 else end

    recovered = (end - base) < max(thr, 0.5 * (peak - base)) \
        and (peak - base) > thr
    if recovered:
        return "spike_recovery", onset
    if (mid75 - mid25) > rise_thr or (end - early) > rise_thr:
        return "sustained_rise", onset
    return "step_stable", onset


def _tail_rule(at, ay, base, thr, onset_idx):
    """Departure found but confirmation failed: rule C may still apply.

    Rule C: a clear upward departure only at the very end with 2-5
    elevated active readings (excluding glitches), where
    t_last_active - midpoint(t_last_pre, t_first_elevated) < 7 days
    -> insufficient_data. Otherwise no_change. The tail is judged
    against the pre-tail envelope, not the noise threshold, so a
    recurring high operating level at the end does not count.
    """
    total = len(at)
    # Trailing run above the low threshold (first pass).
    j = total - 1
    while j >= 0 and ay[j] > base + thr:
        j -= 1
    if total - 1 - j < 2:
        return "no_change", None
    # Envelope of everything before that run.
    pre = sorted(ay[:j + 1])
    if len(pre) >= 10:
        n = len(pre)
        top = max(2, n // 7)
        best_gap = 0.0
        best_k = None
        for k in range(n - top, n - 1):
            g = pre[k + 1] - pre[k]
            if g > best_gap:
                best_gap = g
                best_k = k
        s = pre
        if best_k is not None and best_gap > 0.05 \
                and (n - 1 - best_k) <= max(2, n // 10):
            s = pre[:best_k + 1]
        env = s[min(len(s) - 1, (90 * len(s)) // 100)]
        thr_tail = max(base + thr, env + math.log10(1.03))
    else:
        thr_tail = base + thr
    # Trailing run above the envelope threshold (second pass).
    j = total - 1
    while j >= 0 and ay[j] > thr_tail:
        j -= 1
    tail_count = total - 1 - j
    if 2 <= tail_count <= 5 and j >= 0:
        first_tail = j + 1
        mid = 0.5 * (at[j] + at[first_tail])
        if at[-1] - mid < 7.0:
            return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        sys.stderr.write("no .in files in %s\n" % in_dir)
        return 1
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.read())
        ts = data["timestamps"]
        vs = data["values"]
        # Defensive guard for malformed input: the brief guarantees
        # equal-length, non-empty arrays, but a truncated or mismatched
        # case should not crash the run -- answer insufficient_data.
        if not isinstance(ts, list) or not isinstance(vs, list) \
                or len(ts) == 0 or len(ts) != len(vs):
            out = {"label": "insufficient_data", "onset_time": None}
            stem = name[:-3]
            with open(os.path.join(out_dir, stem + ".out"), "w",
                      encoding="utf-8") as fh:
                fh.write(json.dumps(out) + "\n")
            continue
        label, onset = classify(ts, vs)
        if label in ("sustained_rise", "step_stable", "spike_recovery"):
            if onset is None:
                onset = float(ts[0])
            onset = min(max(float(onset), float(ts[0])), float(ts[-1]))
            out = {"label": label, "onset_time": onset}
        else:
            out = {"label": label, "onset_time": None}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
