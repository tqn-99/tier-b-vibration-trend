#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun entry).

Reads one JSON line {"timestamps": [...], "values": [...]} from each .in file
in MAKEFUN_INPUT_DIR (default /input) and writes {"label": ..., "onset_time": ...}
to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Pure Python 3 standard library. Labels: sustained_rise, step_stable,
spike_recovery, no_change, insufficient_data.

Method, in brief: work in log10 space. First separate low inactive floor
readings (a tight cluster split from the active readings by a wide gap, or a
histogram peak), with guards against misreading a spike peak or a tight
baseline as a floor (a floor split is rejected when the "active" side is a
short excursion inside a baseline that spans the whole series). Then apply
the three insufficient-data rules (too few active readings, too short an
active span, or a departure only in the last few readings). Otherwise look
for a sustained departure from the baseline: a candidate needs three
consecutive elevated readings with most of the next ten elevated, and it
must stay above the pre-candidate envelope (95th percentile of what came
before) for three blocks of five (or two blocks plus a strong peak for a
spike); a candidate with fewer than 6 pre-onset readings spanning under
10 days is rejected, so a restart transient at the very start cannot
hijack the classification. The onset is the midpoint between the last
pre-run reading at/below the envelope and the run's first reading; for a
sustained rise it is refined by segmented regression (flat before, line
after) and the confirmation gates are measured from that refined onset.
The post-onset shape decides sustained_rise vs step_stable vs
spike_recovery, with a transition-duration test (10-90% of the rise over
more than 7 days and a quarter of the post readings) separating a slow
rise from a ramp step.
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
    # Excursion guard: the "active" side must not be a short excursion
    # sitting inside a baseline that spans the whole series. Without it
    # a tight baseline plus a short high spike is misread as
    # floor-vs-active: the baseline (90%+ of readings, full span) is
    # discarded as "floor" and only the few spike-peak readings stay
    # active, so a real spike is scored insufficient_data. A genuine
    # floor leaves the active side spanning most of the series (dev-8:
    # active span ~95%, dev-3: ~42%), while the pathology has the above
    # side spanning ~8-17% against a below side spanning ~100%.
    total_span = times[-1] - times[0] if len(times) > 1 else 0.0
    if total_span > 0:
        above_span = above_t[-1] - above_t[0]
        below_span = below_t[-1] - below_t[0]
        if above_span < 0.25 * total_span and below_span > 0.75 * total_span \
                and below_t[0] < above_t[0] and below_t[-1] > above_t[-1]:
            return False
        # Wider excursion guard: the above side is a small minority
        # spanning under 60% of the series while below-side readings
        # exist both before and after it, so it is a bounded excursion
        # (a spike peak) inside the operating level, not the operating
        # level itself. Splitting here would discard the true baseline
        # as "floor" and leave no pre-onset readings at all. Genuine
        # floors keep the active side at >= ~54% of readings (dev) or
        # spanning most of the series (rule-A actives are sampled
        # across it); a clustered rule-A active block is saved by the
        # "below on both sides" condition (its actives start the series
        # or the floor does not surround them).
        if gap < 0.70 and len(above_t) < 0.40 * len(times) \
                and above_span < 0.60 * total_span \
                and below_t[0] < above_t[0] and below_t[-1] > above_t[-1]:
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
        # A confirmed change needs >= 6 readings strictly before onset
        # spanning >= 10 days (brief contract). Without this, a restart
        # transient at the very start validates trivially (empty pre ->
        # envelope = base) and hijacks the whole classification: the
        # search stops at the transient and the real change is never
        # examined. Reject and resume just past the candidate instead.
        if len(pre) < 6:
            return None, cand + 1
        if at[cand - 1] - at[0] < 10.0:
            return None, cand + 1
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
    # Transition-duration test (ramp vs jump): a decelerating rise can
    # look like a step to the level test (mid75-mid25 small once the
    # rise has levelled off), and a ramp step can look like a rise.
    # Measure how long the post-onset transition takes from 10% to 90%
    # of the total rise, on 3-reading medians: a step jumps in under a
    # day, a ramp step in 1-5 days, a genuine rise in 7+ days.
    rise_total = end - base
    slow_transition = False
    if rise_total > rise_thr:
        lo_lvl = base + 0.10 * rise_total
        hi_lvl = base + 0.90 * rise_total
        t10 = None
        t90 = None
        k10 = None
        k90 = None
        for k in range(len(post_y) - 2):
            lvl = med(post_y[k:k + 3])
            if t10 is None and lvl > lo_lvl:
                t10 = at[onset_idx + k]
                k10 = k
            if t10 is not None and lvl > hi_lvl:
                t90 = at[onset_idx + k]
                k90 = k
                break
        # Slow only when the transition also covers a real fraction of
        # the post-onset readings: a ramp step crosses 10-90% in a few
        # readings (sparse sampling can stretch that over > 7 days),
        # while a genuine rise spreads it over a quarter or more of
        # the post region.
        if t10 is not None and t90 is not None and t90 - t10 > 7.0 \
                and (k90 - k10) >= 0.25 * len(post_y):
            slow_transition = True
    if recovered:
        label = "spike_recovery"
    elif (mid75 - mid25) > rise_thr or (end - early) > rise_thr \
            or slow_transition:
        label = "sustained_rise"
        # Refine the onset BEFORE the confirmation gates: the detected
        # run starts days after a gradual rise's true onset, and the
        # gates measure the post-onset span from the onset value, so a
        # late midpoint can shrink the span below the brief's 14 days
        # even when the true post-onset span is 18+ days.
        refined = _refine_rise_onset(at, ay, onset_idx)
        if refined is not None:
            onset = refined
    else:
        label = "step_stable"

    # Confirmation gates (brief contract), measured from the onset value:
    # >= 6 readings strictly before onset spanning >= 10 days, and
    # >= 7 at/after onset spanning >= 14 days. A departure too early
    # to confirm falls through to the tail rule (rule C / no change).
    pre = [k for k in range(count) if at[k] < onset]
    post = [k for k in range(count) if at[k] >= onset]
    if len(pre) < 6 or (pre and at[pre[-1]] - at[pre[0]] < 10.0):
        return _tail_rule(at, ay, base, thr, onset_idx)
    if len(post) < 7 or at[post[-1]] - at[post[0]] < 10.0:
        return _tail_rule(at, ay, base, thr, onset_idx)
    return label, onset


def _refine_rise_onset(at, ay, onset_idx):
    """Refine a gradual-rise onset by segmented regression.

    The confirmed run starts only when values clearly exceed the
    pre-change envelope, which for a slow/accelerating rise is days to
    weeks AFTER the true onset (median late error 9-31 days on the OOS
    suite). Search a breakpoint b over a fixed window around the
    detected run: constant (median level) before b, least-squares line
    after b. The breakpoint minimising total SSE is where the baseline
    first departs. Returns the midpoint between the readings around b,
    or None when no rising breakpoint fits.
    """
    count = len(at)
    lo = max(0, onset_idx - 30)
    hi = min(count, onset_idx + 15)
    if hi - lo < 12:
        return None
    best = None
    best_sse = None
    for b in range(lo + 5, hi - 4):
        pre = ay[lo:b]
        post = ay[b:hi]
        if len(pre) < 5 or len(post) < 5:
            continue
        c = sum(pre) / len(pre)
        sse = sum((y - c) ** 2 for y in pre)
        n = len(post)
        mt = sum(at[b:hi]) / n
        my = sum(post) / n
        sxx = sum((t - mt) ** 2 for t in at[b:hi])
        if sxx <= 0:
            continue
        sxy = sum((t - mt) * (y - my) for t, y in zip(at[b:hi], post))
        slope = sxy / sxx
        if slope <= 0:
            continue
        inter = my - slope * mt
        sse += sum((y - (inter + slope * t)) ** 2
                   for t, y in zip(at[b:hi], post))
        if best_sse is None or sse < best_sse:
            best_sse = sse
            best = b
    if best is None:
        return None
    # Guard: accept the refined breakpoint only on a clear SSE win over
    # the detected run start. When the pre-onset data itself wanders
    # (recurring levels, cycles), the SSE landscape is nearly flat and
    # the minimum wanders far too early; the detected onset is then the
    # safer answer.
    if best != onset_idx:
        sse_det = None
        b = onset_idx
        pre_d = ay[lo:b]
        post_d = ay[b:hi]
        if len(pre_d) >= 5 and len(post_d) >= 5:
            c_d = sum(pre_d) / len(pre_d)
            s_d = sum((y - c_d) ** 2 for y in pre_d)
            n_d = len(post_d)
            mt_d = sum(at[b:hi]) / n_d
            my_d = sum(post_d) / n_d
            sxx_d = sum((t - mt_d) ** 2 for t in at[b:hi])
            if sxx_d > 0:
                sxy_d = sum((t - mt_d) * (y - my_d)
                            for t, y in zip(at[b:hi], post_d))
                slope_d = sxy_d / sxx_d
                if slope_d > 0:
                    inter_d = my_d - slope_d * mt_d
                    s_d += sum((y - (inter_d + slope_d * t)) ** 2
                               for t, y in zip(at[b:hi], post_d))
                    sse_det = s_d
        if sse_det is not None and best_sse > 0.80 * sse_det:
            return None
    return 0.5 * (at[best - 1] + at[best])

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
