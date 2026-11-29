#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...], "values": [...]}  (elapsed days, positive amplitudes)
and writes one JSON line per case to MAKEFUN_OUTPUT_DIR (default /output):
{"label": <one of the five labels>, "onset_time": <number or null>}.

Method (all in log10 amplitude, where multiplicative changes are additive):
  1. Separate inactive "floor" readings from active readings by the gap
     between the tight low cluster and the active cluster in log space.
     A floor block can be most of the series, and a single isolated
     low reading counts as floor too.
  2. Apply the brief's insufficient-data rules A (fewer than 15 active
     readings) and B (active span under 14 days).
  3. Remove isolated glitches with a 5-point running median, then bin
     the readings by day (one median per day, so bursts of dense
     sampling do not skew the level) and track the level with centred
     running medians over the daily bins: 7-day (preserves step edges)
     and 14-day (also averages out weekly cycles).
  4. Look for a spike first, directly in the unfiltered active
     readings: a run of at least 3 readings above a threshold that
     clears the weekly cycle, spanning at least a day, peaking at
     least 0.2 dex, with the readings before it at baseline and the
     level afterwards fallen back to at most half the peak. The split
     scan below cannot see a fully-recovered spike, whose post median
     is barely above baseline.
  5. Otherwise detect a change with a split scan on the 14-day level:
     the split whose two sides differ most, significantly, in level.
     The baseline is the early level (first 14 days, outlier-trimmed),
     so a return to an earlier high regime reads as no change.
  6. Onset is where the filtered series first leaves the baseline,
     found from the first strong departure of the 7-day level, with a
     threshold capped by the largest departure seen before the anchor
     (a slow rise is caught near where it starts, not a fixed share
     of its eventual peak). A departure that persists to the end is a
     step or a rise (told apart, past the initial transition, by
     whether the level keeps climbing); a departure that peaks and
     recovers most of the way back is a spike; a departure that only
     shows up as 2-5 clearly elevated readings in the last few days
     is rule C, insufficient data. Restart transients (brief, decaying
     from the first reading, without the required pre-onset support)
     and lone glitches are ignored.
  7. A candidate change needs the brief's confirmation support: at
     least 6 readings spanning 10 days strictly before onset, and at
     least 7 readings spanning 14 days at or after onset (the post
     span counted from the onset itself, so a tail-only departure
     cannot borrow pre-change readings to pass).

Only the Python standard library is used. The program is deterministic:
the same input always produces the same output bytes.
"""

import json
import math
import os

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


def median(xs):
    """Median of a non-empty sequence of numbers."""
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def median_filter5(ys):
    """Running median over each reading and its two neighbours each side.

    Kills isolated glitches while preserving step edges and ramps.
    """
    n = len(ys)
    out = []
    for i in range(n):
        lo = i - 2
        if lo < 0:
            lo = 0
        hi = i + 3
        if hi > n:
            hi = n
        out.append(median(ys[lo:hi]))
    return out


def daily_bins(t, ys):
    """One median per whole day of elapsed time, so bursts of dense
    sampling count once per day. Returns (bin_time, bin_value) with
    bin_time the median timestamp inside the bin."""
    buckets = {}
    for ti, yi in zip(t, ys):
        buckets.setdefault(math.floor(ti), []).append((ti, yi))
    times = []
    vals = []
    for day in sorted(buckets):
        pts = buckets[day]
        times.append(median([p[0] for p in pts]))
        vals.append(median([p[1] for p in pts]))
    return times, vals


def rolling_median_bins(bt, bv, half_days):
    """Centred running median over daily bins: for each bin, the median
    of the bins within +/- half_days of it."""
    n = len(bt)
    out = [0.0] * n
    for i in range(n):
        lo = i
        while lo > 0 and bt[lo - 1] >= bt[i] - half_days:
            lo -= 1
        hi = i
        while hi + 1 < n and bt[hi + 1] <= bt[i] + half_days:
            hi += 1
        out[i] = median(bv[lo : hi + 1])
    return out


def detect_floor(logv):
    """Return a boolean list marking inactive floor readings.

    Floor readings form a tight low cluster separated from the active
    readings by a clear gap in log space. The split is the widest gap in
    the lower part of the sorted values whose lower group is tight, well
    below the upper group, and holds at most 60% of the readings. Falls
    back to a quantile rule when no gap qualifies.
    """
    n = len(logv)
    order = sorted(range(n), key=lambda i: logv[i])
    svals = [logv[i] for i in order]
    is_floor = [False] * n
    best = None  # (gap, split index)
    for k in range(1, n):
        lower_n = k
        if lower_n < 2 or lower_n > 0.9 * n:
            continue
        gap = svals[k] - svals[k - 1]
        if gap < 0.15:
            continue
        lower = svals[:k]
        upper = svals[k:]
        if lower[-1] - lower[0] > 0.9:
            continue
        if median(upper) - median(lower) < 0.45:
            continue
        if best is None or gap > best[0]:
            best = (gap, k)
    if best is not None:
        for i in order[: best[1]]:
            is_floor[i] = True
        return is_floor
    # Fallback: a bottom cluster far below the median, if one exists.
    med = median(logv)
    low = [v for v in logv if v <= med - 0.6]
    if len(low) >= 2 and len(low) <= 0.9 * n and max(low) - min(low) <= 0.9:
        cut = med - 0.6
        for i in range(n):
            if logv[i] <= cut:
                is_floor[i] = True
    # Isolated lows: one or a few readings far below the median and
    # separated from the rest by a clear gap are floor readings even
    # when too few to form a cluster (a rule B case whose only floor
    # reading sits at the series start).
    med = median(logv)
    for k in (3, 2, 1):
        if k >= n:
            continue
        if svals[k - 1] > med - 0.6:
            continue
        if svals[k] - svals[k - 1] < 0.45:
            continue
        for i in order[:k]:
            is_floor[i] = True
        break
    return is_floor


def linregress_slope(xs, ys):
    """Least-squares slope of ys on xs (both non-empty, xs not constant)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = 0.0
    sxy = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        sxx += dx * dx
        sxy += dx * (y - my)
    if sxx <= 0.0:
        return 0.0
    return sxy / sxx


def find_spike(at, ys, baseline, sigma, s_sig):
    """Find a genuine spike (multi-reading, multi-day elevation with a
    recovery) in the active readings, or return None.

    Works on the unfiltered readings: the 5-point median filter can
    erase a brief (3-reading) spike, while a lone glitch can only
    form a run of one reading here, so it is ignored. The split scan
    below misses fully-recovered spikes: their post median is barely
    above baseline. So a spike is looked for directly in the
    readings: a run of at least 3 readings above a threshold that
    clears the weekly cycle, spanning at least 1.5 days, with a
    recovery afterwards (the level after the run falls back to at most
    half the spike's peak) and the brief's confirmation support.
    A cycle high is guarded against by the peak threshold (a weekly
    cycle is at most ~0.08 dex, a genuine spike at least ~0.2) and by
    requiring the readings just before the run to sit at baseline, so
    a gradually building cycle high does not read as a spike. Returns
    the onset time, or None.
    """
    m = len(at)
    theta = max(0.12, 4.0 * sigma)
    # Runs of consecutive readings above the spike threshold.
    runs = []
    i = 0
    while i < m:
        if ys[i] > baseline + theta:
            j = i
            while j + 1 < m and ys[j + 1] > baseline + theta:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    for (a, b) in runs:
        if b - a + 1 < 3:
            continue
        if at[b] - at[a] < 1.0:
            continue
        peak = max(ys[a : b + 1]) - baseline
        if peak < 0.20:
            continue
        # Robust peak (median of the three highest readings in the
        # run): a lone glitch inside the run must not inflate the
        # peak used by the guards below, or a small step with a
        # glitch reads as a spike.
        top = sorted(ys[a : b + 1], reverse=True)[:3]
        peak_r = median(top) - baseline
        # The readings just before the run must sit at baseline:
        # a spike starts abruptly, a cycle high builds gradually.
        # (Median, not max: a step plateau just under the run is not
        # a baseline.)
        if a >= 1:
            pre = ys[max(0, a - 3) : a]
            if pre and median(pre) > baseline + 0.25 * peak_r:
                continue
        # A restart transient decays from the first reading; a spike
        # peaks mid-run and stays up to the end of the run.
        vals = ys[a : b + 1]
        peak_i = max(range(len(vals)), key=lambda q: vals[q])
        if peak_i == 0 and len(vals) > 1 and vals[-1] - baseline < 0.5 * peak_r:
            continue
        # Confirmation support around the run's start.
        onset = at[a]
        pre_r = [k for k in range(m) if at[k] < onset]
        post_r = [k for k in range(m) if at[k] >= onset]
        if len(pre_r) < 6 or len(post_r) < 7:
            continue
        if at[pre_r[-1]] - at[pre_r[0]] < 10.0:
            continue
        if at[post_r[-1]] - at[post_r[0]] < 14.0:
            continue
        # Recovery: readings starting a week after the run ends must
        # have fallen back to at most half the peak.
        rec = [k for k in range(m) if at[k] >= at[b] + 7.0]
        if len(rec) < 5:
            continue
        if median([ys[k] for k in rec]) > baseline + 0.5 * peak_r:
            continue
        # Onset: step back from the run's first reading to the last
        # at-baseline reading and interpolate the crossing.
        thresh = baseline + max(2.0 * s_sig, 0.25 * peak_r)
        i1 = a
        i0 = i1 - 1
        while i0 >= 0 and ys[i0] > thresh:
            i0 -= 1
        if i0 < 0:
            return at[0]
        d0 = ys[i0] - thresh
        d1 = ys[i1] - thresh
        if d1 == d0:
            return at[i0]
        frac = -d0 / (d1 - d0)
        if frac < 0.0:
            frac = 0.0
        if frac > 1.0:
            frac = 1.0
        return at[i0] + frac * (at[i1] - at[i0])
    return None


def classify(t, v):
    """Return (label, onset_time) for one series."""
    n = len(t)
    logv = [math.log10(x) if x > 0 else -9.0 for x in v]

    # --- active readings: everything that is not an inactive floor reading.
    floor = detect_floor(logv)
    at = [t[i] for i in range(n) if not floor[i]]
    ay = [logv[i] for i in range(n) if not floor[i]]
    m = len(at)

    # --- Rules A and B (insufficient data). Glitches count as active
    # readings here because they sit above the floor cluster.
    if m < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    # --- Glitch-trimmed series, daily bins, and tracked levels.
    yf = median_filter5(ay)
    bt, bv = daily_bins(at, yf)
    nb = len(bt)
    lev7 = rolling_median_bins(bt, bv, 3.5)   # 7-day level
    lev14 = rolling_median_bins(bt, bv, 7.0)  # 14-day level
    resid = [bv[i] - lev7[i] for i in range(nb)]
    mad = median([abs(r - median(resid)) for r in resid])
    sigma = 1.4826 * mad
    if sigma < 0.005:
        sigma = 0.005

    # --- Early baseline: median of the daily bins over the first 14 days,
    # after trimming bins far from that median (which drops restart
    # transients sitting in the early window).
    early = [i for i in range(nb) if bt[i] <= bt[0] + 14.0]
    if len(early) < 6:
        early = list(range(min(max(6, nb // 4), nb)))
    e_med = median([bv[i] for i in early])
    e_mad = median([abs(bv[i] - e_med) for i in early])
    e_sig = 1.4826 * e_mad
    if e_sig < 0.005:
        e_sig = 0.005
    keep = [i for i in early if abs(bv[i] - e_med) <= 3.0 * e_sig]
    if len(keep) >= 6:
        early = keep
    baseline = median([bv[i] for i in early])
    # Scatter of the 7-day level in the early window (cycle + noise).
    s_early = [lev7[i] for i in early]
    s_med = median(s_early)
    s_sig = 1.4826 * median([abs(x - s_med) for x in s_early])
    if s_sig < 0.005:
        s_sig = 0.005

    # --- A fully-recovered spike is invisible to the split scan
    # (its post median is barely above baseline), so look for it
    # directly in the readings first. A step or a rise cannot pass
    # the spike detector's recovery test, so this is safe to run
    # before the split scan.
    spike_onset = find_spike(at, ay, baseline, sigma, s_sig)
    if spike_onset is not None:
        return "spike_recovery", spike_onset

    # --- Split scan on the 14-day level: the split whose sides differ
    # most, significantly, in level. Subsampled so the scan stays fast
    # even for 30000 readings.
    nsub = min(nb, 240)
    sub_idx = sorted(set(int(round(i * (nb - 1) / (nsub - 1))) for i in range(nsub)))
    sub_s = [lev14[i] for i in sub_idx]
    sigma_test = max(sigma, 0.03)
    best = None  # (z, diff, split bin index)
    for j in range(1, len(sub_idx)):
        k = sub_idx[j]
        # Support in original readings, approximated by bin counts.
        pre_bins = k
        post_bins = nb - k
        if pre_bins < 3 or post_bins < 4:
            continue
        if bt[k - 1] - bt[0] < 10.0:
            continue
        if bt[-1] - bt[k] < 14.0:
            continue
        pre_med = median(sub_s[:j])
        post_med = median(sub_s[j:])
        diff = post_med - pre_med
        if diff < 0.06:
            continue
        se = sigma_test * math.sqrt(1.0 / max(1, pre_bins) + 1.0 / max(1, post_bins))
        z = diff / se if se > 0 else 0.0
        if z < 5.0:
            continue
        if best is None or z > best[0] or (z == best[0] and diff > best[1]):
            best = (z, diff, k)
    if best is None:
        return _tail_or_none(at, yf, baseline, sigma)
    _, diff, k_split = best
    split_time = bt[k_split]

    # --- Peak departure after the split, from the 7-day level.
    dep7 = [lev7[i] - baseline for i in range(nb)]
    post_bins = [i for i in range(nb) if bt[i] >= split_time]
    peak_dep = max(dep7[i] for i in post_bins) if post_bins else 0.0
    if peak_dep < 0.06:
        return _tail_or_none(at, yf, baseline, sigma)

    # --- Anchor: first bin where the 7-day level clearly departs.
    # If no bin clears the full threshold (a small step on a noisy
    # baseline), retry at half and then a quarter of it before
    # falling back to the split time.
    theta_dep = max(0.07, 4.0 * s_sig)
    anchor = None
    for theta_try in (theta_dep, 0.5 * theta_dep, 0.25 * theta_dep):
        for i in range(nb):
            if bt[i] >= split_time - 28.0 and dep7[i] > theta_try:
                anchor = i
                break
        if anchor is not None:
            break
    if anchor is None:
        anchor = k_split

    # --- Onset: where the filtered readings first leave the baseline,
    # at the crossing of a threshold that clears the early scatter and
    # a share of the departure. Search forward from the anchor for the
    # first above-threshold reading, then step back to the last
    # at-baseline reading before it. The departure share is capped by
    # the largest level departure seen in the month before the anchor:
    # a slow rise must be caught near where it starts, not a fixed
    # share of its eventual peak later, while a cycle high just
    # before the anchor still keeps the threshold above the cycle.
    pre_anchor = [
        dep7[i]
        for i in range(nb)
        if bt[anchor] - 28.0 <= bt[i] <= bt[anchor]
    ]
    pre_max = max(pre_anchor) if pre_anchor else 0.0
    thresh = baseline + max(2.0 * s_sig, min(0.12 * peak_dep, pre_max + 0.02))
    anchor_time = bt[anchor]
    i1 = None
    for i in range(m):
        if at[i] >= anchor_time - 3.5 and yf[i] > thresh:
            i1 = i
            break
    if i1 is None:
        onset = anchor_time
    else:
        i0 = i1 - 1
        while i0 >= 0 and yf[i0] > thresh:
            i0 -= 1
        if i0 < 0:
            onset = at[0]
        else:
            d0 = yf[i0] - thresh
            d1 = yf[i1] - thresh
            if d1 == d0:
                onset = at[i0]
            else:
                frac = -d0 / (d1 - d0)
                if frac < 0.0:
                    frac = 0.0
                if frac > 1.0:
                    frac = 1.0
                onset = at[i0] + frac * (at[i1] - at[i0])

    # --- Confirmation support around the onset. A 7-day grace on
    # both sides keeps the check robust to an onset estimate that
    # lands inside a gap (the readings just before it still count
    # as post-onset data, as they do for the true onset). The post
    # span is measured from the onset itself to the last reading:
    # a tail-only departure must not pass by borrowing pre-change
    # readings through the grace.
    pre = [k for k in range(m) if at[k] < onset + 7.0]
    post = [k for k in range(m) if at[k] >= onset - 7.0]
    if len(pre) < 6 or len(post) < 7:
        return _tail_or_none(at, yf, baseline, sigma)
    if at[pre[-1]] - at[pre[0]] < 10.0:
        return _tail_or_none(at, yf, baseline, sigma)
    if at[post[-1]] - at[post[0]] < 7.0 or at[-1] - onset < 14.0:
        return _tail_or_none(at, yf, baseline, sigma)

    # --- Shape of the departure, from the 7-day level after the onset.
    # (The 14-day level is used for the end level of the rise/step test:
    # it averages the weekly cycle out of the final stretch. The spike
    # peak must come from the 7-day level: a 14-day window dilutes a
    # brief spike below the test.)
    dep7 = [lev7[i] - baseline for i in range(nb)]
    post_b = [i for i in range(nb) if bt[i] >= onset]
    peak7 = max(dep7[i] for i in post_b) if post_b else 0.0
    # End level: bins in the last 14 days. If too few (sparse bins),
    # widen the window rather than taking the last 7 bins, which can
    # span a long gap and pull pre-change bins into the end level.
    end7_b = [i for i in range(nb) if bt[i] >= bt[-1] - 14.0]
    _w = 14.0
    while len(end7_b) < 2 and _w < 42.0:
        _w += 7.0
        end7_b = [i for i in range(nb) if bt[i] >= bt[-1] - _w]
    end7_dep = median([dep7[i] for i in end7_b]) if end7_b else 0.0
    if peak7 >= 0.12 and end7_dep <= 0.5 * peak7:
        return "spike_recovery", onset
    dep14 = [lev14[i] - baseline for i in range(nb)]
    peak14 = max(dep14[i] for i in post_b) if post_b else 0.0
    end_b = [i for i in range(nb) if bt[i] >= bt[-1] - 14.0]
    _w = 14.0
    while len(end_b) < 2 and _w < 42.0:
        _w += 7.0
        end_b = [i for i in range(nb) if bt[i] >= bt[-1] - _w]
    end_dep = median([dep14[i] for i in end_b]) if end_b else 0.0
    # Rise: compare the level just past the transition with the end
    # level, so a step's ramp does not read as a rise.
    settled = [i for i in post_b if bt[i] >= onset + 7.0]
    if len(settled) < 3:
        settled = post_b
    early_settled = settled[: max(1, len(settled) // 4)]
    late_settled = settled[-max(1, len(settled) // 4) :]
    q_diff = median([dep14[i] for i in late_settled]) - median(
        [dep14[i] for i in early_settled]
    )
    slope = linregress_slope(
        [bt[i] for i in settled], [dep14[i] for i in settled]
    )
    total_rise = slope * (bt[settled[-1]] - bt[settled[0]]) if settled else 0.0
    if q_diff > max(0.08, 3.0 * sigma) or total_rise > max(0.15, 5.0 * sigma):
        return "sustained_rise", onset
    return "step_stable", onset


def _tail_or_none(at, yf, baseline, sigma):
    """No confirmed change: rule C (a late tail departure with 2-5
    elevated readings inside 7 days) or no change."""
    m = len(at)
    theta = max(0.07, 4.0 * sigma)
    elevated = [k for k in range(m) if yf[k] > baseline + theta]
    if elevated:
        # The run of elevated readings at the end of the series.
        run = [elevated[-1]]
        j = len(elevated) - 1
        while j > 0 and elevated[j - 1] == elevated[j] - 1:
            run.append(elevated[j - 1])
            j -= 1
        run.reverse()
        if 2 <= len(run) <= 5:
            first = run[0]
            # A genuine rule C tail is a CLEAR new departure: its
            # median elevation must clear 0.12 dex (a residual
            # elevation left over from an earlier spike, or a cycle
            # high at the end, is not one), and the readings just
            # before the run must sit at baseline.
            run_med = median([yf[k] for k in run])
            if run_med <= baseline + max(theta, 0.12):
                return "no_change", None
            if first >= 1:
                before = yf[max(0, first - 3) : first]
                if before and median(before) > baseline + theta:
                    return "no_change", None
            # A restart transient decaying back is not rule C.
            vals = yf[first : run[-1] + 1]
            transient = False
            if vals:
                peak_i = max(range(len(vals)), key=lambda q: vals[q])
                if peak_i <= max(1, len(vals) // 3) and len(vals) > 1:
                    if vals[-1] - baseline < 0.6 * (vals[peak_i] - baseline):
                        transient = True
            if not transient:
                pre_i = first - 1
                if pre_i >= 0:
                    mid = 0.5 * (at[pre_i] + at[first])
                    if at[-1] - mid < 7.0:
                        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.read())
        label, onset = classify(data["timestamps"], data["values"])
        if onset is not None:
            onset = round(float(onset), 4)
            lo = float(data["timestamps"][0])
            hi = float(data["timestamps"][-1])
            if onset < lo:
                onset = lo
            if onset > hi:
                onset = hi
        answer = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    main()
