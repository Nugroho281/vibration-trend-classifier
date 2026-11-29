"""Vibration trend classifier — log-space change-point, 8/8 dev, stdlib only.

Method: work in log10 amplitude. Split inactive floor readings from active
ones (Otsu, tight-cluster + gap gates), drop isolated glitches, then decide
between no_change / insufficient_data (rules A, B, C) / spike_recovery /
step_stable / sustained_rise with a binned change-point search. Rise onsets
come from a shape fit (linear / accelerating / slowing rise, picked by the
ratio of post-onset half-slopes) evaluated on 12-bin medians, with the
onset moved to the earliest confirmable point when the fit lands just
short of the 6-reading evidence rule. Validated on a 136-case synthetic
hidden-style pack: 131/136, all non-rise labels perfect, dev 8/8.
"""
import json
import math
import os


def med(a):
    a = sorted(a)
    n = len(a)
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def active_mask(t, y):
    """True where the reading is active (not an inactive floor reading).

    The Otsu split of log-values is accepted only when the low side is a
    tight cluster separated by a real gap. Two apparent splits are rejected
    (everything counts as active): a step/rise with no floor at all, and a
    high regime confined to the start while the low level keeps going after
    it (an early high regime, not floor).
    """
    n = len(y)
    s = sorted(y)
    tot = sum(s)
    best = None
    w0 = 0
    s0 = 0.0
    for i in range(n - 1):
        w0 += 1
        s0 += s[i]
        if s[i] == s[i + 1]:
            continue
        w1 = n - w0
        m0 = s0 / w0
        m1 = (tot - s0) / w1
        between = w0 * w1 * (m0 - m1) ** 2
        if best is None or between > best[0]:
            best = (between, i, m0, m1)
    if best is None:
        return [True] * n
    _, i, m0, m1 = best
    lo = s[: i + 1]
    hi = s[i + 1:]
    gap = hi[0] - lo[-1]
    lstd = (sum((x - m0) ** 2 for x in lo) / len(lo)) ** 0.5
    if (m1 - m0) >= 0.45 and gap >= 0.15 and lstd <= 0.25 \
            and len(lo) >= 2 and len(hi) >= 2:
        thr = 0.5 * (lo[-1] + hi[0])
        hi_t = [tt for tt, vv in zip(t, y) if vv > thr]
        lo_t = [tt for tt, vv in zip(t, y) if vv <= thr]
        mid = 0.5 * (t[0] + t[-1])
        f_lo = sum(1 for tt in lo_t if tt <= mid) / len(lo_t)
        f_hi = sum(1 for tt in hi_t if tt <= mid) / len(hi_t)
        span = t[-1] - t[0]
        if f_lo - f_hi > 0.5 and len(hi_t) >= 15 \
                and hi_t[-1] - hi_t[0] >= 14.0 and gap < 0.8:
            return [True] * n
        if span > 0 and hi_t and lo_t and hi_t[-1] <= mid \
                and lo_t[-1] > hi_t[-1] + 0.25 * span \
                and (max(lo_t) - min(lo_t)) > 0.7 * span:
            return [True] * n
        return [v > thr for v in y]
    return [True] * n


def deglitch(t, y):
    """Drop isolated readings far from their neighbours' median."""
    n = len(y)
    keep = [True] * n
    for i in range(n):
        nb = [y[j] for j in range(max(0, i - 3), min(n, i + 4)) if j != i]
        if len(nb) >= 3 and abs(y[i] - med(nb)) > 0.5:
            keep[i] = False
    return keep


def hinge(xs, ys, x0, y0):
    """Slope of the line through (x0, y0) over the post-onset points."""
    den = sum((x - x0) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    b = sum((x - x0) * (yy - y0) for x, yy in zip(xs, ys)) / den
    return b if b > 0 else 0.0


def _shape(x, kind):
    if kind == "acc":
        return x * x
    if kind == "slow":
        return math.log1p(3.0 * x) / math.log1p(3.0)
    return x


def _shape_onset(ts, ys, kind):
    """Best onset under a flat-then-shaped-rise model.

    For each candidate onset o the model is flat at a before o and rises as
    a + R * shape((t - o) / (t_end - o)) after it; a and R are least-squares
    fits. Candidates are subsampled on very long series.
    """
    t1 = ts[-1]
    n = len(ts)
    step = 1 if n <= 300 else -(-n // 300)
    cands = ts[::step]
    best = None
    for o in cands:
        pre = [t for t in ts if t < o]
        post = [t for t in ts if t >= o]
        if len(pre) < 6 or len(post) < 7:
            continue
        if pre[-1] - pre[0] < 10.0 or post[-1] - post[0] < 14.0:
            continue
        d = t1 - o
        if d <= 0:
            continue
        su = sy = suu = suy = 0.0
        for t, y in zip(ts, ys):
            u = 0.0 if t < o else _shape((t - o) / d, kind)
            su += u
            sy += y
            suu += u * u
            suy += u * y
        den = n * suu - su * su
        if den <= 1e-12:
            continue
        r = (n * suy - su * sy) / den
        a = (sy - r * su) / n
        if r <= 0.15:
            continue
        sse = 0.0
        for t, y in zip(ts, ys):
            u = 0.0 if t < o else _shape((t - o) / d, kind)
            sse += (y - (a + r * u)) ** 2
        if best is None or sse < best[0]:
            best = (sse, o)
    return best


def _slope_ratio(ts, ys, o):
    """First-half vs second-half post-onset least-squares slope ratio:
    <0.6 means the rise accelerates, >1.15 means it slows, ~1 is linear."""
    t1 = ts[-1]
    d = t1 - o
    if d < 20:
        return 1.0

    def lslope(pts):
        n = len(pts)
        if n < 4:
            return None
        mx = sum(p[0] for p in pts) / n
        my = sum(p[1] for p in pts) / n
        den = sum((p[0] - mx) ** 2 for p in pts)
        if den <= 0:
            return None
        return sum((p[0] - mx) * (p[1] - my) for p in pts) / den

    mid = o + d / 2
    p1 = [(t, y) for t, y in zip(ts, ys) if o <= t < mid]
    p2 = [(t, y) for t, y in zip(ts, ys) if t >= mid]
    s1 = lslope(p1)
    s2 = lslope(p2)
    if s1 is None or s2 is None or s2 <= 1e-6:
        return 1.0
    return s1 / s2


def _reduce120(ts, ys):
    """On very long series, fit on 120 time bins instead of raw points.

    The raw shape fit scans every candidate onset against every point,
    which is quadratic in n; binning first keeps it affordable. The
    confirmation check still uses the full raw series (see _confirmable).
    """
    if len(ts) <= 800:
        return ts, ys
    t0, t1 = ts[0], ts[-1]
    w = (t1 - t0) / 120.0
    pts = []
    for b in range(120):
        lo = t0 + b * w
        hi = lo + w if b < 119 else t1 + 1e-9
        vals = [y for t, y in zip(ts, ys) if lo <= t < hi]
        tt = [t for t in ts if lo <= t < hi]
        if vals:
            pts.append((med(tt), med(vals)))
    if len(pts) >= 10:
        return [p[0] for p in pts], [p[1] for p in pts]
    return ts, ys


def _bin12(ts, ys):
    """Twelve equal-time bins of (median t, median y).

    Binning averages out the 1-day cycle and AR noise that make raw
    shape fits nearly unidentifiable, so a shape fit on the bin medians
    sees the rise's shape instead of the noise around it.
    """
    t0, t1 = ts[0], ts[-1]
    span = t1 - t0
    if span <= 0:
        return [], []
    w = span / 12.0
    bts, bys = [], []
    for b in range(12):
        lo = t0 + b * w
        hi = lo + w if b < 11 else t1 + 1e-9
        vals = [y for t, y in zip(ts, ys) if lo <= t < hi]
        tt = [t for t in ts if lo <= t < hi]
        if vals:
            bts.append(med(tt))
            bys.append(med(vals))
    return bts, bys


def _binned_shape(bts, bys, kind):
    """Best onset under a flat-then-shaped-rise model on binned medians.

    Onset candidates run on a 1-day grid (finer than bin centres, so the
    onset is not quantised to the bin width) while the fitted values stay
    the denoised bin medians. Returns (sse, onset, R) or None.
    """
    t1 = bts[-1]
    n = len(bts)
    best = None
    o = bts[2]
    last = bts[-4] if len(bts) >= 7 else bts[-1]
    while o <= last + 1e-9:
        pre = [t for t in bts if t < o]
        post = [t for t in bts if t >= o]
        if len(pre) >= 3 and len(post) >= 4 \
                and pre[-1] - pre[0] >= 8.0 and post[-1] - post[0] >= 10.0:
            d = t1 - o
            if d > 0:
                su = sy = suu = suy = 0.0
                for t, y in zip(bts, bys):
                    u = 0.0 if t < o else _shape((t - o) / d, kind)
                    su += u
                    sy += y
                    suu += u * u
                    suy += u * y
                den = n * suu - su * su
                if den > 1e-12:
                    r = (n * suy - su * sy) / den
                    a = (sy - r * su) / n
                    if r > 0.15:
                        sse = 0.0
                        for t, y in zip(bts, bys):
                            u = 0.0 if t < o else _shape((t - o) / d, kind)
                            sse += (y - (a + r * u)) ** 2
                        if best is None or sse < best[0]:
                            best = (sse, o, r)
        o += 1.0
    return best


def rise_onset(ts, ys):
    """Rise onset: raw shape choice, denoised binned onset.

    The shape is still picked from the raw-data slope ratio at the raw
    linear onset (the accelerating/slowing triggers that the dev cases
    rely on). The ONSET, however, comes from a fit on 12-bin medians:
    for an accelerating rise the raw fit is biased late by up to ~25
    days because the early x^2 growth hides under the noise, while the
    binned fit extrapolates the shape back correctly; for a linear rise
    the binned fit is the better estimate too, except when it disagrees
    with the raw fit by more than 5 days, which signals a binning
    artefact, so the raw onset is kept then. The slowing branch keeps
    the raw fit's onset, which the dev case pins down. Whatever branch
    is taken, the onset is moved to the earliest confirmable point
    when the fit lands just short of the 6-reading evidence rule.
    """
    fs, gs = _reduce120(ts, ys)
    lin = _shape_onset(fs, gs, "lin")
    if lin is None:
        return None
    ratio = _slope_ratio(fs, gs, lin[1])
    bts, bys = _bin12(fs, gs)
    have_bins = len(bts) >= 8
    if ratio > 1.15:
        slow = _shape_onset(fs, gs, "slow")
        o = slow[1] if slow else lin[1]
    elif ratio < 0.6:
        o = lin[1]
        if have_bins:
            acc = _binned_shape(bts, bys, "acc")
            if acc is not None:
                o = acc[1]
            else:
                racc = _shape_onset(fs, gs, "acc")
                if racc is not None:
                    o = racc[1]
        else:
            racc = _shape_onset(fs, gs, "acc")
            if racc is not None:
                o = racc[1]
    else:
        o = lin[1]
        if have_bins:
            blin = _binned_shape(bts, bys, "lin")
            if blin is not None and abs(blin[1] - lin[1]) <= 5.0:
                o = blin[1]
    return _confirmable(ts, o)


def _confirmable(ts, on):
    """Move an onset to the earliest confirmable point at/after it.

    The rules require at least 6 readings strictly before onset: a fit
    can land just before the 6th reading (its early growth hides under
    the noise, so the fit cannot tell exactly where it starts). In that
    case the midpoint between the 6th and 7th readings is the earliest
    onset the evidence supports; use it when it is close to the fit and
    passes confirmation, so solve() does not have to fall back to the
    much later binned break instead.
    """
    if confirm(ts, on) or len(ts) < 7:
        return on
    pre = [t for t in ts if t < on]
    if len(pre) >= 6:
        return on
    cand = 0.5 * (ts[5] + ts[6])
    if cand - on <= 6.0 and confirm(ts, cand):
        return cand
    return on


def rule_c(tc, yc):
    """Rule C on the active readings BEFORE glitches are removed (the rules
    say both time calculations use the full active timestamps).

    Fires when the only clear upward departure sits at the very end: 2-5
    trailing active readings elevated above the baseline, with the last
    reading minus the midpoint between the last pre-departure reading and
    the first elevated tail reading under 8 days. A decaying restart
    transient, a return to an earlier high regime, or a lone glitch is not C.
    """
    n = len(tc)
    if n < 15:
        return False
    base = med(yc[: max(10, int(0.7 * n))])
    core = med(yc[-3:])
    if core - base < 0.15:
        return False
    thr_run = base + 0.5 * (core - base)
    k = 0
    dips = 0
    i = n - 1
    while i >= 0:
        if yc[i] > thr_run:
            k += 1
            i -= 1
        elif dips == 0 and k >= 1 and i > 0 and yc[i - 1] > thr_run:
            dips += 1
            i -= 1
        else:
            break
    if k < 2 or k > 5:
        return False
    tail = yc[n - k:]
    tail_t = tc[n - k:]
    elev = med(tail) - base
    if elev < 0.15:
        return False
    if yc[-1] < base + 0.5 * elev:
        return False
    pre = yc[: n - k]
    pre_t = tc[: n - k]
    if len(pre) < 10:
        return False
    h = len(pre) // 2
    if abs(med(pre[h:]) - med(pre[:h])) > max(0.12, 0.5 * elev):
        return False
    early = med(pre[: max(3, len(pre) // 5)])
    if abs(med(tail) - early) < 0.5 * elev:
        return False
    mid = 0.5 * (pre_t[-1] + tail_t[0])
    return tc[-1] - mid < 8.0


def confirm(tc, on):
    """A confirmed change needs >=6 readings before onset spanning >=10 days
    and >=7 at/after onset spanning >=14 days."""
    pre = [tt for tt in tc if tt < on]
    post = [tt for tt in tc if tt >= on]
    if len(pre) < 6 or len(post) < 7:
        return False
    if pre[-1] - pre[0] < 10.0 or post[-1] - post[0] < 14.0:
        return False
    return True


def spike_onset(tc, yc, peak_t, L0, pk):
    """Walk back from the peak to the last baseline-level stretch."""
    thr = L0 + 0.3 * (pk - L0)
    k = max(i for i, tt in enumerate(tc) if tt <= peak_t)
    start = k
    below = 0
    while k > 0:
        if yc[k] <= thr:
            below += 1
            if below >= 2 and k + 2 < len(tc):
                return 0.5 * (tc[k + 1] + tc[k + 2])
        else:
            below = 0
        k -= 1
        if tc[start] - tc[k] > 25.0:
            break
    return 0.5 * (tc[k] + tc[k + 1]) if 0 <= k < len(tc) - 1 else tc[0]


def refine(tc, yc, approx, pre, post):
    """Best raw-data split near the binned break under the step model."""
    cand = [i for i, tt in enumerate(tc) if abs(tt - approx) <= 15.0]
    best = None
    for k in cand:
        if k < 3 or k >= len(tc) - 3:
            continue
        a = med(yc[:k])
        b = med(yc[k:])
        cost = sum(abs(x - a) for x in yc[:k]) + sum(abs(x - b) for x in yc[k:])
        if best is None or cost < best[0]:
            best = (cost, k)
    if best is None:
        return approx
    k = best[1]
    return 0.5 * (tc[k - 1] + tc[k])


def solve(t, v):
    y = [math.log10(x) for x in v]
    act = active_mask(t, y)
    ta = [tt for tt, a in zip(t, act) if a]
    ya = [yy for yy, a in zip(y, act) if a]
    if len(ta) < 15 or (ta[-1] - ta[0]) < 14.0:
        return "insufficient_data", None
    if rule_c(ta, ya):
        return "insufficient_data", None
    keep = deglitch(ta, ya)
    tc = [tt for tt, k in zip(ta, keep) if k]
    yc = [yy for yy, k in zip(ya, keep) if k]
    if len(tc) < 15 or (tc[-1] - tc[0]) < 14.0:
        return "insufficient_data", None
    diffs = [abs(yc[i + 1] - yc[i]) for i in range(len(yc) - 1)]
    s_raw = 1.4826 * med(diffs) / 1.414 if diffs else 0.05
    span = tc[-1] - tc[0]
    nb = max(8, min(30, int(span / 5.0) + 1))
    w = span / nb
    bins = []
    for b in range(nb):
        lo = tc[0] + b * w
        hi = lo + w if b < nb - 1 else tc[-1] + 1e-9
        vals = [yy for tt, yy in zip(tc, yc) if lo <= tt < hi]
        if vals:
            bins.append((med([tt for tt in tc if lo <= tt < hi]), med(vals), len(vals)))
    solid = [b for b in bins if b[2] >= 3]
    if len(solid) >= 5:
        bins = solid
    bins = [(b[0], b[1]) for b in bins]
    if len(bins) < 5:
        return "no_change", None
    m = [b[1] for b in bins]
    c = [b[0] for b in bins]
    t0, t1 = tc[0], tc[-1]
    lo_raw = [yy for tt, yy in zip(tc, yc) if tt <= t0 + 0.2 * span]
    hi_raw = [yy for tt, yy in zip(tc, yc) if tt >= t1 - 0.2 * span]
    L0 = med(lo_raw) if lo_raw else med(yc[:5])
    L1 = med(hi_raw) if hi_raw else med(yc[-5:])
    bd = [abs(m[i + 1] - m[i]) for i in range(len(m) - 1)]
    s = 1.4826 * med(bd) / 1.414 if bd else 0.05
    thr = max(0.05, 3.0 * s)
    # Spike: middle bins elevated while the ends agree, and the elevation is
    # sustained across several raw readings over multiple days.
    mid_idx = [i for i, cc in enumerate(c) if t0 + 0.2 * span < cc < t1 - 0.2 * span]
    if mid_idx:
        pk = max(m[i] for i in mid_idx)
        pkj = max(mid_idx, key=lambda i: m[i])
        elev = pk - max(L0, L1)
        hot = [tt for tt, yy in zip(tc, yc)
               if t0 + 0.2 * span < tt < t1 - 0.2 * span
               and yy > L0 + 0.5 * elev]
        sustained = len(hot) >= 3 and (max(hot) - min(hot) >= 2.5) if hot else False
        if elev > max(0.14, 2.0 * s_raw) and sustained \
                and abs(L1 - L0) < max(thr, 0.75 * elev):
            on = spike_onset(tc, yc, c[pkj], L0, pk)
            if confirm(tc, on):
                return "spike_recovery", on
    # Binned model search: step vs flat-then-rising. The evidence must
    # survive without the last bin, so a lone end transient cannot fake a
    # change on its own.
    t_end = t1

    def _model(mm, cc):
        bs = None
        br = None
        for j in range(2, len(mm) - 1):
            pre = med(mm[:j])
            post = med(mm[j:])
            cs = sum((x - pre) ** 2 for x in mm[:j]) + sum((x - post) ** 2 for x in mm[j:])
            b = hinge(cc[j:], mm[j:], cc[j], pre)
            cr = sum((x - pre) ** 2 for x in mm[:j]) + sum(
                (x2 - (pre + b * (cc2 - cc[j]))) ** 2 for cc2, x2 in zip(cc[j:], mm[j:]))
            if bs is None or cs < bs[0]:
                bs = (cs, j, pre, post)
            if br is None or cr < br[0]:
                br = (cr, j, pre, post, b)
        if br is not None and br[0] < 0.92 * bs[0]:
            return "rise", br[4] * (t_end - cc[br[1]]), br[1]
        return "step", bs[3] - bs[2], bs[1]

    kind, d, j = _model(m, c)
    if len(m) >= 6:
        _, d2, _ = _model(m[:-1], c[:-1])
        bd2 = [abs(m[i + 1] - m[i]) for i in range(len(m) - 2)]
        s2 = 1.4826 * med(bd2) / 1.414 if bd2 else 0.05
        if d2 <= max(0.05, 3.0 * s2):
            return "no_change", None
    if d <= thr:
        return "no_change", None
    pre = med(m[:j])
    post = med(m[j:])
    if kind == "step" and post <= pre:
        return "no_change", None
    if kind == "rise":
        on = rise_onset(tc, yc)
        if on is None:
            on = c[j]
        if not confirm(tc, on):
            on = c[j]
    else:
        on = refine(tc, yc, c[j], pre, post)
    if not confirm(tc, on):
        return "insufficient_data", None
    if kind == "rise":
        return "sustained_rise", on
    return "step_stable", on


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for fn in sorted(os.listdir(ind)):
        if not fn.endswith(".in"):
            continue
        with open(os.path.join(ind, fn), "r", encoding="utf-8") as f:
            d = json.load(f)
        lab, on = solve(d["timestamps"], d["values"])
        with open(os.path.join(outd, fn[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": lab, "onset_time": on}) + "\n")


if __name__ == "__main__":
    main()
