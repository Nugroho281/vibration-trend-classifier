import json, math, os


def _m(a):
    a = sorted(a)
    n = len(a)
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def _cost(vals, c):
    return sum(min(abs(x - c), 0.3) for x in vals)


def _gates(T, on):
    pre = [t for t in T if t < on]
    post = [t for t in T if t >= on]
    if len(pre) < 6 or len(post) < 7:
        return False
    return pre[-1] - pre[0] >= 10 and post[-1] - post[0] >= 14


def _base(vals):
    # median of the densest quarter-log window: the operating level,
    # ignoring floor dips and stray highs in the head segment
    a = sorted(vals)
    bj = 0
    bn = -1
    j = 0
    for i in range(len(a)):
        while a[i] - a[j] > 0.25:
            j += 1
        if i - j > bn:
            bn, bj = i - j, j
    return _m(a[bj:bj + bn + 1])


def solve(t, v):
    n = len(t)
    y = [math.log10(x) if x > 0 else -9.0 for x in v]
    # floor split: the lowest wide gap in sorted log-values separates
    # inactive floor readings from the operating signal
    act = [True] * n
    for gap_min, tight, max_share in ((0.35, 0.55, 1.0), (0.5, 0.35, 0.2)):
        ys = sorted(y[i] for i in range(n) if act[i])
        cut = -1
        for i in range(len(ys) - 2):
            if ys[i + 1] - ys[i] >= gap_min and i + 1 >= 2:
                if ys[i] - ys[max(0, i - 4)] <= tight:
                    cut = i
                    break
        if cut < 0 or cut + 1 > max_share * len(ys):
            continue
        thr = 0.5 * (ys[cut] + ys[cut + 1])
        low = [act[i] and y[i] <= thr for i in range(n)]
        hi = [i for i in range(n) if act[i] and not low[i]]
        if not hi:
            continue
        pure_pre = max(i for i in range(n) if low[i]) < hi[0]
        hi_span = t[hi[-1]] - t[hi[0]] if len(hi) > 1 else 0.0
        lo_idx = [i for i in range(n) if low[i]]
        high_pre = hi[-1] < lo_idx[0] if lo_idx else False
        early_high = high_pre and hi_span < 0.25 * (t[-1] - t[0])
        if not (pure_pre and len(hi) >= 15 and hi_span >= 14) and not early_high:
            act = [act[i] and not low[i] for i in range(n)]
    T = [t[i] for i in range(n) if act[i]]
    Y = [y[i] for i in range(n) if act[i]]
    m = len(T)
    # rules A and B on active readings (glitches still count here)
    if m < 15 or T[-1] - T[0] < 14:
        return "insufficient_data", None
    # deglitch: a point is a glitch only if both sides disagree with it,
    # so step edges and the ends of a genuine tail survive
    keep = []
    for i in range(m):
        pv = Y[max(0, i - 2):i]
        nx = Y[i + 1:i + 3]
        bad = True
        if pv and abs(Y[i] - _m(pv)) <= 0.55:
            bad = False
        if nx and abs(Y[i] - _m(nx)) <= 0.55:
            bad = False
        if bad and (pv or nx):
            continue
        keep.append(i)
    T2 = [T[i] for i in keep]
    Y2 = [Y[i] for i in keep]
    m2 = len(T2)
    span = T2[-1] - T2[0]
    b0 = _base(Y2[:max(8, int(0.6 * m2))])
    # spike: a genuine multi-reading elevation that recovers; single
    # points dipping below the line do not break the run
    i = 0
    while i < m2:
        if Y2[i] <= b0 + 0.2:
            i += 1
            continue
        j = i
        gap = 0
        k = i
        while k + 1 < m2:
            if Y2[k + 1] > b0 + 0.2:
                j = k + 1
                gap = 0
            else:
                gap += 1
                if gap > 1:
                    break
            k += 1
        pk = max(range(i, j + 1), key=lambda q: Y2[q])
        pe = Y2[pk] - b0
        tail = Y2[j + 1:]
        rise_edge = any(0.3 * pe <= Y2[q] - b0 <= 0.85 * pe for q in range(i, pk))
        top = [q for q in range(i, j + 1) if Y2[q] - b0 >= 0.8 * pe]
        broad = len(top) >= 2 and top[-1] >= i + 2
        if (j - i + 1 >= 3 and T2[j] - T2[i] >= 2.5 and pe >= 0.3 and pk > i
                and (rise_edge or broad) and len(tail) >= 3
                and _m(tail) <= b0 + 0.16 and _m(Y2[-4:]) <= b0 + 0.16):
            s0 = i
            while s0 > 0 and i - s0 < 6 and Y2[s0 - 1] > b0 + 0.16:
                s0 -= 1
            on = 0.5 * (T2[s0 - 1] + T2[s0]) if s0 > 0 else T2[s0]
            if _gates(T2, on):
                return "spike_recovery", on
        i = j + 1
    # rule C: the only departure is a short elevated tail at the very end
    rest = Y2[:-6] if m2 > 6 else Y2
    bb = _m(rest)
    ts0 = m2
    while ts0 > 0 and Y2[ts0 - 1] > bb + 0.25:
        ts0 -= 1
    tl = m2 - ts0
    if 2 <= tl <= 5 and ts0 >= 10:
        ft = T2[ts0]
        pre_t = [tt for tt in T if tt < ft]
        if pre_t:
            mid = 0.5 * (pre_t[-1] + ft)
            tail_v = Y2[ts0:]
            settled = (tail_v[-1] <= bb + 0.2
                       or (tail_v[-1] <= tail_v[0] - 0.12
                           and tail_v[-1] <= bb + 0.35 * (tail_v[0] - bb) + 0.05))
            new_high = _m(tail_v) > max(Y2[:ts0]) - 0.05
            if T[-1] - mid < 8 and not settled and new_high:
                return "insufficient_data", None
    # model comparison: flat vs step vs rise shapes
    flat = _cost(Y2, _m(Y2))
    pre_sum = [0.0]
    for yy in Y2:
        pre_sum.append(pre_sum[-1] + yy)
    cand = []
    for k in range(6, m2 - 6):
        d = (pre_sum[m2] - pre_sum[k]) / (m2 - k) - pre_sum[k] / k
        cand.append((abs(d), k))
    cand.sort(reverse=True)
    fits = []
    seen = set()
    for _, k0 in cand[:6]:
        for k in range(max(6, k0 - 3), min(m2 - 6, k0 + 3) + 1):
            if k in seen:
                continue
            seen.add(k)
            c = _cost(Y2[:k], _m(Y2[:k])) + _cost(Y2[k:], _m(Y2[k:]))
            fits.append((c, k, _m(Y2[k:]) - _m(Y2[:k])))
    fits.sort()
    step = None
    for c, k, sh in fits:
        if sh < 0.08 or c > 0.9 * flat:
            continue
        if sh < 0.19 and c > 0.52 * flat:
            continue
        on = 0.5 * (T2[k - 1] + T2[k])
        win = [Y2[q] for q in range(m2) if on + 8 <= T2[q] <= on + 16]
        if len(win) >= 2 and _m(win) < _m(Y2[:k]) + 0.6 * sh:
            continue
        post = Y2[k:]
        h = len(post) // 2
        if h >= 3 and abs(_m(post[:h]) - _m(post[h:])) >= 0.6 * sh:
            continue
        step = (c, k, sh)
        break
    rise = None
    step_c = max(1, m2 // 250)
    shapes = (lambda x: x, lambda x: x * x,
              lambda x: math.log1p(3 * x) / math.log1p(3))
    for j in range(6, m2 - 6, step_c):
        ton = T2[j]
        dur = T2[-1] - ton
        if dur <= 0:
            continue
        pre = _m(Y2[:j])
        cpre = sum(min(abs(x - pre), 0.6) for x in Y2[:j])
        px = [(T2[q] - ton) / dur for q in range(j, m2)]
        py = [Y2[q] - pre for q in range(j, m2)]
        for si, f in enumerate(shapes):
            fv = [f(x) for x in px]
            den = sum(a * a for a in fv)
            if den <= 0:
                continue
            a = sum(p * q for p, q in zip(py, fv)) / den
            if a < 0.35:
                continue
            c = cpre + sum(min(abs(p - a * q), 0.6) for p, q in zip(py, fv))
            if rise is None or c < rise[0]:
                rise = (c, j, a, si)
    flat6 = sum(min(abs(x - _m(Y2)), 0.6) for x in Y2)
    change = None
    if step is not None:
        k = step[1]
        seg = Y2[k:]
        mt = sum(T2[k:]) / len(seg)
        my = sum(seg) / len(seg)
        sxx = sum((x - mt) ** 2 for x in T2[k:])
        slope = (sum((x - mt) * (yy - my) for x, yy in zip(T2[k:], seg)) / sxx
                 if sxx > 0 else 0.0)
        post_amt = slope * (T2[-1] - T2[k])
        if rise is None or rise[0] > 0.88 * flat6 or (
                step[0] <= rise[0] * 1.05 and post_amt <= 0.45 * step[2]):
            on = 0.5 * (T2[k - 1] + T2[k])
            if _gates(T2, on):
                change = ("step_stable", on)
    if change is None and rise is not None:
        ok = rise[0] <= 0.88 * flat6
        if not ok and rise[0] <= 0.95 * flat6:
            ok = _m(Y2[-5:]) - _m(Y2[:5]) >= 0.3
        if ok:
            j, a, si = rise[1], rise[2], rise[3]
            on = 0.5 * (T2[j - 1] + T2[j])
            if si != 1:
                # onset = last sustained crossing of baseline + 8% of amp
                pre = _m(Y2[:j])
                line = pre + 0.08 * a
                lo = pre + 0.04 * a
                sm = [_m(Y2[max(0, q - 1):q + 2]) for q in range(m2)]
                cross = None
                for idx in range(7, m2 - 6):
                    if sm[idx - 1] <= line < sm[idx]:
                        rest = sm[idx:]
                        if sum(1 for x in rest if x > lo) >= 0.85 * len(rest):
                            cross = idx
                if cross is not None and T2[cross] - T2[j] >= 8:
                    on = 0.5 * (T2[cross - 1] + T2[cross])
            if _gates(T2, on):
                change = ("sustained_rise", on)
    if change is not None:
        return change
    return "no_change", None


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for f in sorted(os.listdir(ind)):
        if not f.endswith(".in"):
            continue
        with open(os.path.join(ind, f)) as fh:
            d = json.loads(fh.readline())
        lab, on = solve(d["timestamps"], d["values"])
        with open(os.path.join(outd, f[:-3] + ".out"), "w") as fh:
            fh.write(json.dumps({"label": lab, "onset_time": on}) + "\n")


if __name__ == "__main__":
    main()
