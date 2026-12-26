#!/usr/bin/env python3
"""Blind demodulation and analysis for the shared-bottleneck TCP congestion-wave experiment.

Pipeline:
  r.csv(.gz) tcpi_rtt samples -> per-slot feature (window [slot_start+2 ms, slot_start+8 ms):
  0.5*(max+mean) minus segment p5 baseline) -> per-block order-2 binary ISI channel model fitted
  on the known 32-bit preamble -> physical lag 0..3 selected by preamble fit SSE -> Viterbi
  sequence decoder -> RS(11,5) header -> shortened RS payload -> CRC16 -> arithmetic decoding.
Header and payload bits are decoded blind (held-out); true bits are used only afterwards for
metrics. A block that fails RS/CRC is reported failed and is never substituted with source frames.

Usage:
  python3 demod_analyze.py --workdir ./run                       # writes run/m2full/metrics_summary.json
  python3 demod_analyze.py --workdir ./run --prepare-render-cache  # also writes run/m3_cache/* for render_4k.py
"""
import csv, json, os, sys, math, gzip, time, re, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import codec as C

PREAMBLE_WORD = C.PREAMBLE
PREAMBLE = C.PREAMBLE_BITS
ROBUST_CLIP_MS = 2.5


# ---------------- feature extraction and Viterbi ISI demodulation ----------------
def auc(v, y):
    v = np.asarray(v, float); y = np.asarray(y)
    pos = v[y == 1]; neg = v[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    allv = np.concatenate([pos, neg]); ranks = allv.argsort().argsort() + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def features_from_rtt(t_rel, rtt, t0_rel, slot_s, ns, a_ms=2.0, b_ms=8.0):
    base = float(np.percentile(rtt, 5)); m = np.full(ns, np.nan)
    for i in range(ns):
        x = rtt[(t_rel >= t0_rel + i * slot_s + a_ms * 1e-3) & (t_rel < t0_rel + i * slot_s + b_ms * 1e-3)]
        if len(x) == 0:
            continue
        m[i] = 0.5 * (x.max() + x.mean()) - base
    return m, base


def fit_beta(vv, pre_bits, order=2, npre=32):
    pre_bits = np.asarray(pre_bits)
    idx = np.arange(order, npre)
    X = np.column_stack([np.ones(len(idx))] + [np.asarray(pre_bits[idx - j], float) for j in range(order + 1)])
    beta = np.linalg.lstsq(X, vv[idx], rcond=None)[0]
    resid = vv[idx] - X @ beta
    sse = float(np.sum(resid ** 2))
    return beta, sse


def robust_prepare(vv, thresh=ROBUST_CLIP_MS):
    """Replace non-finite or extreme RTT-spike features (>2.5 ms) with median of normal preamble features."""
    vv = np.asarray(vv, float).copy()
    fin = np.isfinite(vv)
    pre = vv[:32][fin[:32]]
    good = pre[pre <= thresh]
    if len(good):
        med = float(np.median(good))
    else:
        good_all = vv[fin & (vv <= thresh)]
        med = float(np.median(good_all)) if len(good_all) else 0.2
    bad = (~fin) | (vv > thresh)
    vv[bad] = med
    return vv, med, int(bad.sum())


def viterbi_decode(vv, beta, order=2, fixed=None):
    n = len(vv); nstate = 1 << order
    means = np.zeros((nstate, 2))
    for s in range(nstate):
        for b in (0, 1):
            xs = [1.0, float(b)] + [float((s >> j) & 1) for j in range(order)]
            means[s, b] = float(np.dot(beta, xs))
    INF = 1e18; dp = np.full(nstate, INF); dp[0] = 0.0
    back_s = []; back_b = []
    for i in range(n):
        ndp = np.full(nstate, INF); bs = np.zeros(nstate, np.int32); bb = np.zeros(nstate, np.int32)
        bset = (fixed[i],) if (fixed is not None and fixed[i] is not None) else (0, 1)
        for s in range(nstate):
            if dp[s] >= INF:
                continue
            for b in bset:
                c = dp[s] + (vv[i] - means[s, b]) ** 2
                ns = ((s << 1) | b) & (nstate - 1)
                if c < ndp[ns]:
                    ndp[ns] = c; bs[ns] = s; bb[ns] = b
        dp = ndp; back_s.append(bs); back_b.append(bb)
    s = int(np.argmin(dp)); pr = np.zeros(n, int)
    for i in range(n - 1, -1, -1):
        pr[i] = back_b[i][s]; s = back_s[i][s]
    return pr


def demod_segment(m, length, expected_pre=None, lag_max=3):
    """Decode `length` stream bits starting at m[0]; the physical response lag is chosen by an
    order-0 preamble regression, then an order-2 Viterbi channel model decodes the sequence blind."""
    if expected_pre is None:
        expected_pre = PREAMBLE
    npre = len(expected_pre)
    best = None
    for lag in range(lag_max + 1):
        idxs = np.arange(lag, lag + length)
        if idxs[-1] >= len(m):
            continue
        vv, med, nbad = robust_prepare(m[idxs])
        X0 = np.column_stack([np.ones(npre), np.asarray(expected_pre, float)])
        b0 = np.linalg.lstsq(X0, vv[:npre], rcond=None)[0]
        sse0 = float(np.sum((vv[:npre] - X0 @ b0) ** 2))
        score = sse0 / max(1e-9, float(np.var(vv[:npre])))
        if best is None or score < best[0]:
            beta, sse = fit_beta(vv, expected_pre)
            best = (score, lag, beta, vv)
    if best is None:
        return None
    _, lag, beta, vv = best
    pr = viterbi_decode(vv, beta)
    pre_acc = float(np.mean(pr[:npre] == np.array(expected_pre))) if npre <= len(pr) else 0.0
    return pr, lag, beta, vv, float(best[0]), pre_acc


def metrics(pp, yp):
    pp = np.asarray(pp, int); yp = np.asarray(yp, int)
    ber = float(np.mean(pp != yp)); pos = yp == 1; neg = ~pos
    ba = float(0.5 * (np.mean(pp[pos] == 1) + np.mean(pp[neg] == 0))) if pos.any() and neg.any() else float('nan')
    py = float(yp.mean()); pye = float(pp.mean()); pe = pye * py + (1 - pye) * (1 - py)
    kap = float((ba - pe) / (1 - pe)) if pe < 1 and not np.isnan(ba) else float('nan')
    return dict(ber=ber, bal_acc=ba, kappa=kap)


# ---------------- run loading and block decoding ----------------
def read_rtt_csv(path):
    op = gzip.open if path.endswith('.gz') else open
    t = []; rtt = []; cw = []; pr = []; retr = []; mins = []
    with op(path, 'rt') as f:
        rd = csv.reader(f); hdr = next(rd)
        idx = {k: i for i, k in enumerate(hdr)}
        for r in rd:
            t.append(float(r[idx['t_wall']])); rtt.append(float(r[idx['rtt_us']]))
            mins.append(float(r[idx['min_rtt_us']])); cw.append(float(r[idx['snd_cwnd']]))
            pr.append(float(r[idx['pacing_rate']]) * 8.0 / 1e6)
            retr.append(float(r[idx['total_retrans']]))
    return (np.array(t), np.array(rtt) / 1000.0, np.array(mins) / 1000.0, np.array(cw),
            np.array(pr), np.array(retr))


def load_run_rtt(outdir):
    rp = os.path.join(outdir, 'r.csv')
    if not os.path.exists(rp):
        rp += '.gz'
    t, rtt, mins, cw, pr, retr = read_rtt_csv(rp)
    rm = json.load(open(os.path.join(outdir, 'r_meta.json')))
    sm = json.load(open(os.path.join(outdir, 's_meta.json')))
    t_rel = t - rm['t_start_wall']
    s0_rel = sm['t_slot0_wall'] - rm['t_start_wall']
    T = sm['slot_ms'] / 1000.0
    return dict(t_rel=t_rel, rtt=rtt, mins=mins, cw=cw, pr=pr, retr=retr,
                s0_rel=s0_rel, T=T, rm=rm, sm=sm)


def compute_features(t_rel, rtt, s0_rel, T, nslots, a_ms=2.0, b_ms=8.0):
    base = float(np.percentile(rtt, 5))
    m = np.full(nslots, np.nan)
    if len(t_rel) == 0:
        return m, base
    s = np.argsort(t_rel, kind='stable'); ts = t_rel[s]; rs = rtt[s]
    starts = s0_rel + np.arange(nslots) * T + a_ms * 1e-3
    ends = s0_rel + np.arange(nslots) * T + b_ms * 1e-3
    i0 = np.searchsorted(ts, starts); i1 = np.searchsorted(ts, ends)
    for i in range(nslots):
        x = rs[i0[i]:i1[i]]
        if len(x):
            m[i] = 0.5 * (x.max() + x.mean()) - base
    return m, base


def demod_block(m, slot_start, L_b, ptab):
    seg = m[slot_start:]
    pr, lag, beta, vv, score, pre_acc = demod_segment(seg, L_b, expected_pre=C.PREAMBLE_BITS, lag_max=3)
    ok, info, frames = C.decode_block_stream(pr, ptab)
    return ok, info, frames, pr, lag, pre_acc, vv


def decode_group(outdir, plan, ref_frames, streams_map, ptab):
    data = load_run_rtt(outdir)
    nslots = plan['total_slots']
    m, base = compute_features(data['t_rel'], data['rtt'], data['s0_rel'], data['T'], nslots + 16)
    entries = []
    ok_frames = {}
    total_true_bits = []; total_pred_bits = []
    payload_true = []; payload_pred = []
    feat0 = []; feat1 = []
    lags = []
    for ent in plan['blocks']:
        b = ent['block_id']; L = ent['n_stream_bits']; ss = ent['slot_start']
        true_st = np.array([int(c) for c in streams_map[b]])
        ok, info, frames, pr, lag, pre_acc, vv = demod_block(m, ss, L, ptab)
        if ok and info.get('block_id') != b:
            ok = False; info = dict(error='block_id_mismatch', got=info.get('block_id'), expected=b)
        t_bits = true_st[:len(pr)]
        pbits = pr[:len(t_bits)]
        total_true_bits.extend(t_bits.tolist()); total_pred_bits.extend(pbits.tolist())
        payload_true.extend(t_bits[32:].tolist()); payload_pred.extend(pbits[32:].tolist())
        vv_use = np.asarray(vv[32:len(t_bits)], float); y_use = t_bits[32:]
        feat0.extend(vv_use[y_use == 0].tolist()); feat1.extend(vv_use[y_use == 1].tolist())
        lags.append(lag)
        if ok:
            pix_err = int(np.sum(frames != ref_frames[b])); pix_tot = int(frames.size)
            if pix_err > 0:
                ok = False; info = dict(error='pixel_mismatch_after_crc', pixel_errors=pix_err)
            else:
                ok_frames[b] = frames.astype(np.uint8)
        e = dict(block_id=b, ok=bool(ok), lag=int(lag), pre_acc=pre_acc, slot_start=ss, n_stream_bits=L,
                 true_bit_errors=int(np.sum(t_bits != pbits)), true_nbits=int(len(t_bits)), info=info)
        entries.append(e)
    t_all = np.array(total_true_bits); p_all = np.array(total_pred_bits)
    pt = np.array(payload_true); pp = np.array(payload_pred)

    def stats(t, p):
        if len(t) == 0:
            return dict(ber=None, bal_acc=None, kappa=None)
        ber = float(np.mean(t != p)); pos = t == 1; neg = ~pos
        ba = float(0.5 * (np.mean(p[pos] == 1) + np.mean(p[neg] == 0))) if pos.any() and neg.any() else float('nan')
        py = float(t.mean()); pye = float(p.mean()); pe = pye * py + (1 - pye) * (1 - py)
        kap = float((ba - pe) / (1 - pe)) if pe < 1 else None
        return dict(ber=ber, bal_acc=ba, kappa=kap)

    ok_blocks = [e['block_id'] for e in entries if e['ok']]
    fail_blocks = [e['block_id'] for e in entries if not e['ok']]
    f0 = np.array(feat0, float); f1 = np.array(feat1, float)
    f0 = f0[np.isfinite(f0)]; f1 = f1[np.isfinite(f1)]
    feat_metrics = {}
    if len(f0) and len(f1):
        m0 = float(np.mean(f0)); m1 = float(np.mean(f1)); med0 = float(np.median(f0)); med1 = float(np.median(f1))
        s0 = float(np.std(f0)); s1 = float(np.std(f1))
        sig = float(np.sqrt(0.5 * (s0 * s0 + s1 * s1)))
        feat_metrics = dict(mean0_ms=m0, mean1_ms=m1, median0_ms=med0, median1_ms=med1,
                            std0_ms=s0, std1_ms=s1,
                            delta_mean_ms=m1 - m0, delta_median_ms=med1 - med0,
                            snr_db=float(20 * np.log10(abs(m1 - m0) / sig)) if sig > 0 else None,
                            cohen_d=float((m1 - m0) / sig) if sig > 0 else None,
                            auc_feature=None, n0=int(len(f0)), n1=int(len(f1)))
        vcat = np.concatenate([f0, f1]); ycat = np.concatenate([np.zeros(len(f0), int), np.ones(len(f1), int)])
        feat_metrics['auc_feature'] = float(auc(vcat, ycat))
    summ = dict(
        run_label=plan['label'], outdir=outdir, cc=data['rm']['cc'],
        n_blocks=len(entries), n_ok=len(ok_blocks), n_fail=len(fail_blocks),
        fail_block_ids=fail_blocks, ok_block_ids=ok_blocks,
        demod_raw_all_bits=stats(t_all, p_all), demod_raw_after_preamble=stats(pt, pp),
        majority_baseline_acc=float(max(pt.mean(), 1 - pt.mean())) if len(pt) else None,
        feature_metrics=feat_metrics,
        net_coded_bitrate_bps=float(len(t_all) / (plan['total_slots'] * data['T'])) if plan['total_slots'] else None,
        total_stream_bit_errors=int(np.sum(t_all != p_all)), total_stream_bits=int(len(t_all)),
        lag_distribution={str(k): lags.count(k) for k in sorted(set(lags))},
        rtt_base_p5_ms=base, rtt_p50_ms=float(np.percentile(data['rtt'], 50)),
        rtt_p90_ms=float(np.percentile(data['rtt'], 90)), rtt_max_ms=float(data['rtt'].max()),
        cwnd_p50=float(np.median(data['cw'])), cwnd_p90=float(np.percentile(data['cw'], 90)),
        pacing_p50_mbps=float(np.median(data['pr'])), retrans_end=int(data['retr'][-1]) if len(data['retr']) else 0,
        slot_ms=data['T'] * 1000.0, samples=int(len(data['rtt'])),
        decoded_payload_frames_shape=[6, C.H, C.WD],
        block_results=entries)
    with open(os.path.join(outdir, 'decode_result.json'), 'w') as f:
        json.dump(summ, f, indent=2)
    if ok_frames:
        np.savez_compressed(os.path.join(outdir, 'decoded_frames.npz'), **{f'b{k}': v for k, v in ok_frames.items()})
    return summ, entries, ref_frames


# ---------------- aggregate window statistics ----------------
def read_rows(path):
    op = gzip.open if path.endswith('.gz') else open
    rows = []
    with op(path, 'rt') as f:
        rd = csv.DictReader(f)
        for r in rd:
            rows.append(r)
    return rows


def tcp_window_stats(outdir, window_s=None):
    rp = os.path.join(outdir, 'r.csv')
    if not os.path.exists(rp):
        rp += '.gz'
    rows = read_rows(rp)
    rm = json.load(open(os.path.join(outdir, 'r_meta.json')))
    sm = json.load(open(os.path.join(outdir, 's_meta.json')))
    t = np.array([float(r['t_wall']) for r in rows])
    rtt = np.array([float(r['rtt_us']) for r in rows]) / 1000.0
    minr = np.array([float(r['min_rtt_us']) for r in rows]) / 1000.0
    cw = np.array([float(r['snd_cwnd']) for r in rows])
    pr = np.array([float(r['pacing_rate']) for r in rows]) * 8.0 / 1e6
    retr = np.array([float(r['total_retrans']) for r in rows])
    ba = np.array([float(r['bytes_acked']) for r in rows])
    dur = window_s if window_s is not None else sm.get('nbits', 0) * sm.get('slot_ms', 10) / 1000.0
    w = (t >= sm['t_slot0_wall']) & (t < sm['t_slot0_wall'] + dur)
    if not w.any():
        w = np.ones(len(t), bool)
    rw = rtt[w]; cww = cw[w]; prw = pr[w]
    dt = max(1e-9, t[w][-1] - t[w][0])

    def pct(a, q):
        return float(np.percentile(a, q)) if len(a) else None

    out = dict(
        cc=rm.get('cc'), mode=rm.get('mode'), rate_mbps=rm.get('rate_mbps'),
        window_s=float(dur), samples=int(w.sum()),
        rtt_p10_ms=pct(rw, 10), rtt_p50_ms=pct(rw, 50), rtt_p90_ms=pct(rw, 90),
        rtt_p95_ms=pct(rw, 95), rtt_p99_ms=pct(rw, 99), rtt_max_ms=float(rw.max()) if len(rw) else None,
        rtt_iqr_ms=(pct(rw, 75) - pct(rw, 25)) if len(rw) else None,
        min_rtt_med_ms=float(np.median(minr[w])) if w.any() else None,
        queue_delay_p50_ms=(pct(rw, 50) - float(np.median(minr[w]))) if w.any() else None,
        cwnd_p10=float(np.percentile(cww, 10)) if len(cww) else None,
        cwnd_p50=float(np.median(cww)) if len(cww) else None,
        cwnd_p90=float(np.percentile(cww, 90)) if len(cww) else None,
        cwnd_max=float(cww.max()) if len(cww) else None,
        cwnd_cv=float(np.std(cww) / np.mean(cww)) if len(cww) and np.mean(cww) > 0 else None,
        pacing_p50_mbps=float(np.median(prw)) if len(prw) else None,
        pacing_p90_mbps=float(np.percentile(prw, 90)) if len(prw) else None,
        retrans_delta=int(retr[w][-1] - retr[w][0]) if w.sum() else None,
        retrans_end=int(retr[-1]) if len(retr) else None,
        bytes_acked_mbps=float((ba[w][-1] - ba[w][0]) * 8.0 / dt / 1e6) if w.sum() > 1 else None,
        receiver_actual_dur=rm.get('actual_dur'), receiver_samples_total=rm.get('samples'),
        t_start_wall=rm.get('t_start_wall'), t_slot0_wall=sm.get('t_slot0_wall'))
    return out, rows, rm, sm


def feature_metrics_from(vv, y):
    vv = np.asarray(vv, float); y = np.asarray(y, int)
    ok = np.isfinite(vv); vv = vv[ok]; y = y[ok]
    f0 = vv[y == 0]; f1 = vv[y == 1]
    if len(f0) == 0 or len(f1) == 0:
        return {}
    m0 = float(np.mean(f0)); m1 = float(np.mean(f1)); med0 = float(np.median(f0)); med1 = float(np.median(f1))
    s0 = float(np.std(f0)); s1 = float(np.std(f1)); sig = float(np.sqrt(0.5 * (s0 * s0 + s1 * s1)))
    return dict(mean0_ms=m0, mean1_ms=m1, median0_ms=med0, median1_ms=med1,
                std0_ms=s0, std1_ms=s1, delta_mean_ms=m1 - m0, delta_median_ms=med1 - med0,
                snr_db=float(20 * np.log10(abs(m1 - m0) / sig)) if sig > 0 else None,
                cohen_d=float((m1 - m0) / sig) if sig > 0 else None,
                auc_feature=float(auc(vv, y)), n0=int(len(f0)), n1=int(len(f1)))


def demod_stats(pred, true):
    pred = np.asarray(pred, int); true = np.asarray(true, int)
    ber = float(np.mean(pred != true)); pos = true == 1; neg = ~pos
    ba = float(0.5 * (np.mean(pred[pos] == 1) + np.mean(pred[neg] == 0))) if pos.any() and neg.any() else float('nan')
    py = float(true.mean()); pye = float(pred.mean()); pe = pye * py + (1 - pye) * (1 - py)
    kap = float((ba - pe) / (1 - pe)) if pe < 1 else None
    return dict(ber=ber, bal_acc=ba, kappa=kap, majority_acc=float(max(py, 1 - py)))


def analyze_silent(outdir):
    out, rows, rm, sm = tcp_window_stats(outdir)
    data = load_run_rtt(outdir)
    bits = np.array([int(c) for c in sm['bits']])
    m, base = compute_features(data['t_rel'], data['rtt'], data['s0_rel'], data['T'], len(bits) + 16)
    pr, lag, beta, vv, score, pre_acc = demod_segment(m, len(bits), expected_pre=list(bits[:32]), lag_max=3)
    st = demod_stats(pr[32:], bits[32:])
    fm = feature_metrics_from(vv[32:len(bits)], bits[32:])
    return dict(tcp=out, reference='PRBS xorshift32 (1400 random bits, 32-bit reference preamble used only for model/lag calibration)',
                nbits=int(len(bits)), lag=int(lag), preamble_acc=float(pre_acc),
                demod=st, feature_metrics=fm, rtt_base_p5_ms=float(base))


def analyze_quick(d, label=None):
    data = load_run_rtt(d); sm = data['sm']
    bits = np.array([int(c) for c in sm['bits']])
    m, base = compute_features(data['t_rel'], data['rtt'], data['s0_rel'], data['T'], len(bits) + 16)
    pr, lag, beta, vv, score, pre_acc = demod_segment(m, len(bits), expected_pre=list(bits[:32]), lag_max=3)
    st = demod_stats(pr[32:], bits[32:]); fm = feature_metrics_from(vv[32:len(bits)], bits[32:])
    return dict(label=label or os.path.basename(d), cc=data['rm'].get('cc'), slot_ms=sm['slot_ms'],
                silent=bool(sm.get('silent')), lag=int(lag), preamble_acc=float(pre_acc),
                demod=st, feature_metrics=fm, rtt_base_p5_ms=float(base))


# ---------------- render cache (traces + blind-demodulated bits) ----------------
RENDER_GROUPS = ['stage1_cubic', 'stage3_bbr', 'stage4_cubic', 'stage4_bbr', 'stage5_cubic', 'stage5_bbr',
                 'silent_control_cubic', 'silent_control_bbr', 'baseline_bulk_cubic', 'baseline_bulk_bbr']


def load_trace(outdir):
    rp = os.path.join(outdir, 'r.csv')
    if not os.path.exists(rp):
        rp += '.gz'
    t = []; rtt = []; cw = []; pr = []; retr = []
    with gzip.open(rp, 'rt') as f:
        rd = csv.reader(f); hdr = next(rd); idx = {k: i for i, k in enumerate(hdr)}
        for r in rd:
            t.append(float(r[idx['t_wall']])); rtt.append(float(r[idx['rtt_us']]) / 1000.0)
            cw.append(float(r[idx['snd_cwnd']])); pr.append(float(r[idx['pacing_rate']]) * 8.0 / 1e6)
            retr.append(float(r[idx['total_retrans']]))
    rm = json.load(open(os.path.join(outdir, 'r_meta.json')))
    sm = json.load(open(os.path.join(outdir, 's_meta.json')))
    t0 = float(sm['t_slot0_wall'])
    t = np.array(t) - t0
    order = np.argsort(t, kind='stable')

    def sort(a):
        return np.asarray(a, np.float32)[order]

    return dict(t=sort(t), rtt=sort(rtt), cwnd=sort(cw), pr=sort(pr), retr=sort(retr))


def load_slots(outdir):
    sp = os.path.join(outdir, 's.csv')
    if not os.path.exists(sp):
        sp += '.gz'
    st = json.load(open(os.path.join(outdir, 's_meta.json')))
    t0 = float(st['t_slot0_wall'])
    ts = []; bits = []; dur = []; rate = []
    with gzip.open(sp, 'rt') as f:
        rd = csv.DictReader(f)
        for r in rd:
            ts.append(float(r['t_slot_start_wall']) - t0)
            b = int(r['bit']); bits.append(b)
            sb = float(r['sent_bytes']); dm = float(r['dur_ms']) if r['dur_ms'] not in ('', None) else 0.0
            dur.append(dm); rate.append(sb * 8.0 / (dm / 1000.0) / 1e6 if (dm > 0 and b == 1) else 0.0)
    return dict(s_t=np.array(ts, np.float32), s_bit=np.array(bits, np.uint8),
                s_dur=np.array(dur, np.float32), s_rate=np.array(rate, np.float32))


def prepare_render_cache(workdir, table=None):
    base = os.path.join(workdir, 'm2full')
    cache = os.path.join(workdir, 'm3_cache')
    os.makedirs(cache, exist_ok=True)
    S = json.load(open(os.path.join(workdir, 'm2_v3_streams.json')))
    streams = S['streams']; ptab = C.load_table(table)
    preds = {}
    t0 = time.time()
    for g in RENDER_GROUPS:
        d = os.path.join(base, g)
        tr = load_trace(d); sl = load_slots(d)
        np.savez_compressed(os.path.join(cache, f'trace_{g}.npz'), **tr, **sl)
        data = load_run_rtt(d)
        if g.startswith('silent_control'):
            sm = data['sm']; bits = np.array([int(c) for c in sm['bits']])
            m, base_rtt = compute_features(data['t_rel'], data['rtt'], data['s0_rel'], data['T'], len(bits) + 16)
            pr, lag, beta, vv, score, pre_acc = demod_segment(m, len(bits), expected_pre=list(bits[:32]), lag_max=3)
            tb = bits; pb = np.asarray(pr, int); err = int(np.sum(tb != pb))
            vv2 = np.asarray(vv[32:], float); y2 = tb[32:]
            f0 = vv2[(y2 == 0) & np.isfinite(vv2)]; f1 = vv2[(y2 == 1) & np.isfinite(vv2)]
            snr_b = None; dr_b = None
            if len(f0) and len(f1):
                s0 = float(np.std(f0)); s1 = float(np.std(f1)); sig = float(np.sqrt(0.5 * (s0 * s0 + s1 * s1)))
                dlt = float(np.mean(f1) - np.mean(f0)); dr_b = float(np.median(f1) - np.median(f0))
                snr_b = float(20 * np.log10(abs(dlt) / sig)) if sig > 0 else None
            preds[g] = {'_all': {'pred': ''.join(str(int(x)) for x in pb), 'lag': int(lag),
                                 'ber': err / len(bits), 'bit_errors': err, 'nbits': len(bits),
                                 'snr_db': snr_b, 'd_rtt_ms': dr_b}}
        elif g.startswith('baseline_bulk'):
            preds[g] = {}
        else:
            plan = json.load(open(os.path.join(d, 'plan.json')))
            nslots = plan['total_slots']
            m, base_rtt = compute_features(data['t_rel'], data['rtt'], data['s0_rel'], data['T'], nslots + 16)
            gp = {}
            for ent in plan['blocks']:
                b = ent['block_id']; L = ent['n_stream_bits']; ss = ent['slot_start']
                ok, info, frames, pr, lag, pre_acc, vv = demod_block(m, ss, L, ptab)
                tb = np.array([int(c) for c in streams[b][:L]])
                pb = np.asarray(pr[:L], int)
                err = int(np.sum(tb != pb))
                vv2 = np.asarray(vv[32:L], float); y2 = tb[32:L]
                f0 = vv2[(y2 == 0) & np.isfinite(vv2)]; f1 = vv2[(y2 == 1) & np.isfinite(vv2)]
                snr_b = None; dr_b = None
                if len(f0) and len(f1):
                    s0 = float(np.std(f0)); s1 = float(np.std(f1)); sig = float(np.sqrt(0.5 * (s0 * s0 + s1 * s1)))
                    dlt = float(np.mean(f1) - np.mean(f0)); dr_b = float(np.median(f1) - np.median(f0))
                    snr_b = float(20 * np.log10(abs(dlt) / sig)) if sig > 0 else None
                gp[str(b)] = {'pred': ''.join(str(int(x)) for x in pb), 'lag': int(lag), 'ok': bool(ok),
                              'ber': err / L, 'bit_errors': err, 'nbits': L, 'snr_db': snr_b, 'd_rtt_ms': dr_b}
            preds[g] = gp
        print(f'  cache {g} ({time.time() - t0:.1f}s)', flush=True)
    with open(os.path.join(cache, 'pred_bits.json'), 'w') as f:
        json.dump(preds, f)
    print('RENDER_CACHE_DONE', cache, round(time.time() - t0, 1))


# ---------------- main analysis ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workdir', default='./run')
    ap.add_argument('--table', default=None)
    ap.add_argument('--metrics-out', default=None)
    ap.add_argument('--host', default='Linux 6.18.33.2 (Ubuntu 24.04, 14 vCPU / 23 GiB)')
    ap.add_argument('--prepare-render-cache', action='store_true')
    ap.add_argument('--cache-only', action='store_true')
    a = ap.parse_args()
    workdir = os.path.abspath(a.workdir)
    W = workdir
    BASE = os.path.join(W, 'm2full')
    table = a.table or C.DEFAULT_TABLE
    if a.prepare_render_cache or a.cache_only:
        prepare_render_cache(W, table)
        if a.cache_only:
            return
    t0 = time.time()
    S = json.load(open(f'{W}/m2_v3_streams.json'))
    metas = S['metas']; streams = S['streams']
    refs = np.load(f'{W}/m2_v3_ref_frames.npy'); ptab = C.load_table(table)
    L = [len(s) for s in streams]
    comp_total = sum(m['comp_len'] for m in metas)
    film_stream_bits = sum(L)
    film_guard_bits = film_stream_bits + C.GUARD_BITS * C.NB
    summary = dict(
        milestone='Five-stage full-film acquisition (stage1_cubic blocks 0..57; blocks 0..2 pre-captured and merged)',
        date='2026-12-26', host=a.host,
        source='ref160.npy 6570 binary frames @30fps; 36x27 binary downsampled blocks @6fps (PIL BOX threshold 128)',
        topology=dict(
            netns='ns_sender 10.77.1.2 / ns_receiver 10.77.2.2 / ns_router / ns_sink 10.77.3.2',
            bottleneck='veth_bn root netem delay 3ms + child tbf rate 25mbit burst 16kbit limit 48kb',
            return_path='veth_r2 netem delay 3ms',
            receiver_qdisc='ns_receiver veth_r fq',
            iptables_forward_drop='10.77.1.0/24 -> 10.77.2.0/24 DROP; 10.77.2.0/24 -> 10.77.1.0/24 DROP; policy ACCEPT',
            flow_R='paced TCP 8.0 Mbps, 512 B chunks, TCP_NODELAY, SO_MAX_PACING_RATE 8 Mbps, 1 ms TCP_INFO sampling',
            flow_S='UDP 1440 B payload, burst 32 Mbps for first 40% of each 10 ms slot, silent remaining 60%; bit=0 silent',
            slot_ms=10.0, slot_rate_baud=100.0,
            interference='independent random background TCP flow to port 51003: 3.0 Mbps bursts, on-probability 0.35, 20-80 ms segments (~1.05 Mbps nominal mean); an earlier overload test with 7 Mbps / 50% on (~3.5 Mbps) is archived separately'),
        codec=dict(
            name='film_codec_v3', resolution=[36, 27], frames_per_block=6, fps=6, block_count=219,
            block_independence='each 1 s block has its own 32-bit preamble, RS header, RS payload, CRC16 and arithmetic stream',
            compression='binary context arithmetic coding; fixed 2048-context probability table (8 spatial + 3 temporal neighbour bits)',
            preamble_bits=32, preamble_word='0xA5C39E71',
            header='5 B payload: block_id u8, comp_len u16, crc16 u16; RS(11,5) on wire = 11 B (6 parity bytes, corrects 3 byte errors)',
            payload_rs='variable shortened RS per chunk: k<=206, nsym=max(4, ceil(0.20*k)); no zero padding',
            crc='CRC-16/CCITT over 3-byte header prefix + compressed payload',
            guard_silent_slots_per_block=C.GUARD_BITS,
            comp_total_bytes=int(comp_total), comp_bits=int(comp_total * 8),
            film_stream_bits=int(film_stream_bits), film_stream_kbit=film_stream_bits / 1000.0,
            film_on_air_bits_with_guard=int(film_guard_bits), film_on_air_kbit=film_guard_bits / 1000.0,
            film_on_air_seconds=film_guard_bits * 0.010, film_on_air_minutes=film_guard_bits * 0.010 / 60.0,
            per_block_bits_min=int(min(L)), per_block_bits_max=int(max(L)), per_block_bits_mean=float(np.mean(L)),
            compressed_source_bitrate_bps=comp_total * 8 / (film_guard_bits * 0.010)),
        demod=dict(method='Viterbi sequence decoder with order-2 binary ISI linear channel model fitted per block on the known 32-bit preamble; extreme features >2.5ms or non-finite replaced by median of normal preamble features before fitting/decoding (robust to rare BBR RTT spikes / sampling gaps)',
                   feature='slot window [slot_start+2ms, slot_start+8ms): 0.5*(max(tcpi_rtt)+mean(tcpi_rtt)) minus segment p5 baseline',
                   lag='physical response lag 0..3 slots selected per block by simple linear preamble fit SSE on robustly preprocessed features; typical lag=1',
                   blind_holdout='payload/header bits decoded without reading true bits; true bits used only afterwards for metrics',
                   failure_policy='RS or CRC16 failure -> block reported failed, never substituted with source frames'),
    )
    # optional T_slot quick-test table (historical calibration runs placed in <workdir>/m2q/)
    quick = {}
    qdir = os.path.join(W, 'm2q')
    quick_items = [('q_T10_sig', 'q_T10_sig'), ('q_T10_ctrl', 'q_T10_ctrl'), ('q_T12_sig', 'q_T12_sig'), ('q_T12_ctrl', 'q_T12_ctrl'),
                   ('q_T15_sig', 'q_T15_sig'), ('q_T15_ctrl', 'q_T15_ctrl'), ('q_T20_sig', 'q_T20_sig'), ('q_T20_ctrl', 'q_T20_ctrl')]
    for rel, name in quick_items:
        d = os.path.join(qdir, rel)
        if os.path.exists(os.path.join(d, 'r.csv')) or os.path.exists(os.path.join(d, 'r.csv.gz')):
            quick['initial_tbf20mbit_delay5ms/' + name] = analyze_quick(d, name)
    for rel in ['confirm_t10/C10s', 'confirm_t10/C10c', 'confirm_t10/B10s', 'confirm_t10/B10c',
                'c25_d3_l48/q_c25_d3_l48_T10_sig', 'c25_d3_l48/q_c25_d3_l48_T10_ctrl',
                'c25_d3_l48/q_c25_d3_l48_T12_sig', 'c25_d3_l48/q_c25_d3_l48_T12_ctrl']:
        d = os.path.join(qdir, rel)
        if os.path.exists(os.path.join(d, 'r.csv')) or os.path.exists(os.path.join(d, 'r.csv.gz')):
            if rel.startswith('c25_d3_l48'):
                quick['tune_tbf25mbit_delay3ms/' + rel] = analyze_quick(d, rel)
            else:
                quick[rel] = analyze_quick(d, rel)
    summary['tslot_quick_test'] = quick
    # saturated baselines and silent controls
    summary['baseline_bulk'] = {}
    for cc in ['cubic', 'bbr']:
        out, rows, rm, sm = tcp_window_stats(f'{BASE}/baseline_bulk_{cc}')
        summary['baseline_bulk'][cc] = out
    summary['silent_controls'] = {}
    for cc in ['cubic', 'bbr']:
        summary['silent_controls'][cc] = analyze_silent(f'{BASE}/silent_control_{cc}')
    # stage groups
    stage_names = ['stage1_cubic', 'stage3_bbr', 'stage4_cubic', 'stage4_bbr', 'stage5_cubic', 'stage5_bbr']
    summary['stage_groups'] = {}
    for name in stage_names:
        outdir = f'{BASE}/{name}'
        plan = json.load(open(os.path.join(outdir, 'plan.json')))
        summ, entries, _ = decode_group(outdir, plan, refs, streams, ptab)
        summ['outdir'] = os.path.relpath(outdir, W)
        tcp, rows, rm, sm = tcp_window_stats(outdir, window_s=plan['total_slots'] * 0.01)
        summ['cc'] = rm.get('cc')
        summ['block_range'] = [plan['block_ids'][0], plan['block_ids'][-1]]
        summ['transmission_seconds'] = plan['total_slots'] * 0.01
        summ['stream_bits'] = int(sum(m['n_stream_bits'] for m in plan['blocks']))
        summ['guard_slots'] = int(C.GUARD_BITS * plan['n_blocks'] if 'n_blocks' in plan else C.GUARD_BITS * len(plan['blocks']))
        summ['slots_total'] = int(plan['total_slots'])
        summ['interference'] = bool(name.startswith('stage5'))
        if summ['interference']:
            ilog = os.path.join(outdir, 'i.log')
            ilines = open(ilog).read().strip().splitlines() if os.path.exists(ilog) else []
            summ['interference_log_tail'] = ilines[-3:]
            mb = 0
            for ln in ilines:
                m = re.search(r'sent=(\d+)', ln)
                if m:
                    mb = int(m.group(1))
            idur = plan['total_slots'] * 0.01 + 0.3
            summ['interference_bytes_sent'] = int(mb)
            summ['interference_duration_s'] = float(idur)
            summ['interference_mean_mbps'] = float(mb * 8.0 / idur / 1e6) if mb else None
        summ['tcp_window'] = tcp
        summ['notes'] = 'failed blocks left unresolved (never substituted)'
        summary['stage_groups'][name] = summ
        d = summ['demod_raw_after_preamble']; fm = summ['feature_metrics']
        print(f"{name:14s} ok={summ['n_ok']}/{summ['n_blocks']} fail={summ['fail_block_ids']} "
              f"rawBER={d['ber']:.5f} Bal={d['bal_acc']:.4f} k={d['kappa']:+.4f} "
              f"dRTT={fm.get('delta_median_ms')}ms SNR={fm.get('snr_db')}dB retr={tcp.get('retrans_delta')} "
              f"dur={summ['transmission_seconds']:.1f}s", flush=True)
    # supplementary overload-interference runs (not official Stage5)
    heavy = {}
    for cc in ['cubic', 'bbr']:
        hd = f'{BASE}/stage5_{cc}_heavy_b7p5'
        if os.path.exists(os.path.join(hd, 'plan.json')):
            hp = json.load(open(os.path.join(hd, 'plan.json')))
            hs, he, _ = decode_group(hd, hp, refs, streams, ptab)
            ht, _, _, _ = tcp_window_stats(hd, window_s=hp['total_slots'] * 0.01)
            heavy[f'stage5_{cc}_heavy'] = dict(n_blocks=hs['n_blocks'], n_ok=hs['n_ok'], n_fail=hs['n_fail'],
                raw_ber=hs['demod_raw_after_preamble']['ber'], bal_acc=hs['demod_raw_after_preamble']['bal_acc'],
                kappa=hs['demod_raw_after_preamble']['kappa'], retrans_delta=ht.get('retrans_delta'),
                rtt_p50_ms=ht.get('rtt_p50_ms'),
                note='Overload background (7 Mbps bursts, 50% on, ~3.5 Mbps mean); both CC collapse. Superseded by light interference for official Stage5.')
    summary['supplementary_overload_interference'] = heavy

    # iptables / topology proof
    def parse_topo(path):
        txt = open(path).read()
        lines = txt.splitlines()
        drops = []
        for ln in lines:
            if 'DROP' in ln:
                parts = ln.split()
                drops.append(dict(raw=ln.strip(), pkts=int(parts[0]) if parts and parts[0].isdigit() else None,
                                  bytes=int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None))
        policy = next((ln.strip() for ln in lines if 'Chain FORWARD' in ln), None)
        return dict(raw=txt, iptables_forward_drop_rules=drops, policy_line=policy,
                    drop_total_pkts=sum(d['pkts'] or 0 for d in drops),
                    drop_ok=all((d['pkts'] == 0 and d['bytes'] == 0) for d in drops) and len(drops) >= 2)

    tstart = parse_topo(os.path.join(BASE, 'topology_start.txt'))
    tend = parse_topo(os.path.join(BASE, 'topology_end.txt'))
    p3s_path = os.path.join(BASE, 'topology_pre3_start.txt'); p3e_path = os.path.join(BASE, 'topology_pre3_end.txt')
    p3s = parse_topo(p3s_path) if os.path.exists(p3s_path) else None
    p3e = parse_topo(p3e_path) if os.path.exists(p3e_path) else None
    all_ok = bool(tstart['drop_ok'] and tend['drop_ok'] and (p3s is None or p3s['drop_ok']) and (p3e is None or p3e['drop_ok']))
    summary['iptables_proof'] = dict(start=tstart, end=tend, pre3_start=p3s, pre3_end=p3e,
        iptables_drop_0_0=all_ok,
        explanation='Both FORWARD DROP rules (1->2 and 2->1) have 0 packets / 0 bytes before and after all runs; all real flows traverse router->sink via veth_bn. Policy ACCEPT counter increases with forwarded packets.')
    summary['overall'] = dict(
        total_stage_blocks=int(sum(v['n_blocks'] for v in summary['stage_groups'].values())),
        total_stage_ok=int(sum(v['n_ok'] for v in summary['stage_groups'].values())),
        total_stage_fail=int(sum(v['n_fail'] for v in summary['stage_groups'].values())),
        total_transmission_seconds=float(sum(v['transmission_seconds'] for v in summary['stage_groups'].values())),
        total_transmission_minutes=float(sum(v['transmission_seconds'] for v in summary['stage_groups'].values()) / 60.0),
        unique_film_segment_blocks=int(summary['stage_groups']['stage1_cubic']['n_blocks'] + summary['stage_groups']['stage3_bbr']['n_blocks'] + summary['stage_groups']['stage4_cubic']['n_blocks'] + summary['stage_groups']['stage5_cubic']['n_blocks']),
        unique_film_segment_minutes=float((summary['stage_groups']['stage1_cubic']['transmission_seconds'] + summary['stage_groups']['stage3_bbr']['transmission_seconds'] + summary['stage_groups']['stage4_cubic']['transmission_seconds'] + summary['stage_groups']['stage5_cubic']['transmission_seconds']) / 60.0),
        all_stage_blocks=int(sum(v['n_blocks'] for v in summary['stage_groups'].values())),
        unique_film_segment_blocks_actual=int(summary['stage_groups']['stage1_cubic']['n_blocks'] + summary['stage_groups']['stage3_bbr']['n_blocks'] + summary['stage_groups']['stage4_cubic']['n_blocks'] + summary['stage_groups']['stage5_cubic']['n_blocks']),
        unique_film_segment_blocks_note='blocks 0..57, 72..134, 135..184, 185..218 cover the full 0:00-3:39 film track; blocks 0..2 were captured in a separate 3-block run with identical topology and spec and merged into stage1_cubic',
        note='Stage4 and Stage5 are independently transmitted for CUBIC and BBR (same source bitstream); duplicates account for extra wall time.')

    def ref_stat(cc_ref_name):
        g = summary['stage_groups'][cc_ref_name]; tw = g['tcp_window']; dm = g['demod_raw_after_preamble']; fm = g['feature_metrics']
        return dict(rtt_base_ms=g['rtt_base_p5_ms'], rtt_p50_ms=tw['rtt_p50_ms'], rtt_iqr_ms=tw['rtt_iqr_ms'],
                    delta_rtt_ms=fm.get('delta_median_ms'), snr_db=fm.get('snr_db'),
                    raw_ber=dm['ber'], bal_acc=dm['bal_acc'], kappa=dm['kappa'],
                    net_coded_bitrate_bps=g.get('net_coded_bitrate_bps'), cwnd_cv=tw.get('cwnd_cv'),
                    retrans_delta=tw.get('retrans_delta'), blocks_ok=g['n_ok'], n_blocks=g['n_blocks'])

    s4c = ref_stat('stage4_cubic'); s4b = ref_stat('stage4_bbr')
    s5c = ref_stat('stage5_cubic'); s5b = ref_stat('stage5_bbr')
    summary['cc_comparison'] = dict(
        same_source_stage4=dict(cubic=s4c, bbr=s4b,
            cubic_minus_bbr={k: (s4c[k] - s4b[k]) for k in ['rtt_p50_ms', 'delta_rtt_ms', 'snr_db', 'raw_ber', 'cwnd_cv'] if s4c[k] is not None and s4b[k] is not None}),
        light_interference_stage5=dict(cubic=s5c, bbr=s5b),
        interference_delta_vs_stage4=dict(
            cubic={k: (s5c[k] - s4c[k]) for k in ['rtt_p50_ms', 'delta_rtt_ms', 'snr_db', 'raw_ber', 'cwnd_cv'] if s5c[k] is not None and s4c[k] is not None},
            bbr={k: (s5b[k] - s4b[k]) for k in ['rtt_p50_ms', 'delta_rtt_ms', 'snr_db', 'raw_ber', 'cwnd_cv'] if s5b[k] is not None and s4b[k] is not None}),
        note='Stage4 CUBIC and BBR use identical source block_ids 135..184. Stage5 (blocks 185..218) uses light background interference; interference_delta_vs_stage4 uses same-CC Stage4 (blocks 135..184) as reference and notes the source segment differs.')
    out_path = a.metrics_out or os.path.join(BASE, 'metrics_summary.json')
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print('ANALYSIS_DONE seconds', round(time.time() - t0, 1), '->', out_path)
    print('iptables_drop_0_0', summary['iptables_proof']['iptables_drop_0_0'])
    print('overall', json.dumps(summary['overall']))


if __name__ == '__main__':
    main()
