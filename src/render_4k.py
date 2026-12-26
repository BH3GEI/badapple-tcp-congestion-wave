#!/usr/bin/env python3
"""4K (3840x2160) frame renderer — dark instrument layout (background #0D1117).
Renders a single film time t (0..219 s) to an RGB PIL image; also supports the 7 preview frames,
the full 6570-frame render piped into ffmpeg, and the 16-frame 4x4 contact sheet."""
import sys, os, json, math, argparse, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def _resolve_base():
    wd = None
    for i, a in enumerate(sys.argv):
        if a == '--workdir' and i + 1 < len(sys.argv):
            wd = sys.argv[i + 1]
        elif a.startswith('--workdir='):
            wd = a.split('=', 1)[1]
    if wd is None:
        wd = os.environ.get('REPRO_WORKDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'run'))
    return os.path.abspath(wd)

BASE = _resolve_base()
CACHE = os.path.join(BASE, 'm3_cache')
W, H = 3840, 2160
FPS = 30

def rgb(h):
    h = h.lstrip('#')
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

BG = rgb('#0D1117'); PANEL = rgb('#11161F'); BORDER = rgb('#262C36'); GRID = rgb('#1F2937')
SUB = rgb('#94A3B8'); TXT = rgb('#F8FAFC')
AMBER = rgb('#F59E0B'); CUB = rgb('#38BDF8'); BBR = rgb('#22C55E'); RED = rgb('#EF4444'); PURP = rgb('#A78BFA')
BLACKF = rgb('#090D13'); WHITEF = rgb('#F1F5F9')
NOISE0 = rgb('#141A22'); NOISE1 = rgb('#222C3A')
PTR = rgb('#CBD5E1')

FONT_REG = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
FONT_BOLD = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
_fc = {}

def font(size, bold=False):
    key = (size, bold)
    if key not in _fc:
        _fc[key] = ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size, index=2)
    return _fc[key]

def tw(d, s, size, bold=False):
    return d.textlength(s, font=font(size, bold))

def text(d, x, y, s, size=26, bold=False, fill=TXT, anchor='la'):
    d.text((x, y), s, font=font(size, bold), fill=fill, anchor=anchor)

def fit_text(d, x, y, s, maxw, size=28, bold=False, fill=TXT, anchor='la', minsize=22):
    fs = size
    while fs > minsize and tw(d, s, fs, bold) > maxw:
        fs -= 1
    text(d, x, y, s, fs, bold, fill, anchor)

def wrap_lines(d, s, maxw, size=24, bold=False):
    lines = []
    breaks = ' ；，、（）/'
    for para in s.split('\n'):
        cur = ''
        for ch in para:
            if tw(d, cur + ch, size, bold) <= maxw or not cur:
                cur += ch
            else:
                cut = -1
                for bc in breaks:
                    k = cur.rfind(bc)
                    if k > cut: cut = k
                if cut >= 0 and cut >= len(cur) - 14:
                    lines.append(cur[:cut + 1].rstrip()); cur = (cur[cut + 1:] + ch).lstrip()
                else:
                    lines.append(cur); cur = ch
        if cur: lines.append(cur)
    return lines

def panel(d, x0, y0, x1, y1, fill=PANEL, outline=BORDER, radius=10, width=2):
    d.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=fill, outline=outline, width=width)

def dashed_line(d, p0, p1, color, width=2, dash=12, gap=8):
    x0, y0 = p0; x1, y1 = p1
    dx = x1 - x0; dy = y1 - y0
    L = math.hypot(dx, dy)
    if L <= 0: return
    ux = dx / L; uy = dy / L
    s = 0.0
    while s < L:
        e = min(L, s + dash)
        d.line([(x0 + ux * s, y0 + uy * s), (x0 + ux * e, y0 + uy * e)], fill=color, width=width)
        s += dash + gap

# ---------------- data loading ----------------
STAGE_GROUPS = ['stage1_cubic', 'stage3_bbr', 'stage4_cubic', 'stage4_bbr', 'stage5_cubic', 'stage5_bbr']
SILENT_GROUPS = ['silent_control_cubic', 'silent_control_bbr']
BULK_GROUPS = ['baseline_bulk_cubic', 'baseline_bulk_bbr']
ALL_TRACE = STAGE_GROUPS + SILENT_GROUPS + BULK_GROUPS

M = json.load(open(f'{BASE}/m2full/metrics_summary.json'))
S = json.load(open(f'{BASE}/m2_v3_streams.json'))
streams = S['streams']; metas = S['metas']
preds = json.load(open(f'{CACHE}/pred_bits.json'))
plans = {g: json.load(open(f'{BASE}/m2full/{g}/plan.json')) for g in STAGE_GROUPS}
traces = {}
for g in ALL_TRACE:
    z = np.load(f'{CACHE}/trace_{g}.npz')
    traces[g] = {k: z[k] for k in z.files}

decoded = {}
for g in STAGE_GROUPS:
    z = np.load(f'{BASE}/m2full/{g}/decoded_frames.npz')
    decoded[g] = {int(k[1:]): z[k] for k in z.files}

refs36 = np.load(f'{BASE}/m2_v3_ref_frames.npy')
ref160 = np.load(f'{BASE}/assets/ref160.npy', mmap_mode='r')
SG = M['stage_groups']; SC = M['silent_controls']; BM = M['baseline_bulk']
IPT = M['iptables_proof']

# slot-level true/pred arrays
slot_true = {}; slot_pred = {}
for g in STAGE_GROUPS:
    plan = plans[g]
    tb = ''.join(streams[b] + '0' * 4 for b in plan['block_ids'])
    pb = ''.join(preds[g][str(b)]['pred'] + '0' * 4 for b in plan['block_ids'])
    slot_true[g] = np.frombuffer(tb.encode(), np.uint8) - 48
    slot_pred[g] = np.frombuffer(pb.encode(), np.uint8) - 48
for g in SILENT_GROUPS:
    sm = json.load(open(f'{BASE}/m2full/{g}/s_meta.json'))
    tb = sm['bits']
    pb = preds[g]['_all']['pred']
    slot_true[g] = np.frombuffer(tb.encode(), np.uint8) - 48
    slot_pred[g] = np.frombuffer(pb.encode(), np.uint8) - 48

BLK = {g: {int(e['block_id']): e for e in plans[g]['blocks']} for g in STAGE_GROUPS}

TITLES = {
    'stage1': '阶段 1｜Linux TCP CUBIC 共享瓶颈队列实采解调',
    'stage2': '阶段 2｜发端停发阴性对照（零调制信号验证）',
    'stage3': '阶段 3｜Linux TCP BBR 共享瓶颈队列实采解调',
    'stage4': '阶段 4｜TCP CUBIC 与 BBR 同源比特流并行对比',
    'stage5': '阶段 5｜第三方背景流干扰对比与全片实测汇总',
}

def stage_of(t):
    if t < 58: return 'stage1'
    if t < 72: return 'stage2'
    if t < 135: return 'stage3'
    if t < 185: return 'stage4'
    return 'stage5'

def stage_groups(stage):
    return {'stage1': ['stage1_cubic'], 'stage2': ['silent_control_cubic', 'silent_control_bbr'],
            'stage3': ['stage3_bbr'], 'stage4': ['stage4_cubic', 'stage4_bbr'],
            'stage5': ['stage5_cubic', 'stage5_bbr']}[stage]

def seg_metrics(g):
    if g in SILENT_GROUPS:
        sc_ = SC['cubic' if g.endswith('cubic') else 'bbr']
        d = sc_['demod']; fm = sc_['feature_metrics']; tw_ = sc_['tcp']
        return dict(ber=d['ber'], bal=d['bal_acc'], kap=d['kappa'], snr=fm.get('snr_db', 0.0),
                    drtt=fm.get('delta_median_ms', 0.0), retr=tw_.get('retrans_delta', 0))
    x = SG[g]; d = x['demod_raw_after_preamble']; fm = x['feature_metrics']; tw_ = x['tcp_window']
    return dict(ber=d['ber'], bal=d['bal_acc'], kap=d['kappa'], snr=fm.get('snr_db', 0.0),
                drtt=fm.get('delta_median_ms', 0.0), retr=tw_.get('retrans_delta', 0))

# ---------------- drawing helpers ----------------
def map_x(x, xlim, x0, x1):
    return x0 + (x - xlim[0]) / (xlim[1] - xlim[0]) * (x1 - x0)

def map_y(y, ylim, y0, y1):
    return y1 - (y - ylim[0]) / (ylim[1] - ylim[0]) * (y1 - y0)

def draw_grid(d, box, xlim, ylim, xticks, yticks, yfmt=lambda v: f'{v:g}', show_xticklabels=True, xtick_size=22):
    x0, y0, x1, y1 = box
    for yt in yticks:
        py = map_y(yt, ylim, y0, y1)
        d.line([(x0, py), (x1, py)], fill=GRID, width=1)
        d.text((x0 - 12, py), yfmt(yt), font=font(22), fill=SUB, anchor='rm')
    for xt in xticks:
        px = map_x(xt, xlim, x0, x1)
        d.line([(px, y0), (px, y1)], fill=GRID, width=1)
        if show_xticklabels:
            d.text((px, y1 + 10), f'{xt:.2f}' if abs(xt - round(xt)) > 1e-6 else f'{xt:g}', font=font(xtick_size), fill=SUB, anchor='ma')

def draw_poly(d, box, xlim, ylim, xs, ys, color, width=3, clip=True, dash=None):
    x0, y0, x1, y1 = box
    if len(xs) == 0: return
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    m = np.isfinite(xs) & np.isfinite(ys)
    if clip:
        ys = np.clip(ys, ylim[0], ylim[1])
    px = x0 + (xs[m] - xlim[0]) / (xlim[1] - xlim[0]) * (x1 - x0)
    py = y1 - (ys[m] - ylim[0]) / (ylim[1] - ylim[0]) * (y1 - y0)
    keep = (px >= x0 - 2) & (px <= x1 + 2)
    px = px[keep]; py = py[keep]
    if len(px) < 2: return
    pts = list(zip(px.tolist(), py.tolist()))
    if dash is None:
        d.line(pts, fill=color, width=width, joint='curve')
    else:
        # dashed polyline by arc length
        on, off = dash
        s_acc = 0.0
        drawing = True
        start = pts[0]; cur_seg = [pts[0]]
        for i in range(1, len(pts)):
            xa, ya = pts[i - 1]; xb, yb = pts[i]
            seg = math.hypot(xb - xa, yb - ya)
            if not drawing and seg == 0: continue
            pos = 0.0
            while pos < seg:
                remain = (on if drawing else off) - s_acc
                step = min(seg - pos, remain)
                x2 = xa + (xb - xa) * (pos + step) / seg
                y2 = ya + (yb - ya) * (pos + step) / seg
                if drawing:
                    d.line([(xa + (xb - xa) * pos / seg, ya + (yb - ya) * pos / seg), (x2, y2)], fill=color, width=width)
                pos += step; s_acc += step
                if s_acc >= (on if drawing else off) - 1e-9:
                    s_acc = 0.0; drawing = not drawing

def bin_xy(x, y, xlim, nb, mode='max'):
    m = (x >= xlim[0]) & (x <= xlim[1]) & np.isfinite(y)
    x = x[m]; y = y[m]
    if len(x) == 0: return np.array([]), np.array([])
    idx = np.clip(((x - xlim[0]) / (xlim[1] - xlim[0]) * nb).astype(int), 0, nb - 1)
    if mode == 'max':
        yb = np.full(nb, -np.inf)
        np.maximum.at(yb, idx, y)
        ok = np.isfinite(yb)
    else:
        s = np.bincount(idx, weights=y, minlength=nb); c = np.bincount(idx, minlength=nb)
        ok = c > 0; yb = np.full(nb, np.nan); yb[ok] = s[ok] / c[ok]
    xb = xlim[0] + (np.arange(nb) + 0.5) / nb * (xlim[1] - xlim[0])
    return xb[ok], yb[ok]

def frame_img(arr, palette='normal'):
    a = (arr > 0)
    out = np.empty(arr.shape + (3,), np.uint8)
    if palette == 'normal':
        out[...] = BLACKF; out[a] = WHITEF
    else:
        out[...] = NOISE0; out[a] = NOISE1
    return Image.fromarray(out, 'RGB')

def paste_image(img, im, x, y, w, h):
    img.paste(im.resize((w, h), Image.NEAREST), (x, y))

def window_ticks(w0, w1, step=0.25):
    out = []; k = math.ceil(w0 / step - 1e-9); tk = k * step
    while tk <= w1 + 1e-9:
        out.append(round(tk, 2)); tk += step
    return out

def retrans_in(window_t, retr, a, b):
    if len(window_t) == 0: return 0
    i1 = np.searchsorted(window_t, b, 'right') - 1
    i0 = np.searchsorted(window_t, a, 'left') - 1
    if i1 < 0: return 0
    r1 = retr[i1]; r0 = retr[i0] if i0 >= 0 else retr[0]
    return int(max(0, r1 - r0))

# ---------------- top bar ----------------
def draw_top(d, img, t, stage):
    d.line([(0, 108), (W, 108)], fill=BORDER, width=2)
    fit_text(d, 40, 28, TITLES[stage], 2080, size=48, bold=True, fill=TXT)
    gs = stage_groups(stage)
    ms = [seg_metrics(g) for g in gs]
    if len(ms) == 1:
        ber_txt = f"{ms[0]['ber']:.4f}"; snr_txt = f"{ms[0]['snr']:.1f} dB"
        ber_full = f"{ms[0]['ber']:.4f} / {ms[0]['snr']:.1f} dB"
    else:
        ber_full = f"{ms[0]['ber']:.4f} / {ms[1]['ber']:.4f} · SNR {ms[0]['snr']:.1f} / {ms[1]['snr']:.1f} dB"
    time_txt = f"{int(t // 60):02d}:{t % 60:04.1f} / 03:39.0"
    uniq = sum(SG[k]['tcp_window']['receiver_actual_dur'] for k in ['stage1_cubic', 'stage3_bbr', 'stage4_cubic', 'stage5_cubic'])
    tot = sum(SG[k]['tcp_window']['receiver_actual_dur'] for k in STAGE_GROUPS)
    um = uniq / 60.0; tm = tot / 60.0
    items = [
        ('时隙 / 符号率', '10 ms · 100 baud'),
        ('当前段 Raw BER / SNR (dB)', ber_full),
        ('时间 / 总长', time_txt),
        (f'实采倍率（唯一成片 {um:.1f} min）', f'{uniq / 219.0:.1f}×（含双算法 {tm:.1f} min）'),
    ]
    # layout right-to-left; widen gaps to >= 40 px and expand into the free left space
    VS, LS, PAD, GAP = 32, 22, 34, 48
    widths = []
    for lab, val in items:
        vw = min(tw(d, val, VS, True), 700)
        lw = tw(d, lab, LS)
        widths.append(max(vw, lw) + 2 * PAD)
    total = sum(widths) + GAP * (len(items) - 1)
    while total > 2500 and VS > 26:
        VS -= 2
        widths = []
        for lab, val in items:
            vw = min(tw(d, val, VS, True), 700); lw = tw(d, lab, LS)
            widths.append(max(vw, lw) + 2 * PAD)
        total = sum(widths) + GAP * (len(items) - 1)
    x = 3800 - total
    for i, ((lab, val), wd) in enumerate(zip(items, widths)):
        fit_text(d, x + PAD, 18, lab, wd - 2 * PAD, size=LS, bold=False, fill=SUB)
        fit_text(d, x + PAD, 46, val, wd - 2 * PAD, size=VS, bold=True, fill=TXT)
        if i > 0:
            d.line([(x - GAP / 2, 22), (x - GAP / 2, 86)], fill=BORDER, width=2)
        x += wd + GAP

# ---------------- original window / topology / metrics ----------------
def draw_original(img, d, t):
    panel(d, 40, 1768, 490, 2128)
    d.rectangle([40, 1768, 490, 1774], fill=rgb('#334155'))
    text(d, 56, 1784, '原作对照', 26, True, TXT)
    f = int(t * FPS); f = max(0, min(len(ref160) - 1, f))
    a = ref160[f]
    im = Image.fromarray(((a > 0) * 255).astype(np.uint8), 'L')
    out = np.empty((a.shape[0], a.shape[1], 3), np.uint8)
    out[...] = BLACKF; out[a > 0] = WHITEF
    paste_image(img, Image.fromarray(out, 'RGB'), 65, 1812, 400, 300)

def draw_topology(d, t, stage, groups, phys_p, active_bit_known=True, active=None, delta_ms=0.0):
    x0, y0, x1, y1 = 510, 1768, 1270, 2128
    panel(d, x0, y0, x1, y1)
    text(d, x0 + 14, y0 + 10, '共享瓶颈拓扑与实时队列（4-netns 隔离）', 26, True, TXT)
    # node boxes row1
    by0, by1 = 1814, 1904
    sb = (522, by0, 700, by1); bb = (730, by0, 1008, by1); kb = (1038, by0, 1258, by1)
    rb = (522, 1938, 700, 2004)
    on = (active == 'ON')
    # sender
    d.rounded_rectangle(sb, radius=8, fill=rgb('#141B26'), outline=(AMBER if on else BORDER), width=(3 if on else 2))
    text(d, (sb[0]+sb[2])//2, by0 + 18, '发送端', 26, True, TXT, anchor='ma')
    sub_txt = {'ON': 'UDP 脉冲 · ON', 'OFF': 'UDP 脉冲 · OFF', 'SILENT': '停发（0 Mbps）'}.get(active, 'UDP 脉冲')
    sub_col = {'ON': AMBER, 'OFF': SUB, 'SILENT': RED}.get(active, SUB)
    text(d, (sb[0]+sb[2])//2, by0 + 52, sub_txt, 22, True if on else False, sub_col, anchor='ma')
    # bottleneck
    d.rounded_rectangle(bb, radius=8, fill=rgb('#141B26'), outline=BORDER, width=2)
    text(d, (bb[0]+bb[2])//2, by0 + 14, '共享瓶颈队列', 26, True, TXT, anchor='ma')
    text(d, (bb[0]+bb[2])//2, by0 + 50, '25 Mbps · 48 KB · 3 ms', 22, False, SUB, anchor='ma')
    # sink
    d.rounded_rectangle(kb, radius=8, fill=rgb('#141B26'), outline=BORDER, width=2)
    text(d, (kb[0]+kb[2])//2, by0 + 18, '独立汇点', 26, True, TXT, anchor='ma')
    text(d, (kb[0]+kb[2])//2, by0 + 52, 'UDP / TCP 流量', 22, False, SUB, anchor='ma')
    # receiver
    d.rounded_rectangle(rb, radius=8, fill=rgb('#141B26'), outline=BORDER, width=2)
    text(d, (rb[0]+rb[2])//2, rb[1] + 10, '接收端', 26, True, TXT, anchor='ma')
    text(d, (rb[0]+rb[2])//2, rb[1] + 42, 'Linux TCP 8 Mbps', 22, False, SUB, anchor='ma')
    # arrows
    def arrow(p0, p1, color=BORDER):
        d.line([p0, p1], fill=color, width=3)
        ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        s = 10
        for da in (2.6, -2.6):
            d.line([p1, (p1[0] + s * math.cos(ang + da), p1[1] + s * math.sin(ang + da))], fill=color, width=3)
    arrow((sb[2], (by0 + by1) // 2), (bb[0] - 2, (by0 + by1) // 2))
    arrow((bb[2], (by0 + by1) // 2), (kb[0] - 2, (by0 + by1) // 2))
    # receiver to sink elbow
    rx = 1160; ry = (rb[1] + rb[3]) // 2
    d.line([(rb[2], ry), (rx, ry), (rx, kb[3] + 2)], fill=BORDER, width=3)
    d.line([(rx, kb[3] + 2), (rx - 8, kb[3] + 14)], fill=BORDER, width=3)
    d.line([(rx, kb[3] + 2), (rx + 8, kb[3] + 14)], fill=BORDER, width=3)
    # delta RTT bar
    text(d, 522, 2018, f'实测 ΔRTT {delta_ms:+.2f} ms', 24, True, TXT)
    bx0, bx1, by = 790, 1258, 2022
    d.rounded_rectangle([bx0, by, bx1, by + 22], radius=5, fill=GRID)
    frac = max(0.0, min(1.0, abs(delta_ms) / 1.2))
    if frac > 0.01:
        d.rounded_rectangle([bx0, by, bx0 + int((bx1 - bx0) * frac), by + 22], radius=5, fill=AMBER)
    pop = IPT['end']['policy_line'] or ''
    import re
    mm = re.search(r'policy ACCEPT (\d+) packets', pop)
    pol = f'{mm.group(1)}' if mm else '19M'
    text(d, 522, 2060, '发收零直接发包｜iptables FORWARD DROP：0 包 / 0 字节', 22, False, TXT)
    text(d, 522, 2088, f'（经由路由转发 {pol} 包；策略 ACCEPT 计数正常增长）', 22, False, SUB)

def draw_metrics(d, stage, groups, delta_ms=0.0):
    x0, y0, x1, y1 = 1290, 1768, 2200, 2128
    panel(d, x0, y0, x1, y1)
    text(d, x0 + 14, y0 + 10, '实时与段级量化指标（当前段实测）', 26, True, TXT)
    ms = [seg_metrics(g) for g in groups]
    def fmt_pair(fn, single=None):
        if len(ms) == 1: return fn(ms[0])
        return ' / '.join(fn(m) for m in ms)
    cells = [
        ('BalAcc（平衡准确率）', fmt_pair(lambda m: f"{m['bal']:.4f}" if len(ms) == 1 else f"{m['bal']:.3f}", )),
        ("Cohen's κ", fmt_pair(lambda m: f"{m['kap']:+.3f}" if len(ms) == 1 else f"{m['kap']:+.3f}")),
        ('Raw BER（RS 前）', fmt_pair(lambda m: f"{m['ber']:.4f}" if len(ms) == 1 else f"{m['ber']:.4f}")),
        ('SNR（特征，dB）', fmt_pair(lambda m: f"{m['snr']:.1f} dB" if len(ms) == 1 else f"{m['snr']:.1f} dB")),
        ('ΔRTT（中位，ms）', fmt_pair(lambda m: f"{m['drtt']:+.2f} ms" if len(ms) == 1 else f"{m['drtt']:+.2f} ms")),
        ('重传增量（当前段）', fmt_pair(lambda m: f"{m['retr']}")),
        ('停发对照 κ（CUBIC / BBR）', f"{SC['cubic']['demod']['kappa']:+.3f} / {SC['bbr']['demod']['kappa']:+.3f}"),
        ('净编码码率（源 / 线上）', '74 bps / 100 baud'),
    ]
    cw = (x1 - x0 - 28) // 2
    for i, (lab, val) in enumerate(cells):
        cx = x0 + 14 + (i % 2) * cw
        cy = y0 + 50 + (i // 2) * 62
        text(d, cx, cy, lab, 22, False, SUB)
        fit_text(d, cx, cy + 24, val, cw - 16, size=30, bold=True, fill=TXT)
    text(d, x0 + 14, y1 - 44, '多数类基线 50.2%–50.7% · 全片 219 块 · 线上 248.9 kbit（含 4 槽保护）', 22, False, SUB)

# ---------------- rails ----------------
RX0, RX1 = 2240, 3800
PLOT_X0, PLOT_X1 = 2368, 3726

def draw_rails(img, d, t, stage, groups, win, pointer, phys_t, active, delta_ms):
    w0, w1 = win; xlim = (w0, w1)
    # ============ Rail 1 ============
    p1y0, p1y1 = 128, 568
    panel(d, RX0, p1y0, RX1, p1y1)
    text(d, RX0 + 16, p1y0 + 14, '轨 1｜发送端突发队列脉冲 Flow S（UDP 32 Mbps · 40% 占空比）', 28, True, TXT)
    if stage == 'stage2':
        text(d, RX1 - 16, p1y0 + 18, '停发（0 Mbps）', 28, True, RED, anchor='ra')
    elif stage == 'stage5':
        text(d, RX1 - 16, p1y0 + 18, '叠加第三方背景流 3.0 Mbps / 35%（20–80 ms 随机段）', 22, False, PURP, anchor='ra')
    elif stage == 'stage4':
        text(d, RX1 - 16, p1y0 + 18, '同源比特流 · 两算法独立实采', 22, False, SUB, anchor='ra')
    else:
        text(d, RX1 - 16, p1y0 + 18, '10 ms 时隙 · bit=1 前 4 ms 突发', 22, False, SUB, anchor='ra')
    box1 = (PLOT_X0, 214, PLOT_X1, 530)
    ylim1 = (0.0, 42.0); yticks1 = [0, 16, 32]
    g_primary = groups[0]
    s_t = traces[g_primary]['s_t']; s_bit = traces[g_primary]['s_bit']; s_dur = traces[g_primary]['s_dur']
    xt1 = window_ticks(w0, w1)
    draw_grid(d, box1, xlim, ylim1, xt1, yticks1, yfmt=lambda v: f'{v:g}', show_xticklabels=False)
    d.text((PLOT_X0 - 12, 200), 'Mbps', font=font(22), fill=SUB, anchor='rm')
    if stage == 'stage2':
        py0 = map_y(0.0, ylim1, box1[1], box1[3])
        d.line([(box1[0], py0), (box1[2], py0)], fill=AMBER, width=4)
    else:
        m = (s_t >= w0 - 0.02) & (s_t <= w1 + 0.02) & (s_bit == 1)
        idxs = np.where(m)[0]
        for i in idxs:
            st = float(s_t[i])
            dur = max(0.5, float(s_dur[i])) / 1000.0
            sa = max(st, w0); sb_ = min(st + dur, w1)
            if sb_ <= sa: continue
            xa = int(round(map_x(sa, xlim, box1[0], box1[2])))
            xb = int(round(map_x(sb_, xlim, box1[0], box1[2])))
            xa = max(box1[0], min(box1[2], xa)); xb = max(box1[0], min(box1[2], xb))
            if xb <= xa:
                if xa >= box1[2]: continue
                xb = min(box1[2], xa + 2)
            ya = int(round(map_y(32.0, ylim1, box1[1], box1[3])))
            yb = int(round(map_y(0.0, ylim1, box1[1], box1[3])))
            d.rectangle([xa, ya, xb, yb], fill=AMBER)
    if stage == 'stage5':
        yb = map_y(3.0, ylim1, box1[1], box1[3])
        dashed_line(d, (box1[0], yb), (box1[2], yb), PURP, width=2, dash=10, gap=8)
    # pointer
    px = map_x(pointer, xlim, box1[0], box1[2])
    dashed_line(d, (px, box1[1]), (px, box1[3]), PTR, width=2, dash=10, gap=8)

    # ============ Rail 2 ============
    p2y0, p2y1 = 588, 1348
    panel(d, RX0, p2y0, RX1, p2y1)
    text(d, RX0 + 16, p2y0 + 14, '轨 2｜接收端内核 tcpi_rtt 排队时延（ms，1 ms 采样）', 28, True, TXT)
    # legend top right
    def legend_item(d, x, y, lab, col, dashed=False):
        if dashed:
            dashed_line(d, (x, y + 12), (x + 34, y + 12), col, width=3, dash=8, gap=6)
        else:
            d.line([(x, y + 12), (x + 34, y + 12)], fill=col, width=4)
        d.text((x + 42, y), lab, font=font(22), fill=SUB, anchor='la')
        return x + 42 + tw(d, lab, 22) + 26
    # bit strip layout
    strip_y = 652
    row_h = 42
    if stage == 'stage2':
        rows = [('CUBIC', 'silent_control_cubic', CUB), ('BBR', 'silent_control_bbr', BBR)]
    elif stage in ('stage4', 'stage5'):
        rows = [('CUBIC', 'stage4_cubic' if stage == 'stage4' else 'stage5_cubic', CUB),
                ('BBR', 'stage4_bbr' if stage == 'stage4' else 'stage5_bbr', BBR)]
    else:
        rows = [('解调比特', groups[0], CUB if stage == 'stage1' else BBR)]
    # legend right aligned in title line
    lx = RX1 - 16
    items_leg = []
    if stage == 'stage2': items_leg = [('CUBIC', CUB), ('BBR', BBR)]
    elif stage in ('stage4', 'stage5'): items_leg = [('CUBIC', CUB), ('BBR', BBR)]
    else: items_leg = [('CUBIC' if stage == 'stage1' else 'BBR', CUB if stage == 'stage1' else BBR)]
    # compute total legend width
    extra = '红点＝比特错误'
    totw = 24 + tw(d, extra, 22) + 20
    for lab, col in reversed(items_leg):
        totw += 42 + tw(d, lab, 22) + 26
    lx = RX1 - 16 - totw
    for lab, col in items_leg:
        lx = legend_item(d, lx, p2y0 + 16, lab, col)
    lx += 6
    d.ellipse([lx, p2y0 + 23, lx + 10, p2y0 + 33], fill=RED)
    d.text((lx + 18, p2y0 + 16), extra, font=font(22), fill=SUB, anchor='la')
    # strip
    for ri, (rlab, g, col) in enumerate(rows):
        ry = strip_y + ri * row_h
        d.text((RX0 + 16, ry + 14), rlab, font=font(22, bold=True), fill=col if stage in ('stage4', 'stage5') or stage == 'stage2' else TXT, anchor='lm')
        pred = slot_pred[g]; tru = slot_true[g]; err = pred != tru
        i0 = max(0, int(math.ceil(w0 * 100 - 1e-9))); i1 = min(len(pred) - 1, int(math.floor(w1 * 100 + 1e-9)))
        for i in range(i0, i1 + 1):
            ts = i * 0.01
            xa = map_x(ts, xlim, PLOT_X0, PLOT_X1) + 1
            xb = map_x(ts + 0.01, xlim, PLOT_X0, PLOT_X1) - 1
            if xb <= xa: xb = xa + 1
            ty0 = ry + 8; ty1 = ry + 28
            if pred[i] == 1:
                d.rectangle([xa, ty0, xb, ty1], fill=col)
            else:
                d.rectangle([xa, ty0, xb, ty1], fill=PANEL, outline=rgb('#334155'), width=1)
            if err[i]:
                cx = (xa + xb) / 2; cy = ry + 3
                d.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=RED)
    d.line([(PLOT_X0 - 10, strip_y + 0), (PLOT_X1, strip_y + 0)], fill=BORDER, width=1) if False else None
    # rtt plot
    box2 = (PLOT_X0, 770, PLOT_X1, 1316)
    if stage == 'stage2':
        ylim2 = (5.8, 9.0); yt2 = [6, 7, 8, 9]
    elif stage == 'stage5':
        ylim2 = (5.8, 11.5); yt2 = [6, 8, 10]
    else:
        ylim2 = (5.8, 8.2); yt2 = [6, 7, 8]
    xt2 = window_ticks(w0, w1)
    draw_grid(d, box2, xlim, ylim2, xt2, yt2, yfmt=lambda v: f'{v:g}', show_xticklabels=False)
    d.text((PLOT_X0 - 12, 740), 'ms', font=font(22), fill=SUB, anchor='rm')
    # baseline p5 dashed
    base_ms = None
    if stage == 'stage2':
        base_ms = SC['cubic']['rtt_base_p5_ms']
    else:
        base_ms = SG[groups[0]]['rtt_base_p5_ms']
    yb = map_y(base_ms, ylim2, box2[1], box2[3])
    dashed_line(d, (box2[0], yb), (box2[2], yb), rgb('#64748B'), width=2, dash=8, gap=6)
    plab = f'p5 基线 {base_ms:.2f} ms'
    plw = tw(d, plab, 22)
    d.rectangle([box2[0] + 4, yb - 34, box2[0] + 26 + plw, yb - 2], fill=BG, outline=BORDER, width=1)
    text(d, box2[0] + 14, yb - 7, plab, 22, False, SUB, anchor='lb')
    # curves
    pairs = []
    if stage == 'stage2':
        pairs = [('silent_control_cubic', CUB), ('silent_control_bbr', BBR)]
    elif stage in ('stage4', 'stage5'):
        pairs = [('stage4_cubic' if stage == 'stage4' else 'stage5_cubic', CUB),
                 ('stage4_bbr' if stage == 'stage4' else 'stage5_bbr', BBR)]
    else:
        pairs = [(groups[0], CUB if stage == 'stage1' else BBR)]
    for g, col in pairs:
        tr = traces[g]
        tt = tr['t']; i0 = np.searchsorted(tt, w0, 'left'); i1 = np.searchsorted(tt, w1, 'right')
        draw_poly(d, box2, xlim, ylim2, tt[i0:i1], tr['rtt'][i0:i1], col, width=3, clip=True)
    px = map_x(pointer, xlim, box2[0], box2[2])
    dashed_line(d, (px, strip_y - 6), (px, box2[3]), PTR, width=2, dash=10, gap=8)

    # ============ Rail 3 ============
    p3y0, p3y1 = 1368, 2128
    panel(d, RX0, p3y0, RX1, p3y1)
    text(d, RX0 + 16, p3y0 + 14, '轨 3｜接收端内核 tcpi_snd_cwnd（MSS，实线）· tcpi_pacing_rate（Mbps，虚线）· 重传（红色）', 28, True, TXT)
    box3 = (PLOT_X0, 1492, PLOT_X1, 2048)
    ylimL = (0.0, 100.0); ytL = [0, 25, 50, 75, 100]
    ylimR = (0.0, 160.0); ytR = [0, 40, 80, 120, 160]
    xt3 = window_ticks(w0, w1, step=0.25)
    draw_grid(d, box3, xlim, ylimL, xt3, ytL, yfmt=lambda v: f'{v:g}', show_xticklabels=True)
    for yt in ytR:
        py = map_y(yt, ylimR, box3[1], box3[3])
        d.text((box3[2] + 12, py), f'{yt:g}', font=font(22), fill=SUB, anchor='lm')
    d.text((box3[2] + 12, 1454), 'Mbps', font=font(22), fill=SUB, anchor='lm')
    d.text((PLOT_X0 - 12, 1454), 'MSS', font=font(22), fill=SUB, anchor='rm')
    d.text((PLOT_X0 + 100, 1336), '实采时间（s）', font=font(22), fill=SUB, anchor='la') if False else None
    # legend inside plot top-left
    lx = box3[0] + 12; ly = box3[1] + 10
    for g, col in pairs:
        cname = 'CUBIC' if col == CUB else 'BBR'
        d.line([(lx, ly + 14), (lx + 34, ly + 14)], fill=col, width=4)
        s1 = f'{cname} cwnd'; d.text((lx + 42, ly), s1, font=font(22), fill=SUB, anchor='la'); lx += 42 + tw(d, s1, 22) + 20
        dashed_line(d, (lx, ly + 14), (lx + 34, ly + 14), col, width=2, dash=7, gap=5)
        s2 = f'{cname} pacing'; d.text((lx + 42, ly), s2, font=font(22), fill=SUB, anchor='la'); lx += 42 + tw(d, s2, 22) + 28
    # curves: pacing dashed first, then cwnd solid, retrans markers
    for g, col in pairs:
        tr = traces[g]; tt = tr['t']; i0 = np.searchsorted(tt, w0, 'left'); i1 = np.searchsorted(tt, w1, 'right')
        draw_poly(d, box3, xlim, ylimR, tt[i0:i1], tr['pr'][i0:i1], col, width=2, clip=True, dash=(9, 6))
    for g, col in pairs:
        tr = traces[g]; tt = tr['t']; i0 = np.searchsorted(tt, w0, 'left'); i1 = np.searchsorted(tt, w1, 'right')
        draw_poly(d, box3, xlim, ylimL, tt[i0:i1], tr['cwnd'][i0:i1], col, width=3, clip=True)
    # retrans increments in window
    for g, col in pairs:
        tr = traces[g]; tt = tr['t']; rr = tr['retr']
        i0 = max(1, np.searchsorted(tt, w0, 'left')); i1 = np.searchsorted(tt, w1, 'right')
        last_draw_x = -1e9
        for i in range(i0, i1):
            if rr[i] > rr[i - 1]:
                xr = map_x(float(tt[i]), xlim, box3[0], box3[2])
                d.line([(xr, box3[3] - 44), (xr, box3[3])], fill=RED, width=4)
                d.polygon([(xr - 7, box3[3]), (xr + 7, box3[3]), (xr, box3[3] - 12)], fill=RED)
                n = int(rr[i] - rr[i - 1])
                if xr - last_draw_x > 60:
                    d.text((xr, box3[3] - 48), f'重传 +{n}', font=font(22, True), fill=RED, anchor='mb')
                    last_draw_x = xr
    px = map_x(pointer, xlim, box3[0], box3[2])
    dashed_line(d, (px, box3[1]), (px, box3[3]), PTR, width=2, dash=10, gap=8)

# ---------------- main area: stages 1/3/4/5 and stage2 ----------------
def draw_stage_13(img, d, t, stage, bid, k):
    g = 'stage1_cubic' if stage == 'stage1' else 'stage3_bbr'
    col = CUB if stage == 'stage1' else BBR
    arr = decoded[g][bid][k]
    paste_image(img, frame_img(arr), 40, 128, 2160, 1620)
    d.rectangle([40, 128, 2200, 1748], outline=col, width=4)
    if stage == 'stage1' and t < 3.0:
        s = '4-netns 隔离共享瓶颈（25 Mbps / 48 KB）· 发收零直接发包（iptables 0/0）'
        wd = tw(d, s, 28, True) + 44
        d.rounded_rectangle([60, 144, 60 + wd, 204], radius=8, fill=rgb('#11161F'), outline=BORDER, width=2)
        text(d, 82, 158, s, 28, True, TXT)

def draw_stage2(img, d, t):
    nfr = int((t - 58) * 6)
    pred = slot_pred['silent_control_cubic']
    off = (nfr * 137) % (len(pred) - 972)
    grid = pred[off:off + 972].reshape(27, 36)
    paste_image(img, frame_img(grid, 'noise'), 40, 128, 2160, 1620)
    cx0, cx1 = 270, 1970; cy0, cy1 = 770, 1110
    d.rounded_rectangle([cx0, cy0, cx1, cy1], radius=16, fill=PANEL, outline=RED, width=4)
    c = (cx0 + cx1) // 2
    text(d, c, cy0 + 30, '发端停发对照（Flow S = 0 B）', 40, True, TXT, anchor='ma')
    text(d, c, cy0 + 102, 'RS(11,5) 帧头 / CRC16 校验失败 — 未用原片替换', 34, True, TXT, anchor='ma')
    kc = SC['cubic']['demod']['kappa']; kb = SC['bbr']['demod']['kappa']
    bc = SC['cubic']['demod']['bal_acc'] * 100; bb = SC['bbr']['demod']['bal_acc'] * 100
    s3 = f'盲解调结果：CUBIC BalAcc {bc:.1f}% (κ = {kc:+.3f}) ｜ BBR BalAcc {bb:.1f}% (κ = {kb:+.3f})'
    fit_text(d, c, cy0 + 178, s3, cx1 - cx0 - 80, size=32, bold=True, fill=TXT, anchor='ma')
    d.rectangle([40, 128, 2200, 1748], outline=RED, width=4)

def block_pic(g, bid, k):
    if bid in decoded[g]:
        return decoded[g][bid][k], True, None
    info = preds[g][str(bid)]
    pb = np.frombuffer(info['pred'].encode(), np.uint8) - 48
    if len(pb) == 0:
        pb = np.zeros(1, np.uint8)
    reps = int(math.ceil(972.0 / len(pb)))
    bits = np.tile(pb, reps)[:972]
    return bits.reshape(27, 36), False, info

def draw_stage45_duo(img, d, t, stage, bid, k):
    gs = ['stage4_cubic', 'stage4_bbr'] if stage == 'stage4' else ['stage5_cubic', 'stage5_bbr']
    cols = [CUB, BBR]; names = ['TCP CUBIC', 'TCP BBR']
    for si, (g, col, nm) in enumerate(zip(gs, cols, names)):
        sx0 = 60 + si * 1070
        sy0 = 208
        sw, sh = 1050, 788
        # header
        d.rectangle([sx0, 128, sx0 + sw, 138], fill=col)
        text(d, sx0 + 2, 146, nm, 34, True, col)
        arr, ok, info = block_pic(g, bid, k)
        xpos = sx0 + 190
        d.text((xpos, 148), f'块 #{bid}', font=font(30, True), fill=TXT, anchor='la')
        # status chip
        chip_s = 'OK' if ok else 'FAIL'
        chip_col = BBR if ok else RED
        cw = tw(d, chip_s, 26, True) + 28
        d.rounded_rectangle([sx0 + 360, 146, sx0 + 360 + cw, 184], radius=6, fill=chip_col)
        text(d, sx0 + 360 + cw / 2, 149, chip_s, 26, True, rgb('#0D1117'), anchor='ma')
        # live per-block values
        ber_v = info['ber'] if info else preds[g][str(bid)]['ber']
        snr_v = info['snr_db'] if (info and info.get('snr_db') is not None) else preds[g][str(bid)].get('snr_db')
        P0 = BLK[g][bid]['slot_start'] * 0.01
        P1 = (BLK[g][bid]['slot_start'] + BLK[g][bid]['n_stream_bits'] + 4) * 0.01
        tr = traces[g]
        retr_b = retrans_in(tr['t'], tr['retr'], P0, P1)
        mtxt = f"BER {ber_v:.4f} · SNR {snr_v:.1f} dB · 重传 {retr_b}" if snr_v is not None else f"BER {ber_v:.4f} · 重传 {retr_b}"
        fit_text(d, sx0 + sw, 150, mtxt, 520, size=24, bold=False, fill=SUB, anchor='ra')
        # screen
        if ok:
            paste_image(img, frame_img(arr), sx0, sy0, sw, sh)
            d.rectangle([sx0 - 1, sy0 - 1, sx0 + sw, sy0 + sh], outline=BORDER, width=2)
        else:
            paste_image(img, frame_img(arr, 'noise'), sx0, sy0, sw, sh)
            d.rectangle([sx0 - 1, sy0 - 1, sx0 + sw, sy0 + sh], outline=RED, width=4)
            bw, bh = 680, 176
            bx0 = sx0 + (sw - bw) // 2; by0 = sy0 + (sh - bh) // 2
            d.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=12, fill=PANEL, outline=RED, width=4)
            text(d, sx0 + sw // 2, by0 + 26, f'块 #{bid} RS/CRC 校验失败', 38, True, TXT, anchor='ma')
            text(d, sx0 + sw // 2, by0 + 96, '（未替换原片）', 30, True, RED, anchor='ma')

def progress_band(d, gs, start_bid, n, title, right_note=''):
    text(d, 60, 1042, title, 28, True, TXT)
    if right_note:
        fit_text(d, 2180, 1046, right_note, 1050, size=24, bold=False, fill=SUB, anchor='ra')
    names = ['CUBIC', 'BBR']; cols = [CUB, BBR]
    tile_x0, tile_x1 = 190, 2180
    gap = 4
    tw_ = (tile_x1 - tile_x0 - gap * (n - 1)) / n
    for ri, (g, nm, col) in enumerate(zip(gs, names, cols)):
        ry = 1090 + ri * 31
        d.text((60, ry + 10), nm, font=font(24, True), fill=col, anchor='lm')
        for i in range(n):
            b = start_bid + i
            ok = b in decoded[g]
            xa = tile_x0 + i * (tw_ + gap)
            d.rounded_rectangle([xa, ry, xa + tw_, ry + 20], radius=4, fill=(BBR if ok else RED))
    # count annotation at right end of each row? keep clean

def draw_stage4_lower(d, t):
    gs = ['stage4_cubic', 'stage4_bbr']
    progress_band(d, gs, 135, 50, '50 块同源解码进度（CUBIC 50/50 · BBR 50/50 通过；块 135–184）',
                  '逐块状态色带：绿=通过 · 红=失败')
    text(d, 60, 1168, '满载饱和基线对比（真实 10 s baseline_bulk 实测，无 Flow S 脉冲）', 28, True, TXT)
    # two columns
    for ci, (g, col, nm, tag) in enumerate([('baseline_bulk_cubic', CUB, 'TCP CUBIC', 'CUBIC'), ('baseline_bulk_bbr', BBR, 'TCP BBR', 'BBR')]):
        cx0 = 60 + ci * 1070
        cx1 = cx0 + 1020
        panel(d, cx0, 1216, cx1, 1744, fill=PANEL, outline=BORDER, radius=10)
        bmk = BM['cubic' if tag == 'CUBIC' else 'bbr']
        if tag == 'CUBIC':
            hdr = f"TCP CUBIC｜RTT p50 {bmk['rtt_p50_ms']:.2f} ms · cwnd p50 {bmk['cwnd_p50']:.0f} · 重传 {bmk['retrans_delta']}"
        else:
            hdr = f"TCP BBR｜RTT p50 {bmk['rtt_p50_ms']:.2f} ms · cwnd p50 {bmk['cwnd_p50']:.0f} · 重传 {bmk['retrans_delta']} · 8.6 s ProbeRTT 谷"
        fit_text(d, cx0 + 16, 1226, hdr, cx1 - cx0 - 32, size=26, bold=True, fill=col)
        tr = traces[g]
        xl = (0.0, 10.0)
        # RTT subplot
        d.text((cx0 + 16, 1260), 'tcpi_rtt（ms）', font=font(22), fill=SUB, anchor='la')
        box_r = (cx0 + 84, 1288, cx1 - 18, 1490)
        if tag == 'CUBIC':
            yl = (7.5, 22.0); ytk = [8, 12, 16]
        else:
            yl = (6.0, 14.0); ytk = [6, 8, 10, 12]
        draw_grid(d, box_r, xl, yl, [], ytk, yfmt=lambda v: f'{v:g}', show_xticklabels=False)
        xb, yb = bin_xy(tr['t'], tr['rtt'], xl, 900, 'max')
        draw_poly(d, box_r, xl, yl, xb, yb, col, width=3, clip=True)
        if tag == 'BBR':
            xpr = map_x(8.6, xl, box_r[0], box_r[2])
            dashed_line(d, (xpr, box_r[1]), (xpr, box_r[3]), rgb('#64748B'), width=2, dash=8, gap=6)
            d.text((xpr - 8, box_r[1] + 6), '8.6 s ProbeRTT', font=font(22), fill=SUB, anchor='ra')
        # cwnd subplot
        d.text((cx0 + 16, 1502), 'tcpi_snd_cwnd（MSS，横轴时间 s）', font=font(22), fill=SUB, anchor='la')
        box_c = (cx0 + 84, 1536, cx1 - 18, 1710)
        yc = (0.0, 50.0); ytc = [0, 25]
        xt = [0, 2, 4, 6, 8, 10]
        draw_grid(d, box_c, xl, yc, xt, ytc, yfmt=lambda v: f'{v:g}', show_xticklabels=True)
        xb, yb = bin_xy(tr['t'], tr['cwnd'], xl, 900, 'max')
        draw_poly(d, box_c, xl, yc, xb, yb, col, width=3, clip=True)
        if tag == 'BBR':
            xpr = map_x(8.6, xl, box_c[0], box_c[2])
            d.text((xpr + 8, box_c[3] - 14), 'ProbeRTT 谷', font=font(22), fill=SUB, anchor='lb')

def draw_stage5_lower(d, t):
    if t < 213.0:
        gs = ['stage5_cubic', 'stage5_bbr']
        progress_band(d, gs, 185, 34, '34 块背景干扰解码状态（CUBIC 26/34 · BBR 23/34 通过；块 185–218）',
                      '红=RS/CRC 校验失败（未替换原片）')
        text(d, 60, 1180, '背景干扰量化对比（官方 Stage 5：轻度 3.0 Mbps / 35% 随机背景流；过载 7.0 Mbps / 50% 为补充披露）', 28, True, TXT)
        # table
        hx0, hy0, hx1 = 60, 1232, 2180
        cols = ['干扰条件', '算法', '通过块', 'Raw BER', 'BalAcc', 'Cohen κ', 'SNR (dB)', '重传 Δ', 'ΔRTT (ms)']
        widths = [380, 150, 170, 190, 190, 190, 190, 190, 240]
        scale = (hx1 - hx0) / sum(widths)
        widths = [int(w_ * scale) for w_ in widths]
        rows = []
        s5c = seg_metrics('stage5_cubic'); s5b = seg_metrics('stage5_bbr')
        H_ = M.get('supplementary_overload_interference', {})
        hc = H_.get('stage5_cubic_heavy', {}); hb = H_.get('stage5_bbr_heavy', {})
        rows.append(['轻度 3.0 Mbps / 35%', 'CUBIC', '26/34', f"{s5c['ber']:.4f}", f"{s5c['bal']:.4f}", f"{s5c['kap']:+.3f}", f"{s5c['snr']:.1f}", f"{s5c['retr']}", f"{s5c['drtt']:+.2f}"])
        rows.append(['轻度 3.0 Mbps / 35%', 'BBR', '23/34', f"{s5b['ber']:.4f}", f"{s5b['bal']:.4f}", f"{s5b['kap']:+.3f}", f"{s5b['snr']:.1f}", f"{s5b['retr']}", f"{s5b['drtt']:+.2f}"])
        rows.append(['过载 7.0 Mbps / 50%', 'CUBIC', '0/34', f"{hc.get('raw_ber', 0):.4f}", f"{hc.get('bal_acc', 0):.4f}", f"{hc.get('kappa', 0):+.3f}", '—', f"{hc.get('retrans_delta', 0)}", '—'])
        rows.append(['过载 7.0 Mbps / 50%', 'BBR', '0/34', f"{hb.get('raw_ber', 0):.4f}", f"{hb.get('bal_acc', 0):.4f}", f"{hb.get('kappa', 0):+.3f}", '—', f"{hb.get('retrans_delta', 0)}", '—'])
        rw = 74
        # header
        x = hx0
        d.rounded_rectangle([hx0, hy0, hx1, hy0 + 54], radius=6, fill=rgb('#18202C'))
        for cn, wd in zip(cols, widths):
            d.text((x + wd // 2, hy0 + 27), cn, font=font(24, True), fill=TXT, anchor='mm')
            x += wd
        for ri, row in enumerate(rows):
            ry = hy0 + 58 + ri * rw
            if ri % 2 == 1:
                d.rectangle([hx0, ry, hx1, ry + rw - 4], fill=rgb('#0F141C'))
            d.line([(hx0, ry + rw - 4), (hx1, ry + rw - 4)], fill=BORDER, width=1)
            x = hx0
            for ci, (cv, wd) in enumerate(zip(row, widths)):
                colr = TXT
                if ci == 1: colr = CUB if cv == 'CUBIC' else BBR
                fit_text(d, x + wd // 2, ry + (rw - 4) // 2, cv, wd - 12, size=26, bold=(ci <= 1), fill=colr, anchor='mm')
                x += wd
        text(d, 60, 1692, '注：Raw BER 为 RS 解码前盲 Viterbi 解调比特错误率；过载条件 SNR/ΔRTT 未纳入对比表；失败块均记为 FAIL，未用原片替换。', 22, False, SUB)
        return
    # summary table (t >= 213)
    text(d, 60, 1040, '全片实测核心参数汇总（0:00–3:39.0，219 块零缺口、零原片替补）', 30, True, TXT)
    s1 = seg_metrics('stage1_cubic'); s3 = seg_metrics('stage3_bbr'); s4c = seg_metrics('stage4_cubic'); s4b = seg_metrics('stage4_bbr')
    s5c = seg_metrics('stage5_cubic'); s5b = seg_metrics('stage5_bbr')
    sc_c = seg_metrics('silent_control_cubic'); sc_b = seg_metrics('silent_control_bbr')
    bc = BM['cubic']; bb_ = BM['bbr']
    rows = [
        ('拓扑与环境', 'Linux 6.18 4-netns 隔离共享瓶颈链路；单向传播延迟 3 ms（往返 6 ms）+ 令牌桶 25 Mbps / 48 KB；接收端 Linux TCP 8 Mbps（用户态 pacing，1 ms TCP_INFO 采样）'),
        ('发端调制 / 时隙', 'Flow S：UDP 32 Mbps × 40% 占空比；时隙 10 ms（100 baud）；bit=1 前 4 ms 突发，bit=0 静默；每块尾 4 个静默保护槽'),
        ('编码与校验', '36×27 @ 6 fps，219 个 1 s 独立块（每块 6 帧）；32-bit 前导 + RS(11,5) 头 + 变长 RS 载荷（约 20%）+ CRC16；流 248,056 bit（含保护 248,932 bit）'),
        ('阶段 1｜CUBIC（0:00–0:58，58 块）', f"58/58 通过；Raw BER {s1['ber']:.4f}；BalAcc {s1['bal']:.4f}；Cohen κ {s1['kap']:+.3f}；SNR {s1['snr']:.1f} dB；ΔRTT {s1['drtt']:+.2f} ms；重传 {s1['retr']}"),
        ('阶段 2｜停发对照（0:58–1:12，14 s）', f"Flow S = 0 B；盲解调 CUBIC BalAcc {sc_c['bal']*100:.1f}% / κ {sc_c['kap']:+.3f}，BBR BalAcc {sc_b['bal']*100:.1f}% / κ {sc_b['kap']:+.3f}；RS/CRC 失败，未用原片替换"),
        ('阶段 3｜BBR（1:12–2:15，63 块）', f"63/63 通过；Raw BER {s3['ber']:.4f}；BalAcc {s3['bal']:.4f}；Cohen κ {s3['kap']:+.3f}；SNR {s3['snr']:.1f} dB；ΔRTT {s3['drtt']:+.2f} ms；重传 {s3['retr']}"),
        ('阶段 4｜同源并行（2:15–3:05，50 块×2）', f"CUBIC 50/50 · BER {s4c['ber']:.4f} · κ {s4c['kap']:+.3f} · SNR {s4c['snr']:.1f} dB · 重传 {s4c['retr']}；BBR 50/50 · BER {s4b['ber']:.4f} · κ {s4b['kap']:+.3f} · SNR {s4b['snr']:.1f} dB · 重传 {s4b['retr']}"),
        ('阶段 5｜干扰对比（3:05–3:39，34 块×2）', f"轻度 3.0 Mbps/35%：CUBIC 26/34 · BER {s5c['ber']:.4f} · κ {s5c['kap']:+.3f}；BBR 23/34 · BER {s5b['ber']:.4f} · κ {s5b['kap']:+.3f}（过载 7.0 Mbps/50% 均 0/34）"),
        ('满载饱和基线 / 隔离核验', f"CUBIC RTT p50 {bc['rtt_p50_ms']:.2f} ms / cwnd {bc['cwnd_p50']:.0f} / 重传 {bc['retrans_delta']}；BBR RTT p50 {bb_['rtt_p50_ms']:.2f} ms / cwnd {bb_['cwnd_p50']:.0f} / 重传 {bb_['retrans_delta']}；iptables FORWARD DROP 0 包 / 0 字节（经路由 19M 包）"),
        ('采集时长与加速倍率', '唯一成片实采 38.4 min ≈ 10.5× 实时（含双算法对照 53.6 min）；五段时隙传输合计 53.3 min；4K 30 fps 共 6570 帧（精确 219.00 s）'),
    ]
    tx0, ty0, tx1 = 60, 1092, 2180
    labw = 470
    rh = 63
    for i, (lab, val) in enumerate(rows):
        ry = ty0 + i * rh
        if i % 2 == 1:
            d.rectangle([tx0, ry, tx1, ry + rh - 2], fill=rgb('#0F141C'))
        d.line([(tx0, ry + rh - 2), (tx1, ry + rh - 2)], fill=BORDER, width=1)
        fit_text(d, tx0 + 14, ry + rh // 2 - 2, lab, labw - 24, size=24, bold=True, fill=TXT, anchor='lm')
        d.line([(tx0 + labw, ry + 6), (tx0 + labw, ry + rh - 8)], fill=BORDER, width=1)
        avail = tx1 - tx0 - labw - 30
        fsz = 24
        lines = wrap_lines(d, val, avail, size=fsz, bold=False)
        if i == 7 and len(lines) > 1:
            fsz = 22; lines = wrap_lines(d, val, avail, size=fsz, bold=False)
        if len(lines) > 2:
            fsz = 22; lines = wrap_lines(d, val, avail, size=fsz, bold=False)
        lh = 28 if len(lines) <= 2 else 25
        ystart = ry + rh // 2 - (len(lines) * lh) // 2 - 2
        for li, ln in enumerate(lines[:3]):
            d.text((tx0 + labw + 16, ystart + li * lh), ln, font=font(fsz), fill=TXT, anchor='la')

# ---------------- main render ----------------
def render_t(t, out_png=None):
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    stage = stage_of(t)
    groups = stage_groups(stage)
    # film block mapping
    bid = None; k = 0; u = 0.0
    if stage == 'stage1':
        bid = int(math.floor(t)); u = t - bid
        k = min(5, int(u * 6))
    elif stage == 'stage3':
        bid = 72 + int(math.floor(t - 72)); u = (t - 72) - (bid - 72)
        k = min(5, int(u * 6))
    elif stage == 'stage4':
        bid = 135 + int(math.floor(t - 135)); u = (t - 135) - (bid - 135)
        k = min(5, int(u * 6))
    elif stage == 'stage5':
        bid = 185 + int(math.floor(t - 185)); u = (t - 185) - (bid - 185)
        k = min(5, int(u * 6))
    # physical pointer / scope window
    if stage == 'stage2':
        phys_t = t - 58.0
        win = (phys_t - 0.50, phys_t + 1.00)
        pointer = phys_t
        active = 'SILENT'
        delta_ms = 0.0
    else:
        g_ref = groups[0]
        ent = BLK[g_ref][bid]
        P0 = ent['slot_start'] * 0.01
        P1 = (ent['slot_start'] + ent['n_stream_bits'] + 4) * 0.01
        phys_t = P0 + u * (P1 - P0)
        win = (phys_t - 0.50, phys_t + 1.00); pointer = phys_t
        tr = traces[g_ref]
        si = int(round(phys_t * 100))
        if 0 <= si < len(slot_pred[g_ref]):
            b = int(slot_pred[g_ref][si])
            dur = float(tr['s_dur'][si]) / 1000.0 if si < len(tr['s_dur']) else 0.004
            active = 'ON' if (b == 1 and (phys_t - si * 0.01) <= max(dur, 0.004)) else ('ON' if b == 1 and stage == 'stage4' else 'OFF')
            if b == 1 and stage == 'stage5': active = 'ON' if (phys_t - si * 0.01) <= max(dur, 0.004) else 'OFF'
        else:
            active = 'OFF'
        delta_ms = seg_metrics(g_ref)['drtt']
    draw_top(d, img, t, stage)
    if stage == 'stage1':
        draw_stage_13(img, d, t, 'stage1', bid, k)
    elif stage == 'stage3':
        draw_stage_13(img, d, t, 'stage3', bid, k)
    elif stage == 'stage2':
        draw_stage2(img, d, t)
    else:
        draw_stage45_duo(img, d, t, stage, bid, k)
        if stage == 'stage4':
            draw_stage4_lower(d, t)
        else:
            draw_stage5_lower(d, t)
    draw_original(img, d, t)
    draw_topology(d, t, stage, groups, phys_t, active=active, delta_ms=delta_ms)
    draw_metrics(d, stage, groups, delta_ms)
    draw_rails(img, d, t, stage, groups, win, pointer, phys_t, active, delta_ms)
    if out_png:
        img.save(out_png, 'PNG', optimize=False)
    return img

def render_full(args):
    """Render all 6570 frames @30 fps, piping raw RGB24 into ffmpeg (no intermediate PNGs)."""
    import subprocess, multiprocessing as mp
    width, height, fps, nf = W, H, FPS, 6570
    OUT = os.path.join(BASE, 'out')
    os.makedirs(OUT, exist_ok=True)
    mp4 = args.mp4 or os.path.join(OUT, 'badapple_tcp_congestion_wave_4k.mp4')
    audio = args.audio or os.path.join(BASE, 'assets', 'audio.m4a')
    log_path = os.path.join(OUT, 'render_full.log')
    fflog_path = os.path.join(OUT, 'ffmpeg.log')

    def log(msg):
        line = f'[{time.time():.2f}] {msg}'
        print(line, flush=True)
        with open(log_path, 'a') as f:
            f.write(line + '\n')

    cmd = [
        'ffmpeg', '-y', '-hide_banner',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(fps), '-i', '-',
        '-i', audio,
        '-map', '0:v:0', '-map', '1:a:0',
        '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
        '-c:v', 'libx264', '-preset', 'fast', '-profile:v', 'high', '-level:v', '5.1', '-pix_fmt', 'yuv420p',
        '-b:v', '21M', '-maxrate', '24M', '-bufsize', '40M', '-g', '60', '-bf', '2',
        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv',
        '-r', str(fps), '-frames:v', str(nf),
        '-af', 'aresample=48000,alimiter=limit=0.95',
        '-c:a', 'aac', '-b:a', '256k', '-ar', '48000', '-ac', '2',
        '-t', '219.0', '-movflags', '+faststart', mp4,
    ]
    log('CMD ' + ' '.join(cmd))
    fflog = open(fflog_path, 'w')
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=fflog, stderr=subprocess.STDOUT)
    ctx = mp.get_context('fork')
    t0 = time.time()
    n = 0
    log(f'RENDER_START workers={args.workers} frames={nf}')
    try:
        with ctx.Pool(args.workers) as pool:
            for raw in pool.imap(_render_worker, range(nf), chunksize=1):
                p.stdin.write(raw)
                n += 1
                if n % 90 == 0 or n == nf:
                    el = time.time() - t0
                    log(f'FRAME {n}/{nf} render_fps={n / el:.2f} elapsed={el:.1f}s')
                if n == nf:
                    break
        p.stdin.close()
    except Exception as e:
        log(f'PIPE_ERROR {e!r}')
        try:
            p.stdin.close()
        except Exception:
            pass
    rc = p.wait()
    fflog.close()
    log(f'RENDER_DONE rc={rc} frames={n} wall={time.time() - t0:.1f}s mp4={mp4}')


def _render_worker(i):
    return render_t(i / FPS).tobytes()


def make_contact(args):
    """Extract 16 frames from the 4K master and compose a 4x4 contact sheet (3840x2160)."""
    import subprocess, tempfile
    mp4 = args.mp4 or os.path.join(BASE, 'out', 'badapple_tcp_congestion_wave_4k.mp4')
    out = args.contact_out or os.path.join(BASE, 'out', 'master_4k_contact_sheet.png')
    TW, TH = 960, 540
    frame_idx = [45, 300, 900, 1560, 1860, 2100, 2340, 3150, 4200, 4800, 5460, 5700, 6000, 6255, 6480, 6555]

    def stage_label(t):
        if t < 58: return '阶段 1｜CUBIC'
        if t < 72: return '阶段 2｜停发对照'
        if t < 135: return '阶段 3｜BBR'
        if t < 185: return '阶段 4｜同源并行'
        return '阶段 5｜干扰对比与汇总'

    tmp = tempfile.mkdtemp(prefix='m3c_')
    sheet = Image.new('RGB', (TW * 4, TH * 4), BG)
    d = ImageDraw.Draw(sheet)
    f = font(24, bold=True)
    for k, fi in enumerate(frame_idx):
        t = fi / 30.0
        pth = f'{tmp}/f{k:02d}.png'
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', f'{t:.4f}', '-i', mp4,
                        '-frames:v', '1', '-vf', f'scale={TW}:{TH}:flags=lanczos', pth], check=True)
        im = Image.open(pth).convert('RGB')
        r, c = divmod(k, 4)
        sheet.paste(im, (c * TW, r * TH))
        lab = f'{int(t // 60):02d}:{t % 60:04.1f} · {stage_label(t)}'
        tw_ = d.textlength(lab, font=f)
        d.rectangle([c * TW + 10, r * TH + TH - 44, c * TW + 26 + tw_, r * TH + TH - 8], fill=BG)
        d.text((c * TW + 17, r * TH + TH - 41), lab, font=f, fill=TXT)
        d.rectangle([c * TW, r * TH, c * TW + TW - 1, r * TH + TH - 1], outline=BORDER, width=2)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    sheet.save(out, 'PNG')
    print('saved', out, sheet.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workdir', default=None, help='run directory (contains m2full/, m3_cache/, assets/, m2_v3_*.json/npy)')
    ap.add_argument('--t', type=float, default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--previews', action='store_true', help='render 7 preview frames')
    ap.add_argument('--full', action='store_true', help='render the full 6570-frame 4K master through ffmpeg')
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--audio', default=None)
    ap.add_argument('--mp4', default=None)
    ap.add_argument('--contact', action='store_true', help='build the 4x4 contact sheet from the master')
    ap.add_argument('--contact-out', default=None)
    a = ap.parse_args()
    if a.full:
        render_full(a)
    elif a.contact:
        make_contact(a)
    elif a.previews:
        outdir = os.path.join(BASE, 'm3_previews')
        os.makedirs(outdir, exist_ok=True)
        items = [(1.5, '01_open_0001s.png'), (30.0, '02_stage1_cubic_0030s.png'), (65.0, '03_stage2_null_0105s.png'),
                 (105.0, '04_stage3_bbr_0145s.png'), (160.0, '05_stage4_compare_0240s.png'),
                 (208.5, '06_stage5_interf_0328s.png'), (216.0, '07_summary_0336s.png')]
        for t, fn in items:
            t0 = time.time()
            render_t(t, os.path.join(outdir, fn))
            print('saved', fn, 't=%.1f' % t, '%.2fs' % (time.time() - t0), flush=True)
    else:
        t0 = time.time()
        t = 0.0 if a.t is None else a.t
        out = a.out or os.path.join(BASE, 'm3_previews', f'frame_{t:06.2f}.png')
        render_t(t, out)
        print('saved', out, '%.2fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
