#!/usr/bin/env python3
"""Reproduce the full single-link acquisition (topology + baselines + silent controls + stages 1/3/4/5).

Requires root (ip netns / tc / iptables) and the bitstream files produced by codec.py in --workdir:
  m2_v3_streams.json, m2_v3_ref_frames.npy

Outputs <workdir>/m2full/<label>/{r.csv.gz,s.csv.gz,r_meta.json,s_meta.json,plan.json,run_summary.json,...}
and <workdir>/m2full/topology_{start,end}.txt.

Typical use:
  sudo python3 run_experiment.py --workdir ./run --only baseline,silent,stage1,stage3,stage4,stage5
  sudo python3 run_experiment.py --workdir ./run --only heavy      # optional overload reference
"""
import os, sys, time, json, subprocess, signal, argparse, shutil, gzip

HERE = os.path.dirname(os.path.abspath(__file__))
import codec as C

PY = sys.executable or 'python3'


def ns_exec(ns, cmd):
    return ['ip', 'netns', 'exec', ns] + cmd


def wait_file(path, timeout=10.0, poll=0.005):
    t0 = time.monotonic()
    while not os.path.exists(path):
        if time.monotonic() - t0 > timeout:
            raise TimeoutError(f'wait_file {path} timeout')
        time.sleep(poll)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def gzip_and_remove(path):
    if not os.path.exists(path):
        return
    with open(path, 'rb') as fi, gzip.open(path + '.gz', 'wb', compresslevel=6) as fo:
        shutil.copyfileobj(fi, fo)
    os.remove(path)


def run_one(spec, base, log=print):
    t0_wall = time.time()
    label = spec['label']
    outdir = spec.get('outdir') or os.path.join(base, label)
    os.makedirs(outdir, exist_ok=True)
    for fn in ['sink_ready', 'r_meta_start', 's_ready', 'start', 'stop', 'sink.log', 'r.log', 's.log', 'i.log']:
        p = os.path.join(outdir, fn)
        if os.path.exists(p):
            os.remove(p)
    r_out = os.path.join(outdir, 'r.csv'); r_meta = os.path.join(outdir, 'r_meta.json')
    s_out = os.path.join(outdir, 's.csv'); s_meta = os.path.join(outdir, 's_meta.json')
    sink_ready = os.path.join(outdir, 'sink_ready')
    r_start_file = os.path.join(outdir, 'r_meta_start')
    stop_file = os.path.join(outdir, 'stop')
    start_file = os.path.join(outdir, 'start')

    bits = spec['bits']
    bits_file = os.path.join(outdir, 'bits.txt')
    with open(bits_file, 'w') as f:
        f.write(bits)
    nbits = len(bits)
    T = float(spec['slot_ms'])
    silent = bool(spec.get('silent', False))
    slot_total_s = nbits * T / 1000.0
    warmup_s = float(spec.get('warmup_s', 1.5))
    tail_s = float(spec.get('tail_s', 0.8))
    rec_dur = warmup_s + slot_total_s + tail_s + 8.0  # fallback timeout

    logs = {}
    procs = []

    def spawn(name, cmd, outlog):
        lf = open(outlog, 'w')
        logs[name] = lf
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        procs.append(p)
        return p

    # 1) sink
    sink_log = os.path.join(outdir, 'sink.log')
    sink_p = spawn('sink', ns_exec('ns_sink', [PY, os.path.join(HERE, 'sink.py'), '--ready-file', sink_ready]), sink_log)
    wait_file(sink_ready, 8.0)
    time.sleep(0.05)

    # 2) Flow R receiver
    r_log = os.path.join(outdir, 'r.log')
    r_cmd = [PY, os.path.join(HERE, 'receiver.py'), '--host', '10.77.3.2', '--port', '51001',
             '--cc', spec.get('cc', 'cubic'), '--mode', spec.get('mode', 'paced'),
             '--rate-mbps', str(spec.get('rate_mbps', 8.0)), '--chunk', str(spec.get('chunk', 512)),
             '--sample-ms', str(spec.get('sample_ms', 1.0)),
             '--max-pacing-mbps', str(spec.get('max_pacing_mbps', 8.0)),
             '--duration', str(rec_dur), '--out', r_out, '--meta', r_meta, '--stop-file', stop_file]
    r_p = spawn('receiver', ns_exec('ns_receiver', r_cmd), r_log)
    try:
        wait_file(r_start_file, 8.0, poll=0.01)
    except Exception as e:
        for lfn in logs.values():
            lfn.flush()
        raise RuntimeError(f'receiver start failed: {e}') from e
    time.sleep(warmup_s)

    # 3) optional independent background interference flow
    intf_p = None
    if spec.get('interference'):
        intf = spec['interference']
        i_log = os.path.join(outdir, 'i.log')
        i_out = os.path.join(outdir, 'intf.csv')
        i_cmd = [PY, os.path.join(HERE, 'interf.py'), '--host', '10.77.3.2', '--port', '51003',
                 '--mean-mbps', str(intf.get('mean_mbps', 3.0)),
                 '--on-prob', str(intf.get('on_prob', 0.5)),
                 '--burst-mbps', str(intf.get('burst_mbps', 7.0)),
                 '--duration', str(slot_total_s + 0.3), '--out', i_out]
        intf_p = spawn('interf', ns_exec('ns_sender', i_cmd), i_log)
        time.sleep(0.08)

    # 4) Flow S pulse sender: start file triggers slot 0 at +50 ms
    s_log = os.path.join(outdir, 's.log')
    s_cmd = [PY, os.path.join(HERE, 'pulse_sender.py'), '--host', '10.77.3.2', '--port', '51002',
             '--slot-ms', str(T), '--duty', str(spec.get('duty', 0.40)),
             '--rate-mbps', str(spec.get('s_rate_mbps', 32.0)),
             '--payload', str(spec.get('payload', 1440)),
             '--bits-file', bits_file, '--spin-ms', str(spec.get('spin_ms', 1.0)),
             '--ready-file', os.path.join(outdir, 's_ready'), '--start-file', start_file,
             '--out', s_out, '--meta', s_meta]
    if silent:
        s_cmd.append('--silent')
    s_p = spawn('sender', ns_exec('ns_sender', s_cmd), s_log)
    wait_file(os.path.join(outdir, 's_ready'), 5.0)
    open(start_file, 'w').write(repr(time.time()))
    s_deadline = time.monotonic() + slot_total_s + 6.0
    while s_p.poll() is None and time.monotonic() < s_deadline:
        time.sleep(0.02)
    if s_p.poll() is None:
        s_p.kill()
    time.sleep(tail_s)
    # stop receiver
    open(stop_file, 'w').write(repr(time.time()))
    r_deadline = time.monotonic() + 8.0
    while r_p.poll() is None and time.monotonic() < r_deadline:
        time.sleep(0.02)
    if r_p.poll() is None:
        r_p.send_signal(signal.SIGTERM); time.sleep(0.3)
        if r_p.poll() is None:
            r_p.kill()
    if intf_p is not None and intf_p.poll() is None:
        try:
            intf_p.wait(timeout=3.0)
        except Exception:
            intf_p.kill()
    sink_p.send_signal(signal.SIGTERM)
    try:
        sink_p.wait(timeout=3.0)
    except Exception:
        sink_p.kill()
    for lf in logs.values():
        lf.close()

    rmeta = read_json(r_meta) if os.path.exists(r_meta) else {}
    smeta = read_json(s_meta) if os.path.exists(s_meta) else {}
    out = dict(label=label, spec={k: v for k, v in spec.items() if k != 'bits'}, nbits=nbits,
               slot_ms=T, slot_total_s=slot_total_s, actual_dur=rmeta.get('actual_dur'),
               samples=rmeta.get('samples'), rate_mbps=rmeta.get('rate_mbps'),
               cc=rmeta.get('cc'), silent=silent, t_slot0_wall=smeta.get('t_slot0_wall'),
               t_start_wall=rmeta.get('t_start_wall'), outdir=outdir,
               receiver_rc=r_p.returncode, sender_rc=s_p.returncode,
               interference=bool(spec.get('interference')))
    with open(os.path.join(outdir, 'run_summary.json'), 'w') as f:
        json.dump(out, f, indent=2)
    gzip_and_remove(r_out)
    gzip_and_remove(s_out)
    log(f'RUN_DONE {label} wall={time.time() - t0_wall:.1f}s samples={out.get("samples")} '
        f'rc_r={out["receiver_rc"]} rc_s={out["sender_rc"]}')
    return out


def prbs(n, seed=0xC0FFEE):
    x = seed & 0xffffffff; out = []
    for _ in range(n):
        x ^= (x << 13) & 0xffffffff; x ^= (x >> 17); x ^= (x << 5) & 0xffffffff
        out.append(x & 1)
    return ''.join(map(str, out))


def make_group_plan(label, bids, outdir, streams):
    ss = 0; bits = ''; entries = []
    for b in bids:
        st = streams[b]
        entries.append(dict(block_id=int(b), slot_start=int(ss), n_stream_bits=int(len(st))))
        bits += st + '0' * C.GUARD_BITS
        ss += len(st) + C.GUARD_BITS
    plan = dict(label=label, slot_ms=10.0, guard_bits=C.GUARD_BITS, total_slots=int(ss),
                n_blocks=len(bids),
                total_stream_bits=int(sum(len(streams[b]) for b in bids)),
                total_slots_with_guard=int(ss), block_ids=[int(b) for b in bids],
                blocks=entries, bits=bits)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, 'plan.json'), 'w') as f:
        json.dump({k: v for k, v in plan.items() if k != 'bits'}, f, indent=2)
    return plan, bits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workdir', default='./run', help='directory containing m2_v3_streams.json')
    ap.add_argument('--netns-script', default=os.path.join(HERE, 'netns_setup.sh'))
    ap.add_argument('--netns-args', default='48 3 25 16', help='limit_kb delay_ms rate_mbit burst_kbit')
    ap.add_argument('--only', default='baseline,silent,stage1,stage3,stage4,stage5',
                    help='comma list of: baseline,silent,stage1,stage3,stage4,stage5,heavy')
    ap.add_argument('--no-netns', action='store_true', help='reuse an already configured topology')
    ap.add_argument('--keep-netns', action='store_true', help='do not run netns down at the end')
    a = ap.parse_args()
    workdir = os.path.abspath(a.workdir)
    base = os.path.join(workdir, 'm2full')
    os.makedirs(base, exist_ok=True)
    S = json.load(open(os.path.join(workdir, 'm2_v3_streams.json')))
    streams = S['streams']
    only = set(x.strip() for x in a.only.split(',') if x.strip())

    def log(msg):
        line = f'[{time.time():.3f}] {msg}'
        print(line, flush=True)
        with open(os.path.join(base, 'progress.log'), 'a') as f:
            f.write(line + '\n')

    if not a.no_netns:
        subprocess.run(['bash', a.netns_script, 'down'], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(['bash', a.netns_script, 'up'] + a.netns_args.split(), check=True)
    with open(os.path.join(base, 'topology_start.txt'), 'w') as f:
        subprocess.run(['bash', a.netns_script, 'status'], check=True, stdout=f)

    specs = []
    if 'baseline' in only:
        for cc in ['cubic', 'bbr']:
            lab = f'baseline_bulk_{cc}'
            specs.append(dict(label=lab, outdir=f'{base}/{lab}', bits='0' * 1000, slot_ms=10, cc=cc,
                              mode='bulk', rate_mbps=8.0, chunk=1460, sample_ms=1.0, max_pacing_mbps=0.0,
                              duty=0.40, s_rate_mbps=32.0, silent=True, warmup_s=1.5, tail_s=0.8))
    if 'silent' in only:
        for cc in ['cubic', 'bbr']:
            lab = f'silent_control_{cc}'
            specs.append(dict(label=lab, outdir=f'{base}/{lab}', bits=prbs(1400), slot_ms=10, cc=cc,
                              mode='paced', rate_mbps=8.0, chunk=512, sample_ms=1.0, max_pacing_mbps=8.0,
                              duty=0.40, s_rate_mbps=32.0, silent=True, warmup_s=1.5, tail_s=0.8))
    groups = []
    if 'stage1' in only:
        groups.append(('stage1_cubic', list(range(0, 58)), 'cubic', None))
    if 'stage3' in only:
        groups.append(('stage3_bbr', list(range(72, 135)), 'bbr', None))
    if 'stage4' in only:
        groups.append(('stage4_cubic', list(range(135, 185)), 'cubic', None))
        groups.append(('stage4_bbr', list(range(135, 185)), 'bbr', None))
    if 'stage5' in only:
        light = dict(mean_mbps=1.05, on_prob=0.35, burst_mbps=3.0)
        groups.append(('stage5_cubic', list(range(185, 219)), 'cubic', light))
        groups.append(('stage5_bbr', list(range(185, 219)), 'bbr', light))
    if 'heavy' in only:
        heavy = dict(mean_mbps=3.5, on_prob=0.50, burst_mbps=7.0)
        groups.append(('stage5_cubic_heavy_b7p5', list(range(185, 219)), 'cubic', heavy))
        groups.append(('stage5_bbr_heavy_b7p5', list(range(185, 219)), 'bbr', heavy))
    for label, bids, cc, intf in groups:
        outdir = f'{base}/{label}'
        plan, bits = make_group_plan(label, bids, outdir, streams)
        log(f'GROUP {label}: {len(bids)} blocks, {len(bits)} slots = {len(bits) * 0.01:.1f}s')
        specs.append(dict(label=label, outdir=outdir, bits=bits, slot_ms=10, cc=cc, mode='paced',
                          rate_mbps=8.0, chunk=512, sample_ms=1.0, max_pacing_mbps=8.0,
                          duty=0.40, s_rate_mbps=32.0, silent=False, warmup_s=1.5, tail_s=0.8,
                          interference=intf))

    for sp in specs:
        log(f'RUN_START {sp["label"]} mode={sp["mode"]} cc={sp["cc"]} slots={len(sp["bits"])} '
            f'dur={len(sp["bits"]) * sp["slot_ms"] / 1000:.1f}s')
        run_one(sp, base, log)

    with open(os.path.join(base, 'topology_end.txt'), 'w') as f:
        subprocess.run(['bash', a.netns_script, 'status'], check=True, stdout=f)
    if not a.no_netns and not a.keep_netns:
        subprocess.run(['bash', a.netns_script, 'down'], check=True)
    log('=== RUN COMPLETE ===')
    with open(os.path.join(base, 'DONE'), 'w') as f:
        f.write(str(time.time()))


if __name__ == '__main__':
    main()
