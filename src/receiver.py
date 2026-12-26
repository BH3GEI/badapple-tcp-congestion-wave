#!/usr/bin/env python3
"""Flow R receiver: one continuous TCP connection to the sink, explicit TCP_CONGESTION
(cubic or bbr), user-space paced or bulk sending, and high-rate getsockopt(TCP_INFO) sampling
(1 ms nominal). Writes one CSV row per sample (t_wall, rtt_us, min_rtt_us, snd_cwnd,
pacing_rate, total_retrans, ...) and a JSON metadata file."""
import socket, struct, threading, time, sys, os, json, argparse, csv

TCP_INFO = 11
TCP_CONGESTION = 13


def parse_tcp_info(b):
    d = {}
    if len(b) < 104:
        return d
    (rto, ato, snd_mss, rcv_mss, unacked, sacked, lost, retrans) = struct.unpack_from('<8I', b, 8)
    d.update(rto=rto, snd_mss=snd_mss, unacked=unacked, sacked=sacked, lost=lost, retrans=retrans)
    (rcv_ssthresh, rtt, rttvar, snd_ssthresh, snd_cwnd) = struct.unpack_from('<5I', b, 64)
    d.update(rcv_ssthresh=rcv_ssthresh, rtt=rtt, rttvar=rttvar, snd_ssthresh=snd_ssthresh, snd_cwnd=snd_cwnd)
    (advmss, reordering, rcv_rtt, rcv_space, total_retrans) = struct.unpack_from('<5I', b, 84)
    d.update(rcv_rtt=rcv_rtt, total_retrans=total_retrans)
    if len(b) >= 160:
        pacing_rate, max_pacing_rate, bytes_acked, bytes_received = struct.unpack_from('<4Q', b, 104)
        segs_out, segs_in, notsent_bytes, min_rtt, data_segs_in, data_segs_out, delivery_rate = struct.unpack_from('<6IQ', b, 136)
        d.update(pacing_rate=pacing_rate, max_pacing_rate=max_pacing_rate, bytes_acked=bytes_acked,
                 bytes_received=bytes_received, segs_out=segs_out, segs_in=segs_in,
                 notsent_bytes=notsent_bytes, min_rtt=min_rtt, delivery_rate=delivery_rate)
    if len(b) >= 208:
        busy_time, rwnd_limited, sndbuf_limited, delivered, delivered_ce = struct.unpack_from('<3QII', b, 168)
        bytes_sent, bytes_retrans = struct.unpack_from('<2Q', b, 200)
        d.update(busy_time=busy_time, delivered=delivered, bytes_sent=bytes_sent, bytes_retrans=bytes_retrans)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='10.77.3.2', help='sink address')
    ap.add_argument('--port', type=int, default=51001)
    ap.add_argument('--cc', default='cubic', choices=['cubic', 'bbr'])
    ap.add_argument('--duration', type=float, default=10.0)
    ap.add_argument('--mode', default='paced', choices=['paced', 'bulk'])
    ap.add_argument('--rate-mbps', type=float, default=8.0, help='paced send rate (mode=paced)')
    ap.add_argument('--sample-ms', type=float, default=1.0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--meta', default='')
    ap.add_argument('--delay', type=float, default=0.0, help='seconds to wait before starting send/sampling')
    ap.add_argument('--chunk', type=int, default=1460)
    ap.add_argument('--stop-file', default='', help='stop sampling when this file exists')
    ap.add_argument('--max-pacing-mbps', type=float, default=0.0,
                    help='if >0, set SO_MAX_PACING_RATE (Linux 109) in bytes/s')
    args = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 20)
    if args.max_pacing_mbps > 0:
        try:
            sock.setsockopt(socket.SOL_SOCKET, 109, int(args.max_pacing_mbps * 1e6 / 8))
        except Exception as e:
            print(f'WARN SO_MAX_PACING_RATE failed: {e}', flush=True)
    sock.connect((args.host, args.port))
    wanted = args.cc.encode()
    sock.setsockopt(socket.IPPROTO_TCP, TCP_CONGESTION, wanted)
    got = sock.getsockopt(socket.IPPROTO_TCP, TCP_CONGESTION, 16).split(b'\0')[0].decode()
    if got != args.cc:
        print(f'ERROR congestion set failed: wanted={args.cc} got={got}', flush=True)
        sys.exit(2)
    if args.delay > 0:
        time.sleep(args.delay)

    stop = threading.Event()
    lock = threading.Lock()
    sent = [0]

    def sender():
        payload = b'R' * args.chunk
        if args.mode == 'bulk':
            while not stop.is_set():
                try:
                    n = sock.send(payload)
                except Exception:
                    break
                with lock:
                    sent[0] += n
        else:
            target_bps = args.rate_mbps * 1e6 / 8.0
            t0 = time.monotonic()
            acc = 0
            while not stop.is_set():
                try:
                    n = sock.send(payload)
                except Exception:
                    break
                acc += n
                with lock:
                    sent[0] += n
                due = t0 + acc / target_bps
                d = due - time.monotonic()
                if d > 0:
                    time.sleep(d)

    th = threading.Thread(target=sender, daemon=True)
    th.start()
    t_start = time.time()
    try:
        open(args.meta.replace('.json', '_start'), 'w').write(repr(t_start))
    except Exception:
        pass
    m_start = time.monotonic_ns()
    f = open(args.out, 'w', newline='')
    w = csv.writer(f)
    cols = ['t_mono_s', 't_wall', 'rtt_us', 'rttvar_us', 'min_rtt_us', 'snd_cwnd', 'snd_ssthresh',
            'pacing_rate', 'delivery_rate', 'total_retrans', 'lost', 'unacked', 'bytes_sent',
            'bytes_acked', 'notsent', 'segs_out', 'segs_in']
    w.writerow(cols)
    buf = []
    interval = args.sample_ms / 1000.0
    next_t = time.monotonic()
    nsamp = 0
    end_t = t_start + args.duration
    while True:
        now_wall = time.time()
        if now_wall >= end_t or stop.is_set() or (args.stop_file and os.path.exists(args.stop_file)):
            break
        now_m = time.monotonic()
        if now_m < next_t:
            d = next_t - now_m
            if d > 0.0002:
                time.sleep(d - 0.0001)
        next_t += interval
        if next_t < now_m - 0.05:
            next_t = now_m + interval
        try:
            raw = sock.getsockopt(socket.IPPROTO_TCP, TCP_INFO, 240)
        except Exception:
            break
        d = parse_tcp_info(raw)
        t_mono = (time.monotonic_ns() - m_start) / 1e9
        buf.append([f'{t_mono:.6f}', f'{now_wall:.6f}', d.get('rtt', 0), d.get('rttvar', 0), d.get('min_rtt', 0),
                    d.get('snd_cwnd', 0), d.get('snd_ssthresh', 0), d.get('pacing_rate', 0),
                    d.get('delivery_rate', 0), d.get('total_retrans', 0), d.get('lost', 0),
                    d.get('unacked', 0), d.get('bytes_sent', 0), d.get('bytes_acked', 0),
                    d.get('notsent_bytes', 0), d.get('segs_out', 0), d.get('segs_in', 0)])
        nsamp += 1
        if len(buf) >= 50000:
            w.writerows(buf)
            buf = []
            f.flush()
    w.writerows(buf)
    f.flush(); f.close()
    stop.set()
    with lock:
        total_sent = sent[0]
    try:
        sock.close()
    except Exception:
        pass
    dur = time.time() - t_start
    meta = dict(cc=got, mode=args.mode, rate_mbps=args.rate_mbps, max_pacing_mbps=args.max_pacing_mbps,
                chunk=args.chunk, duration=args.duration, actual_dur=dur, samples=nsamp,
                sample_hz=nsamp / dur if dur > 0 else 0, bytes_sent=total_sent, out=args.out,
                t_start_wall=t_start, t_end_wall=time.time())
    print(json.dumps(meta), flush=True)
    if args.meta:
        with open(args.meta, 'w') as mf:
            json.dump(meta, mf)


if __name__ == '__main__':
    main()
