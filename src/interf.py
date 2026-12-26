#!/usr/bin/env python3
"""Independent background interference flow (TCP to sink port 51003).

Alternates random ON/OFF segments of 20-80 ms. During ON segments it sends at burst_mbps
with probability on_prob per segment. Official Stage 5 uses burst 3.0 Mbps, on_prob 0.35
(~1.05 Mbps nominal mean); the overload reference uses burst 7.0 Mbps, on_prob 0.50
(~3.5 Mbps nominal mean)."""
import socket, time, random, argparse, json, csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='10.77.3.2')
    ap.add_argument('--port', type=int, default=51003)
    ap.add_argument('--mean-mbps', type=float, default=3.0, help='informational only')
    ap.add_argument('--duration', type=float, default=5.0)
    ap.add_argument('--on-prob', type=float, default=0.5)
    ap.add_argument('--burst-mbps', type=float, default=7.0)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 20)
    s.connect((a.host, a.port))
    payload = b'I' * 1460
    random.seed(77)
    fout = open(a.out, 'w', newline='') if a.out else None
    wout = csv.writer(fout) if fout else None
    if wout:
        wout.writerow(['t', 'on', 'dur_s', 'rate_mbps'])
    t0_all = time.monotonic()
    t_end = t0_all + a.duration
    sent = 0
    t_now = time.monotonic()
    while t_now < t_end:
        on = random.random() < a.on_prob
        seg = random.uniform(0.02, 0.08)
        t1 = min(t_end, t_now + seg)
        if on:
            rate_bps = a.burst_mbps * 1e6 / 8.0
            t0 = time.monotonic(); acc = 0
            while time.monotonic() < t1:
                try:
                    s.send(payload)
                except Exception:
                    break
                acc += len(payload); sent += len(payload)
                due = t0 + acc / rate_bps
                d = due - time.monotonic()
                if d > 0:
                    time.sleep(d)
        else:
            time.sleep(max(0, t1 - time.monotonic()))
        if wout:
            wout.writerow([f'{t_now:.6f}', int(on), f'{t1 - t_now:.4f}', a.burst_mbps if on else 0])
        t_now = time.monotonic()
    s.close()
    if fout:
        fout.flush(); fout.close()
    dur = time.time() - t0_all
    print(f'interf done sent={sent} dur={time.time():.3f} mbps={sent * 8 / dur / 1e6:.2f}', flush=True)


if __name__ == '__main__':
    main()
