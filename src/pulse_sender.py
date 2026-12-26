#!/usr/bin/env python3
"""Flow S pulse sender (UDP) to the independent sink (port 51002).

Modulation: bit=1 sends a rate-limited UDP burst during the first duty*T_slot of the slot,
then stays silent; bit=0 is silent for the whole slot. The burst is timed with a spin margin
in user space; there is no TCP buffering or retransmission on this flow.
Outputs one CSV row per slot and a JSON metadata file (including the driven bit string)."""
import socket, time, argparse, csv, json, os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='10.77.3.2')
    ap.add_argument('--port', type=int, default=51002)
    ap.add_argument('--slot-ms', type=float, default=10.0)
    ap.add_argument('--duty', type=float, default=0.40)
    ap.add_argument('--rate-mbps', type=float, default=32.0)
    ap.add_argument('--payload', type=int, default=1440)
    ap.add_argument('--nbits', type=int, default=128)
    ap.add_argument('--bits-file', default='')
    ap.add_argument('--seed', type=int, default=0xACE1)
    ap.add_argument('--silent', action='store_true', help='send zero datagrams (no-pulse control)')
    ap.add_argument('--spin-ms', type=float, default=1.0, help='spin margin before slot start (ms)')
    ap.add_argument('--start-at-wall', type=float, default=0.0, help='absolute wall-clock (epoch s) for slot 0')
    ap.add_argument('--start-file', default='', help='wait until this file exists, then anchor slot 0 at now+0.05')
    ap.add_argument('--ready-file', default='', help='write this file once socket is ready')
    ap.add_argument('--out', required=True)
    ap.add_argument('--meta', default='')
    args = ap.parse_args()

    if args.bits_file:
        bits = [int(c) for c in open(args.bits_file).read().strip() if c in '01']
    else:
        x = args.seed & 0xffffffff or 0xACE1
        bits = []
        for _ in range(args.nbits):
            x ^= (x << 13) & 0xffffffff; x ^= (x >> 17); x ^= (x << 5) & 0xffffffff
            bits.append(x & 1)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 20)
    payload = b'S' * args.payload
    dst = (args.host, args.port)

    slot_s = args.slot_ms / 1000.0
    burst_s = slot_s * args.duty
    target_bps = args.rate_mbps * 1e6 / 8.0
    pkt_interval = len(payload) / target_bps

    if args.ready_file:
        open(args.ready_file, 'w').write(repr(time.time()))
    if args.start_file:
        while not os.path.exists(args.start_file):
            time.sleep(0.001)
        t_anchor = time.monotonic() + 0.05
        t_slot0_wall = time.time() + 0.05
    elif args.start_at_wall > 0:
        t_slot0_wall = float(args.start_at_wall)
        t_anchor = time.monotonic() + (t_slot0_wall - time.time())
    else:
        t_anchor = time.monotonic() + 0.05
        t_slot0_wall = time.time() + 0.05

    out_f = open(args.out, 'w', newline='')
    w = csv.writer(out_f)
    w.writerow(['slot', 'bit', 't_slot_start_wall', 'sent_bytes', 't_first_wall', 't_last_wall', 'dur_ms', 'n_pkts'])
    for i, bit in enumerate(bits):
        s0 = t_anchor + i * slot_s
        while True:
            now = time.monotonic()
            if now >= s0:
                break
            d = s0 - now
            if d > args.spin_ms / 1000.0:
                time.sleep(d - args.spin_ms / 1000.0)
        if bit == 1 and not args.silent:
            b_end = s0 + burst_s
            next_pkt = s0
            n = 0
            t_first = 0.0; t_last = 0.0
            while True:
                now = time.monotonic()
                if now >= b_end:
                    break
                if now >= next_pkt:
                    try:
                        sock.sendto(payload, dst)
                        tw = time.time()
                        if n == 0:
                            t_first = tw
                        t_last = tw
                        n += 1
                        next_pkt = s0 + n * pkt_interval
                    except OSError:
                        next_pkt = now + 0.00005
            w.writerow([i, 1, f'{t_slot0_wall + i * slot_s:.6f}', n * len(payload),
                        f'{t_first:.6f}' if n else '', f'{t_last:.6f}' if n else '',
                        (t_last - t_first) * 1000 if n else 0, n])
        else:
            w.writerow([i, bit, f'{t_slot0_wall + i * slot_s:.6f}', 0, '', '', 0, 0])
        if i % 32 == 0:
            out_f.flush()
    out_f.flush(); out_f.close()
    time.sleep(0.05)
    sock.close()
    meta = dict(start_at_wall=args.start_at_wall, spin_ms=args.spin_ms, slot_ms=args.slot_ms,
                duty=args.duty, rate_mbps=args.rate_mbps, payload=args.payload, nbits=len(bits),
                silent=bool(args.silent), t_slot0_wall=t_slot0_wall, t_end_wall=time.time(),
                bits=''.join(str(b) for b in bits))
    print(json.dumps(meta), flush=True)
    if args.meta:
        with open(args.meta, 'w') as f:
            json.dump(meta, f)


if __name__ == '__main__':
    main()
