#!/usr/bin/env python3
"""Independent sink: TCP 51001 (Flow R, QUICKACK), UDP 51002 (Flow S pulses),
TCP 51003 (independent background interference flow). Receives and discards payloads."""
import socket, threading, time, sys, signal, argparse

TCP_QUICKACK = 12
stop = threading.Event()
stats = {'tcp_rx': 0, 'tcp_conns': 0, 'udp_pkts': 0, 'udp_bytes': 0, 'intf_bytes': 0}


def log(msg):
    print(f'[{time.time():.3f}] {msg}', flush=True)


def tcp_r_worker(conn, addr):
    try:
        conn.setsockopt(socket.IPPROTO_TCP, TCP_QUICKACK, 1)
    except Exception:
        pass
    nbytes = 0; t0 = time.time()
    try:
        while not stop.is_set():
            try:
                d = conn.recv(2048)
            except OSError:
                break
            if not d:
                break
            nbytes += len(d)
            stats['tcp_rx'] += len(d)
            try:
                conn.setsockopt(socket.IPPROTO_TCP, TCP_QUICKACK, 1)
            except Exception:
                pass
    finally:
        log(f'close port=51001 from={addr[0]}:{addr[1]} bytes={nbytes} dur={time.time() - t0:.2f}s')
        try:
            conn.close()
        except Exception:
            pass


def tcp_intf_worker(conn, addr):
    nbytes = 0; t0 = time.time()
    try:
        while not stop.is_set():
            try:
                d = conn.recv(65536)
            except OSError:
                break
            if not d:
                break
            nbytes += len(d); stats['intf_bytes'] += len(d)
    finally:
        log(f'close port=51003 from={addr[0]}:{addr[1]} bytes={nbytes} dur={time.time() - t0:.2f}s')
        try:
            conn.close()
        except Exception:
            pass


def tcp_listener(port, handler):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
    s.bind(('0.0.0.0', port)); s.listen(8)
    log(f'listen tcp {port}')
    while not stop.is_set():
        try:
            s.settimeout(0.2)
            conn, addr = s.accept()
        except socket.timeout:
            continue
        except OSError:
            break
        log(f'accept port={port} from={addr[0]}:{addr[1]}')
        if port == 51001:
            stats['tcp_conns'] += 1
            threading.Thread(target=handler, args=(conn, addr), daemon=True).start()
        else:
            threading.Thread(target=tcp_intf_worker, args=(conn, addr), daemon=True).start()
    try:
        s.close()
    except Exception:
        pass


def udp_worker():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
    s.bind(('0.0.0.0', 51002))
    log('listen udp 51002')
    while not stop.is_set():
        try:
            s.settimeout(0.2)
            d, addr = s.recvfrom(4096)
        except socket.timeout:
            continue
        except OSError:
            break
        stats['udp_pkts'] += 1; stats['udp_bytes'] += len(d)
    try:
        s.close()
    except Exception:
        pass


def on_term(signum, frame):
    log(f'SUMMARY tcp_rx={stats["tcp_rx"]} tcp_conns={stats["tcp_conns"]} '
        f'udp_pkts={stats["udp_pkts"]} udp_bytes={stats["udp_bytes"]} intf_bytes={stats["intf_bytes"]}')
    stop.set()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ready-file', default='')
    aa = ap.parse_args()
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    threading.Thread(target=tcp_listener, args=(51001, tcp_r_worker), daemon=True).start()
    threading.Thread(target=tcp_listener, args=(51003, None), daemon=True).start()
    threading.Thread(target=udp_worker, daemon=True).start()
    if aa.ready_file:
        time.sleep(0.25)  # allow listener threads to bind
        open(aa.ready_file, 'w').write(repr(time.time()))
    while not stop.is_set():
        time.sleep(0.2)
    time.sleep(0.05)
