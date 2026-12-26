#!/usr/bin/env python3
"""Film codec: 36x27 binary video @ 6 fps, 219 independent 1 s blocks.

Context arithmetic coding (fixed 2048-context probability table: 8 spatial + 3 temporal
neighbour bits). Per-block wire format:
  32-bit preamble (0xA5C39E71)
  + RS(11,5) header (5 B payload: block_id u8, comp_len u16, crc16 u16; 6 parity bytes)
  + variable shortened Reed-Solomon payload (k <= 206, nsym = max(4, ceil(0.20*k)); no padding)
  + 4 guard silent slots after the block (ISI lag margin; not counted in film code bits).

Usage:
  python3 codec.py --ref assets/ref160.npy --outdir . [--table data/m2_ctx_table.json]
"""
import struct, sys, os, math, json, argparse
import numpy as np

H, WD = 27, 36
NF = 6
NB = 219
CTX_K = 2048
_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TABLE = os.environ.get('REPRO_TABLE', os.path.join(_HERE, '..', 'data', 'm2_ctx_table.json'))
PREAMBLE = 0xA5C39E71  # 32-bit
PREAMBLE_BITS = [(PREAMBLE >> (31 - i)) & 1 for i in range(32)]
GUARD_BITS = 4


def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= (b << 8)
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc & 0xFFFF


SP = [(0, -1), (-1, 0), (-1, -1), (-1, 1), (-2, 0), (-1, -2), (-1, 2), (0, -2)]
TC = [(0, 0), (-1, 0), (0, -1)]


def pixel_ctx(cur, prev, r, c):
    # Only causal neighbours in raster order are used (already decoded).
    ctx = 0; sh = 0
    Hn, Wn = cur.shape

    def get(a, rr, cc):
        return int(a[rr, cc]) if (0 <= rr < Hn and 0 <= cc < Wn) else 0

    nvals = [get(cur, r, c - 1), get(cur, r - 1, c), get(cur, r - 1, c - 1), get(cur, r - 1, c + 1),
             get(cur, r - 2, c), get(cur, r - 1, c - 2), get(cur, r - 1, c + 2), get(cur, r, c - 2)]
    for v in nvals:
        ctx |= (v << sh); sh += 1
    tvals = [get(prev, r, c), get(prev, r - 1, c), get(prev, r, c - 1)]
    for v in tvals:
        ctx |= (v << sh); sh += 1
    return ctx


def block_ctx_bits(frames):
    prev = np.zeros((H, WD), np.uint8)
    ctxs = []
    for k in range(NF):
        cur = frames[k]
        cc = [pixel_ctx(cur, prev, i // WD, i % WD) for i in range(H * WD)]
        ctxs.extend(cc); prev = cur
    return np.array(ctxs, np.int64), np.concatenate([np.asarray(f).reshape(-1) for f in frames])


# ---------------- classic 32-bit arithmetic coder ----------------
TOP = 0xFFFFFFFF; HALF = 0x80000000; Q1 = 0x40000000; Q3 = 0xC0000000


def ac_encode(bits, ctxs, p1_table):
    low = 0; high = TOP; pending = 0; outb = []

    def emit(b):
        nonlocal pending
        outb.append(b)
        if b == 0:
            outb.extend([1] * pending)
        else:
            outb.extend([0] * pending)
        pending = 0

    for b, c in zip(bits, ctxs):
        p1 = int(p1_table[c]); p0 = 4096 - p1
        rng = high - low + 1
        split = low + (rng * p0 >> 12)
        if b == 0:
            high = split - 1
        else:
            low = split
        while True:
            if high < HALF:
                emit(0)
            elif low >= HALF:
                emit(1); low -= HALF; high -= HALF
            elif low >= Q1 and high < Q3:
                pending += 1; low -= Q1; high -= Q1
            else:
                break
            low = (low << 1) & 0xFFFFFFFF
            high = ((high << 1) | 1) & 0xFFFFFFFF
    pending += 1
    emit(0 if low < Q1 else 1)
    nbytes = (len(outb) + 7) // 8
    bb = outb + [0] * (nbytes * 8 - len(outb))
    arr = np.array(bb, np.uint8).reshape(-1, 8)
    packed = (arr * (1 << np.arange(7, -1, -1))).sum(axis=1).astype(np.uint8).tobytes()
    return packed


def ac_decode_stream(data: bytes, p1_table):
    total_bits = len(data) * 8; pos = 0

    def readbit():
        nonlocal pos
        if pos < total_bits:
            b = (data[pos >> 3] >> (7 - (pos & 7))) & 1
        else:
            b = 0
        pos += 1
        return b

    val = 0
    for _ in range(32):
        val = (val << 1) | readbit()
    low = 0; high = TOP
    frames = []
    prev = np.zeros((H, WD), np.uint8)
    for k in range(NF):
        cur = np.zeros((H, WD), np.uint8)
        for p in range(H * WD):
            r = p // WD; c = p % WD
            ctx = pixel_ctx(cur, prev, r, c)
            p1 = int(p1_table[ctx]); p0 = 4096 - p1
            rng = high - low + 1
            split = low + (rng * p0 >> 12)
            if val < split:
                b = 0; high = split - 1
            else:
                b = 1; low = split
            cur[r, c] = b
            while True:
                if high < HALF:
                    pass
                elif low >= HALF:
                    low -= HALF; high -= HALF; val -= HALF
                elif low >= Q1 and high < Q3:
                    low -= Q1; high -= Q1; val -= Q1
                else:
                    break
                low = (low << 1) & 0xFFFFFFFF
                high = ((high << 1) | 1) & 0xFFFFFFFF
                val = ((val << 1) | readbit()) & 0xFFFFFFFF
        frames.append(cur); prev = cur
    return np.array(frames, np.uint8)


# ---------------- Reed-Solomon wrappers (reedsolo, GF(2^8), nsize=255) ----------------
def rs_enc(data: bytes, nsym: int) -> bytes:
    from reedsolo import RSCodec
    return bytes(RSCodec(nsym, nsize=255).encode(data))


def rs_dec(data: bytes, nsym: int, k: int):
    from reedsolo import RSCodec
    try:
        d = RSCodec(nsym, nsize=255).decode(data)
        out = d[0] if isinstance(d, tuple) else d
        out = bytes(out)
        if len(out) > k:
            out = out[-k:]
        return out, len(out) == k
    except Exception:
        return b'', False


def payload_chunks_spec(comp_len):
    out = []; pos = 0
    while pos < comp_len:
        k = min(206, comp_len - pos)
        nsym = max(4, math.ceil(0.20 * k))
        out.append((k, nsym)); pos += k
    return out


def bits_from_bytes(b):
    return np.unpackbits(np.frombuffer(b, np.uint8)).tolist()


def packbits_bytes(bitlist):
    arr = np.array(bitlist, np.uint8)
    return np.packbits(arr, bitorder='big').tobytes()


def encode_block_stream(frames, b, ptab):
    ctxs, bits = block_ctx_bits(frames)
    comp = ac_encode(bits, ctxs, ptab)
    hdr3 = struct.pack('<BH', b, len(comp))
    crc = crc16(hdr3 + comp)
    hdr = hdr3 + struct.pack('<H', crc)  # 5 B: block_id u8, comp_len u16, crc16 u16
    hcw = rs_enc(hdr, 6)                 # RS(11,5) -> 11 B on wire, corrects 3 byte errors
    pcws = []; pos = 0
    for k, nsym in payload_chunks_spec(len(comp)):
        pcws.append(rs_enc(comp[pos:pos + k], nsym)); pos += k
    pcw = b''.join(pcws)
    stream_bits = list(PREAMBLE_BITS) + bits_from_bytes(hcw) + bits_from_bytes(pcw)
    return stream_bits, dict(block_id=int(b), comp_len=len(comp), comp_hex=comp.hex(),
                             n_stream_bits=len(stream_bits), hcw_bytes=len(hcw),
                             pcw_bytes=len(pcw), n_frames=NF)


def decode_block_stream(bits, ptab):
    """bits: predicted (or true) bits starting at block preamble.
    Returns (ok, info, frames_or_None)."""
    if len(bits) < 120:
        return False, dict(error='short_bits'), None
    hbytes = packbits_bytes(bits[32:120])  # header codeword: 11 bytes, RS(11,5)
    hdr, ok = rs_dec(hbytes, 6, 5)
    if not ok:
        return False, dict(error='header_rs_fail'), None
    try:
        b_id, comp_len, crc = struct.unpack('<BHH', hdr)
    except Exception:
        return False, dict(error='header_unpack_fail'), None
    if not (0 <= b_id < NB) or comp_len < 1 or comp_len > 2000:
        return False, dict(error='header_invalid', block_id=int(b_id), comp_len=int(comp_len)), None
    spec = payload_chunks_spec(comp_len)
    pcw_bytes = sum(k + nsym for k, nsym in spec)
    need_bits = 120 + 8 * pcw_bytes
    if len(bits) < need_bits:
        return False, dict(error='not_enough_demod_bits', need=need_bits, have=len(bits)), None
    comp = b''; pos_bits = 120
    for idx, (k, nsym) in enumerate(spec):
        nbits = 8 * (k + nsym)
        cb = packbits_bytes(bits[pos_bits:pos_bits + nbits]); pos_bits += nbits
        dec, cok = rs_dec(cb, nsym, k)
        if not cok:
            return False, dict(error=f'payload_rs_fail_chunk_{idx}', block_id=int(b_id), comp_len=int(comp_len)), None
        comp += dec
    if crc16(hdr[:3] + comp) != crc:
        return False, dict(error='crc16_mismatch', block_id=int(b_id), comp_len=int(comp_len)), None
    frames = ac_decode_stream(comp, ptab)
    return True, dict(block_id=int(b_id), comp_len=int(comp_len), crc_ok=True), frames


def prep_frames(ref_path: str):
    """Downsample a (N,120,160) binary frame array to 219 blocks x 6 frames of 27x36."""
    from PIL import Image
    ref = np.load(ref_path, mmap_mode='r')
    N = len(ref); blocks = []
    for b in range(NB):
        frs = []
        for k in range(NF):
            i = int(round((b * NF + k) * (N - 1) / (NB * NF - 1)))
            f = (ref[i] * 255).astype(np.uint8)
            out = np.array(Image.fromarray(f).resize((WD, H), Image.BOX)) >= 128
            frs.append(out.astype(np.uint8))
        blocks.append(frs)
    return blocks


def build_table(blocks, path=None):
    allbits = []; allctx = []
    for b in range(NB):
        ctxs, bits = block_ctx_bits(blocks[b]); allctx.append(ctxs); allbits.append(bits)
    allctx = np.concatenate(allctx); allbits = np.concatenate(allbits)
    n1 = np.bincount(allctx, weights=allbits, minlength=CTX_K)
    nt = np.bincount(allctx, minlength=CTX_K)
    p = np.clip(np.round((n1 + 0.5) / (nt + 1.0) * 4096), 1, 4095).astype(int)
    if path:
        with open(path, 'w') as f:
            json.dump([int(x) for x in p], f)
    return p


def load_table(path=None):
    path = path or DEFAULT_TABLE
    with open(path) as f:
        return np.array(json.load(f), np.int64)


def encode_all(blocks, ptab):
    streams = []; metas = []; ref_frames = []
    for b in range(NB):
        st, meta = encode_block_stream(blocks[b], b, ptab)
        streams.append(st); metas.append(meta)
        ref_frames.append(np.array(blocks[b], np.uint8))
    return streams, metas, np.array(ref_frames, np.uint8)


def main():
    ap = argparse.ArgumentParser(description='Encode the 219-block film bitstream from ref160.npy')
    ap.add_argument('--ref', default='assets/ref160.npy', help='(N,120,160) binary frame array (.npy)')
    ap.add_argument('--outdir', default='.', help='output directory')
    ap.add_argument('--table', default=DEFAULT_TABLE, help='2048-context probability table JSON')
    ap.add_argument('--manifest', action='store_true', help='also write m2_film_manifest.json')
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    blocks = prep_frames(a.ref)
    if os.path.exists(a.table):
        ptab = load_table(a.table)
    else:
        os.makedirs(os.path.dirname(os.path.abspath(a.table)), exist_ok=True)
        ptab = build_table(blocks, a.table)
    streams, metas, refs = encode_all(blocks, ptab)
    np.save(os.path.join(a.outdir, 'm2_v3_ref_frames.npy'), refs)
    with open(os.path.join(a.outdir, 'm2_v3_streams.json'), 'w') as f:
        json.dump(dict(metas=metas, streams=[''.join(map(str, s)) for s in streams]), f)
    total_stream_bits = sum(len(s) for s in streams)
    film_guard_bits = total_stream_bits + GUARD_BITS * NB
    print(f'film stream bits={total_stream_bits} ({total_stream_bits / 1000:.2f} kbit); '
          f'with {GUARD_BITS}-slot guard={film_guard_bits} ({film_guard_bits / 1000:.2f} kbit)')
    # uncorrupted roundtrip check
    fails = 0; mism = 0
    for b in range(NB):
        ok, info, fr = decode_block_stream(np.array(streams[b] + [0] * GUARD_BITS, np.int64), ptab)
        if not ok:
            fails += 1
        elif not np.array_equal(fr, refs[b]):
            mism += 1
    print(f'uncorrupted roundtrip: fails={fails} pixel_mismatched_blocks={mism}')
    # simulated channel bit flips
    rng = np.random.default_rng(7)
    for ber in [0.003, 0.01, 0.02]:
        nfail = 0; nmis = 0; n = 60
        for b in range(n):
            arr = np.array(streams[b] + [0] * GUARD_BITS, np.int64).copy()
            fl = rng.random(len(arr)) < ber; arr[fl] ^= 1
            ok, info, fr = decode_block_stream(arr, ptab)
            if not ok:
                nfail += 1
            elif not np.array_equal(fr, refs[b]):
                nmis += 1
        print(f'simulated channel BER {ber}: fails={nfail}/{n} undetected_pixel_mismatch_blocks={nmis}')
    if a.manifest:
        manifest = dict(
            codec='context arithmetic coding (2048 fixed contexts: 8 spatial + 3 temporal neighbour bits)',
            resolution=[WD, H], frames_per_block=NF, fps=6, block_count=NB,
            preamble_bits=32, preamble_word=hex(PREAMBLE), guard_silent_slots_per_block=GUARD_BITS,
            header_bits=120, header_payload_bytes=5, header_rs=[11, 5],
            payload_rs='shortened RS per chunk: k<=206, nsym=max(4, ceil(0.20*k))',
            crc16='CRC-16/CCITT over 3-byte header prefix + compressed payload',
            comp_total_bytes=int(sum(m['comp_len'] for m in metas)),
            film_stream_bits=int(total_stream_bits),
            film_on_air_bits_with_guard=int(film_guard_bits),
            blocks=metas)
        with open(os.path.join(a.outdir, 'm2_film_manifest.json'), 'w') as f:
            json.dump(manifest, f, indent=1)
        print('saved manifest')


if __name__ == '__main__':
    main()
