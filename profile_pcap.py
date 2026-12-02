# Streaming pcap profiler (pure Python, no scapy). Usage: python -I .\profile_pcap.py data\raw\iec104
import struct, sys, statistics, datetime
from pathlib import Path

FMT = {b"\xd4\xc3\xb2\xa1": ("<", 1e-6), b"\xa1\xb2\xc3\xd4": (">", 1e-6),
       b"\x4d\x3c\xb2\xa1": ("<", 1e-9), b"\xa1\xb2\x3c\x4d": (">", 1e-9)}


def profile(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic == b"\x0a\x0d\x0d\x0a":
            return "pcapng (not supported by this script)"
        if magic not in FMT:
            return "unknown magic " + magic.hex()
        e, res = FMT[magic]
        hdr = f.read(20)
        link = struct.unpack(e + "HHiIII", hdr)[5]
        n = syn = synack = rst = arp = nontcp = 0
        hosts = set(); t0 = tl = None
        pk, by = {}, {}
        while True:
            h = f.read(16)
            if len(h) < 16:
                break
            s, fr, cl, ol = struct.unpack(e + "IIII", h)
            d = f.read(cl)
            if len(d) < cl:
                break                                   # truncated last packet
            t = s + fr * res
            if t0 is None:
                t0 = t
            tl = t; n += 1
            k = int(t - t0)
            pk[k] = pk.get(k, 0) + 1; by[k] = by.get(k, 0) + ol
            if link != 1 or len(d) < 34:
                continue
            et = struct.unpack(">H", d[12:14])[0]
            if et == 0x0806:
                arp += 1; continue
            if et != 0x0800 or d[23] != 6:
                nontcp += 1; continue
            hosts.add(d[26:30]); hosts.add(d[30:34])
            ihl = (d[14] & 15) * 4
            if len(d) >= 14 + ihl + 14:
                fl = d[14 + ihl + 13]
                syn += bool(fl & 2 and not fl & 16); synack += bool(fl & 2 and fl & 16); rst += bool(fl & 4)
    if n == 0:
        return "no packets"
    dur = int(tl - t0) + 1
    v = [pk.get(i, 0) for i in range(dur)]; b = [by.get(i, 0) / 1024.0 for i in range(dur)]
    q = lambda a, p: sorted(a)[min(len(a) - 1, int(p * len(a)))]
    u = lambda x: datetime.datetime.fromtimestamp(x, datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    return ("packets=%d | UTC %s -> %s | windows(1s)=%d | hosts=%d | arp=%d non-tcp/other=%d\n"
            "    syn_only=%d syn_ack=%d rst=%d\n"
            "    pps   median=%.1f p95=%.1f max=%d | KB/s median=%.1f p95=%.1f max=%.1f | secs>20pkts=%d (%.1f%%)"
            % (n, u(t0), u(tl), dur, len(hosts), arp, nontcp, syn, synack, rst,
               statistics.median(v), q(v, .95), max(v), statistics.median(b), q(b, .95), max(b),
               sum(1 for x in v if x > 20), 100.0 * sum(1 for x in v if x > 20) / dur))


root = Path(sys.argv[1])
for p in sorted(root.rglob("*.pcap")):
    print("\n==", p.name, "|", round(p.stat().st_size / 1e6, 1), "MB")
    print("   ", profile(p))
