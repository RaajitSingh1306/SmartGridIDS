"""Streaming pcap profiler (pure Python, no scapy).

Usage: python -I .\\profile_pcap.py data\\raw\\iec104
"""
import datetime
import statistics
import struct
import sys
from pathlib import Path

FMT = {
    b"\xd4\xc3\xb2\xa1": ("<", 1e-6),
    b"\xa1\xb2\xc3\xd4": (">", 1e-6),
    b"\x4d\x3c\xb2\xa1": ("<", 1e-9),
    b"\xa1\xb2\x3c\x4d": (">", 1e-9),
}


def profile(path):
    """Compute per-second packet/byte rates and TCP flag summary for a pcap file."""
    with open(path, "rb") as pcap_file:
        magic = pcap_file.read(4)
        if magic == b"\x0a\x0d\x0d\x0a":
            return "pcapng (not supported by this script)"
        if magic not in FMT:
            return "unknown magic " + magic.hex()
        endian, ts_resolution = FMT[magic]
        global_header = pcap_file.read(20)
        link_type = struct.unpack(endian + "HHiIII", global_header)[5]
        n_packets = syn = synack = rst = arp = nontcp = 0
        hosts = set()
        first_ts = last_ts = None
        packets_per_sec, bytes_per_sec = {}, {}
        while True:
            pkt_header = pcap_file.read(16)
            if len(pkt_header) < 16:
                break
            sec, frac, cap_len, orig_len = struct.unpack(endian + "IIII", pkt_header)
            pkt_data = pcap_file.read(cap_len)
            if len(pkt_data) < cap_len:
                break                                   # truncated last packet
            timestamp = sec + frac * ts_resolution
            if first_ts is None:
                first_ts = timestamp
            last_ts = timestamp
            n_packets += 1
            bucket = int(timestamp - first_ts)
            packets_per_sec[bucket] = packets_per_sec.get(bucket, 0) + 1
            bytes_per_sec[bucket] = bytes_per_sec.get(bucket, 0) + orig_len
            if link_type != 1 or len(pkt_data) < 34:
                continue
            ethertype = struct.unpack(">H", pkt_data[12:14])[0]
            if ethertype == 0x0806:
                arp += 1
                continue
            if ethertype != 0x0800 or pkt_data[23] != 6:
                nontcp += 1
                continue
            hosts.add(pkt_data[26:30])
            hosts.add(pkt_data[30:34])
            ihl = (pkt_data[14] & 15) * 4
            if len(pkt_data) >= 14 + ihl + 14:
                tcp_flags = pkt_data[14 + ihl + 13]
                syn += bool(tcp_flags & 2 and not tcp_flags & 16)
                synack += bool(tcp_flags & 2 and tcp_flags & 16)
                rst += bool(tcp_flags & 4)
    if n_packets == 0:
        return "no packets"
    duration_sec = int(last_ts - first_ts) + 1
    pps_series = [packets_per_sec.get(i, 0) for i in range(duration_sec)]
    kbps_series = [bytes_per_sec.get(i, 0) / 1024.0 for i in range(duration_sec)]

    def quantile(values, pct):
        return sorted(values)[min(len(values) - 1, int(pct * len(values)))]

    def format_utc(epoch_sec):
        return datetime.datetime.fromtimestamp(epoch_sec, datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    return (
        "packets=%d | UTC %s -> %s | windows(1s)=%d | hosts=%d | arp=%d non-tcp/other=%d\n"
        "    syn_only=%d syn_ack=%d rst=%d\n"
        "    pps   median=%.1f p95=%.1f max=%d | KB/s median=%.1f p95=%.1f max=%.1f | secs>20pkts=%d (%.1f%%)"
        % (
            n_packets,
            format_utc(first_ts),
            format_utc(last_ts),
            duration_sec,
            len(hosts),
            arp,
            nontcp,
            syn,
            synack,
            rst,
            statistics.median(pps_series),
            quantile(pps_series, 0.95),
            max(pps_series),
            statistics.median(kbps_series),
            quantile(kbps_series, 0.95),
            max(kbps_series),
            sum(1 for x in pps_series if x > 20),
            100.0 * sum(1 for x in pps_series if x > 20) / duration_sec,
        )
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for pcap_path in sorted(root.rglob("*.pcap")):
        print("\n==", pcap_path.name, "|", round(pcap_path.stat().st_size / 1e6, 1), "MB")
        print("   ", profile(pcap_path))
