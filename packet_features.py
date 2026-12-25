"""Summarise existing offline captures. No connections or packet transmission."""
from scapy.all import ARP, ICMP, TCP, PcapReader
from scapy.contrib.modbus import ModbusADURequest, ModbusADUResponse
import pandas as pd

FIELDS = """icmp_pkt_no arp_pkt_no tcp_pkt_no mb_request_no mb_response_no pkt_size
payload_size fc1_pkt_no fc3_pkt_no fc5_pkt_no fc6_pkt_no fin_flag_no syn_flag_no
rst_flag_no psh_flag_no ack_flag_no""".split()


def packet_values(packet):
    values = dict.fromkeys(FIELDS, 0)
    values["pkt_size"] = len(packet)
    values["icmp_pkt_no"] = int(ICMP in packet)
    values["arp_pkt_no"] = int(ARP in packet)
    if TCP in packet:
        tcp = packet[TCP]
        values["tcp_pkt_no"] = 1
        values["payload_size"] = len(tcp.payload)
        for i, flag in enumerate(["fin", "syn", "rst", "psh", "ack"]):
            values[flag + "_flag_no"] = int(bool(int(tcp.flags) & (1 << i)))
        if ModbusADURequest in packet:
            values["mb_request_no"] = 1
            code = getattr(packet[ModbusADURequest].payload, "funcCode", None)
            if code in (1, 3, 5, 6):
                values[f"fc{code}_pkt_no"] = 1
        elif ModbusADUResponse in packet:
            values["mb_response_no"] = 1
    return values


def per_second(packets, session_id):
    # Maintain one bucket per observed second. Never keep every packet in memory.
    buckets = {}
    for p in packets:
        sec = int(p.time)
        if sec not in buckets:
            buckets[sec] = [0, dict.fromkeys(FIELDS, 0)]
        entry = buckets[sec]
        entry[0] += 1
        for key, value in packet_values(p).items():
            entry[1][key] += value
    rows = []
    for sec, (n, values) in sorted(buckets.items()):
        for k in ("pkt_size", "payload_size"):
            values[k] /= n
        rows.append(dict(session_id=session_id, time=pd.Timestamp(sec, unit="s", tz="UTC"), **values))
    return pd.DataFrame(rows, columns=["session_id", "time", *FIELDS])


def aggregate(path, session_id):
    with PcapReader(str(path)) as packets:
        return per_second(packets, session_id)
