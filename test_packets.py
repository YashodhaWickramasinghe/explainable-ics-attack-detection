import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from scapy.all import Ether, IP, TCP, wrpcap
from scapy.contrib.modbus import ModbusADURequest, ModbusPDU03ReadHoldingRegistersRequest
from packet_features import aggregate


class PacketChecks(unittest.TestCase):
    def test_recorded_request(self):
        pkt = (Ether(src="00:00:00:00:00:01", dst="00:00:00:00:00:02") /
               IP(src="192.0.2.1", dst="192.0.2.2") / TCP(sport=12345, dport=502) /
               ModbusADURequest() / ModbusPDU03ReadHoldingRegistersRequest())
        pkt.time = 1704067200
        with TemporaryDirectory() as folder:
            path = Path(folder)/"record.pcap"
            wrpcap(str(path), [pkt, pkt])
            summary = aggregate(path, "example")
            self.assertEqual(len(summary), 1)
            self.assertEqual(summary.loc[0, "mb_request_no"], 2)
            self.assertEqual(summary.loc[0, "fc3_pkt_no"], 2)
