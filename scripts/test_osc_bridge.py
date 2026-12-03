import struct
import unittest

import numpy as np

from osc_bridge import message, parse, set_buffer


class OSCBridgeTests(unittest.TestCase):
    def test_roundtrip_control_and_ring_wrapping(self):
        packet = message("/fqp/need", 5, 0.25)
        address, values = parse(packet)
        self.assertEqual(address, "/fqp/need")
        self.assertEqual(values, (5, 0.25))
        samples = np.linspace(-1, 1, 2048, dtype="float32")
        packet = set_buffer(7, 9, samples)
        tags_start = packet.index(b",iii") + 4
        tags_end = packet.index(b"\0", tags_start)
        data_start = (tags_end + 4) & ~3
        self.assertEqual(struct.unpack(">iii", packet[data_start:data_start + 12]),
                         (7, 2048, 2048))
        self.assertTrue(np.allclose(np.frombuffer(packet[data_start + 12:], dtype=">f4"), samples))
        with self.assertRaises(ValueError):
            set_buffer(7, 0, np.array([np.nan], dtype="float32"), chunk_size=1)
        with self.assertRaises(ValueError):
            parse(b"broken")


if __name__ == "__main__":
    unittest.main()
