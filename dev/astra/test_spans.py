"""Synthetic, CPU-only checks for the AF3 trunk profiler."""
import unittest

from dev.astra.spans import spans


def trace():
    for graph in range(18):
        # Descending launch IDs and out-of-order callback buffers.
        for block in reversed(range(52)):
            t = (graph * 52 + block) * 100
            for offset, name in [(0, "tin90K"), (10, "toutgTin90K"), (20, "toutGin90K"),
                                 (30, "flash90K"), (40, "goutgGin90K"), (50, "flash90K"),
                                 (60, "goutTrans90K")]:
                start = t + offset
                end = start + (45 if name == "goutTrans90K" else 10)
                yield f"{start} {end} 1 {99-graph} 1 1 {name}"


class SpanTest(unittest.TestCase):
    def test_overlap(self):
        rows = spans(trace())
        self.assertEqual(len(rows), 9 * 47)
        self.assertEqual(rows[0], [100, -5, 30, 10, 10, 10, 45])
        self.assertTrue(all(sum(row[1:]) == row[0] for row in rows))

    def test_separate_input_fused_bridge(self):
        # The 200-token path launches gin separately for row attention.
        def short_trace():
            for line in trace():
                yield line.replace("toutGin90K", "gin90K").replace("toutgTin90K", "tin90K")

        self.assertEqual(spans(short_trace()), spans(trace()))
        with self.assertRaisesRegex(ValueError, "block markers"):
            spans(line for line in short_trace() if "gin90K" not in line)

    def test_peer_stream(self):
        for flash, transition in (("streamRows8_4x2K", "goutTrans3K"),
                                  ("streamRows16_4x2K", "goutTrans3F16K")):
            peer = (line.replace("flash90K", flash).replace("goutTrans90K", transition)
                    for line in trace())
            self.assertEqual(spans(peer), spans(trace()))

    def test_incomplete(self):
        with self.assertRaisesRegex(ValueError, "warmup"):
            spans([])
        with self.assertRaisesRegex(ValueError, "block markers"):
            spans(line for line in trace() if "flash90K" not in line)

    def test_sliced(self):
        for count in (1, 2, 3, 4):
            names = (["tin90K", "tin90K"] +
                     ["gin90K", "flash90K", "goutg90K"] * count +
                     ["gin90K", "flash90K", "goutTrans90K"] * count)
            lines = [f"{t} {t+1} 1 {graph} 1 1 {name}"
                     for graph in range(1, 19) for block in range(52)
                     for t, name in enumerate(names, block * 30)]
            rows = spans(reversed(lines))
            self.assertEqual(len(rows), 9 * 47)
            self.assertEqual(rows[0], [30, 30-len(names), 2+count, count,
                                       2*count, count, count])
            with self.assertRaisesRegex(ValueError, "block markers"):
                spans(line for line in lines if "goutg90K" not in line)
