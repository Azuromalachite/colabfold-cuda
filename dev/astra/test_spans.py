"""Synthetic, CPU-only checks for the AF3 trunk profiler."""
import unittest

from dev.astra.spans import diffusion_gaps, diffusion_spans, opm_spans, spans


def trace(graphs=18):
    for graph in range(graphs):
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
    def test_opm(self):
        def sample(names, count=88):
            for i in reversed(range(count)):
                for j, name in enumerate(["layerNormDualK", *names]):
                    start = i * 100 + j * 10
                    yield f"{start} {start + (4 if i < 44 else 6)} 1 0 1 1 {name}"

        fused = ["inK16TiledTrans", "opm16FusedK"]
        chunks = ["opmOut90K"] * 3
        self.assertEqual(opm_spans(sample(fused)), [("fused", 1, 26)] * 44)
        self.assertEqual(opm_spans(sample(chunks)), [("chunked", 3, 36)] * 44)
        for names in ([], fused[1:], fused + chunks):
            with self.assertRaisesRegex(ValueError, "unexpected OPM"):
                opm_spans(sample(names))
        with self.assertRaisesRegex(ValueError, "44 dual norms"):
            opm_spans(sample(fused, 87))
        with self.assertRaisesRegex(ValueError, "schedule changed"):
            opm_spans(line for line in sample(chunks) if not line.startswith("30 "))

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
        for flash, transition in (("queryQuadK", "goutTrans90K"),
                                  ("streamRows8_4x2K", "goutTrans3K"),
                                  ("streamRows8_4x4K", "goutTrans3K"),
                                  ("streamRows16_4x4K", "goutTrans3F16K"),
                                  ("streamRows16_4x2K", "goutTrans3F16K")):
            peer = (line.replace("flash90K", flash).replace("goutTrans90K", transition)
                    for line in trace())
            self.assertEqual(spans(peer), spans(trace()))

    def test_chunked_attention(self):
        def chunked(count, drop=False):
            for line in trace():
                if "flash90K" not in line:
                    yield line
                    continue
                start, end, rest = line.split(maxsplit=2)
                for j in reversed(range(count)):
                    if drop and j == 1 and int(start) % 100 == 30:
                        continue
                    yield f"{int(start)+j} {int(end)-count+1+j} {rest}"

        self.assertEqual(spans(chunked(4)), spans(trace()))
        with self.assertRaisesRegex(ValueError, "block markers"):
            spans(chunked(0))
        with self.assertRaisesRegex(ValueError, "block markers"):
            spans(chunked(4, drop=True))

    def test_first_pass_capture(self):
        def marked():
            for line in trace(20):
                # Launch 89 is the first replay of the timed call.
                if line.split()[3] == "89":
                    line = line.replace("tin90K", "unused")
                yield line

        self.assertEqual(spans(marked(), replays_per_call=10), spans(trace()))
        with self.assertRaisesRegex(ValueError, "warmup"):
            spans(trace(20))
        with self.assertRaisesRegex(ValueError, "9 or 10"):
            spans(trace(20), replays_per_call=5)
        for count in (10, 19, 21):
            with self.assertRaisesRegex(ValueError, "warmup"):
                spans(trace(count), replays_per_call=10)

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


def diffusion_trace():
    names = ("out", "gatedAddAdaLnTokK", "upSwiglu", "down", "gatedAddAdaLnSamplesK", "qkvg", "tok90K")
    for step in range(4):
        for block in range(24):
            for i, name in enumerate(names):
                start = step * 5000 + block * 70 + i * 10
                duration = 15 if step >= 2 else 11
                yield f"{start} {start+duration} {9-step} 0 1 1 {name}"


class DiffusionSpanTest(unittest.TestCase):
    def test_step_windows(self):
        lines = list(diffusion_trace())
        # 23 spans of 75 ns overlap at 22 boundaries by 5 ns each.
        self.assertEqual(diffusion_spans(reversed(lines), steps=2, windows=True),
                         [[1615, 1725, -110]])
        # Shorter kernels leave a positive gap instead.
        gapped = []
        for line in lines:
            start, _, tail = line.split(maxsplit=2)
            gapped.append(f"{start} {int(start)+7} {tail}")
        self.assertEqual(diffusion_spans(gapped, steps=2, windows=True),
                         [[1607, 1541, 66]])

    def test_compact_residual(self):
        lines = [line.replace("gatedAddAdaLnTokK", "_Z13compactNorm8KILb0ELb1EE")
                 .replace("gatedAddAdaLnSamplesK", "_Z13compactNorm8KILb1ELb0EE")
                 for line in diffusion_trace()]
        self.assertEqual(diffusion_spans(lines, steps=2, windows=True), [[1615, 1725, -110]])
        with self.assertRaisesRegex(ValueError, "unexpected diffusion block"):
            diffusion_spans([s.replace("compactNorm8K", "other") for s in lines], steps=2, windows=True)

    def test_full_windows(self):
        lines = list(diffusion_trace())
        # Last attention starts at 16670. The last norm is either fused
        # with the residual or follows it as a separate kernel.
        for i, name in enumerate(("out", "gatedAddAdaLnTokK", "upSwiglu", "down"), 1):
            t = 16670 + 10 * i
            lines.append(f"{t} {t+15} 6 0 1 1 {name}")
        fused = lines + ["16720 16735 6 0 1 1 addLnHalf768K"]
        split = lines + ["16720 16735 6 0 1 1 addGatedStridedK",
                         "16730 16745 6 0 1 1 layerNormSlowK"]
        self.assertEqual(diffusion_spans(reversed(fused), steps=2, full_windows=True),
                         [[1685, 1800, -115]])
        self.assertEqual(diffusion_spans(split, steps=2, full_windows=True),
                         [[1695, 1810, -115]])
        with self.assertRaisesRegex(ValueError, "final normalization"):
            diffusion_spans(split[:-1], steps=2, full_windows=True)

    def test_chain(self):
        lines = list(diffusion_trace())[:2 * 24 * 7]
        rows = diffusion_spans(reversed(lines), steps=2, chain=True)
        self.assertEqual(len(rows), 23)
        self.assertTrue(all(row == [71, 11] + [10] * 6 + [11] * 7 for row in rows))
        with self.assertRaisesRegex(ValueError, "complete calls"):
            diffusion_spans(lines[:-1], steps=2, chain=True)
        with self.assertRaisesRegex(ValueError, "missing QKVG"):
            diffusion_spans([s.replace("qkvg", "other") for s in lines], steps=2, chain=True)
        with self.assertRaisesRegex(ValueError, "invalid chain"):
            diffusion_spans([s.replace("5050 5061", "5050 5200") for s in lines], steps=2, chain=True)

    def test_overlap_with_unordered_streams(self):
        for name in ("streamUpK", "tokenProduct"):
            lines = (line.replace("upSwiglu", name) for line in diffusion_trace())
            self.assertEqual(diffusion_spans(lines, steps=2), diffusion_spans(diffusion_trace(), steps=2))
        with self.assertRaisesRegex(ValueError, "unexpected diffusion"):
            diffusion_spans((line.replace("upSwiglu", "unknown") for line in diffusion_trace()), steps=2)
        rows = diffusion_spans(reversed(list(diffusion_trace())), steps=2)
        self.assertEqual(len(rows), 46)
        self.assertTrue(all(row == [70] + [10] * 7 + [15] * 7 for row in rows))

    def test_incomplete(self):
        with self.assertRaisesRegex(ValueError, "warmup"):
            diffusion_spans(list(diffusion_trace())[:-1], steps=2)
        with self.assertRaisesRegex(ValueError, "unexpected diffusion"):
            diffusion_spans((l for l in diffusion_trace() if "down" not in l), steps=2)
        with self.assertRaisesRegex(ValueError, "switched streams"):
            lines = list(diffusion_trace())
            lines[-1] = lines[-1].replace(" 6 0 ", " 5 0 ")
            diffusion_spans(lines, steps=2)

    def test_gap_union(self):
        lines = list(diffusion_trace())
        rows = diffusion_gaps(reversed(lines), steps=2)
        self.assertEqual(rows["within"], [(70, [])] * 46)
        self.assertEqual(rows["between"], [(3390, [3315])])
        # A second stream begins before the last token finishes and
        # continues across the next step's first two completions.
        lines.append("11660 15150 42 0 1 1 other")
        self.assertEqual(diffusion_gaps(lines, steps=2)["between"], [(3390, [])])
        with self.assertRaisesRegex(ValueError, "warmup"):
            diffusion_gaps(lines[7:], steps=2)
