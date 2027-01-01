"""Saved resource dumps, no CUDA installation needed."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).with_name("resusage.py")
A = """Fatbin elf code:
arch = sm_80
Resource usage:
 Common:
  GLOBAL:0
 Function _Z7aliveKv:
  REG:128 STACK:16 SHARED:1024 LOCAL:0 CONSTANT[0]:560
"""
B = """Fatbin elf code:
arch = sm_90a
  Function : _Z7aliveKv
  REG:64 STACK:0 SHARED:0 LOCAL:0
"""
COMMON = """Fatbin elf code:
arch = sm_80
 Common:
  GLOBAL:0
Fatbin ptx code:
arch = sm_90
"""


class ResourceTests(unittest.TestCase):
    def invoke(self, expected, *args, before=A, after=None):
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for i, text in enumerate([before] if after is None else [before, after]):
                file = Path(tmp) / str(i)
                file.write_text(text)
                files.append(str(file))
            proc = subprocess.run([sys.executable, "-I", str(TOOL), "--json", *args, *files],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, expected, (proc.stderr, proc.stdout))
            if expected == 2:
                self.assertIn("error:", proc.stderr)
                self.assertNotIn("Traceback", proc.stderr)
            else:
                return json.loads(proc.stdout)

    def test_image_numbers_count_elf_images_including_empty_ones(self):
        data = self.invoke(0, "--kernel", "aliveK", "--arch", "sm_90a",
                           "--expect-present", before=A + COMMON + B)
        self.assertEqual([(r["image"], r["arch"], r["REG"]) for r in data["selected"]],
                         [(2, "sm_90a", 64)])

    def test_absence_requires_decodable_rows(self):
        self.invoke(0, "--kernel", "other", "--expect-absent")
        self.invoke(1, "--kernel", "other", "--expect-present")
        self.invoke(1, "--kernel", "aliveK", "--expect-absent")
        for bad in ("", COMMON, A + B.split("  REG")[0], A + B.split(" LOCAL")[0],
                    A + B.replace("arch = sm_90a", ""), A.split("  REG")[0] + B,
                    A + B.replace("LOCAL:0", "LOCAL:0bad"), A + "  REG:12\n"):
            with self.subTest(dump=bad):
                self.invoke(2, "--kernel", "other", "--expect-absent", before=bad)
        self.invoke(2, "--arch", "sm_90a", "--kernel", "other", "--expect-absent")
        self.invoke(2, "--expect-present")

    def test_check_every_occurrence(self):
        rows = self.invoke(1, "--no-frame", before=A + B)["violations"]
        self.assertEqual([r["STACK"] for r in rows], [16])
        self.invoke(0, "--no-frame", before=B)
        self.invoke(0, "--reg-headroom", "127")
        self.invoke(1, "--reg-headroom", "128")
        self.invoke(2, "--match", "miss", "--no-frame")
        self.invoke(2, "--compare", "--no-frame", after=B)
        self.invoke(2, "--compare", "--reg-headroom", "8", after=B)

    def test_change_below_max_and_missing_image(self):
        for new in (A, A + B.replace("REG:64", "REG:96")):
            out = self.invoke(0, "--compare", before=A + B, after=new)
            self.assertEqual([(r["arch"], r["REG"]) for r in out["removed"]], [("sm_90a", 64)])
            self.assertEqual([r["REG"] for r in out["added"]], [] if new == A else [96])

    def test_raw_names_repetition_and_same_target(self):
        name1 = "_GLOBAL__N__11111111_K"
        name2 = "_GLOBAL__N__22222222_K"
        first = A.replace("_Z7aliveKv", name1)
        second = B.replace("_Z7aliveKv", name2).replace("sm_90a", "sm_80")
        out = self.invoke(0, "--compare", before=first + second,
                          after=first + second.replace("REG:64", "REG:96"))
        self.assertEqual([(r["name"], r["REG"]) for r in out["added"]], [(name2, 96)])
        out = self.invoke(0, "--compare", before=A + A, after=A)
        self.assertEqual([r["image"] for r in out["removed"]], [1])


if __name__ == "__main__":
    unittest.main()
