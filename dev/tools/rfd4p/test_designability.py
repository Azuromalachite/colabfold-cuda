import os
import sys
import tempfile
import unittest

import designability


FAKE_SERVER = """import os, sys, time
jobs = sys.argv[1]
print("serving", flush=True)
while True:
    if os.path.exists(os.path.join(jobs, "~quit.job")):
        open(os.path.join(jobs, "quit_seen"), "w").write("yes")
        sys.exit(0)
    for name in sorted(os.listdir(jobs)):
        if name.endswith(".job") and not name.startswith("~"):
            stem = os.path.join(jobs, name[:-4])
            open(stem + ".log", "w").write("simulated fold failure\\n")
            open(stem + ".done", "w").write("1\\n")
            os.remove(os.path.join(jobs, name))
    time.sleep(0.01)
"""


class DesignabilityServerCleanupTests(unittest.TestCase):
    def test_failed_job_checks_exit_code_and_quits_resident_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "ef2")
            jobs = os.path.join(root, "jobs")
            os.makedirs(jobs)
            server_py = os.path.join(tmp, "fake_server.py")
            with open(server_py, "w") as f:
                f.write(FAKE_SERVER)
            design_pdb = os.path.join(tmp, "design.pdb")
            with open(design_pdb, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n")

            with self.assertRaises(RuntimeError) as ctx:
                designability.refold_designs(
                    [sys.executable, server_py, jobs],
                    root,
                    jobs,
                    [("off", 1, design_pdb)],
                    cwd=tmp,
                )
            self.assertIn("failed (exit 1", str(ctx.exception))
            self.assertTrue(os.path.exists(os.path.join(jobs, "quit_seen")))


if __name__ == "__main__":
    unittest.main()
