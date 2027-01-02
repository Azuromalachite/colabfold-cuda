"""Local Git fixture for replay_docs.py. No remote or GPU required."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


REPLAY = Path(__file__).resolve().with_name("replay_docs.py")
DOC = "dev/notes with spaces.md"
BASE = "# Existing\n\n~~~text\n## Exact\n~~~\n"
PART = "## Exact\n\n````md\n## Example\n```\n````\n### Child\n- item\n"
SOURCE = "## Exact match\nwrong\n\n" + PART + "\n# End\nwrong\n"


class Replay(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        (self.dir / "dev").mkdir()
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.env.update(GIT_AUTHOR_NAME="Test", GIT_COMMITTER_NAME="Test",
                        GIT_AUTHOR_EMAIL="test@example.org", GIT_COMMITTER_EMAIL="test@example.org")
        self.git("init", "-q")
        (self.dir / "other").write_text("original\n")
        self.snapshot("faster", BASE)
        self.git("branch", "_replay")
        self.snapshot("topic", SOURCE)
        self.git("checkout", "-q", "--detach", "origin/faster")
        (self.dir / "other").write_text("staged\n")
        self.git("add", "other")
        (self.dir / "other").write_text("unstaged\n")

    def git(self, *args, data=None):
        return subprocess.check_output(["git", *args], cwd=self.dir, env=self.env, input=data)

    def snapshot(self, name, body):
        (self.dir / DOC).write_bytes(body.encode())
        self.git("add", DOC, "other")
        self.git("commit", "-qm", name)
        self.git("update-ref", "refs/remotes/origin/" + name, "HEAD")

    def state(self):
        return (self.git("show-ref", "--head"), (self.dir / ".git/HEAD").read_bytes(),
                (self.dir / ".git/index").read_bytes(), (self.dir / "other").read_bytes(),
                (self.dir / DOC).read_bytes())

    def check(self, code, path=DOC):
        before = self.state()
        result = subprocess.run([sys.executable, str(REPLAY), "topic", path, "## Exact"],
                                cwd=self.dir / "dev", env=self.env, capture_output=True)
        self.assertEqual(self.state(), before)
        self.assertEqual(result.returncode, code, result.stderr)
        if code:
            self.assertEqual(result.stdout, b"")
        return result.stdout

    def test_additions(self):
        patch = self.check(0)
        self.git("apply", "--check", "-", data=patch)
        self.git("apply", "-", data=patch)
        self.assertEqual((self.dir / DOC).read_bytes(), (BASE + "\n" + PART).encode())

    def test_refusals(self):
        self.check(1, "dev/missing.md")
        for source in (PART + PART, "## Exact suffix\n", PART + "~~~\n"):
            self.snapshot("topic", source)
            self.check(1)

    def test_upstream(self):
        self.snapshot("faster", BASE + "\n" + PART)
        self.check(2)
        for body in (PART + "changed\n", PART + PART, "# No final newline", "```\n"):
            self.snapshot("faster", body)
            self.check(1)


if __name__ == "__main__":
    unittest.main()
