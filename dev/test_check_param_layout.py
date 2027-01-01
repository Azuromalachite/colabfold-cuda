"""Pure-CPU unit tests for dev/check_param_layout.sh using a mocked nvcc and real g++.

Run from the repository root: python3 -m unittest dev/test_check_param_layout.py
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
CHECK_SH = REPO / "dev" / "check_param_layout.sh"

BAD_STRUCT = """\
#include <cstdint>
struct BadBase { alignas(64) uint64_t opaque[16]; int a = 0; };
struct BadDerived : BadBase { int b; };
int use_bad(BadDerived x) { return x.b; }
"""

GOOD_STRUCT = """\
#include <cstdint>
struct GoodBase { alignas(64) uint64_t opaque[16]; int a = 0; };
struct GoodDerived : GoodBase { alignas(alignof(GoodBase)) int b; };
int use_good(GoodDerived x) { return x.b; }
"""


def _find_bash():
    if os.name == "nt":
        candidates = [
            Path(r"C:\Program Files\Git\bin\bash.exe"),
            Path(r"C:\Program Files\Git\usr\bin\bash.exe"),
        ]
        git = shutil.which("git")
        if git:
            git_root = Path(git).resolve().parents[1]
            candidates.extend([git_root / "bin" / "bash.exe", git_root / "usr" / "bin" / "bash.exe"])
        for cand in candidates:
            if cand.is_file():
                return str(cand)
        found = shutil.which("bash")
        if found and "system32" not in found.lower():
            return found
        return None
    return shutil.which("bash")


def _to_shell_path(bash, path):
    p = str(path)
    if os.name != "nt":
        return p
    r = subprocess.run([bash, "-c", 'cygpath -u "$1"', "_", p], capture_output=True, text=True, check=True)
    return r.stdout.strip()


def _host_compiler():
    """The compiler check_param_layout.sh will use, so the suite gates on that one.

    The checker reads NVCC_CCBIN and treats a directory as holding g++ (see
    check_param_layout.sh, "cxx=${NVCC_CCBIN:-g++}" and the -d test below it).
    Looking only at g++ on PATH left the suite skipped on a host where the
    checker itself runs: NVCC_CCBIN pointed at a newer compiler and the suite
    never saw it.  The -ccbin flags are not mirrored here; this suite invokes
    the checker without them.
    """
    cand = os.environ.get("NVCC_CCBIN") or "g++"
    if os.path.isdir(cand):
        cand = os.path.join(cand, "g++")
    if os.path.sep in cand or (os.path.altsep and os.path.altsep in cand):
        # A path, not a name.  Make it absolute: the checker runs through bash
        # with its own working directory, so a relative one would resolve
        # somewhere else there than it does here.  Require it to be runnable
        # rather than merely present, so a non-executable file skips with a
        # reason instead of failing later inside the checker.
        cand = os.path.abspath(cand)
        return cand if os.access(cand, os.X_OK) and os.path.isfile(cand) else None
    return shutil.which(cand)


def _gxx_abi_version(gxx):
    r = subprocess.run(
        [gxx, "-dM", "-E", "-x", "c++", "-"],
        input="",
        capture_output=True,
        text=True,
        timeout=15,
    )
    if r.returncode != 0:
        return None
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] == "__GXX_ABI_VERSION":
            try:
                return int(parts[2])
            except ValueError:
                return None
    return None


class CheckParamLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bash = _find_bash()
        if not cls.bash:
            raise unittest.SkipTest("bash not found")
        cls.gxx = _host_compiler()
        if not cls.gxx:
            raise unittest.SkipTest(
                "g++ not found (NVCC_CCBIN=%r)" % os.environ.get("NVCC_CCBIN")
            )
        cls.host_abi = _gxx_abi_version(cls.gxx)
        if cls.host_abi is None or cls.host_abi < 1017:
            raise unittest.SkipTest(f"need host g++ with __GXX_ABI_VERSION >= 1017 (got {cls.host_abi})")
        cls.check_sh = _to_shell_path(cls.bash, CHECK_SH)
        cls.gxx_sh = _to_shell_path(cls.bash, cls.gxx)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.cuda_root = self.tmp / "fake_cuda"
        self.cuda_bin = self.cuda_root / "bin"
        self.cuda_bin.mkdir(parents=True)
        self.fake_bin = self.tmp / "fake_bin"
        self.fake_bin.mkdir()
        self._write_fake_nvcc()
        # The fake nvcc starts from ccbin="g++" and _run_check drops NVCC_CCBIN
        # from the child.  Without this, a case that installs no wrapper of its
        # own resolves g++ from PATH - the host default, which on a mixed host
        # is the older compiler setUpClass just rejected - and the run exits 2
        # at the ABI check before reaching what the case is about.  cuda_bin
        # comes after the explicit simulated-ABI wrappers in PATH, so a case
        # that does install one still wins.
        self._write_exec(
            self.cuda_bin / "g++",
            f'#!/usr/bin/env bash\nexec "{self.gxx_sh}" "$@"\n',
        )

    def _write_exec(self, path, content):
        path.write_text(content, encoding="utf-8", newline="\n")
        if os.name != "nt":
            path.chmod(0o755)

    def _write_fake_nvcc(self, fail_dryrun=False, fail_first_step=False):
        fail_block = 'echo "nvcc: simulated dryrun failure" >&2\nexit 1\n' if fail_dryrun else ""
        first_step = (
            'printf \'#$ false "%s/%s.cpp1.ii"\\n\' "$keep_dir" "$base"\n'
            if fail_first_step
            else ""
        )
        script = f"""#!/usr/bin/env bash
set -eu
{fail_block}keep_dir=""
out_file=""
unit=""
ccbin="g++"
extra_cxx=()
while [ $# -gt 0 ]; do
  case "$1" in
    --keep-dir) keep_dir="$2"; shift 2 ;;
    --keep-dir=*) keep_dir="${{1#*=}}"; shift ;;
    -o) out_file="$2"; shift 2 ;;
    -ccbin|--compiler-bindir) ccbin="$2"; shift 2 ;;
    -ccbin=*|--compiler-bindir=*) ccbin="${{1#*=}}"; shift ;;
    -Xcompiler) extra_cxx+=("$2"); shift 2 ;;
    -Xcompiler=*) extra_cxx+=("${{1#*=}}"); shift ;;
    -I*|-D*|-W*) extra_cxx+=("$1"); shift ;;
    *.cu) unit="$1"; shift ;;
    *) shift ;;
  esac
done
[ -d "$ccbin" ] && ccbin="$ccbin/g++"
base=$(basename "$unit" .cu)
q_extra=""
for f in "${{extra_cxx[@]}}"; do
  q_extra+=" $(printf '%q' "$f")"
done
printf '#$ PATH=%s\\n' "$PATH"
{first_step}printf '#$ %q -E -x c++%s "%s" -o "%s/%s.cpp1.ii"\\n' "$ccbin" "$q_extra" "$unit" "$keep_dir" "$base"
printf '#$ "/fake/cuda/nvvm/bin/cicc" --c++17 "%s/%s.cpp1.ii" -o "%s/%s.ptx"\\n' "$keep_dir" "$base" "$keep_dir" "$base"
printf '#$ ptxas "%s/%s.ptx" -o "%s/%s.cubin"\\n' "$keep_dir" "$base" "$keep_dir" "$base"
printf '#$ fatbinary --64 "%s/%s.cubin"\\n' "$keep_dir" "$base"
printf '#$ nvlink "%s/%s.cubin"\\n' "$keep_dir" "$base"
printf '#$ %q -c -x c++ -std=c++17%s "%s/%s.cpp1.ii" -o "%s"\\n' "$ccbin" "$q_extra" "$keep_dir" "$base" "$out_file"
printf '#$ rm "%s/%s.cpp1.ii"\\n' "$keep_dir" "$base"
"""
        self._write_exec(self.cuda_bin / "nvcc", script)

    def _make_gxx_wrapper(self, name, abi_flag):
        wrapper = self.fake_bin / name
        self._write_exec(wrapper, f'#!/usr/bin/env bash\nexec "{self.gxx_sh}" {abi_flag} "$@"\n')
        return wrapper

    def _run_check(self, unit, arch="80", extra_args=(), prepend_dirs=(), extra_env=None):
        env = dict(os.environ)
        env.pop("CUDA_HOME", None)
        env.pop("NVCC_CCBIN", None)
        if extra_env:
            env.update(extra_env)
        dirs_sh = [_to_shell_path(self.bash, d) for d in (*prepend_dirs, self.cuda_bin)]
        unit_sh = _to_shell_path(self.bash, unit)
        arg_list = " ".join(f'"{a}"' for a in extra_args)
        cmd = f'export PATH="{":".join(dirs_sh)}:$PATH"\nbash "{self.check_sh}" "{unit_sh}" "{arch}" {arg_list}'
        return subprocess.run(
            [self.bash, "-c", cmd],
            capture_output=True,
            text=True,
            cwd=str(REPO),
            env=env,
            timeout=30,
        )

    def test_rejects_gcc11_abi_version_instead_of_silent_pass(self):
        # Simulate Ubuntu 22.04 GCC 11 (__GXX_ABI_VERSION == 1016).
        self._make_gxx_wrapper("g++", "-fabi-version=16")
        unit = self.tmp / "bad.cu"
        unit.write_text(BAD_STRUCT, encoding="utf-8")
        r = self._run_check(unit, prepend_dirs=[self.fake_bin])
        self.assertEqual(r.returncode, 2, f"expected exit 2 on ABI 1016, got {r.returncode}: out={r.stdout!r} err={r.stderr!r}")
        self.assertNotIn("one layout", r.stdout)
        self.assertIn("__GXX_ABI_VERSION", r.stderr)

    def test_detects_real_abi16_vs_abi17_mismatch_and_clean_aligned_struct(self):
        self._make_gxx_wrapper("g++", "-fabi-version=17")
        bad = self.tmp / "bad_abi.cu"
        bad.write_text(BAD_STRUCT, encoding="utf-8")
        r_bad = self._run_check(bad, prepend_dirs=[self.fake_bin])
        self.assertEqual(r_bad.returncode, 1, f"expected exit 1 on layout mismatch: out={r_bad.stdout!r} err={r_bad.stderr!r}")
        self.assertIn("BadDerived::b", r_bad.stdout)
        self.assertNotIn("one layout", r_bad.stdout)

        good = self.tmp / "good_abi.cu"
        good.write_text(GOOD_STRUCT, encoding="utf-8")
        r_good = self._run_check(good, prepend_dirs=[self.fake_bin])
        self.assertEqual(r_good.returncode, 0, f"expected exit 0 on aligned struct: out={r_good.stdout!r} err={r_good.stderr!r}")
        self.assertIn("one layout", r_good.stdout)

    def test_paths_containing_tool_names_not_dropped(self):
        unit_dir = self.tmp / "ptxas_cicc_dir"
        unit_dir.mkdir()
        unit = unit_dir / "unit.cu"
        unit.write_text(GOOD_STRUCT, encoding="utf-8")
        tmp_dir = self.tmp / "fatbinary_nvlink_tmp"
        tmp_dir.mkdir()
        r = self._run_check(unit, extra_env={"TMPDIR": _to_shell_path(self.bash, tmp_dir)})
        self.assertEqual(r.returncode, 0, f"tool-named path dropped host cmd: out={r.stdout!r} err={r.stderr!r}")
        self.assertIn("one layout", r.stdout)

    def test_forwards_cupti_include_and_extra_flags_without_dead_lf_af3_all(self):
        cupti_inc = self.cuda_root / "extras" / "CUPTI" / "include"
        cupti_inc.mkdir(parents=True)
        (cupti_inc / "cupti.h").write_text("#define FAKE_CUPTI_OK 1\n", encoding="utf-8")
        unit = self.tmp / "cupti_unit.cu"
        unit.write_text(
            """\
#include <cupti.h>
#ifdef LF_AF3_ALL
#error dead LF_AF3_ALL macro should not be defined
#endif
#if !defined(FAKE_CUPTI_OK) || !defined(EXTRA_FLAG)
#error missing CUPTI include or forwarded extra flag
#endif
int ok() { return FAKE_CUPTI_OK + EXTRA_FLAG; }
""",
            encoding="utf-8",
        )
        r = self._run_check(unit, arch="80", extra_args=("-DEXTRA_FLAG=1",))
        self.assertEqual(r.returncode, 0, f"CUPTI/extra flags failed: out={r.stdout!r} err={r.stderr!r}")
        self.assertIn("one layout", r.stdout)

    def test_non_wabi_warning_mentioning_wabi_not_false_positive(self):
        unit = self.tmp / "Wabi_named.cu"
        unit.write_text(
            """\
#warning "Wabi substring in unrelated diagnostic"
int f() { return 0; }
""",
            encoding="utf-8",
        )
        r = self._run_check(unit)
        self.assertEqual(r.returncode, 0, f"non-Wabi warning caused false positive: out={r.stdout!r} err={r.stderr!r}")
        self.assertIn("one layout", r.stdout)

    def test_failed_dryrun_and_earlier_host_step_exit_2(self):
        unit = self.tmp / "unit.cu"
        unit.write_text(GOOD_STRUCT, encoding="utf-8")

        self._write_fake_nvcc(fail_dryrun=True)
        r_dry = self._run_check(unit)
        self.assertEqual(r_dry.returncode, 2, f"failed dryrun should exit 2: out={r_dry.stdout!r} err={r_dry.stderr!r}")
        # exit 2 is also what an ABI-1016 host returns before either simulated
        # failure runs, so assert the reason and not only the code (ORBIT)
        self.assertIn("nvcc --dryrun failed", r_dry.stderr)

        self._write_fake_nvcc(fail_first_step=True)
        r_step = self._run_check(unit)
        self.assertEqual(r_step.returncode, 2, f"failed earlier host step should exit 2: out={r_step.stdout!r} err={r_step.stderr!r}")
        self.assertIn("the host half did not compile", r_step.stderr)

    def test_ccbin_override_checks_selected_compiler_abi(self):
        gxx11 = self._make_gxx_wrapper("g++-11-sim", "-fabi-version=16")
        unit = self.tmp / "bad.cu"
        unit.write_text(BAD_STRUCT, encoding="utf-8")
        r = self._run_check(unit, extra_args=("-ccbin", _to_shell_path(self.bash, gxx11)))
        self.assertEqual(r.returncode, 2, f"-ccbin ABI 1016 should exit 2: out={r.stdout!r} err={r.stderr!r}")
        self.assertIn("__GXX_ABI_VERSION", r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
