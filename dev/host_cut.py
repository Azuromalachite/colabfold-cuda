#!/usr/bin/env python3
"""A copy of the CUDA sources with the bodies of their host functions taken out, for the kernel parts of a build.

A part (<port>/src/kshard<N>_tu.cu) exists for its kernels, which src/kshard_forms/<N>.inc names one by one. The host code
of the driver's headers is compiled in the driver's own units; in a part it costs 20-50 s of parsing and instantiating and
is thrown away at the link. `inline void f(int a) { ... }` becomes `inline void f(int a);` here, on the same lines, so
messages keep their line numbers. Left whole: kernels and device functions, constexpr functions, structs, members defined
outside their class, functions that are not inline, static or a template (one part alone defines them for the program), macros,
one-line bodies that call nothing, and host templates under 40 lines (what stays whole may use these two).

    dev/host_cut.py <repository> <copy>      start with a new or empty output directory
"""
import glob, hashlib, json, os, re, sys, tempfile
from multiprocessing import Pool

PORTS = ('af3', 'ef2', 'af2', 'bioemu2', 'rfd4p', 'plm', 'msap', 'mfold')
SHORT = 40

_DEFINE = re.compile(r'#[ \t]*define[ \t]+(\w+)(?:\([^)]*\))?[ \t]+((?:[^\n\\]|\\\r?\n|\\[^\n]?)*)')
_WORD = re.compile(r'\w+')
_COMMENTS = re.compile(r'//(?:[^\n\\]|\\\r?\n|\\[^\n]?)*|/\*.*?\*/', re.S)
_HEAD_COND = re.compile(r'^[ \t]*#[ \t]*(?:if|ifdef|ifndef|elif|else|endif)\b(?:[^\n\\]|\\\r?\n|\\[^\n]?)*$', re.M)
_GHEAD_DIR = re.compile(r'^[ \t]*#(?:[^\n\\]|\\\r?\n|\\[^\n]?)*$', re.M)
_DIR_SCAN_RE = re.compile(r'[/"\'#]')
_COMMENT_LIT_RE = re.compile(r'[/"\']')
_HEX_DIGITS = frozenset('0123456789abcdefABCDEF')
_CLOSE_RE = {
    ('{', '}'): re.compile(r'[/"\'#(){}]'),
    ('(', ')'): re.compile(r'[/"\'#()]'),
}
_CUT_RE = re.compile(r'[/"\'#();{}]')
_KEEP_TU = re.compile(r'^(?:kshard\d+_tu\.cu|.*_driver_tu\.cu)$')
_PRELOADED = {}


def strip_head(s):
    """Strip comments and conditional preprocessor lines from a function head for classification."""
    return _HEAD_COND.sub('', _COMMENTS.sub(' ', s)).strip()


def macro_users(texts):
    """Reverse dependency map token -> {macro names whose #define body mentions token}."""
    users = {}
    find_def = _DEFINE.finditer
    find_w = _WORD.findall
    for text in texts:
        if '#' not in text or 'define' not in text:
            continue
        for m in find_def(text):
            s = m.start()
            nl = text.rfind('\n', 0, s)
            if nl + 1 < s and text[nl + 1:s].strip():
                continue
            name = m.group(1)
            for token in find_w(m.group(2)):
                users.setdefault(token, set()).add(name)
    return users


def resolve_macros(users, seeds):
    """All macro names transitively expanding to any name in seeds."""
    names = set(seeds)
    todo = list(names)
    while todo:
        for name in users.get(todo.pop(), ()):
            if name not in names:
                names.add(name)
                todo.append(name)
    return names


def device_macros(texts):
    """The macros that stand for __device__ or __global__ (FL90_DEVI and the like)."""
    return resolve_macros(macro_users(texts), ('__device__', '__global__'))


_RAW_STRING_OPEN = re.compile(r'"([^()\\\s]{0,16})\(')


def _is_raw_string_prefix(t, i):
    for prefix in ('u8R', 'uR', 'UR', 'LR', 'R'):
        start = i - len(prefix)
        if start >= 0 and t.startswith(prefix, start):
            return start == 0 or not (t[start - 1].isalnum() or t[start - 1] == '_')
    return False


def _line_continued(t, nl):
    """Whether the physical line ending at newline index `nl` ends with a backslash (LF or CRLF)."""
    k = nl - 1
    if k >= 0 and t[k] == '\r':
        k -= 1
    return k >= 0 and t[k] == '\\'


def _is_digit_sep(t, i):
    """Whether a single quote at `i` is a C++14 numeric digit separator rather than a char literal."""
    if not (i and i + 2 < len(t) and t[i - 1] in _HEX_DIGITS and t[i + 1] in _HEX_DIGITS and t[i + 2] != "'"):
        return False
    k = i - 1
    while k >= 0 and (t[k].isalnum() or t[k] in "_'"):
        k -= 1
    if k >= 0 and t[k] == '.':
        k -= 1
        while k >= 0 and (t[k].isalnum() or t[k] in "_'"):
            k -= 1
        start = k + 1
        return t[start].isdigit() or (t[start] == '.' and start + 1 < len(t) and t[start + 1].isdigit())
    return t[k + 1].isdigit()


def skip(t, i):
    """The end of the comment, string, character or directive that starts at i, or 0."""
    c = t[i]
    if c == '/':
        if t.startswith('//', i):
            j = i + 2
            while True:
                j = t.find('\n', j)
                if j < 0:
                    return len(t)
                if not _line_continued(t, j):
                    return j
                j += 1
        if t.startswith('/*', i):
            j = t.find('*/', i + 2)
            return len(t) if j < 0 else j + 2
        return 0
    if c == '"' and _is_raw_string_prefix(t, i):
        m = _RAW_STRING_OPEN.match(t, i)
        if m:
            tag = m[1]
            j = t.find(')' + tag + '"', m.end())
            return len(t) if j < 0 else j + len(tag) + 2
    if c == '"' or c == "'":
        if c == "'" and _is_digit_sep(t, i):
            return i + 1                       # 1'000'000
        j = i + 1
        while j < len(t) and t[j] != c:
            if t[j] == '\\':
                j += 3 if j + 2 < len(t) and t[j + 1] == '\r' and t[j + 2] == '\n' else 2
            else:
                j += 1
        return min(j + 1, len(t))
    if c == '#' and not t[t.rfind('\n', 0, i) + 1:i].strip():
        j = i
        while True:
            j = t.find('\n', j)
            if j < 0:
                return len(t)
            if not _line_continued(t, j):
                return j
            j += 1
    return 0


def closing(t, i, open_c='{', close_c='}'):
    """The bracket that closes the one at i, as the first branch of every #if has it (a bracket may stand in one branch only)."""
    depth, open_ifs = 0, []
    n = len(t)
    pat = _CLOSE_RE.get((open_c, close_c))
    if pat is None:
        pat = re.compile('[' + re.escape('/"\'#' + open_c + close_c) + ']')
    search = pat.search
    while i < n:
        m = search(t, i)
        if m is None:
            return -1
        i = m.start()
        j = skip(t, i)
        if j:
            if t[i] == '#':
                w = re.match(r'#[ \t]*(\w*)', t[i:j])[1]
                if w in ('if', 'ifdef', 'ifndef'):
                    open_ifs.append([depth, None])
                elif w in ('else', 'elif'):
                    if not open_ifs:           # the head itself stands in the branches
                        depth = 0
                    else:
                        if open_ifs[-1][1] is None:
                            open_ifs[-1][1] = depth
                        depth = open_ifs[-1][0]
                elif w == 'endif' and open_ifs:
                    first = open_ifs.pop()[1]
                    depth = depth if first is None else first
            i = j
            continue
        c = t[i]
        if depth == 0 and open_c == '{' and c == '(':     # the head again, in another branch: a default's {} is no body
            e = closing(t, i, '(', ')')
            if e < 0:
                return -1
            i = e + 1
            continue
        if c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def bare(pattern, s):
    while True:
        r = re.sub(pattern, '', s)
        if r == s:
            return s
        s = r


def host_function(head, device):
    """Whether a brace after `head` opens the body of a host function that can stand as a declaration."""
    p, words = head.find('('), set(re.findall(r'\w+', head))
    if p <= 0 or not words & {'inline', 'static', 'template', 'LF_ONCE_O', 'LF_ONCE_H', 'LF_ONCE_T', 'LF_ONCE_P'} or words & {'for', 'if', 'while', 'switch', 'else', 'do', 'catch', 'return', 'constexpr', 'enum', 'union', 'operator', 'using', '__attribute__'} or words & device:
        return False
    flat = bare(r'\([^()]*\)', head)           # without argument lists
    plain = bare(r'<[^<>]*>', flat)            # ... and template lists
    name = bare(r'<[^<>]*>', head[:p])
    return ('=' not in plain and re.search(r'\)\s*(const|noexcept)?\s*$', head) is not None
            and not re.match(r'^(static\s+|template\s*)*(struct|class)\s+\w+\s*(:|$|final)', plain)
            and not re.search(r'\bauto\b', head[:p]) and not re.search(r'\bclass\b', name)
            and not re.search(r'::\s*~?\w+\s*$', head[:p]))


def _has_unclosed_block_comment(s):
    """Whether a directive slice `s` opens a `/*` comment that stays open past its end."""
    i, n = 0, len(s)
    search = _COMMENT_LIT_RE.search
    while i < n:
        m = search(s, i)
        if m is None:
            return False
        i = m.start()
        if s.startswith('/*', i):
            end = s.find('*/', i + 2)
            if end < 0:
                return True
            i = end + 2
            continue
        j = skip(s, i)
        i = j if j else i + 1
    return False


def _scan_directives(body, start=0):
    """Scan real preprocessor directives in `body[start:]`, ignoring comments and literals."""
    directives = []
    i, n = start, len(body)
    search = _DIR_SCAN_RE.search
    while i < n:
        m = search(body, i)
        if m is None:
            break
        i = m.start()
        j = skip(body, i)
        if j:
            if body[i] == '#':
                dtext = body[i:j]
                if _has_unclosed_block_comment(dtext[1:]):
                    return None
                km = re.match(r'#[ \t]*(\w+)', dtext)
                directives.append((i, j, km[1] if km else ''))
            i = j
            continue
        if body[i] == '#':
            return None
        i += 1
    return directives


def declaration(body):
    """What stands for a body: `;` on as many lines, with the macros it defines (code after it may read them)."""
    # A raw literal may hold e.g. a line starting with "#define". Keep the
    # function intact rather than promote that text to a real macro.
    if 'R"' in body and re.search(r'^[ \t]*#', body, re.M) and re.search(r'(?<!\w)(?:u8|L|u|U)?R"', body):
        return None
    lines = body.split('\n')
    two = re.match(r'\{[ \t]*(//[^\n]*)?\r?\n([ \t]*#[ \t]*else[^\n]*\n)([^{}]*)\{([ \t]*(//[^\n]*)?\r?\n[ \t]*#[ \t]*endif[^\n]*\n)', body)
    if two:                                    # one body under the two heads of an #if
        head_dirs = _scan_directives(two[3])
        directives = _scan_directives(body, two.end())
        if head_dirs is None or directives is None:
            return None
        if any(kw in ('include', 'define', 'undef') for _, _, kw in head_dirs):
            return None
        depth = 0
        for _, _, kw in directives:
            if kw in ('include', 'define', 'undef'):
                return None
            depth += kw.startswith('if') - (kw == 'endif')
            if depth < 0:
                return None
        if depth:
            return None
        r = ';\n' + two[2] + two[3] + ';' + two[4]
        return r + '\n' * (len(lines) - 1 - r.count('\n'))
    directives = _scan_directives(body)
    if directives is None:
        return None
    depth, whole = 0, True
    for _, _, kw in directives:
        # A header included inside a body may define a macro for later
        # kernels. Leave the whole function alone instead of moving the include.
        if kw == 'include':
            return None
        depth += kw.startswith('if') - (kw == 'endif')
        if depth < 0:
            return None
        whole = whole and kw not in ('define', 'undef')
    if depth:
        return None
    if whole:
        return ';' + '\n' * (len(lines) - 1)
    keep_lines = set()
    for ds, de, _ in directives:
        l0 = body.count('\n', 0, ds)
        l1 = body.count('\n', 0, de)
        keep_lines.update(range(l0, l1 + 1))
    kept = [';'] + [l if idx in keep_lines else '' for idx, l in enumerate(lines[1:], 1)]
    return '\n'.join(kept)


def is_nontemplate_global(head):
    """Non-template, non-static __global__ definition that must live only in half 1 of a halved shard."""
    words = set(re.findall(r'\w+', head))
    return '__global__' in words and 'template' not in words and 'static' not in words


def split_kshard_forms(t, part_num):
    """Partition explicit template kernel forms between LF_KSHARD_HALF 1 and 2; keep balanced #if blocks intact."""
    header, h1, h2 = [], [], []
    lines = t.splitlines()
    i, n, idx = 0, len(lines), 0
    while i < n:
        line = lines[i]
        s = line.lstrip()
        if s.startswith('#'):
            # Keep a balanced #if/#ifdef/#ifndef ... #endif block atomic inside one half; bail on other directives.
            m = re.match(r'^#[ \t]*(if|ifdef|ifndef)\b', s)
            if not m:
                return t
            block = [line]
            depth = 1
            i += 1
            while i < n and depth > 0:
                bl = lines[i]
                bs = bl.lstrip()
                if bs.startswith('#'):
                    dm = re.match(r'^#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b', bs)
                    if not dm:
                        return t
                    kw = dm.group(1)
                    if kw in ('if', 'ifdef', 'ifndef'):
                        depth += 1
                    elif kw == 'endif':
                        depth -= 1
                block.append(bl)
                i += 1
            if depth != 0:
                return t
            take_h1 = (idx % 3 == 0) if part_num == 6 else (idx % 2 == 0)
            (h1 if take_h1 else h2).extend(block)
            idx += 1
            continue
        if s.startswith('template __global__'):
            # Part 6 half 1 also compiles ~300 non-template kernels; weight its template slice lighter.
            take_h1 = (idx % 3 == 0) if part_num == 6 else (idx % 2 == 0)
            (h1 if take_h1 else h2).append(line)
            idx += 1
        else:
            header.append(line)
        i += 1
    if not h1 or not h2:
        return t
    orig = t.rstrip('\n')
    out = ['#if !defined(LF_KSHARD_HALF)', orig, '#elif LF_KSHARD_HALF == 1'] + header + h1
    out += ['#elif LF_KSHARD_HALF == 2'] + header + h2 + ['#endif']
    return '\n'.join(out) + '\n'


def cut(t, device, half_guard=False):
    i = last = start = stmt_start = 0
    n = len(t)
    out = []
    search = _CUT_RE.search
    while i < n:
        m = search(t, i)
        if m is None:
            break
        i = m.start()
        j = skip(t, i)
        if j:
            if t[i] == '#' and not t.startswith('#if LF_BODY_', i):     # (af3/src/host_once.h: a guard between a host function's head and its body)
                start = j
            i = j
            continue
        c = t[i]
        if c == '(':                           # an argument list, with the braces of its defaults
            e = closing(t, i, '(', ')')
            i = n if e < 0 else e + 1
            continue
        if c in ';}':
            start = stmt_start = i + 1
        if c != '{':
            i += 1
            continue
        head = strip_head(t[start:i])
        if re.match(r'^(inline\s+)?namespace\b|^extern\s+"C"$', head):
            i += 1
            start = stmt_start = i
            continue
        e = closing(t, i)
        if e < 0:
            raise ValueError(f'no end for the brace on line {t.count(chr(10), 0, i) + 1}')
        body = t[i:e + 1]
        small = (body.count('\n') < SHORT and re.match(r'(static\s+)?template\b', head)
                 or '\n' not in body and '(' not in body)
        if host_function(head, device) and not small:
            d = declaration(body)
            if d is not None:
                out += [t[last:i], d]
                last = e + 1
        elif half_guard:
            ghead = _GHEAD_DIR.sub('', _COMMENTS.sub(' ', t[stmt_start:i])).strip()
            if is_nontemplate_global(ghead):
                out += [t[last:i], '\n#if !defined(LF_KSHARD_HALF) || LF_KSHARD_HALF == 1\n',
                        body, '\n#else\n;\n#endif\n']
                last = e + 1
        i = start = stmt_start = e + 1
    return ''.join(out) + t[last:]


def one(job):
    src, dst, device = job[:3]
    mode = job[3] if len(job) > 3 else None
    t = _PRELOADED.get(src)
    if t is None:
        with open(src, encoding='utf-8', errors='surrogateescape') as f:
            t = f.read()
    if isinstance(mode, tuple) and mode[0] == 'forms':
        t = split_kshard_forms(t, mode[1])
    elif device is not None:
        t = cut(t, device, half_guard=(mode == 'half_guard'))
    try:
        with open(dst, encoding='utf-8', errors='surrogateescape') as f:
            if f.read() == t:
                return
    except OSError:
        pass
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = f'{dst}.{os.getpid()}'
    with open(tmp, 'w', encoding='utf-8', errors='surrogateescape') as f:
        f.write(t)
    os.replace(tmp, dst)


def collect_files(root):
    """Collect headers, inc files, drivers and kernel shards (skip standalone *_tu.cu and non-src tests)."""
    jobs = {}
    for top in PORTS + tuple('cpp/' + p for p in PORTS) + ('cpp/featurise', 'cpp/rfd4p/featurise', 'cpp/relax', 'cpp', '.'):
        for d in ('', 'src', 'src/kshard_forms') if os.path.basename(top) in PORTS else ('',):
            for f in glob.glob(os.path.join(root, top, d, '*')):
                if not (f.endswith(('.cuh', '.h', '.hpp', '.cu', '.inc')) and os.path.isfile(f)):
                    continue
                rel = os.path.normpath(os.path.relpath(f, root))
                p = rel.replace(os.sep, '/')
                if p.endswith('.cu'):
                    if '/src/' not in p:
                        continue
                    bn = os.path.basename(p)
                    if bn.endswith('_tu.cu') and not _KEEP_TU.match(bn):
                        continue
                jobs[rel] = None
    return jobs


def file_sha256(*paths, extra=''):
    h = hashlib.sha256()
    for p in paths:
        with open(p, 'rb') as f:
            h.update(f.read())
        h.update(b'\0')
    if extra:
        h.update(extra.encode('utf-8'))
    return h.hexdigest()


def load_cache(path):
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_cache(copy, filename, data):
    path = os.path.join(copy, filename)
    with tempfile.NamedTemporaryFile(mode='w', dir=copy, delete=False) as f:
        json.dump(data, f)
    os.replace(f.name, path)


def prepare_copy(root, copy, jobs):
    """Reserve output names before workers start. Only forget files we wrote."""
    root, copy = os.path.realpath(root), os.path.realpath(copy)
    if not jobs or os.path.commonpath((root, copy)) == copy:
        raise ValueError('host_cut needs a source tree and a separate output directory')
    os.makedirs(copy, exist_ok=True)
    path = os.path.join(copy, '.host-cut-files.json')
    try:
        with open(path) as f:
            previous = set(json.load(f))
    except FileNotFoundError:
        if os.listdir(copy):
            raise ValueError(f'{copy}: expected an empty directory for the first host cut')
        previous = set()
    current = set(jobs)
    if previous == current:
        return
    for name in current - previous:
        if os.path.lexists(os.path.join(copy, name)):
            raise ValueError(f'{name}: already exists outside the host cut')
    if previous - current:
        for d, _, names in os.walk(copy):
            for name in names:
                p = os.path.join(d, name)
                rel = os.path.relpath(p, copy)
                if rel in previous and rel not in current:
                    os.remove(p)
    # A later invocation can identify partial output after an interrupted cut.
    with tempfile.NamedTemporaryFile(mode='w', dir=copy, delete=False) as f:
        json.dump(sorted(current), f)
    os.replace(f.name, path)


def main(root, copy, half_forms=False, widths=None, models=None):
    jobs = collect_files(root)
    script_key = file_sha256(os.path.abspath(__file__), extra=f'half={int(half_forms)}')
    raw, shas = {}, {}
    for f in jobs:
        src = os.path.join(root, f)
        with open(src, 'rb') as h:
            data = h.read()
        if (widths is not None or models is not None) and re.match(r'^af3/src/kshard_forms/\d+\.inc$', f.replace(os.sep, '/')):      # (build.sh --models=)
            data = model_build.filter_forms(data.decode('utf-8', errors='surrogateescape'), widths, models).encode('utf-8', errors='surrogateescape')
        raw[f] = data
        shas[f] = hashlib.sha256(data).hexdigest()

    cache_path = os.path.join(copy, '.host-cut-cache.json')
    cache = load_cache(cache_path)
    if (cache.get('script_key') == script_key and cache.get('files') == shas
            and os.path.isfile(os.path.join(copy, '.host-cut-files.json'))
            and all(os.path.isfile(os.path.join(copy, f)) for f in jobs)):
        print(f'{len(jobs)} files, {cache.get("n_device", 0)} device macros (cached)')
        return

    texts = {f: raw[f].decode('utf-8', errors='surrogateescape') for f in jobs}
    device = device_macros(texts.values())
    full_key = hashlib.sha256((script_key + '\0' + ','.join(sorted(device))).encode('utf-8')).hexdigest()
    prepare_copy(root, copy, jobs)
    prev_files = cache.get('files', {}) if cache.get('full_key') == full_key else {}

    cutting = tuple(f'{c}{p}/src/' for p in PORTS for c in ('', 'cpp/')) + ('plm/',)
    work = []
    _PRELOADED.clear()
    try:
        for f in jobs:
            src, dst = os.path.join(root, f), os.path.join(copy, f)
            if prev_files.get(f) == shas[f] and os.path.isfile(dst):
                continue
            _PRELOADED[src] = texts[f]
            if half_forms and re.match(r'^af3/src/kshard_forms/[1-6]\.inc$', f.replace(os.sep, '/')):
                pnum = int(os.path.splitext(os.path.basename(f))[0])
                work.append((src, dst, None, ('forms', pnum)))
            elif f.startswith(cutting) and f.endswith(('.cuh', '.cu')):
                work.append((src, dst, device, 'half_guard' if half_forms else None))
            else:
                work.append((src, dst, None, None))
        work.sort(key=lambda w: -len(_PRELOADED[w[0]]))
        if len(work) <= 8:
            for w in work:
                one(w)
        else:
            with Pool(min(16, os.cpu_count() or 1, len(work))) as pool:
                for _ in pool.imap_unordered(one, work):
                    pass
    finally:
        _PRELOADED.clear()
    save_cache(copy, '.host-cut-cache.json', {
        'script_key': script_key,
        'full_key': full_key,
        'n_device': len(device) - 2,
        'files': shas,
    })
    print(f'{len(jobs)} files, {len(device) - 2} device macros')


if __name__ == '__main__':
    args = sys.argv[1:]
    half_forms, widths, models = False, None, None
    while args and args[0].startswith('--'):
        a = args.pop(0)
        if a == '--half-forms':
            half_forms = True
        elif a.startswith('--widths='):      # (the pair widths of 256 and more that the build's models have: dev/model_build.py)
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import model_build
            widths = [int(w) for w in a[9:].split(',') if w]
        elif a.startswith('--models='):
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import model_build
            models = model_build.parse(a[9:])
            widths = model_build.widths(models)
        else:
            sys.exit(f'host_cut.py: unknown flag {a}')
    main(args[0], args[1], half_forms=half_forms, widths=widths, models=models)
