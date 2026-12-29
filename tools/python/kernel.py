import ast, builtins, contextlib, io, json, os, re, signal, subprocess, sys, tempfile, traceback, types
import _thread, math, shutil, threading, time

LIMIT = 6000
TIMEOUT = int(sys.argv[1]) if len(sys.argv) > 1 else 120
CHANNEL = None
REQUESTS = None


def _clip(text, limit=LIMIT):
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + f"\n[... {len(text) - limit} chars cut; the whole text is in the value returned ...]\n" + text[-half:]


class Out(str):
    pass


class ToolError(Exception):
    pass


class TimedOut(BaseException):
    pass


def _tool(name, arguments):
    left = _alarm(0)
    try:
        CHANNEL.write(json.dumps({"call": name, "arguments": arguments}) + "\n")
        CHANNEL.flush()
        answer = json.loads(REQUESTS.readline())
    finally:
        if left:
            _alarm(left)
    return answer["ok"], answer["text"]


def sh(command, timeout=None):
    ok, text = _tool("bash", {"command": command, "timeout": timeout or TIMEOUT, "workdir": os.getcwd()})
    code = re.search(r"\[exit code (-?\d+)\]\s*$", text) if ok else None
    job = re.search(r"goes on as job (\d+)", text) if ok and not code else None
    result = Out(text if ok else f"error: {text}")
    result.code = int(code.group(1)) if code else None
    result.job = int(job.group(1)) if job else None
    return result


def job(id, wait=None, stop=False):
    arguments = {"id": id, "stop": stop}
    if wait is not None:
        arguments["wait"] = wait
    ok, text = _tool("job", arguments)
    if not ok:
        raise ToolError(text)
    return Out(text)


def read(path, start=1, end=None):
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    end = end or min(len(lines), start + 299)
    shown = "\n".join(f"{n:5} {lines[n - 1]}" for n in range(start, min(end, len(lines)) + 1))
    try:
        if path.endswith((".py", ".rs")) and (start > 1 or end < len(lines)):
            shown = _context(path, _items(path)[0], start, end) + "\n" + shown
    except Exception:
        pass
    return Out(shown + (f"\n[{len(lines)} lines in all]" if end < len(lines) or start > 1 else ""))


def _search(pattern, path, context=0, source_only=False):
    try:
        regex = re.compile(pattern)
    except re.error as error:
        return f"error: {error}"
    if os.path.isfile(path):
        files = [path]
    else:
        files = []
        for root, dirs, names in os.walk(path):
            dirs[:] = sorted(d for d in dirs if d not in (".git", ".venv", "target", "node_modules", "__pycache__"))
            files.extend(os.path.join(root, name) for name in sorted(names))
    results = []
    for file in files:
        if source_only and not file.endswith((".py", ".rs", ".js", ".ts", ".go", ".c", ".h", ".cpp")):
            continue
        try:
            with open(file, encoding="utf-8") as stream:
                lines = stream.read().splitlines()
        except (OSError, UnicodeError):
            continue
        selected = set()
        for i, line in enumerate(lines):
            if regex.search(line):
                selected.update(range(max(0, i - context), min(len(lines), i + context + 1)))
        for i in sorted(selected):
            results.append(f"{file}:{i + 1}:{lines[i]}")
            if len(results) >= 10000:
                return "\n".join(results)
    return "\n".join(results)


def grep(pattern, path=".", context=0):
    command = ["rg", "-n", "--no-heading", "-C", str(context), "-e", pattern, path]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        try:
            done = subprocess.run(["grep", "-rnE", "-C", str(context), "--exclude-dir=.venv", "--exclude-dir=.git", pattern, path], capture_output=True, text=True, timeout=60)
        except FileNotFoundError:
            return Out(_search(pattern, path, context) or "[no match]")
    if done.returncode > 1:
        return Out(f"error: {done.stderr.strip()}")
    return Out(done.stdout.rstrip() or "[no match]")


def write(path, text):
    ok, result = _tool("write", {"path": os.path.abspath(path), "content": text})
    if not ok:
        raise ToolError(result)
    return Out(result)


def edit(path, old, new, start=None):
    arguments = {"path": os.path.abspath(path), "old_string": old, "new_string": new}
    if start is not None:
        arguments["start"] = start
    ok, result = _tool("edit", arguments)
    if not ok:
        raise ToolError(result)
    return Out(result)


def _check(check, timeout):
    if callable(check):
        try:
            value = check()
            return bool(value), "" if value is None or isinstance(value, bool) else str(value)
        except TimedOut:
            raise
        except BaseException as error:
            return False, f"{type(error).__name__}: {error}"
    result = sh(check, timeout)
    if result.job is not None:
        with contextlib.suppress(ToolError):
            job(result.job, stop=True)
        return None, str(result)
    return result.code == 0, str(result)


def _verdict(passed):
    if passed is None:
        return "timed out, so it was stopped"
    return "passed" if passed else "failed"


def _restore(saved):
    for path, text in saved.items():
        with contextlib.suppress(ToolError):
            write(path, text)


def attempt(edits, check, timeout=None, keep=True):
    edits = [(os.path.abspath(path), old, new) for path, old, new in edits]
    saved = {}
    try:
        for path, _, _ in edits:
            if path not in saved:
                saved[path] = open(path, encoding="utf-8", newline="").read()
        for path, old, new in edits:
            edit(path, old, new)
    except (OSError, ToolError) as error:
        _restore(saved)
        return Out(f"[not applied, and every file is as it was: {error}]")
    try:
        passed, output = _check(check, timeout)
    except TimedOut:
        _restore(saved)
        raise
    if not (passed and keep):
        _restore(saved)
    verdict = f"{_verdict(passed)}, edits {'kept' if passed and keep else 'undone'}"
    return Out(f"[{verdict}]\n" + _clip(output.rstrip(), 3000))


def original(check, timeout=None):
    with tempfile.TemporaryDirectory(prefix="dwim-original-") as root:
        place = os.path.join(root, "copy")
        made = subprocess.run(["git", "worktree", "add", "--detach", place, "HEAD"], capture_output=True, text=True, timeout=60)
        if made.returncode:
            return Out(f"[could not make a copy of the committed code: {made.stderr}]")
        previous = os.getcwd()
        try:
            for name in (".venv", "node_modules", ".cargo"):
                if os.path.isdir(name) and not os.path.exists(os.path.join(place, name)):
                    with contextlib.suppress(OSError):
                        os.symlink(os.path.abspath(name), os.path.join(place, name), target_is_directory=True)
            os.chdir(place)
            passed, output = _check(check, timeout)
        finally:
            os.chdir(previous)
            subprocess.run(["git", "worktree", "remove", "--force", place], capture_output=True, timeout=60)
    return Out(f"[on the committed code, without your changes: {_verdict(passed)}]\n" + _clip(output.rstrip(), 3000))


_RUST_ITEM = re.compile(r"^(\s*)(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+|const\s+|extern\s+\"[^\"]*\"\s+)*(fn|struct|enum|trait|impl|mod|union|type|const|static|macro_rules!)\s*([^\s({<;=:]*)")


def _items(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    lines = text.splitlines()
    if path.endswith(".py"):
        tree = ast.parse(text)
        found = []
        def walk(node, owner):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    name = f"{owner}.{child.name}" if owner else child.name
                    kind = "class" if isinstance(child, ast.ClassDef) else "def"
                    start = min([d.lineno for d in child.decorator_list] + [child.lineno])
                    found.append((name, kind, start, child.end_lineno, lines[child.lineno - 1].strip()))
                    walk(child, name)
        walk(tree, "")
        return found, lines
    found, stack = [], []
    depth = 0
    for number, line in enumerate(lines, 1):
        code = re.sub(r'"(?:\\.|[^"\\])*"|//.*', "", line)
        match = _RUST_ITEM.match(code)
        if match and not code.strip().startswith("//"):
            kind, name = match.group(2), match.group(3)
            if kind == "impl":
                head = code.strip().rstrip("{").strip()
                name = re.sub(r"^.*\bimpl\b(<[^>]*>)?\s*", "", head).split(" where")[0].strip()
            owner = ".".join(item[0].split(".")[-1] for item in stack if item[1] in ("impl", "mod", "trait"))
            full = f"{owner}.{name}" if owner and kind not in ("impl",) else name
            if "{" in code or ";" not in code:
                stack.append([full, kind, number, None, line.strip(), depth])
            else:
                found.append((full, kind, number, number, line.strip()))
        depth += code.count("{") - code.count("}")
        while stack and depth <= stack[-1][5] and ("}" in code or ";" in code):
            item = stack.pop()
            if number >= item[2]:
                found.append((item[0], item[1], item[2], number, item[4]))
            else:
                break
    found.sort(key=lambda item: item[2])
    return found, lines


def outline(path):
    found, lines = _items(path)
    rows = [f"{start:5}-{end:<5} {'  ' * name.count('.')}{kind} {name.split('.')[-1]}: {head[:110]}" for name, kind, start, end, head in found if kind not in ("const", "static", "type") or name.count(".") == 0]
    return Out(f"{path}: {len(lines)} lines\n" + "\n".join(rows))


def _enclosing(found, number):
    holding = [item for item in found if item[2] <= number <= item[3]]
    return holding[-1] if holding else None


def _context(path, found, start, end):
    item = _enclosing(found, start)
    if not item:
        return ""
    parent = _enclosing([f for f in found if f is not item and f[2] < item[2] and f[3] >= item[3]], start)
    outer = parent or item
    inside = [f for f in found if f[2] > outer[2] and f[3] <= outer[3] and f[0].count(".") == outer[0].count(".") + 1 or (f[2] > outer[2] and f[3] <= outer[3] and outer[1] == "impl")]
    names = sorted({f[0].split(".")[-1] for f in inside})
    note = f"[in {item[1]} {item[0]} (lines {item[2]}-{item[3]})"
    if outer is not item or names:
        note += f"; {outer[1]} {outer[0]} (lines {outer[2]}-{outer[3]}) also has: {', '.join(names)[:600]}"
    kind_name = outer[0].split(".")[-1].split("<")[0].split(" for ")[-1].strip()
    fields = [f for f in found if f[1] in ("struct", "class") and f[0].split(".")[-1] == kind_name]
    if fields and fields[0][1] == "struct":
        _, lines = _items(path)
        body = [l.strip().rstrip(",") for l in lines[fields[0][2]:fields[0][3] - 1] if re.match(r"\s*(pub\s+)?\w+\s*:", l)]
        note += f"; struct {kind_name} fields: {'; '.join(body)[:400]}"
    return note + "]"


def show(path, name):
    found, lines = _items(path)
    matches = [item for item in found if item[0] == name or item[0].endswith("." + name) or item[0].split("<")[0] == name]
    if not matches:
        close = [item[0] for item in found if name.split(".")[-1].lower() in item[0].lower()][:12]
        return Out(f"[no item {name} in {path}; close: {', '.join(close) or 'none'}]")
    parts = []
    for item_name, kind, start, end, _ in matches[:3]:
        body = "\n".join(f"{n:5} {lines[n - 1]}" for n in range(start, end + 1))
        parts.append(_context(path, found, start, end) + "\n" + _clip(body, 16000))
    return Out("\n\n".join(parts))


def refs(name, path="."):
    try:
        done = subprocess.run(["rg", "-n", "--no-heading", "-w", "--type-add", "src:*.{py,rs,js,ts,go,c,h,cpp}", "-t", "src", name, path], capture_output=True, text=True, timeout=60)
        out = done.stdout
    except FileNotFoundError:
        try:
            out = subprocess.run(["grep", "-rnw", "--exclude-dir=.venv", "--exclude-dir=.git", "--exclude-dir=target", name, path], capture_output=True, text=True, timeout=60).stdout
        except FileNotFoundError:
            out = _search(r"\b" + re.escape(name) + r"\b", path, source_only=True)
    groups = {}
    cache = {}
    for line in out.splitlines()[:400]:
        match = re.match(r"^(.*?):(\d+):(.*)$", line)
        if not match:
            continue
        file, number, text = match.groups()
        if file not in cache:
            try:
                cache[file] = _items(file)[0]
            except Exception:
                cache[file] = []
        item = _enclosing(cache[file], int(number))
        key = f"{file} :: {item[1] + ' ' + item[0] if item else 'top level'}"
        groups.setdefault(key, []).append(f"  {number}: {text.strip()[:140]}")
    return Out("\n".join(f"{key}\n" + "\n".join(rows[:8]) + (f"\n  ... {len(rows) - 8} more" if len(rows) > 8 else "") for key, rows in groups.items()) or "[no match]")


BASE = {"ToolError": ToolError, "job": job, "original": original, "outline": outline, "show": show, "refs": refs, "attempt": attempt, "sh": sh, "read": read, "grep": grep, "write": write, "edit": edit, "__name__": "__main__", "__builtins__": builtins}
SPACE = dict(BASE)


def defined():
    found = []
    for name, value in SPACE.items():
        if name.startswith("_") or name in BASE:
            continue
        if isinstance(value, types.FunctionType):
            code = value.__code__
            found.append(f"{name}({', '.join(code.co_varnames[:code.co_argcount])})")
    return found


def alarm(signum, frame):
    raise TimedOut("the code ran past its time limit")


_timer = None
_deadline = None


def _alarm(seconds):
    global _timer, _deadline
    if hasattr(signal, "alarm"):
        return signal.alarm(seconds)
    left = max(0, math.ceil(_deadline - time.monotonic())) if _deadline else 0
    if _timer:
        _timer.cancel()
    _timer, _deadline = None, None
    if seconds:
        _deadline = time.monotonic() + seconds
        _timer = threading.Timer(seconds, _thread.interrupt_main)
        _timer.daemon = True
        _timer.start()
    return left


def run(code, timeout):
    buffer = io.StringIO()
    signal.signal(getattr(signal, "SIGALRM", signal.SIGINT), alarm)
    _alarm(timeout)
    try:
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            tree = compile(code, "<call>", "exec", dont_inherit=True)
            parsed = ast.parse(code)
            last = parsed.body[-1] if parsed.body else None
            if isinstance(last, ast.Expr):
                head = ast.Module(body=parsed.body[:-1], type_ignores=[])
                exec(compile(head, "<call>", "exec"), SPACE)
                value = eval(compile(ast.Expression(last.value), "<call>", "eval"), SPACE)
                if value is not None:
                    print(value if isinstance(value, str) else repr(value))
            else:
                exec(tree, SPACE)
    except BaseException as error:
        frames = [frame for frame in traceback.extract_tb(error.__traceback__) if frame.filename == "<call>"]
        source = code.splitlines()
        where = "".join(f"  line {frame.lineno}: {source[frame.lineno - 1].strip() if 0 < frame.lineno <= len(source) else ''}\n" for frame in frames)
        buffer.write(f"\nTraceback, in your code:\n{where}{''.join(traceback.format_exception_only(type(error), error)).strip()}")
    finally:
        _alarm(0)
    return buffer.getvalue()


def main():
    global CHANNEL, REQUESTS
    sys.path[:0] = [os.getcwd()] + [path for path in os.environ.get("PYTHONPATH", "").split(os.pathsep) if path]
    channel = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    requests = os.fdopen(os.dup(0), "r", encoding="utf-8")
    CHANNEL, REQUESTS = channel, requests
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    sys.stdout = io.TextIOWrapper(io.FileIO(1, "w", closefd=False))
    sys.stdin = io.TextIOWrapper(io.FileIO(0, "r", closefd=False))
    for line in requests:
        message = json.loads(line)
        output = run(message["code"], message.get("timeout", 600))
        SPACE.setdefault("_out", []).append(output)
        channel.write(json.dumps({"output": _clip(output.rstrip(), 12000), "defined": defined()}) + "\n")
        channel.flush()


if __name__ == "__main__":
    main()
