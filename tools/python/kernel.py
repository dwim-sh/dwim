import ast, builtins, contextlib, io, json, os, re, signal, subprocess, sys, traceback, types

LOG = []
LIMIT = 6000
SHELL = os.environ.get("DWIM_SHELL") or "/bin/sh"


def _clip(text, limit=LIMIT):
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + f"\n[... {len(text) - limit} chars cut; the whole text is in the value returned ...]\n" + text[-half:]


class Out(str):
    pass


def sh(command, timeout=120):
    LOG.append({"name": "bash", "detail": command})
    process = subprocess.Popen([SHELL, "-c", command], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", start_new_session=True)
    try:
        out, err = process.communicate(timeout=timeout)
        code = process.returncode
        late = ""
    except BaseException:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        out, err = process.communicate()
        code = None
        late = f"\n[stopped after {timeout} s, its timeout, with what it started]"
    text = out + (("\n" if out and err else "") + err if err else "") + late
    result = Out(text.rstrip() + f"\n[exit {code}]")
    result.code = code
    return result


def read(path, start=1, end=None):
    LOG.append({"name": "read", "detail": f"{path} {start}-{end or ''}"})
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    end = end or min(len(lines), start + 299)
    shown = "\n".join(f"{n:5} {lines[n - 1]}" for n in range(start, min(end, len(lines)) + 1))
    try:
        if path.endswith((".py", ".rs")) and (start > 1 or end < len(lines)):
            shown = _context(path, _items(path)[0], start, end) + "\n" + shown
    except Exception:
        pass
    return Out(shown + (f"\n[{len(lines)} lines in all]" if end < len(lines) or start > 1 else ""))


def grep(pattern, path=".", context=0):
    LOG.append({"name": "grep", "detail": f"{pattern} {path}"})
    command = ["rg", "-n", "--no-heading", "-C", str(context), "-e", pattern, path]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        done = subprocess.run(["grep", "-rnE", "-C", str(context), "--exclude-dir=.venv", "--exclude-dir=.git", pattern, path], capture_output=True, text=True, timeout=60)
    return Out(done.stdout.rstrip() or "[no match]")


def write(path, text):
    LOG.append({"name": "write", "detail": path})
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    open(path, "w", encoding="utf-8").write(text)
    return Out(f"[wrote {path}: {text.count(chr(10)) + 1} lines]")


def edit(path, old, new, count=1):
    LOG.append({"name": "edit", "detail": path})
    text = open(path, encoding="utf-8").read()
    found = text.count(old)
    if found == 0:
        raise ValueError(f"edit {path}: the old text is not in the file")
    if count == 1 and found > 1:
        raise ValueError(f"edit {path}: the old text is in the file {found} times; give more of it, or count={found}")
    text = text.replace(old, new) if count != 1 else text.replace(old, new, 1)
    open(path, "w", encoding="utf-8").write(text)
    line = text[: text.find(new)].count("\n") + 1 if new else 0
    return Out(f"[edited {path} at line {line}]")


def _check(check, timeout):
    if callable(check):
        try:
            value = check()
            return bool(value), "" if value is None or isinstance(value, bool) else str(value)
        except BaseException as error:
            return False, f"{type(error).__name__}: {error}"
    result = sh(check, timeout)
    return result.code == 0, str(result)


def _apply(edits):
    saved = {}
    for path, old, new in edits:
        if path not in saved:
            saved[path] = open(path, encoding="utf-8").read() if os.path.exists(path) else None
        text = open(path, encoding="utf-8").read()
        found = text.count(old)
        if found != 1:
            raise ValueError(f"{path}: the old text is in the file {found} times, not once")
        open(path, "w", encoding="utf-8").write(text.replace(old, new, 1))
    return saved


def _restore(saved):
    for path, text in saved.items():
        if text is None:
            os.remove(path)
        else:
            open(path, "w", encoding="utf-8").write(text)


def _signature(output):
    lines = [line for line in output.splitlines() if re.search(r"Error|error|exit \d|syntax", line)]
    return re.sub(r"\d+", "N", "\n".join(lines[-3:]))


def _crashed(output):
    return bool(re.search(r"syntax error|command not found|No such file or directory|ModuleNotFoundError|ImportError|SyntaxError|NameError|no tests ran|not found: |ERROR: usage|\[exit (2|4|5|126|127)\]", output))


def attempt(edits, check, timeout=120, keep=True):
    LOG.append({"name": "edit", "detail": ", ".join(sorted({path for path, _, _ in edits}))})
    try:
        saved = _apply(edits)
    except (OSError, ValueError) as error:
        return Out(f"[not applied: {error}]")
    passed, output = _check(check, timeout)
    edited = {path: open(path, encoding="utf-8").read() for path in saved if os.path.exists(path)}
    if not (passed and keep):
        _restore(saved)
    verdict = "passed, edits kept" if passed and keep else "passed, edits undone" if passed else "failed, edits undone"
    if not passed and keep:
        before, original = _check(check, timeout)
        if not before and _signature(original) == _signature(output) and _crashed(output):
            for path, text in edited.items():
                open(path, "w", encoding="utf-8").write(text)
            verdict = "the check fails the same way without your edits, so the check itself is broken; your edits are kept. Fix the check"
    return Out(f"[{verdict}]\n" + _clip(output.rstrip(), 3000))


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
    LOG.append({"name": "read", "detail": f"{path} outline"})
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
    LOG.append({"name": "read", "detail": f"{path} {name}"})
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
    LOG.append({"name": "grep", "detail": f"refs {name} {path}"})
    try:
        done = subprocess.run(["rg", "-n", "--no-heading", "-w", "--type-add", "src:*.{py,rs,js,ts,go,c,h,cpp}", "-t", "src", name, path], capture_output=True, text=True, timeout=60)
        out = done.stdout
    except FileNotFoundError:
        out = subprocess.run(["grep", "-rnw", "--exclude-dir=.venv", "--exclude-dir=.git", "--exclude-dir=target", name, path], capture_output=True, text=True, timeout=60).stdout
    groups = {}
    cache = {}
    for line in out.splitlines()[:400]:
        file, number, text = (line.split(":", 2) + ["", ""])[:3]
        if not number.isdigit():
            continue
        if file not in cache:
            try:
                cache[file] = _items(file)[0]
            except Exception:
                cache[file] = []
        item = _enclosing(cache[file], int(number))
        key = f"{file} :: {item[1] + ' ' + item[0] if item else 'top level'}"
        groups.setdefault(key, []).append(f"  {number}: {text.strip()[:140]}")
    return Out("\n".join(f"{key}\n" + "\n".join(rows[:8]) + (f"\n  ... {len(rows) - 8} more" if len(rows) > 8 else "") for key, rows in groups.items()) or "[no match]")


BASE = {"outline": outline, "show": show, "refs": refs, "attempt": attempt, "sh": sh, "read": read, "grep": grep, "write": write, "edit": edit, "__name__": "__main__", "__builtins__": builtins}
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
    raise TimeoutError("the code ran past its time limit")


def run(code, timeout):
    LOG.clear()
    buffer = io.StringIO()
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(timeout)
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
        buffer.write(f"\nTraceback, in your code:\n{where}{''.join(traceback.format_exception_only(error)).strip()}")
    finally:
        signal.alarm(0)
    return buffer.getvalue()


def main():
    channel = os.fdopen(os.dup(1), "w")
    requests = os.fdopen(os.dup(0), "r")
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    sys.stdout = io.TextIOWrapper(io.FileIO(1, "w", closefd=False))
    sys.stdin = io.TextIOWrapper(io.FileIO(0, "r", closefd=False))
    for line in requests:
        message = json.loads(line)
        output = run(message["code"], message.get("timeout", 600))
        SPACE.setdefault("_out", []).append(output)
        channel.write(json.dumps({"output": _clip(output.rstrip(), 12000), "log": list(LOG), "defined": defined()}) + "\n")
        channel.flush()


if __name__ == "__main__":
    main()
