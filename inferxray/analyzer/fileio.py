"""Safe file writing: write to a temporary file in the same folder, then atomically replace the target.
A crash or a failed run therefore never leaves a half-written file and never destroys the previous valid file."""
import contextlib
import json
import os


@contextlib.contextmanager
def atomic_path(path):
    """Yields a temporary path next to `path` (same extension, so libraries can infer the format).
    On success the temporary file replaces `path`; on any error it is deleted and `path` stays untouched."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    tmp = os.path.join(directory, ".tmp_%d_%s" % (os.getpid(), os.path.basename(path)))
    try:
        yield tmp
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def atomic_write_text(path, text, encoding="utf-8"):
    with atomic_path(path) as tmp:
        with open(tmp, "w", encoding=encoding, newline="\n") as f:
            f.write(text)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass


def atomic_write_json(path, obj, **kw):
    atomic_write_text(path, json.dumps(obj, **kw) + "\n")


def read_json_dict(path):
    """Returns the parsed JSON object (a dict) or None if the file is missing, unreadable, invalid or not an object."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def positive(value, name, integer=False, allow_zero=False):
    """Argument/env validator. Returns the number or raises ValueError with a clear message."""
    try:
        v = int(value) if integer else float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be %s, got %r" % (name, "an integer" if integer else "a number", value))
    if v != v or v in (float("inf"), float("-inf")):
        raise ValueError("%s must be a finite number, got %r" % (name, value))
    if v < 0 or (v == 0 and not allow_zero):
        raise ValueError("%s must be %s, got %r" % (name, ">= 0" if allow_zero else "> 0", value))
    return v
