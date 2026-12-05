"""Environment-variable parsing with clear error messages (no heavy imports, easy to test)."""
import os


def env_int(name, default, minimum=None, environ=None):
    raw = (environ if environ is not None else os.environ).get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        v = int(str(raw).strip())
    except ValueError:
        raise ValueError("Invalid %s=%r: expected an integer%s." % (name, raw, "" if minimum is None else " >= %d" % minimum))
    if minimum is not None and v < minimum:
        raise ValueError("Invalid %s=%r: must be >= %d." % (name, raw, minimum))
    return v


def env_float(name, default, minimum=None, environ=None):
    raw = (environ if environ is not None else os.environ).get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        v = float(str(raw).strip())
    except ValueError:
        raise ValueError("Invalid %s=%r: expected a number." % (name, raw))
    if v != v or v in (float("inf"), float("-inf")) or (minimum is not None and v < minimum):
        raise ValueError("Invalid %s=%r: must be a finite number%s." % (name, raw, "" if minimum is None else " >= %g" % minimum))
    return v
