"""Helpers to start/stop the server and run load, shared by experiments.
The server helper checks that the port is free first (otherwise a different process on that port could answer
/health and the experiment would silently measure the wrong server), closes its log file, and always stops the
server, even on errors or Ctrl+C."""
import contextlib, os, socket, subprocess, sys, time

HOST = "127.0.0.1"


def port_in_use(port, host=HOST):
    """True if something is already listening on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def wait_port_free(port, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not port_in_use(port):
            return True
        time.sleep(0.2)
    return not port_in_use(port)


def _log_tail(log_path, n=15):
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return "(server log not readable)"


def _is_our_server(response):
    try:
        body = response.json()
    except ValueError:
        return False
    return response.status_code == 200 and isinstance(body, dict) and body.get("ok") is True and "backend" in body


def wait_ready(srv, port, log_path, timeout=None):
    import httpx
    timeout = float(os.getenv("SERVER_START_TIMEOUT", "900")) if timeout is None else timeout
    t0 = time.time()
    while time.time() - t0 < timeout:
        if srv.poll() is not None:
            raise RuntimeError("server stopped early (exit code %s):\n%s" % (srv.returncode, _log_tail(log_path)))
        try:
            if _is_our_server(httpx.get(f"http://{HOST}:{port}/health", timeout=2)):
                return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("server not ready after %.0f s; see %s" % (timeout, log_path))


def stop_process(srv, grace=30):
    """Terminate, then kill if it does not exit; always reaps the process so no zombie or open port is left."""
    if srv.poll() is not None:
        return
    srv.terminate()
    try:
        srv.wait(grace)
    except subprocess.TimeoutExpired:
        srv.kill()
        try:
            srv.wait(10)
        except subprocess.TimeoutExpired:
            pass


@contextlib.contextmanager
def server(name, env_extra=None, port=8000, results_dir="results"):
    """Starts `uvicorn server.app:app` on 127.0.0.1:port, waits until OUR server answers /health, yields its URL,
    and stops it afterwards. Writes <results_dir>/<name>_server.log and <results_dir>/<name>_spans.jsonl."""
    if not 1 <= int(port) <= 65535:
        raise ValueError("port must be 1..65535, got %r" % (port,))
    if port_in_use(port):
        raise RuntimeError("port %d is already in use by another program. Stop it, or choose another port "
                           "(for example --port %d)." % (port, port + 1))
    os.makedirs(results_dir, exist_ok=True)
    spans = os.path.join(results_dir, f"{name}_spans.jsonl")
    if os.path.exists(spans):
        os.remove(spans)
    env = {**os.environ, "SPAN_LOG": spans, "RESULTS_DIR": results_dir, **(env_extra or {})}
    log_path = os.path.join(results_dir, f"{name}_server.log")
    srv = None
    with open(log_path, "w") as log:  # closed even if the server fails to start (needed on Windows to move/delete it)
        try:
            srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "server.app:app", "--host", HOST,
                                    "--port", str(port)], env=env, stdout=log, stderr=subprocess.STDOUT)
            wait_ready(srv, port, log_path)
            yield f"http://{HOST}:{port}"
        finally:
            if srv is not None:
                stop_process(srv)
                wait_port_free(port)


def run_load(url, rps, dur, max_new, out, api="native", model="", mix="mixed"):
    for label, v, lo in (("rps", rps, 0), ("duration", dur, 0), ("max_new", max_new, 0)):
        if not float(v) > lo:
            raise ValueError("%s must be > 0, got %r" % (label, v))
    cmd = [sys.executable, "-m", "loadgen.load_test", "--url", url, "--rps", str(rps), "--duration", str(dur),
           "--max-new", str(max_new), "--api", api, "--mix", mix, "--out", out]
    if model:
        cmd += ["--model", model]
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        raise RuntimeError("load test failed (exit code %d); the previous results file %s was not overwritten" % (rc, out))
