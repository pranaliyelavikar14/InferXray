"""Helpers to start/stop the server and run load, shared by experiments."""
import contextlib, os, subprocess, sys, time
import httpx


def wait_ready(srv, port, log_path, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if srv.poll() is not None:
            tail = "".join(open(log_path).readlines()[-15:])
            raise RuntimeError("server stopped early:\n" + tail)
        try:
            if httpx.get(f"http://localhost:{port}/health", timeout=2).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("server not ready in time; see " + log_path)


@contextlib.contextmanager
def server(name, env_extra=None, port=8000):
    os.makedirs("results", exist_ok=True)
    spans = f"results/{name}_spans.jsonl"
    if os.path.exists(spans):
        os.remove(spans)
    env = {**os.environ, "SPAN_LOG": spans, **(env_extra or {})}
    log_path = f"results/{name}_server.log"
    log = open(log_path, "w")
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "server.app:app", "--port", str(port)],
                           env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_ready(srv, port, log_path)
        yield f"http://localhost:{port}"
    finally:
        srv.terminate()
        try:
            srv.wait(30)
        except Exception:
            srv.kill()


def run_load(url, rps, dur, max_new, out, api="native", model="", mix="mixed"):
    cmd = [sys.executable, "-m", "loadgen.load_test", "--url", url, "--rps", str(rps), "--duration", str(dur),
           "--max-new", str(max_new), "--api", api, "--mix", mix, "--out", out]
    if model:
        cmd += ["--model", model]
    subprocess.run(cmd, check=True)
