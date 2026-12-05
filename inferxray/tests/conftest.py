"""Test isolation: the server module reads its settings from environment variables when it is imported, so they must
be set BEFORE any test module imports it. They are set here (once, in a private temp folder) and restored, and the
temp folder deleted, when the test session ends. No test module changes os.environ at import time any more."""
import os
import shutil
import tempfile

_TMP = tempfile.mkdtemp(prefix="inferxray_tests_")
_TEST_ENV = {"BACKEND": "mock", "RESULTS_DIR": _TMP, "SPAN_LOG": os.path.join(_TMP, "spans.jsonl"),
             "MOCK_DECODE_PER_TOKEN_S": "0.001"}
_SAVED = {k: os.environ.get(k) for k in _TEST_ENV}
os.environ.update(_TEST_ENV)


def pytest_unconfigure(config):
    for k, v in _SAVED.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    shutil.rmtree(_TMP, ignore_errors=True)
