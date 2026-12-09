"""Shared test setup."""
import os
import sys

_status = {"code": None}


def pytest_sessionfinish(session, exitstatus):
    _status["code"] = int(exitstatus)


def pytest_unconfigure(config):
    # PySide6 can crash while Python tears down the many Qt objects the GUI tests leave
    # behind (after every test has passed). Leave without that teardown, keeping pytest's
    # exit status. Set BONDSIM_TEST_FULL_TEARDOWN=1 to run the normal teardown.
    if _status["code"] is None or os.environ.get("BONDSIM_TEST_FULL_TEARDOWN"):
        return
    if "PySide6.QtWidgets" not in sys.modules:
        return
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_status["code"])
