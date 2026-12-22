import time


def wait_for(condition, timeout=20):
    """Return the first true value of ``condition()``."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value := condition():
            return value
        time.sleep(0.02)
    raise AssertionError("the condition did not become true in time")
