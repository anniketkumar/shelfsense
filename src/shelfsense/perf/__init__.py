"""Performance checks of the running API (`make load-test`)."""


class PerfError(RuntimeError):
    """A load test could not run, or its settings are wrong."""
