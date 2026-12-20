# probe.py
"""Probe: does a test's in-call run_path patch reach an adapter's cached delegate?"""

import runpy
import sys
from collections.abc import Callable, Iterator, Mapping
from unittest import mock

USAGE = "usage: probe.py TEST_FILE ADAPTER_FILE TEST_FN ADAPTER_FN DELEGATE_KEY"


class RecordingSink:
    """Stand-in delegate: drains every group, counts calls and rows only."""

    def __init__(self) -> None:
        self.calls = 0
        self.rows = 0

    def __call__(self, *args: object, **kwargs: object) -> None:
        self.calls += 1
        for arg in (*args, *kwargs.values()):
            if isinstance(arg, Mapping):
                for group in arg.values():
                    for _ in group:
                        self.rows += 1
            elif isinstance(arg, Iterator):
                for _ in arg:
                    self.rows += 1


def attempt(test_fn: Callable, adapter: Callable) -> AssertionError | None:
    try:
        test_fn(adapter)
    except AssertionError as exc:
        return exc
    return None


def main(argv: list[str]) -> int:
    if len(argv) != 6:
        print(USAGE, file=sys.stderr)
        return 2
    test_file, adapter_file, test_name, adapter_name, key = argv[1:]
    original = runpy.run_path
    test_fn = original(test_file)[test_name]

    sink = RecordingSink()
    with mock.patch.object(runpy, "run_path", return_value={key: sink}) as fake:
        preloaded = original(adapter_file)[adapter_name]
    print(f"adapter load-time run_path calls: {fake.call_count}")

    pre_error = attempt(test_fn, preloaded)
    restored_pre = runpy.run_path is original
    print(
        f"preloaded: error={pre_error!r} sink.calls={sink.calls} "
        f"sink.rows={sink.rows} restored={restored_pre}"
    )

    def fresh_adapter(*args: object, **kwargs: object) -> object:
        # Loaded while the fixture's patch is active, so init sees its downstream.
        return original(adapter_file)[adapter_name](*args, **kwargs)

    before = (sink.calls, sink.rows)
    ctl_error = attempt(test_fn, fresh_adapter)
    restored_ctl = runpy.run_path is original
    print(
        f"control: error={ctl_error!r} sink_delta_calls="
        f"{sink.calls - before[0]} restored={restored_ctl}"
    )

    if not (restored_pre and restored_ctl):
        raise AssertionError("runpy.run_path was not restored")
    if ctl_error is not None:
        raise AssertionError(f"positive control failed: {ctl_error!r}")
    if pre_error is not None:
        raise AssertionError(
            f"fixture capture bypassed by cached delegate: {pre_error!r}; "
            f"sink.calls={sink.calls} sink.rows={sink.rows}"
        )
    print("preloaded case passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
