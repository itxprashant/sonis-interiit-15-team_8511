import sys
import weakref

import pytest

from .llm import retry_oom


class FakeOOM(RuntimeError):
    pass


def test_retry_releases_failed_frame_before_smaller_batches():
    class Allocation:
        pass

    allocations, released = [], []

    def work(rows):
        allocation = Allocation()
        allocations.append(weakref.ref(allocation))
        if len(rows) > 2:
            raise FakeOOM("batch too large")
        return list(rows)

    def release():
        assert sys.exception() is None
        assert all(ref() is None for ref in allocations)
        released.append(True)

    assert retry_oom(work, list(range(7)), FakeOOM, release) == list(range(7))
    assert released


def test_single_item_and_non_memory_errors_are_not_swallowed():
    def fail(rows):
        raise FakeOOM("one item cannot fit")

    with pytest.raises(FakeOOM, match="one item"):
        retry_oom(fail, [1], FakeOOM, lambda: None)

    def invalid(rows):
        raise ValueError("bad model output")

    with pytest.raises(ValueError, match="bad model"):
        retry_oom(invalid, [1, 2], FakeOOM, lambda: None)
