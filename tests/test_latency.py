"""The latency summary, on known numbers."""

from evals.latency import summarize


def test_summary_of_one_to_a_hundred():
    summary = summarize([float(n) for n in range(1, 101)])
    assert summary == {
        "min": 1.0,
        "max": 100.0,
        "mean": 50.5,
        "p50": 50.5,
        "p90": 90.1,
        "p99": 99.01,
    }


def test_summary_is_rounded_to_milliseconds():
    summary = summarize([0.12345, 0.12345])
    assert summary["p50"] == 0.123
    assert summary["mean"] == 0.123


def test_single_sample_gives_that_sample_everywhere():
    assert set(summarize([2.5]).values()) == {2.5}
