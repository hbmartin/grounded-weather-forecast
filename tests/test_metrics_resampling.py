from datetime import date, timedelta

import pytest

from grounded_weather_forecast.metrics.resampling import calendar_block_interval


def _days(count, start=date(2026, 12, 1)):
    return [start + timedelta(days=offset) for offset in range(count)]


def test_interval_is_deterministic_and_brackets_the_pooled_rate():
    days = _days(10)
    hits = [9.0, 8.0, 10.0, 7.0, 9.0, 6.0, 10.0, 8.0, 9.0, 7.0]
    pairs = [10.0] * 10
    first = calendar_block_interval(days, hits, pairs)
    assert first == calendar_block_interval(days, hits, pairs)
    assert first is not None
    lower, upper = first
    assert lower <= sum(hits) / sum(pairs) <= upper
    assert 0.0 <= lower < upper <= 1.0


def test_constant_daily_rate_has_a_degenerate_interval():
    assert calendar_block_interval(_days(5), [3.0] * 5, [4.0] * 5) == pytest.approx(
        (0.75, 0.75)
    )


def test_mean_of_daily_values_without_denominator():
    lower, upper = calendar_block_interval(_days(4), [1.0, 1.0, 1.0, 1.0]) or (0, 0)
    assert (lower, upper) == pytest.approx((1.0, 1.0))


def test_repeated_days_are_summed_into_one_calendar_day():
    days = [date(2026, 12, 1), date(2026, 12, 1), date(2026, 12, 4)]
    # Two entries on Dec 1 pool to 2/2; Dec 4 is 0/1; Dec 2 and 3 stay empty.
    bounds = calendar_block_interval(days, [1.0, 1.0, 0.0], [1.0, 1.0, 1.0])
    assert bounds is not None
    assert bounds[0] >= 0.0
    assert bounds[1] <= 1.0


def test_fewer_than_two_observed_days_gives_no_interval():
    assert calendar_block_interval([date(2026, 12, 1)], [1.0], [2.0]) is None
    assert calendar_block_interval([], [], []) is None
    # A day whose denominator is zero is not an observation.
    assert calendar_block_interval(_days(2), [1.0, 0.0], [1.0, 0.0]) is None


@pytest.mark.parametrize(
    ("kwargs", "args"),
    [
        ({}, (_days(2), [1.0], [1.0, 1.0])),
        ({"block_days": 0}, (_days(2), [1.0, 1.0], None)),
        ({"level": 1.0}, (_days(2), [1.0, 1.0], None)),
    ],
)
def test_invalid_arguments_raise(kwargs, args):
    with pytest.raises(ValueError, match="must"):
        calendar_block_interval(*args, **kwargs)


@pytest.mark.parametrize("count", [2, 3])
def test_full_calendar_block_does_not_report_false_precision(count):
    assert (
        calendar_block_interval(_days(count), [0.0, 10.0, 7.0][:count], [10.0] * count)
        is None
    )
