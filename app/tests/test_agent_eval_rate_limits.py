"""What the readings of a Claude rate-limit event keep of the subscription's windows.

The events are copies of recorded ones: the ``unifiedWindows`` shape of the CLI's lines in
``fixtures/agent_eval/claude_streams`` and, at a warning, the top-level shape that the SDK's
``rate_limit_info.raw`` showed in the trial of the baseline run.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from sec_rag.agent_eval.agents.claude.rate_limits import RateLimitLog, window_readings
from sec_rag.agent_eval.trace import RateLimitReading

RESET = 1796180400
RESET_AT = datetime.fromtimestamp(RESET, UTC)

# The recorded event of a token session: the utilization is inside the window.
UNIFIED = {
    "status": "allowed",
    "resetsAt": RESET,
    "rateLimitType": "seven_day",
    "overageStatus": "rejected",
    "isUsingOverage": False,
    "unifiedWindows": {"seven_day": {"utilization": 0.44, "resetsAt": RESET, "status": "allowed"}},
}
# The event that the probe of the baseline run printed at the warning.
WARNING = {
    "status": "allowed_warning",
    "rateLimitType": "seven_day",
    "utilization": 0.99,
    "resetsAt": RESET,
    "surpassedThreshold": 0.75,
    "overageStatus": "rejected",
}
# A recorded event that names no window.
UNNAMED = {"status": "allowed", "isUsingOverage": False}


def event(**changes):
    return {**UNIFIED, **changes}


def test_the_utilization_is_read_from_the_window_of_the_event():
    assert window_readings(UNIFIED) == {
        "seven_day": RateLimitReading(utilization=0.44, resets_at=RESET_AT, status="allowed")
    }


def test_a_warning_carries_the_utilization_at_the_top_level():
    assert window_readings(WARNING) == {
        "seven_day": RateLimitReading(
            utilization=0.99, resets_at=RESET_AT, status="allowed_warning"
        )
    }


def test_a_full_window_is_an_integer_one():
    info = event(unifiedWindows={"five_hour": {"utilization": 1, "resetsAt": RESET}})

    assert window_readings(info)["five_hour"].utilization == 1.0


def test_an_event_that_names_no_window_gives_no_reading():
    assert window_readings(UNNAMED) == {}


def test_every_window_of_an_event_is_read():
    info = event(
        unifiedWindows={
            "five_hour": {"utilization": 0.1, "resetsAt": RESET, "status": "allowed"},
            "seven_day": {"utilization": 0.44, "resetsAt": RESET, "status": "allowed"},
        }
    )

    assert {name: reading.utilization for name, reading in window_readings(info).items()} == {
        "five_hour": 0.1,
        "seven_day": 0.44,
    }


@pytest.mark.parametrize(
    "value", [None, "0.5", True, float("nan"), float("inf"), -0.1], ids=repr
)
def test_a_utilization_that_is_not_a_usable_number_is_not_recorded(value):
    info = {"rateLimitType": "seven_day", "utilization": value}

    assert window_readings(info)["seven_day"].utilization is None


@pytest.mark.parametrize("value", [None, "soon", True, 10**30])
def test_a_reset_time_that_is_not_usable_is_not_recorded(value):
    info = {"rateLimitType": "seven_day", "utilization": 0.2, "resetsAt": value}

    assert window_readings(info)["seven_day"].resets_at is None


def test_the_log_keeps_the_first_and_the_last_reading_of_each_window():
    log = RateLimitLog()
    for utilization in (0.44, 0.45, 0.47):
        log.add(event(unifiedWindows={"seven_day": {"utilization": utilization}}))
    log.add(event(rateLimitType="five_hour", unifiedWindows={"five_hour": {"utilization": 0.2}}))
    log.add(UNNAMED)

    seven_day, five_hour = log.windows()[1], log.windows()[0]
    assert (five_hour.window, five_hour.first.utilization, five_hour.last.utilization) == (
        "five_hour",
        0.2,
        0.2,
    )
    assert (seven_day.window, seven_day.first.utilization, seven_day.last.utilization) == (
        "seven_day",
        0.44,
        0.47,
    )


def test_a_log_without_events_has_no_windows():
    assert RateLimitLog().windows() == ()
