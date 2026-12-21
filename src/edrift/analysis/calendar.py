"""Day types for load analysis: working days, Saturdays, and Sundays with public holidays.

Public holidays are known for Norway only (the Drammen sites): New Year, Maundy Thursday, Good Friday, Easter Monday,
1 May, 17 May, Ascension, Whit Monday, 25 and 26 December. Elsewhere no day is treated as a holiday, rather than the
wrong country's. School holidays are not modelled: a school week off still looks like an unexplained drop.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta
from functools import cache
from typing import Literal

import numpy as np
import pandas as pd

DayType = Literal["working_day", "saturday", "sunday_holiday"]
DAY_TYPES: tuple[DayType, ...] = ("working_day", "saturday", "sunday_holiday")


def easter_sunday(year: int) -> date:
    """Anonymous Gregorian algorithm."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    m_ = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m_) // 451
    month = (h + m_ - 7 * n + 114) // 31
    day = (h + m_ - 7 * n + 114) % 31 + 1
    return date(year, month, day)


@cache
def norwegian_holidays(year: int) -> frozenset[date]:
    easter = easter_sunday(year)
    moving = [easter + timedelta(days=k) for k in (-3, -2, 1, 39, 50)]
    fixed = [date(year, 1, 1), date(year, 5, 1), date(year, 5, 17), date(year, 12, 25), date(year, 12, 26)]
    return frozenset(moving + fixed)


def holiday_calendar(country: str | None) -> Callable[[int], frozenset[date]] | None:
    return norwegian_holidays if country == "NO" else None


def day_types(local: pd.DatetimeIndex, country: str | None = "NO") -> np.ndarray:
    """Day type of each timestamp (already in local time)."""
    days = local.normalize()
    calendar = holiday_calendar(country)
    holiday = np.array([calendar is not None and d.date() in calendar(d.year) for d in days], dtype=bool)
    weekday = local.day_of_week.to_numpy()
    return np.where(holiday | (weekday == 6), "sunday_holiday", np.where(weekday == 5, "saturday", "working_day"))
