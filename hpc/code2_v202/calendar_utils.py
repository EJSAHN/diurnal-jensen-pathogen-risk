"""Calendar translation for GGCMI's canonical 365-day phenology.

Within each native calendar month, a day covers an interval in the corresponding
canonical month. Integrating the canonical daily mask over that interval keeps
month boundaries fixed for 360_day and leap calendars. It is exact selection for
365-day calendars and an explicit fractional-day translation otherwise.
"""
from __future__ import annotations

import calendar
import datetime as dt
import numpy as np

CANONICAL_MONTH_LENGTHS = np.array([31,28,31,30,31,30,31,31,30,31,30,31], dtype=int)
CANONICAL_MONTH_STARTS = np.r_[0, np.cumsum(CANONICAL_MONTH_LENGTHS)[:-1]]
CALENDAR_TRANSLATION = "canonical_365_within_month_fractional_overlap"
MODERN_GREGORIAN_ALIASES = frozenset({"standard", "gregorian", "proleptic_gregorian"})
NOLEAP_ALIASES = frozenset({"noleap", "365_day"})
ALL_LEAP_ALIASES = frozenset({"all_leap", "366_day"})


def canonical_calendar_family(calendar_name: str, y_start: int = 1985) -> str:
    """Map CF calendar aliases that are date-identical on the requested period to one family.

    After the Gregorian reform (year >= 1583), 'standard', 'gregorian', and
    'proleptic_gregorian' produce identical dates, leap years, and day counts.
    Genuine calendar mismatches (e.g., noleap vs gregorian, 360_day vs gregorian,
    or pre-1583 gregorian vs proleptic_gregorian) remain distinct and are rejected.
    """
    name = str(calendar_name).strip().lower()
    if y_start >= 1583 and name in MODERN_GREGORIAN_ALIASES:
        return "gregorian_modern"
    if name in NOLEAP_ALIASES:
        return "noleap"
    if name in ALL_LEAP_ALIASES:
        return "all_leap"
    return name


def normalize_date(value):
    if isinstance(value, np.datetime64):
        return dt.date.fromisoformat(np.datetime_as_string(value, unit="D"))
    return value


def days_in_native_month(value):
    value = normalize_date(value)
    if hasattr(value, "daysinmonth"):
        return int(value.daysinmonth)
    cal = str(getattr(value, "calendar", "standard"))
    if cal == "360_day":
        return 30
    if cal in ("noleap", "365_day"):
        return int(CANONICAL_MONTH_LENGTHS[value.month - 1])
    if cal in ("all_leap", "366_day") and value.month == 2:
        return 29
    return calendar.monthrange(int(value.year), int(value.month))[1]


def canonical_intervals(dates):
    """Return canonical [left,right] boundaries for native dates, length D."""
    dates = [normalize_date(x) for x in dates]
    months = np.array([x.month - 1 for x in dates], dtype=int)
    days = np.array([x.day for x in dates], dtype=float)
    native_lengths = np.array([days_in_native_month(x) for x in dates], dtype=float)
    width = CANONICAL_MONTH_LENGTHS[months] / native_lengths
    left = CANONICAL_MONTH_STARTS[months] + (days - 1) * width
    right = CANONICAL_MONTH_STARTS[months] + days * width
    return left, right


def map_daily_weights(dates, weights365, prefix=None):
    """Translate masks (365,C) to native dates (D,C), preserving missing columns.

    Pass only the cell chunk needed by the caller. An optional precomputed
    cumulative sum must have shape (366,C), with its first row zero.
    """
    values = np.asarray(weights365, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != 365:
        raise ValueError("weights365 must have shape (365, cells)")
    if np.any(np.isfinite(values) & ((values < 0) | (values > 1))):
        raise ValueError("calendar weights must lie within [0,1]")
    valid_column = np.isfinite(values).all(axis=0)
    clean = np.where(np.isfinite(values), values, 0.0)
    if prefix is None:
        prefix = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(clean, axis=0)])
    else:
        prefix = np.asarray(prefix, dtype=float)
        if prefix.shape != (366, values.shape[1]):
            raise ValueError("prefix must have shape (366,cells)")
    left, right = canonical_intervals(dates)

    def integral(x):
        x = np.clip(x, 0.0, 365.0)
        idx = np.floor(x + 1e-12).astype(int)
        idx = np.clip(idx, 0, 365)
        frac = np.maximum(x - idx, 0.0)
        return prefix[idx] + frac[:, None] * clean[np.minimum(idx, 364)]

    result = (integral(right) - integral(left)) / (right - left)[:, None]
    result[:, ~valid_column] = np.nan
    return np.clip(result, 0.0, 1.0).astype(np.float32)


def consecutive_day_mask(dates):
    values = [normalize_date(x) for x in dates]
    return np.array([b == a + dt.timedelta(days=1) for a,b in zip(values[:-1],values[1:])], dtype=bool)


def expected_dates_like(example, y_start, y_end):
    """All native calendar dates in inclusive whole-year bounds."""
    example = normalize_date(example)
    cls = type(example)
    try:
        options = {"calendar": example.calendar} if cls.__name__ == "datetime" and hasattr(example, "calendar") else {}
        first = cls(int(y_start), 1, 1, **options)
        stop = cls(int(y_end) + 1, 1, 1, **options)
    except TypeError:
        first, stop = dt.date(int(y_start), 1, 1), dt.date(int(y_end)+1, 1, 1)
    out = []
    while first < stop:
        out.append(first)
        first = first + dt.timedelta(days=1)
    return out


def check_regular_three_hour_day(hours):
    raw = np.asarray(hours)
    if raw.shape != (8,) or not np.isfinite(raw).all():
        return False
    h = raw.astype(int)
    if np.any(h != raw) or np.any((h < 0) | (h > 23)) or len(np.unique(h)) != 8:
        return False
    h = np.sort(h)
    return bool(np.all(np.diff(np.r_[h, h[0]+24]) == 3))
