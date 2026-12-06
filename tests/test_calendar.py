from datetime import date

import pytest

from bondengine.calendar import (WEEKENDS, BusinessDayConvention as BDC, Calendar, load_calendar,
                                 resolve_calendar, settlement_date)


def test_weekend_adjustment():
    sat = date(2026, 12, 5)
    assert WEEKENDS.adjust(sat, BDC.FOLLOWING) == date(2026, 12, 7)
    assert WEEKENDS.adjust(sat, BDC.PRECEDING) == date(2026, 12, 4)
    assert WEEKENDS.adjust(sat, BDC.MODIFIED_FOLLOWING) == date(2026, 12, 7)
    assert WEEKENDS.adjust(sat, BDC.UNADJUSTED) == sat


def test_modified_following_stays_in_month():
    # Sat 31-Jan-2026: following is Mon 2-Feb (new month) -> roll back to Fri 30-Jan.
    assert WEEKENDS.adjust(date(2026, 1, 31), BDC.MODIFIED_FOLLOWING) == date(2026, 1, 30)
    # Sat 30-May-2026 and Sun 31-May-2026: following is Mon 1-Jun -> Fri 29-May.
    assert WEEKENDS.adjust(date(2026, 5, 31), BDC.MODIFIED_FOLLOWING) == date(2026, 5, 29)


def test_business_day_unchanged_by_every_convention():
    fri = date(2026, 1, 30)
    for bdc in BDC:
        assert WEEKENDS.adjust(fri, bdc) == fri


def test_holidays_are_skipped():
    cal = Calendar("TEST", frozenset({date(2026, 1, 26)}))      # a Monday
    assert not cal.is_business_day(date(2026, 1, 26))
    assert cal.adjust(date(2026, 1, 24), BDC.FOLLOWING) == date(2026, 1, 27)  # Sat -> Tue
    assert cal.adjust(date(2026, 1, 26), BDC.PRECEDING) == date(2026, 1, 23)


def test_settlement_lags():
    fri = date(2026, 1, 23)
    assert settlement_date(fri, 0) == fri
    assert settlement_date(fri, 1) == date(2026, 1, 26)
    assert settlement_date(fri, 2) == date(2026, 1, 27)
    # Trade on Saturday rolls to Monday first.
    assert settlement_date(date(2026, 12, 5), 0) == date(2026, 12, 7)
    cal = Calendar("TEST", frozenset({date(2026, 1, 26)}))
    assert settlement_date(fri, 1, cal) == date(2026, 1, 27)
    with pytest.raises(ValueError):
        settlement_date(fri, 5)


def test_load_calendar_file(tmp_path):
    f = tmp_path / "X.txt"
    f.write_text("# comment\n2026-01-26  # Monday holiday\n\n2026-08-15\n")
    cal = load_calendar(f)
    assert cal.name == "X" and cal.holidays == frozenset({date(2026, 1, 26), date(2026, 8, 15)})
    assert resolve_calendar("X", tmp_path) == cal
    assert resolve_calendar("WEEKENDS") is WEEKENDS
    with pytest.raises(ValueError, match="not found"):
        resolve_calendar("MISSING", tmp_path)
    (tmp_path / "BAD.txt").write_text("26/01/2026\n")
    with pytest.raises(ValueError, match="not an ISO date"):
        load_calendar(tmp_path / "BAD.txt")


def test_parse_conventions():
    assert BDC.parse("modified following") is BDC.MODIFIED_FOLLOWING
    assert BDC.parse("MF") is BDC.MODIFIED_FOLLOWING
    with pytest.raises(ValueError):
        BDC.parse("nearest")
