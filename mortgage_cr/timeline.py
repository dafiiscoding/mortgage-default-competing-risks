"""Training windows, held-out blocks and the out-of-time label of a (train, test, H) triple.

A landmark in month s with horizon H looks at outcomes up to s + H. Two calendars can therefore leak
into each other even when their landmark months do not overlap: a model trained on landmarks up to
2002-12 with H = 12 has seen outcomes up to 2003-12.

Label of a (train, test, H) triple:
    in-time      the landmark calendars overlap
    clean        forward (train before test): reach(train, H) < start(test)
                 backward (train after test): reach(test, H) < start(train)
    adjacent     otherwise; the outcome window touches the other calendar for `touch` months
"""
from __future__ import annotations

from dataclasses import dataclass

#: Development windows (landmark calendars): each model is fit separately per window.
WINDOWS = {
    "W1": ("2000-01", "2002-12"),
    "W2": ("2004-01", "2006-12"),
    "W3": ("2011-01", "2012-12"),
    "W4": ("2013-01", "2014-12"),
}
#: Held-out blocks: block -> (origination vintage, first landmark, last landmark). Loans disjoint from DEV.
BLOCKS = {
    "E1": (2002, "2003-01", "2006-12"),
    "E2": (2006, "2007-01", "2010-12"),
    "E3": (2009, "2010-01", "2013-12"),
    "E4": (2014, "2015-01", "2018-12"),
    "E5": (2019, "2020-01", "2023-12"),
}
HORIZONS = (12, 36)
IN_TIME, CLEAN, ADJACENT = "in-time", "clean", "adjacent"


def month_index(t: str) -> int:
    """'YYYY-MM' -> month index."""
    if len(t) != 7 or t[4] != "-":
        raise ValueError(f"month must be YYYY-MM: {t!r}")
    return int(t[:4]) * 12 + int(t[5:]) - 1


def month_str(m: int) -> str:
    return f"{m // 12:04d}-{m % 12 + 1:02d}"


def overlap(a: int, b: int, c: int, d: int) -> int:
    """Number of months shared by [a, b] and [c, d]."""
    return max(0, min(b, d) - max(a, c) + 1)


def reach(last: str, H: int) -> str:
    """Last calendar month whose outcome a landmark <= `last` with horizon H can see (s + H)."""
    if H <= 0:
        raise ValueError("H must be positive")
    return month_str(month_index(last) + H)


@dataclass(frozen=True)
class TripleLabel:
    label: str
    direction: str  # 'forward' · 'backward' · 'overlap'
    touch: int      # in-time: overlapping landmark months; adjacent: months of contact; clean: 0


def label_calendars(train: tuple[str, str], test: tuple[str, str], H: int) -> TripleLabel:
    a, b = month_index(train[0]), month_index(train[1])
    c, d = month_index(test[0]), month_index(test[1])
    if a > b or c > d:
        raise ValueError("calendar starts after it ends")
    g = overlap(a, b, c, d)
    if g:
        return TripleLabel(IN_TIME, "overlap", g)
    if b < c:                                          # forward: train outcomes [a, b + H] vs test landmarks [c, d]
        touch = overlap(c, d, a, month_index(reach(train[1], H)))
        return TripleLabel(ADJACENT if touch else CLEAN, "forward", touch)
    touch = overlap(a, b, c, month_index(reach(test[1], H)))  # backward: test outcomes vs train landmarks
    return TripleLabel(ADJACENT if touch else CLEAN, "backward", touch)


def calendar_of(name: str) -> tuple[str, str]:
    if name in BLOCKS:
        return BLOCKS[name][1:]
    if name in WINDOWS:
        return WINDOWS[name]
    raise KeyError(name)


def label_triple(train: str, test: str, H: int) -> TripleLabel:
    if H not in HORIZONS:
        raise ValueError(f"H = {H}: only {HORIZONS} are pre-registered")
    if train == test:
        raise ValueError("train == test is not a transfer triple")
    return label_calendars(calendar_of(train), calendar_of(test), H)


def clean_test_months(test: str, H: int, *train: str) -> list[str]:
    """Landmark months of `test` that are clean with respect to EVERY training window given.

    Used to score a contrast between two windows on landmarks neither of them could have seen.
    In-time pairs cannot be cut this way and raise.
    """
    c, d = (month_index(t) for t in calendar_of(test))
    for tr in train:
        if label_triple(tr, test, H).label == IN_TIME:
            raise ValueError(f"({tr}, {test}) is in-time: cannot be made clean by dropping months")
    return [month_str(x) for x in range(c, d + 1)
            if all(label_calendars(calendar_of(tr), (month_str(x), month_str(x)), H).label == CLEAN for tr in train)]
