# session.py
"""Optional trading-session filter shared by all backtest engines.

Indicators (ATR, Supertrend, EMA, Day Box range) always use every bar in the file.
The filter only decides on which bars the engine may open or close trades, so a
24h dataset can be traded with regular-hours (or any custom) rules.

Spec: None / "24h" / "all" -> every bar (default), or "HH:MM-HH:MM" in exchange
time (end exclusive, wraps past midnight if start > end). A bar is inside the
session when its open time falls in the window.
"""

from typing import Any, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DEFAULT_TIMEZONE = "America/New_York"
_FULL = {"", "24h", "24", "all", "full", "full24h", "none"}


def parse_session(spec: Any) -> Optional[Tuple[int, int]]:
    """Returns (start_minute, end_minute) or None when every bar is tradeable."""
    if spec is None:
        return None
    text = str(spec).strip().lower().replace(" ", "")
    if text in _FULL:
        return None
    try:
        start_s, end_s = text.split("-")
        start = int(start_s[:2]) * 60 + int(start_s[3:5])
        end = int(end_s[:2]) * 60 + int(end_s[3:5])
    except (ValueError, IndexError):
        raise ValueError(f"Invalid session '{spec}'; expected 24h or HH:MM-HH:MM")
    if start == end:
        return None
    return start, end


def tradeable_mask(times: Sequence[Any], spec: Any, timezone: str = DEFAULT_TIMEZONE) -> np.ndarray:
    window = parse_session(spec)
    if window is None:
        return np.ones(len(times), dtype=bool)
    index = pd.DatetimeIndex(times)
    index = index.tz_localize("UTC") if index.tz is None else index
    local = index.tz_convert(timezone)
    minutes = np.asarray(local.hour * 60 + local.minute)
    start, end = window
    if start < end:
        return (minutes >= start) & (minutes < end)
    return (minutes >= start) | (minutes < end)
