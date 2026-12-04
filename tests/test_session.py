import copy
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import backtest_daybox as db
import backtest_engine as ref
import backtest_fast as fast
from session import parse_session, tradeable_mask
from test_fast_engine import make_candles

START = datetime(2026, 3, 2, 0, 0, tzinfo=timezone.utc)
PARAMS = {"ticker": "X", "timeframe": "15m", "stMultiplier": 1.5, "stPeriod": 5,
          "atrSLmult": 1.0, "atrTPmult": 1.5, "emaLen": 20}


def timed_candles(n=1500):
    candles = make_candles(n)
    for i, c in enumerate(candles):
        c["time"] = START + timedelta(minutes=15 * i)
    return candles


class SessionTests(unittest.TestCase):
    def test_parse(self):
        self.assertIsNone(parse_session(None))
        self.assertIsNone(parse_session("24h"))
        self.assertEqual(parse_session("09:30-16:00"), (570, 960))
        with self.assertRaises(ValueError):
            parse_session("nonsense")

    def test_mask_uses_exchange_time_and_wraps_midnight(self):
        times = [datetime(2026, 3, 2, 14, 30, tzinfo=timezone.utc),   # 09:30 NY
                 datetime(2026, 3, 2, 21, 0, tzinfo=timezone.utc)]    # 16:00 NY
        self.assertEqual(tradeable_mask(times, "09:30-16:00").tolist(), [True, False])
        self.assertEqual(tradeable_mask(times, "16:00-09:30").tolist(), [False, True])
        self.assertEqual(tradeable_mask(times, "24h").tolist(), [True, True])

    def test_24h_is_default_and_filter_trades_only_in_session(self):
        candles = timed_candles()
        base = fast.run_backtest(candles, PARAMS)["trade_dicts"]
        self.assertEqual(base, fast.run_backtest(candles, {**PARAMS, "session": "24h"})["trade_dicts"])
        trades = fast.run_backtest(candles, {**PARAMS, "session": "09:30-16:00"})["trade_dicts"]
        self.assertGreater(len(trades), 5)
        mask = tradeable_mask([c["time"] for c in candles], "09:30-16:00")
        last = len(candles) - 1
        for t in trades:
            self.assertTrue(mask[t["entry_bar_index"]])
            if t["exit_bar_index"] != last:  # forced close on the final bar
                self.assertTrue(mask[t["exit_bar_index"]])

    def test_reference_and_fast_engines_agree_with_session(self):
        candles = timed_candles()
        params = {**PARAMS, "session": "09:30-16:00"}
        expected = ref.run_backtest(copy.deepcopy(candles), params)["trade_dicts"]
        actual = fast.run_backtest(candles, params)["trade_dicts"]
        self.assertGreater(len(expected), 5)
        self.assertEqual(
            [(e["entry_bar_index"], e["exit_bar_index"], e["exit_reason"]) for e in expected],
            [(a["entry_bar_index"], a["exit_bar_index"], a["exit_reason"]) for a in actual],
        )

    def test_daybox_respects_session(self):
        candles = timed_candles()
        mask = tradeable_mask([c["time"] for c in candles], "09:30-16:00")
        trades = db.run_backtest(candles, {"ticker": "X", "session": "09:30-16:00"})["trade_dicts"]
        self.assertGreater(len(trades), 0)
        for t in trades:
            self.assertTrue(mask[t["entry_bar_index"]])


if __name__ == "__main__":
    unittest.main()
