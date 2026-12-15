Optimizer Engine - Runbook

Core files in this repository:
- /home/runner/work/Optimizer-Engine/Optimizer-Engine/backtest_engine.py
- /home/runner/work/Optimizer-Engine/Optimizer-Engine/data_loader.py
- /home/runner/work/Optimizer-Engine/Optimizer-Engine/optimizer_worker.py
- /home/runner/work/Optimizer-Engine/Optimizer-Engine/optimize_all.py
- /home/runner/work/Optimizer-Engine/Optimizer-Engine/presets.py
- /home/runner/work/Optimizer-Engine/Optimizer-Engine/tickers_supertrend.yaml (or tickers_daybox.yaml for Day Box)
- /home/runner/work/Optimizer-Engine/Optimizer-Engine/export_trades.py
- /home/runner/work/Optimizer-Engine/Optimizer-Engine/compare_parity.py

Workflow (required order):
1) Data sanity check
2) Parity check
3) Per-symbol preset check for the available 15m and 30m entries
4) Staged search per ticker and timeframe:
   a. Initial random grid search over a wide, loose base grid
      (grid_constrained: stMultiplier 1-5, stPeriod 6-18, atrSLmult 1-2.6,
      atrTPmult 1.6-10, emaLen 20-300), seeded per ticker/timeframe so
      parallel workers explore different grid points and take pressure off
      the CPU
   b. Expanded grid narrowed around the best suitable candidate from the
      initial stage
   c. Interactive gate: review the current results and decide whether to move
      to the next ticker or keep widening the expanded search
5) Robustness check
6) Finalize presets

Each ticker/timeframe gets a flat 1 hour budget
(optimization.timeframe_time_budget_seconds), so a ticker with 3 timeframes
takes up to 3h regardless of other timeframes' Status.
optimize_all.py runs 2 tickers in parallel (optimization.workers) and never
prompts, so it can run unattended 24/7. A timeframe moves on immediately,
mid-run, as soon as it finds a suitable candidate strictly better than the best
that existed when the run started (the initial/previous best never counts), or
when its hour is up. optimization.rounds_per_timeframe (default 1) can split
the hour into several equal rounds. The acceptance bar is
positive net profit, profit factor >= 1.8, win rate >= 60%, at least 100 trades,
and a low max drawdown (<= 20% by default).

Candidate suitability filters and the gating summary thresholds are
configurable via the optimization block in tickers_supertrend.yaml / tickers_daybox.yaml (filters /
strong_filters). Candidates are ranked by score, preferring lower drawdown on
ties. Set
staged_search.enabled: false to fall back to the legacy
constrained/fallback/expanded phases.

1) Install dependencies:
   python -m pip install pyyaml pandas pytz

2) Parity export (single ticker, fixed params, use the same timeframe as tickers_supertrend.yaml):
   python export_trades.py \
     --input data/NVDA_30m.tsv \
     --output optimizer_results/parity_nvda.csv \
     --ticker NVDA \
     --intrabar-path ohlc \
     --slippage 0.0 \
     --commission-pct 0.0 \
     --position-size 1.0

3) Compare with TradingView export:
   python compare_parity.py optimizer_results/parity_nvda.csv AutoTrader_30M_NASDAQ_NVDA_YYYY-MM-DD.csv

4) If parity is acceptable, set parity_ok: true in /home/runner/work/Optimizer-Engine/Optimizer-Engine/tickers_supertrend.yaml (or tickers_daybox.yaml for Day Box)

5) Run staged optimization (per ticker entry, i.e. each ticker at 15m and 30m):
   python optimize_all.py

6) Refine a single ticker after optimize_all:
   python optimize_single.py --symbol NVDA

   Optional overrides:
   - --phase refine_nvda
   - --top-k 10
   - --time-budget 2400

   This command runs a focused grid around the timeframe-specific values in
   presets.py. If both 15m and 30m TSVs are available for the symbol, refinement
   runs once per timeframe and writes timeframe-specific output files. The
   refinement grid narrows around each preset with these fixed windows:
   stMultiplier Ã‚Â±1 by 0.1, stPeriod Ã‚Â±1 by 1, atrSLmult Ã‚Â±0.5 by 0.1,
   atrTPmult Ã‚Â±0.5 by 0.1, emaLen Ã‚Â±10 by 1, and maxEntryCandleATR Ã‚Â±2 by 0.1
   (about 6.5M combinations, walked in randomized order with the numba engine). Single-ticker refinement keeps
   only candidates with positive net profit, win rate >= 60%, profit factor >=\n   1.8, at least 100 trades, and max drawdown <= 20%.

Outputs:
- optimizer_results/best_{SYMBOL}_preset.csv
- optimizer_results/best_{SYMBOL}_initial.csv
- optimizer_results/best_{SYMBOL}_expanded.csv
- optimizer_results/report_{SYMBOL}_preset.json
- optimizer_results/report_{SYMBOL}_initial.json
- optimizer_results/report_{SYMBOL}_expanded.json
- optimizer_results/best_presets.csv
- optimizer_results/progress.csv
- optimizer_results/best_{SYMBOL}_refine.csv        (optimize_single.py)
- optimizer_results/report_{SYMBOL}_refine.json     (optimize_single.py)
- optimizer_results/progress_single.csv             (optimize_single.py)

Strategy selection (Supertrend or Day Box):
   python optimize_all.py                      # prompts 1. Supertrend / 2. Day Box when run in a terminal
   python optimize_all.py --strategy supertrend
   python optimize_all.py --strategy daybox
   python optimize_single.py --symbol NVDA --strategy daybox
   Without --strategy and without a terminal (unattended runs) Supertrend is used.
   Day Box reads its own tickers_daybox.yaml (separate Status values per strategy, so finishing a timeframe for Supertrend does not skip it for Day Box),, optimizes
   retestTolerancePct, rejectionTolerancePct, riskReward and slBufferPct (grid and
   fixed Pine inputs configurable under the "daybox:" block in tickers_daybox.yaml) with
   backtest_daybox.py, and writes ONLY to separate folders:
   - optimizer_results/daybox/  (best_*.csv, report_*.json, best_presets.csv, progress.csv)
   - completed_runs/daybox/ and checkpoints/daybox/
   Supertrend results stay in the original top-level folders.
   Extended hours: like Supertrend, Day Box trades every bar in the TSV (pre/after-market included);
   no session filter is applied and the previous day's high/low box includes extended-hours bars.

Sessions (24h data vs. ETH/RTH parity):
   By default every bar in the file is tradeable (full 24h). To trade only inside a
   window, set execution.session in the yaml (also execution.session_timezone,
   default America/New_York) or pass --session to export_trades.py, e.g.
   "09:30-16:00" (RTH) or "04:00-20:00" (ETH). Indicators (ATR, Supertrend, EMA and
   the Day Box previous-day range) always use ALL bars; only opening/closing trades is
   restricted to the window. Positions held outside the window are managed again on the
   next in-session bar (gaps fill at that bar's open). Because 24h data changes the
   indicators, re-run parity against a TradingView export of the same 24h dataset.

Fill model (Supertrend, TradingView parity):
   execution.fill_model (export_trades.py --fill-model) is "signal_close" by default in the
   optimizer config: it matches the updated Pine script (process_orders_on_close=true,
   pyramiding=0) - signals on a bar's close fill at THAT bar's close; one position at a time,
   an opposite signal reverses at the close. Exit levels still use the previous bar's ATR and
   only go live the bar after entry. "next_open" is the old Pine model (fill at the NEXT bar's open;
   re-run parity against a TradingView export from the matching script version). The rest below applies
   to both: exit levels use the previous bar's ATR and only go live the bar after entry, signals wait
   for the EMA warm-up (emaLen bars), one position at a time, gaps fill at the open and
   TradingView's high/low ordering decides bars that touch both stop and target.
   execution.tick_size (--tick-size, default 0.01) snaps opens to the tick and rounds stop/
   target away from entry. "close" keeps the legacy fill-at-signal-close model.
   Verified: AAPL 15m (ST 10/2.1, EMA 150, SL 2.9, TP 2.2, maxEntryCandleATR 1.5) matches all
   166 TradingView trades exactly:
   python export_trades.py -i "data\BATS_AAPL, 15_4bfe3.csv" -t AAPL --timeframe 15M -o t.csv --fill-model next_open --tick-size 0.01 --st-multiplier 2.1 --st-period 10 --atr-sl-mult 2.9 --atr-tp-mult 2.2 --ema-len 150 --max-entry-candle-atr 1.5
   python compare_parity.py t.csv "AutoTrader_15M_(Parametric)_NASDAQ_AAPL_2026-12-04_ac471.csv"

Tests:
   python -m unittest discover -s tests -v


Search mode: both configs use search_mode: full (exhaustive). The whole grid is walked in order from the bottom, in checkpointed windows, until a better suitable candidate is found or the grid is exhausted; restarts resume from the checkpoint. Set search_mode: randomized for the old random walk.
