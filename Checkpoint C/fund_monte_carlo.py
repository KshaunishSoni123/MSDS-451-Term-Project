"""
Monte Carlo of the final fund: LSTM weights + Bollinger overlay + fund fees.

overlay_backtest.py runs the fund once, on the real 2024-2026 prices. This
script runs the same fund on many simulated price histories of the same
length and compares it with XBI and SPY on each one.

Path generation: stationary block bootstrap (Politis & Romano, 1994), the
same method as bollinger_monte_carlo.py and Checkpoint B's monte_carlo.py.
    * Whole real trading days are drawn jointly for every LSTM asset (the
      stocks plus SHY and TLT), XBI and SPY, so cross-asset correlation is
      kept. Blocks of consecutive days (geometric, mean ``--block-length``)
      keep volatility clustering and the short-horizon structure the
      Bollinger signal trades on.
    * Days before a ticker listed are filled with a random day from that
      ticker's own history.
    * Each path is ``trend_window`` warm-up days (so the bands and the
      200-day trend filter are warm) plus as many days as the real backtest.

On every path the fund is run exactly as in overlay_backtest.py:
    * The LSTM weight schedule is held fixed: the real quarterly weights from
      Checkpoint B, applied on the same trading-day offsets. The LSTM is not
      re-run on simulated features, so this measures how the chosen
      portfolios and the overlay hold up across other market paths, not how
      the LSTM would have re-picked weights.
    * The Bollinger overlay (simulate), with the same cash reserve and costs.
    * Fund fees (apply_fund_fees): management fee plus a high-water-mark
      performance fee over the hurdle.

Portfolios compared on each path:
    fund         LSTM + Bollinger overlay, net of trading costs and fund fees
    fund_gross   the same before fund fees
    lstm_only    LSTM weights without the overlay, net of fund fees
    xbi, spy     benchmarks (no fees)

Sharpe ratios are on returns in excess of SHY, as in overlay_backtest.py.

Outputs (data/results/):
    fund_mc_paths.parquet          one row per path x portfolio with its metrics
    fund_mc_summary.csv            distribution of each metric per portfolio and the
                                   probability the fund beats it on the same path
    fund_mc_equity_bands.parquet   percentiles of equity over time (fund, XBI, SPY)

Usage:
    python fund_monte_carlo.py                    # 2,000 paths, real backtest length
    python fund_monte_carlo.py --paths 500 --seed 7
    python fund_monte_carlo.py --block-length 21 --management-fee 0.02
"""

import argparse
import logging
import time

import numpy as np
import pandas as pd

from bollinger_monte_carlo import QUANTILES, rolling_mean_std, simulate_log_returns
from bollinger_trading import (
    RESULTS_DIR, TRADING_DAYS, BollingerMeanReversion, add_cost_args, add_exposure_args,
    cost_bps, performance_metrics,
)
from overlay_backtest import (
    CASH, CHECKPOINT_B, SAFE_HAVENS, apply_fund_fees, load_checkpoint_b, simulate,
)

BENCHMARKS = ["XBI", "SPY"]
PORTFOLIOS = ["fund", "fund_gross", "lstm_only", "xbi", "spy"]

log = logging.getLogger("fund_monte_carlo")


# ---------------------------------------------------------------------------
# Signals on simulated prices
# ---------------------------------------------------------------------------

def simulated_signals(strategy, price):
    """Bollinger signal state (+1/0/-1) for a (time, columns) price array,
    using the same indicator definitions as BollingerMeanReversion.indicators."""
    sma, sigma = rolling_mean_std(price, strategy.window)
    trend, _ = rolling_mean_std(price, strategy.trend_window)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (price - sma) / np.where(sigma > 0, sigma, np.nan)
    return strategy.positions_array(z, price, trend)


def metrics(r, rf):
    m = performance_metrics(r, rf=rf)
    return {k: m[k] for k in ("total_return", "cagr", "ann_vol", "sharpe", "max_drawdown")}


# ---------------------------------------------------------------------------
# Simulation driver
# ---------------------------------------------------------------------------

def run(args, strategy):
    weights, _, px, calendar = load_checkpoint_b(args.checkpoint_b)
    assets = list(weights.columns)
    stocks = [a for a in assets if a not in SAFE_HAVENS]
    cols = assets + BENCHMARKS
    # Non-positive prices (e.g. CBIO's adjusted history before 2022-09-21) are
    # treated as missing and filled from the ticker's valid days
    prices = px[cols].where(px[cols] > 0)
    log_rets = np.log(prices).diff().iloc[1:].to_numpy()
    log_rets = log_rets[~np.isnan(log_rets).all(axis=1)]

    # Rebalances on the same trading-day offsets as the real backtest
    n_test = len(calendar)
    warmup = max(strategy.trend_window, strategy.window)
    n_days = warmup + n_test
    s_cols = [cols.index(s) for s in stocks]
    log.info("Fund Monte Carlo: %d paths x %d days (%d warm-up + %d test) from %d real days "
             "(%s -> %s); %d rebalances", args.paths, n_days, warmup, n_test, len(log_rets),
             px.index[0].date(), px.index[-1].date(), len(weights))

    rng = np.random.default_rng(args.seed)
    rows, equity = [], {p: [] for p in ("fund", "xbi", "spy")}
    started = time.time()
    for b0 in range(0, args.paths, args.batch_size):
        nb = min(args.batch_size, args.paths - b0)
        sim = simulate_log_returns(rng, log_rets, nb, n_days, args.block_length)
        price = np.exp(np.cumsum(sim, axis=0))                         # (days, paths, cols)
        sig = simulated_signals(strategy, price[:, :, s_cols].reshape(n_days, -1))
        sig = sig[warmup:].reshape(n_test, nb, len(stocks))
        simple = np.exp(sim[warmup:]) - 1
        simple[0] = 0.0                                                # first rebalance day

        for p in range(nb):
            returns = pd.DataFrame(simple[:, p, :], index=calendar, columns=cols)
            signals = pd.DataFrame(sig[:, p, :], index=calendar, columns=stocks)
            rf = returns[CASH].iloc[1:]

            gross, _, trades = simulate(weights, returns[assets], signals, strategy,
                                        args.capital, reserve=args.cash_reserve)
            lstm, _, _ = simulate(weights, returns[assets], signals, strategy,
                                  args.capital, overlay=False)
            fee_args = (args.capital, args.management_fee, args.performance_fee,
                        args.hurdle_rate, args.fee_period)
            net, ledger = apply_fund_fees(gross, *fee_args)
            lstm_net, _ = apply_fund_fees(lstm, *fee_args)

            series = {"fund": net, "fund_gross": gross, "lstm_only": lstm_net,
                      "xbi": returns["XBI"].iloc[1:], "spy": returns["SPY"].iloc[1:]}
            for name, r in series.items():
                row = {"path": b0 + p, "portfolio": name, **metrics(r, rf)}
                if name == "fund":
                    row.update(
                        management_fees_usd=ledger["management_fee"].sum(),
                        performance_fees_usd=ledger["performance_fee"].sum(),
                        closed_trades=int((trades["exit_reason"] != "open").sum()),
                        trade_pnl_usd=trades["net_pnl"].sum(),
                    )
                rows.append(row)
            for name in equity:
                equity[name].append((1 + series[name]).cumprod().to_numpy(np.float32))

        done = b0 + nb
        if done == args.paths or done % (args.batch_size * 5) == 0:
            log.info("  %d / %d paths (%.0fs)", done, args.paths, time.time() - started)

    paths = pd.DataFrame(rows)
    bands = {}
    for name, eq in equity.items():
        for q, values in zip(QUANTILES, np.quantile(np.stack(eq, axis=1), QUANTILES, axis=1)):
            bands[f"{name}_p{int(q * 100):02d}"] = values
    bands = pd.DataFrame(bands, index=calendar[1:])
    bands.index.name = "day_of_backtest_calendar"
    return paths, bands, calendar


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def summarize(paths):
    """One row per portfolio: the distribution of its metrics, and for every
    portfolio other than the fund, how often the fund beats it on the same path."""
    wide = {m: paths.pivot(index="path", columns="portfolio", values=m)
            for m in ("total_return", "cagr", "sharpe", "max_drawdown")}
    rows = {}
    for name in PORTFOLIOS:
        g = paths[paths["portfolio"] == name]
        r, s, dd = g["total_return"], g["sharpe"], g["max_drawdown"]
        worst = r <= r.quantile(0.05)
        row = {
            "cagr_mean": g["cagr"].mean(),
            "cagr_median": g["cagr"].median(),
            "cagr_p05": g["cagr"].quantile(0.05),
            "cagr_p95": g["cagr"].quantile(0.95),
            "total_return_median": r.median(),
            "ann_vol_median": g["ann_vol"].median(),
            "sharpe_mean": s.mean(),
            "sharpe_median": s.median(),
            "sharpe_p05": s.quantile(0.05),
            "sharpe_p95": s.quantile(0.95),
            "max_drawdown_median": dd.median(),
            "max_drawdown_p05": dd.quantile(0.05),
            "prob_loss": (r < 0).mean(),
            "var_95_total": -r.quantile(0.05),
            "es_95_total": -r[worst].mean(),
        }
        if name != "fund":
            row["prob_fund_beats_sharpe"] = (wide["sharpe"]["fund"] > wide["sharpe"][name]).mean()
            row["prob_fund_beats_cagr"] = (wide["cagr"]["fund"] > wide["cagr"][name]).mean()
            row["prob_fund_shallower_dd"] = (
                wide["max_drawdown"]["fund"] > wide["max_drawdown"][name]).mean()
        else:
            row["performance_fees_usd_median"] = g["performance_fees_usd"].median()
            row["prob_performance_fee_paid"] = (g["performance_fees_usd"] > 0).mean()
            row["management_fees_usd_median"] = g["management_fees_usd"].median()
        rows[name] = row
    summary = pd.DataFrame(rows).T
    summary.index.name = "portfolio"
    return summary


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--paths", type=int, default=2_000, help="Number of simulated paths")
    parser.add_argument("--block-length", type=float, default=63,
                        help="Mean bootstrap block length in trading days")
    parser.add_argument("--batch-size", type=int, default=50,
                        help="Paths bootstrapped per batch")
    parser.add_argument("--seed", type=int, default=451, help="Random seed")
    parser.add_argument("--checkpoint-b", type=type(CHECKPOINT_B), default=CHECKPOINT_B,
                        help="Checkpoint B folder with the LSTM backtest outputs")
    parser.add_argument("--capital", type=float, default=100_000, help="Starting fund value")
    parser.add_argument("--window", type=int, default=20, help="Bollinger SMA / std window")
    parser.add_argument("--k", type=float, default=2.0, help="Entry threshold in standard deviations")
    parser.add_argument("--trend-window", type=int, default=200, help="Regime filter SMA window")
    parser.add_argument("--no-trend-filter", action="store_true", help="Disable the 200-day SMA filter")
    parser.add_argument("--long-only", action="store_true", help="Disable short (0.5x) signals")
    add_cost_args(parser)
    parser.add_argument("--cash-reserve", type=float, default=0.10,
                        help="Share of the portfolio kept in SHY to fund long tilts (default 0.10)")
    group = parser.add_argument_group("fund fees (same defaults as overlay_backtest.py)")
    group.add_argument("--management-fee", type=float, default=0.01)
    group.add_argument("--performance-fee", type=float, default=0.20)
    group.add_argument("--hurdle-rate", type=float, default=0.05)
    group.add_argument("--fee-period", type=int, default=TRADING_DAYS)
    add_exposure_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    strategy = BollingerMeanReversion(
        window=args.window, k=args.k, trend_window=args.trend_window,
        use_trend_filter=not args.no_trend_filter, allow_short=not args.long_only,
        cost_bps=cost_bps(args), baseline=args.baseline,
        long_exposure=args.long_exposure, short_exposure=args.short_exposure,
    )
    paths, bands, calendar = run(args, strategy)
    summary = summarize(paths)

    paths.to_parquet(RESULTS_DIR / "fund_mc_paths.parquet", index=False)
    summary.to_csv(RESULTS_DIR / "fund_mc_summary.csv")
    bands.to_parquet(RESULTS_DIR / "fund_mc_equity_bands.parquet")
    log.info("Wrote fund Monte Carlo results to %s", RESULTS_DIR)

    show = ["cagr_median", "cagr_p05", "cagr_p95", "sharpe_median", "max_drawdown_median",
            "prob_loss", "prob_fund_beats_sharpe", "prob_fund_beats_cagr", "prob_fund_shallower_dd"]
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200):
        print(f"\nFund Monte Carlo: {args.paths:,} paths x {len(calendar) - 1} trading days "
              f"(same length as the {calendar[1].date()} -> {calendar[-1].date()} backtest)")
        print(summary[show].to_string(na_rep="-"))


if __name__ == "__main__":
    main()
