# -*- coding: utf-8 -*-
"""
Hệ thống Tối ưu hóa Danh mục Đầu tư BB & SMA (Ledoit-Wolf Min-Variance)
Chuyển thể và nâng cấp từ notebook BB_SMA_v4_Colab_FINAL.ipynb sang Streamlit Web App.
"""

from __future__ import annotations

import io
import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.optimize import brentq, minimize
from sklearn.covariance import LedoitWolf

# ==============================================================================
# CẤU HÌNH TRANG & CSS
# ==============================================================================
st.set_page_config(
    page_title="BB & SMA Portfolio Optimizer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.06);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 10px;
        padding: 12px 16px;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.82rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.35rem;
        font-weight: 700;
    }
    .app-banner {
        padding: 1.1rem 1.4rem;
        border-radius: 12px;
        border: 1px solid rgba(29, 78, 216, 0.22);
        background: linear-gradient(135deg, rgba(29, 78, 216, 0.08), rgba(5, 150, 105, 0.06));
        margin-bottom: 1rem;
    }
    .app-banner h1 {
        margin: 0 0 0.3rem 0;
        font-size: 1.65rem;
    }
    .app-banner p {
        margin: 0;
        opacity: 0.85;
        font-size: 0.94rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# CẤU HÌNH MẶC ĐỊNH TỪ NOTEBOOK
# ==============================================================================
DEFAULT_CSV_NAME = "HOSE_2020_2023.csv"
APP_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = APP_DIR / DEFAULT_CSV_NAME

DEFAULT_PARAM_GRID: dict[str, list[Any]] = {
    "bb_period": [14, 20],
    "bb_std": [2.0, 2.5],
    "sma_pair": [(20, 50), (10, 50)],
    "pctb_min": [0.5, 0.8],
    "weight_bb": [0.3, 0.7],
    "max_weight": [0.25, 0.30],
    "lookback": [63, 126],
}


@dataclass(frozen=True)
class StrategyConfig:
    bb_period: int = 14
    bb_std: float = 2.5
    sma_fast: int = 10
    sma_slow: int = 50
    pctb_min: float = 0.8
    pctb_max: float = 1.0
    weight_bb: float = 0.7
    top_n: int = 5
    max_weight: float = 0.25
    lookback: int = 126


NOTEBOOK_BEST_CONFIG = StrategyConfig(
    bb_period=14,
    bb_std=2.5,
    sma_fast=10,
    sma_slow=50,
    pctb_min=0.8,
    pctb_max=1.0,
    weight_bb=0.7,
    top_n=5,
    max_weight=0.25,
    lookback=126,
)

COLOR_MV_FILTER = "#1d4ed8"
COLOR_MV_NOFILTER = "#dc2626"
COLOR_EW_FILTER = "#059669"
COLOR_EW_BENCH = "#6b7280"
COLOR_VNINDEX = "#d97706"
COLOR_WFA = "#0284c7"


# ==============================================================================
# XỬ LÝ DỮ LIỆU & TIỆN ÍCH
# ==============================================================================
def _parse_dates(series: pd.Series, date_format: str) -> pd.Series:
    if date_format != "auto":
        return pd.to_datetime(series, format=date_format, errors="raise")
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return pd.to_datetime(series, format=fmt, errors="raise")
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(series, format="mixed", errors="raise")


def prepare_data(
    raw: pd.DataFrame, date_format: str = "auto", adjusted: bool = True
) -> tuple[pd.DataFrame, bool]:
    """Chuẩn hóa dữ liệu OHLCV, loại bỏ cột rỗng thừa và kiểm tra tính toàn vẹn."""
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    op, cl = ("adj_open", "adj_close") if adjusted else ("open", "close")
    used_adjusted = adjusted
    required = ["date", "ticker", op, cl]
    if set(required) - set(df.columns):
        op, cl = "open", "close"
        used_adjusted = False
        required = ["date", "ticker", op, cl]
        missing = set(required) - set(df.columns)
        if missing:
            raise ValueError(f"Thiếu cột bắt buộc trong dữ liệu: {sorted(missing)}")

    has_vol = "volume" in df.columns
    if has_vol:
        required.append("volume")

    # Chỉ giữ các cột cần thiết (tự động bỏ qua các cột trống 'Unnamed: ...')
    df = df[required].rename(columns={op: "Open", cl: "Close", "volume": "Volume"})

    # Loại bỏ dòng hoàn toàn rỗng nếu có
    df = df.dropna(subset=["date", "ticker"])
    if df["date"].isna().any() or df["ticker"].isna().any():
        raise ValueError("Dữ liệu bị thiếu ngày hoặc mã ticker rỗng.")

    df["date"] = _parse_dates(df["date"], date_format)
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    if df["ticker"].eq("").any():
        raise ValueError("Phát hiện mã ticker rỗng.")

    for col in ["Open", "Close"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if (~np.isfinite(df[col]) | (df[col] <= 0)).any():
            raise ValueError(f"Giá trị {col} bị thiếu, bằng 0 hoặc âm.")

    if has_vol:
        df["Volume"] = pd.to_numeric(df["Volume"], errors="raise")
        if (~np.isfinite(df["Volume"]) | (df["Volume"] < 0)).any():
            raise ValueError("Dữ liệu khối lượng thiếu hoặc có giá trị âm.")

    if df.duplicated(["date", "ticker"]).any():
        raise ValueError("Dữ liệu đầu vào chứa bản ghi trùng ngày và mã ticker.")

    return df.sort_values(["ticker", "date"]).reset_index(drop=True), used_adjusted


def parse_membership(raw_members: pd.DataFrame) -> dict[pd.Timestamp, set[str]]:
    df = raw_members.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if not {"date", "ticker"}.issubset(df.columns):
        raise ValueError("File membership cần có ít nhất 2 cột: `date` và `ticker`.")
    df = df.dropna(subset=["date", "ticker"])
    df["date"] = pd.to_datetime(df["date"], format="mixed", errors="raise")
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    return {day: set(g["ticker"]) for day, g in df.groupby("date")}


@st.cache_data(show_spinner=False)
def load_and_pivot_csv(
    file_bytes: bytes, date_format: str, adjusted: bool
) -> dict[str, Any]:
    raw = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig", low_memory=False)
    data, used_adjusted = prepare_data(raw, date_format=date_format, adjusted=adjusted)
    closes_all = data.pivot(index="date", columns="ticker", values="Close").sort_index()
    opens_all = data.pivot(index="date", columns="ticker", values="Open").reindex_like(
        closes_all
    )
    volumes_all = (
        data.pivot(index="date", columns="ticker", values="Volume").reindex_like(
            closes_all
        )
        if "Volume" in data.columns
        else None
    )
    return {
        "data": data,
        "closes_all": closes_all,
        "opens_all": opens_all,
        "volumes_all": volumes_all,
        "used_adjusted": used_adjusted,
        "has_vnindex": "VNINDEX" in closes_all.columns,
    }


def build_rebalance_schedule(dates: pd.DatetimeIndex) -> dict[pd.Timestamp, pd.Timestamp]:
    """Lịch tái cân bằng chuyển tiếp T+1 từ phiên cuối cùng mỗi tháng."""
    month_end = dates.to_series().groupby(dates.to_period("M")).last()
    schedule: dict[pd.Timestamp, pd.Timestamp] = {}
    for t in month_end:
        loc = dates.get_loc(t)
        if isinstance(loc, int) and loc + 1 < len(dates):
            schedule[dates[loc + 1]] = t
    return schedule


def build_combinations(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys, values = zip(*grid.items())
    return [dict(zip(keys, v)) for v in itertools.product(*values)]


def get_allowed_universe(
    day: pd.Timestamp,
    all_columns: pd.Index,
    membership: dict[pd.Timestamp, set[str]] | None,
) -> set[str]:
    if membership is None:
        return set(all_columns)
    known_dates = [d for d in membership if d <= day]
    if not known_dates:
        return set()
    return membership[max(known_dates)] & set(all_columns)


# ==============================================================================
# LÕI ĐỊNH LƯỢNG: CHỈ BÁO, CHỌN MÃ, TỐI ƯU LEDOIT-WOLF & BACKTEST
# ==============================================================================
def compute_indicators(
    bb_period: int,
    bb_std: float,
    sma_fast: int,
    sma_slow: int,
    closes: pd.DataFrame,
    volumes: pd.DataFrame | None,
    vol_ma20: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame | None]:
    mid = closes.rolling(bb_period, min_periods=bb_period).mean()
    sd = closes.rolling(bb_period, min_periods=bb_period).std(ddof=0)
    upper = mid + bb_std * sd
    lower = mid - bb_std * sd
    width = upper - lower
    pctb = ((closes - lower) / width).where(width > 0)

    sma_f = closes.rolling(sma_fast, min_periods=sma_fast).mean()
    sma_s = closes.rolling(sma_slow, min_periods=sma_slow).mean()
    spread = sma_f / sma_s - 1.0

    if vol_ma20 is None and volumes is not None:
        vol_ma20 = volumes.rolling(20, min_periods=20).mean()

    return {
        "pctb": pctb,
        "sma_fast": sma_f,
        "sma_slow": sma_s,
        "spread": spread,
        "vol_ma20": vol_ma20,
    }


def compute_market_series(
    returns: pd.DataFrame, regime_sma: int
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mkt_ret = returns.mean(axis=1)
    mkt_level = (1.0 + mkt_ret.fillna(0.0)).cumprod() * 100.0
    mkt_sma = mkt_level.rolling(regime_sma, min_periods=regime_sma).mean()
    mkt_on = mkt_level > mkt_sma
    return mkt_level, mkt_sma, mkt_on


def screen_stocks(
    day: pd.Timestamp,
    cfg: StrategyConfig,
    ind: dict[str, pd.DataFrame | None],
    closes: pd.DataFrame,
    returns: pd.DataFrame,
    min_volume: float,
    membership: dict[pd.Timestamp, set[str]] | None = None,
) -> pd.DataFrame:
    """Chấm điểm toàn bộ cổ phiếu tại ngày tín hiệu kèm trạng thái đạt/không đạt bộ lọc."""
    allowed = get_allowed_universe(day, closes.columns, membership)
    frame = pd.DataFrame(
        {
            "pctb": ind["pctb"].loc[day],
            "sma_fast": ind["sma_fast"].loc[day],
            "sma_slow": ind["sma_slow"].loc[day],
            "spread": ind["spread"].loc[day],
            "close": closes.loc[day],
        }
    )
    if ind["vol_ma20"] is not None:
        frame["vol_ma20"] = ind["vol_ma20"].loc[day]
    else:
        frame["vol_ma20"] = np.inf

    frame = frame.reindex(sorted(allowed)).dropna(subset=["close"])
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "ticker",
                "close",
                "pctb",
                "sma_fast",
                "sma_slow",
                "spread",
                "vol_ma20",
                "pass_bb",
                "pass_trend",
                "pass_liq",
                "pass_history",
                "qualified",
                "rank_bb",
                "rank_trend",
                "score",
            ]
        )

    past_ret = returns.loc[:day].tail(cfg.lookback)
    if len(past_ret) == cfg.lookback:
        enough_data = past_ret.notna().all()
    else:
        enough_data = pd.Series(False, index=closes.columns)

    frame["pass_bb"] = frame["pctb"].between(cfg.pctb_min, cfg.pctb_max)
    frame["pass_trend"] = frame["sma_fast"].gt(frame["sma_slow"]) & frame["close"].gt(
        frame["sma_slow"]
    )
    frame["pass_liq"] = frame["vol_ma20"] >= float(min_volume)
    frame["pass_history"] = enough_data.reindex(frame.index, fill_value=False)
    frame["qualified"] = (
        frame["pass_bb"] & frame["pass_trend"] & frame["pass_liq"] & frame["pass_history"]
    )

    frame["rank_bb"] = np.nan
    frame["rank_trend"] = np.nan
    frame["score"] = np.nan
    q_idx = frame.index[frame["qualified"]]
    if len(q_idx) > 0:
        frame.loc[q_idx, "rank_bb"] = frame.loc[q_idx, "pctb"].rank(pct=True)
        frame.loc[q_idx, "rank_trend"] = frame.loc[q_idx, "spread"].rank(pct=True)
        frame.loc[q_idx, "score"] = (
            cfg.weight_bb * frame.loc[q_idx, "rank_bb"]
            + (1.0 - cfg.weight_bb) * frame.loc[q_idx, "rank_trend"]
        )

    return frame.rename_axis("ticker").reset_index()


def select_stocks_v3(
    day: pd.Timestamp,
    cfg: StrategyConfig,
    ind: dict[str, pd.DataFrame | None],
    closes: pd.DataFrame,
    returns: pd.DataFrame,
    min_volume: float,
    membership: dict[pd.Timestamp, set[str]] | None = None,
) -> pd.DataFrame:
    allowed = get_allowed_universe(day, closes.columns, membership)
    if not allowed:
        return pd.DataFrame(columns=["ticker", "score"])

    frame = pd.DataFrame(
        {
            "pctb": ind["pctb"].loc[day],
            "sma_fast": ind["sma_fast"].loc[day],
            "sma_slow": ind["sma_slow"].loc[day],
            "spread": ind["spread"].loc[day],
            "close": closes.loc[day],
        }
    )
    if ind["vol_ma20"] is not None:
        frame["vol_ma20"] = ind["vol_ma20"].loc[day]
    else:
        frame["vol_ma20"] = float(max(min_volume, 1_000_000.0))

    frame = frame.reindex(list(allowed)).dropna(subset=["close"])
    if frame.empty:
        return pd.DataFrame(columns=["ticker", "score"])

    past_ret = returns.loc[:day].tail(cfg.lookback)
    if len(past_ret) == cfg.lookback:
        enough_data = past_ret.notna().all()
    else:
        enough_data = pd.Series(False, index=closes.columns)

    keep = (
        frame["pctb"].between(cfg.pctb_min, cfg.pctb_max)
        & frame["sma_fast"].gt(frame["sma_slow"])
        & frame["close"].gt(frame["sma_slow"])
        & frame["close"].notna()
        & (frame["vol_ma20"] >= float(min_volume))
        & enough_data.reindex(frame.index, fill_value=False)
    )
    frame = frame.loc[keep].copy()
    if frame.empty:
        return pd.DataFrame(columns=["ticker", "score"])

    frame["rank_bb"] = frame["pctb"].rank(pct=True)
    frame["rank_trend"] = frame["spread"].rank(pct=True)
    frame["score"] = cfg.weight_bb * frame["rank_bb"] + (1.0 - cfg.weight_bb) * frame[
        "rank_trend"
    ]
    frame = frame.rename_axis("ticker").reset_index()
    return frame.sort_values(["score", "ticker"], ascending=[False, True]).head(cfg.top_n)


def optimize_portfolio_weights(
    day: pd.Timestamp,
    selected: pd.DataFrame,
    cfg: StrategyConfig,
    returns: pd.DataFrame,
) -> pd.Series:
    """Tối ưu phương sai tối thiểu (Min-Variance) với ước lượng Ledoit-Wolf."""
    names = selected["ticker"].tolist()
    if not names:
        return pd.Series(dtype=float)

    n = len(names)
    invested = min(1.0, n * cfg.max_weight)
    initial = np.full(n, invested / n)
    if n == 1:
        return pd.Series(initial, index=names)

    r = returns.loc[:day, names].tail(cfg.lookback)
    if len(r) != cfg.lookback or r.isna().any().any():
        return pd.Series(initial, index=names)

    cov = LedoitWolf().fit(r.to_numpy()).covariance_
    scale = max(float(np.trace(cov) / n), 1e-12)
    cov = cov / scale

    sol = minimize(
        lambda w: float(w @ cov @ w),
        initial,
        jac=lambda w: 2.0 * (cov @ w),
        method="SLSQP",
        bounds=[(0.0, cfg.max_weight)] * n,
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: float(w.sum() - invested),
                "jac": lambda w: np.ones(n),
            }
        ],
        options={"ftol": 1e-11, "maxiter": 500},
    )
    if not sol.success:
        return pd.Series(initial, index=names)
    return pd.Series(sol.x, index=names)


def _solve_net_equity(
    before: float, w: pd.Series, old_val: pd.Series, cost_rate: float
) -> float:
    if before <= 0.0:
        return 0.0
    if cost_rate <= 0.0:
        return before
    w_arr = w.to_numpy(dtype=float)
    old_arr = old_val.to_numpy(dtype=float)

    def f(n: float) -> float:
        return n + cost_rate * float(np.abs(n * w_arr - old_arr).sum()) - before

    fa = f(0.0)
    fb = f(before)
    if fa >= 0.0:
        return 0.0
    if fb <= 0.0:
        return before
    return float(brentq(f, 0.0, before))


def run_backtest(
    cfg: StrategyConfig,
    start: pd.Timestamp,
    end: pd.Timestamp,
    closes: pd.DataFrame,
    opens: pd.DataFrame,
    volumes: pd.DataFrame | None,
    returns: pd.DataFrame,
    schedule: dict[pd.Timestamp, pd.Timestamp],
    initial_cash: float,
    cost_rate: float,
    min_volume: float,
    method: str = "min_variance",
    filter_regime: bool = True,
    regime_sma: int = 200,
    stop_loss_pct: float = 0.0,
    membership: dict[pd.Timestamp, set[str]] | None = None,
    precomputed_ind: dict[str, pd.DataFrame | None] | None = None,
    precomputed_mkt_on: pd.Series | None = None,
    record_logs: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    ind = (
        precomputed_ind
        if precomputed_ind is not None
        else compute_indicators(
            cfg.bb_period, cfg.bb_std, cfg.sma_fast, cfg.sma_slow, closes, volumes
        )
    )
    if precomputed_mkt_on is not None:
        mkt_on = precomputed_mkt_on
    else:
        _, _, mkt_on = compute_market_series(returns, regime_sma)

    dates = closes.index
    closes_ffill = closes.ffill()
    period_dates = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]

    cash = float(initial_cash)
    holdings = pd.Series(dtype=float)
    entry_prices: dict[str, float] = {}
    daily: list[dict[str, Any]] = []
    rebal_logs: list[dict[str, Any]] = []

    for day in period_dates:
        day_cost, turnover, blocked = 0.0, 0.0, False
        stopped_tickers: list[str] = []

        if day in schedule:
            if volumes is not None and len(holdings):
                blocked = bool(
                    volumes.loc[day].reindex(holdings.index).fillna(0).le(0).any()
                )
            if (not blocked) and len(holdings):
                blocked = bool(opens.loc[day].reindex(holdings.index).isna().any())

            if blocked and record_logs:
                rebal_logs.append(
                    {
                        "exec_date": day,
                        "signal_date": schedule[day],
                        "regime_on": bool(mkt_on.get(schedule[day], False)),
                        "blocked": True,
                        "tickers": ", ".join(sorted(holdings.index.tolist())),
                        "weights": {},
                        "turnover": 0.0,
                        "cost": 0.0,
                        "equity_after": np.nan,
                        "note": "Bị chặn do có mã nắm giữ mất thanh khoản/thiếu giá mở cửa",
                    }
                )

        if day in schedule and not blocked:
            signal_day = schedule[day]
            regime_is_on = bool(mkt_on.get(signal_day, False))

            if filter_regime and not regime_is_on:
                selected = pd.DataFrame(columns=["ticker", "score"])
            else:
                selected = select_stocks_v3(
                    signal_day, cfg, ind, closes, returns, min_volume, membership
                )

            if method == "min_variance":
                weights = optimize_portfolio_weights(signal_day, selected, cfg, returns)
            else:
                names = selected["ticker"].tolist()
                weights = (
                    pd.Series(1.0 / len(names), index=names)
                    if names
                    else pd.Series(dtype=float)
                )

            op = opens.loc[day]
            weights = weights.where(op.reindex(weights.index).notna(), 0.0)
            all_names = holdings.index.union(weights.index)
            old_val = holdings.reindex(all_names, fill_value=0.0) * op.reindex(
                all_names
            ).fillna(0.0)
            w = weights.reindex(all_names, fill_value=0.0)
            before = cash + float(old_val.sum())

            if before > 0.0:
                net = _solve_net_equity(before, w, old_val, cost_rate)
                target = net * w
                trade_val = target - old_val
                day_cost = cost_rate * float(trade_val.abs().sum())
                cash = max(float(before - day_cost - target.sum()), 0.0)
                active = target[target > 1e-9]
                new_holdings = active / op.reindex(active.index)

                # Cập nhật giá vốn cho các vị thế mới (phục vụ stop loss nếu bật)
                new_entries: dict[str, float] = {}
                for tkr in new_holdings.index:
                    exec_price = float(op.loc[tkr])
                    if tkr in entry_prices and tkr in holdings.index:
                        old_sh = float(holdings.loc[tkr])
                        new_sh = float(new_holdings.loc[tkr])
                        if new_sh > old_sh + 1e-9:
                            new_entries[tkr] = (
                                entry_prices[tkr] * old_sh
                                + exec_price * (new_sh - old_sh)
                            ) / new_sh
                        else:
                            new_entries[tkr] = entry_prices[tkr]
                    else:
                        new_entries[tkr] = exec_price
                holdings = new_holdings
                entry_prices = new_entries
                turnover = float(trade_val.abs().sum() / before)

                if record_logs:
                    w_dict = {
                        str(k): float(v)
                        for k, v in weights[weights > 1e-9].sort_values(ascending=False).items()
                    }
                    note = (
                        "Thị trường Downtrend (Risk-Off)"
                        if (filter_regime and not regime_is_on)
                        else ("Không có mã đạt tiêu chí lọc" if not w_dict else "Tái cân bằng")
                    )
                    rebal_logs.append(
                        {
                            "exec_date": day,
                            "signal_date": signal_day,
                            "regime_on": regime_is_on,
                            "blocked": False,
                            "tickers": ", ".join(w_dict.keys()) if w_dict else "100% Tiền mặt",
                            "weights": w_dict,
                            "turnover": turnover,
                            "cost": day_cost,
                            "equity_after": before - day_cost,
                            "note": note,
                        }
                    )

        # Kiểm tra cắt lỗ tùy chọn (tắt mặc định stop_loss_pct = 0.0 để khớp notebook)
        if stop_loss_pct > 0.0 and len(holdings):
            day_close = closes_ffill.loc[day]
            to_drop = []
            for tkr, shares in holdings.items():
                ep = entry_prices.get(tkr, np.nan)
                cp = float(day_close.get(tkr, np.nan))
                if np.isfinite(ep) and ep > 0 and np.isfinite(cp):
                    if (cp / ep - 1.0) <= -stop_loss_pct:
                        gross = shares * cp
                        fee = gross * cost_rate
                        cash += max(gross - fee, 0.0)
                        day_cost += fee
                        to_drop.append(tkr)
                        stopped_tickers.append(tkr)
            if to_drop:
                holdings = holdings.drop(labels=to_drop)
                for tkr in to_drop:
                    entry_prices.pop(tkr, None)

        marks = closes_ffill.loc[day].reindex(holdings.index)
        equity = cash + float((holdings * marks).sum())
        daily.append(
            {
                "date": day,
                "equity": equity,
                "cash": cash,
                "cost": day_cost,
                "turnover": turnover,
                "holdings": len(holdings),
                "blocked": blocked,
                "stopped": ", ".join(stopped_tickers) if stopped_tickers else "",
            }
        )

    curve = pd.DataFrame(daily).set_index("date")
    curve["return"] = curve["equity"].pct_change().fillna(0.0)
    peak = curve["equity"].cummax()
    curve["drawdown"] = curve["equity"] / peak - 1.0
    return curve, rebal_logs


def build_benchmark_curve(
    series_level: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    initial_cash: float,
    holdings_count: int,
) -> pd.DataFrame:
    idx = series_level.index[
        (series_level.index >= pd.Timestamp(start))
        & (series_level.index <= pd.Timestamp(end))
    ]
    proxy = series_level.reindex(idx).dropna()
    if proxy.empty:
        return pd.DataFrame()
    pc = pd.DataFrame({"equity": proxy / proxy.iloc[0] * float(initial_cash)}, index=proxy.index)
    pc["cash"] = 0.0
    pc["return"] = pc["equity"].pct_change().fillna(0.0)
    pc["drawdown"] = pc["equity"] / pc["equity"].cummax() - 1.0
    pc["cost"] = 0.0
    pc["turnover"] = 0.0
    pc["holdings"] = holdings_count
    pc["blocked"] = False
    return pc


def evaluate_metrics(
    curve: pd.DataFrame, initial_cash: float, risk_free_annual: float = 0.0
) -> dict[str, Any]:
    if curve.empty:
        return {
            "Return": np.nan,
            "CAGR": np.nan,
            "Volatility": np.nan,
            "Sharpe": np.nan,
            "Sortino": np.nan,
            "MaxDrawdown": np.nan,
            "Calmar": np.nan,
            "TotalCost": 0.0,
            "TotalTurnover": 0.0,
            "AvgHoldings": 0.0,
            "InvestedDays": 0,
            "BlockedRebalances": 0,
        }

    r = curve["return"]
    rf_daily = (1.0 + risk_free_annual) ** (1.0 / 252.0) - 1.0
    excess = r - rf_daily
    sigma = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    downside = excess[excess < 0.0]
    down_std = float(np.sqrt((downside**2).mean())) if len(downside) > 0 else 0.0

    total_return = float(curve["equity"].iloc[-1] / float(initial_cash) - 1.0)
    n_days = max(len(curve), 1)
    cagr = float((1.0 + total_return) ** (252.0 / n_days) - 1.0) if (1.0 + total_return) > 0 else -1.0
    sharpe = float(np.sqrt(252.0) * excess.mean() / sigma) if sigma > 0 else np.nan
    sortino = float(np.sqrt(252.0) * excess.mean() / down_std) if down_std > 0 else np.nan
    mdd = float(curve["drawdown"].min())
    calmar = float(cagr / abs(mdd)) if mdd < 0 else np.nan

    return {
        "Return": total_return,
        "CAGR": cagr,
        "Volatility": sigma * np.sqrt(252.0),
        "Sharpe": sharpe,
        "Sortino": sortino,
        "MaxDrawdown": mdd,
        "Calmar": calmar,
        "TotalCost": float(curve["cost"].sum()),
        "TotalTurnover": float(curve["turnover"].sum()),
        "AvgHoldings": float(curve["holdings"].mean()),
        "InvestedDays": int((curve["holdings"] > 0).sum()),
        "BlockedRebalances": int(curve["blocked"].sum()),
    }


def run_assert_checks(
    curve: pd.DataFrame, start_date: pd.Timestamp, top_n: int, has_volumes: bool
) -> list[dict[str, Any]]:
    checks = []
    checks.append(
        {
            "Kiểm tra": "Ngày bắt đầu backtest hợp lệ",
            "Đạt": bool(curve.index.min() >= pd.Timestamp(start_date)),
            "Chi tiết": f"{curve.index.min().date()} >= {pd.Timestamp(start_date).date()}",
        }
    )
    min_cash = float(curve["cash"].min())
    checks.append(
        {
            "Kiểm tra": "Không âm tiền mặt trong toàn chu kỳ",
            "Đạt": bool(min_cash >= -1e-6),
            "Chi tiết": f"Min cash = {min_cash:,.2f}",
        }
    )
    max_hold = int(curve["holdings"].max())
    checks.append(
        {
            "Kiểm tra": f"Số mã nắm giữ ≤ top_n ({top_n})",
            "Đạt": bool(max_hold <= top_n),
            "Chi tiết": f"Max holdings = {max_hold}",
        }
    )
    if has_volumes:
        blocked_days = curve[curve["blocked"] == True]  # noqa: E712
        bad = blocked_days[blocked_days["turnover"] > 0]
        checks.append(
            {
                "Kiểm tra": "Ngày bị chặn thanh khoản không phát sinh giao dịch",
                "Đạt": bool(len(bad) == 0),
                "Chi tiết": f"{len(blocked_days)} ngày bị chặn, {len(bad)} vi phạm",
            }
        )
    return checks


def precompute_indicator_cache(
    combinations: list[dict[str, Any]],
    closes: pd.DataFrame,
    volumes: pd.DataFrame | None,
) -> dict[tuple[int, float, int, int], dict[str, pd.DataFrame | None]]:
    vol_ma20 = volumes.rolling(20, min_periods=20).mean() if volumes is not None else None
    cache: dict[tuple[int, float, int, int], dict[str, pd.DataFrame | None]] = {}
    unique_keys = {
        (p["bb_period"], p["bb_std"], p["sma_pair"][0], p["sma_pair"][1])
        for p in combinations
    }
    for key in unique_keys:
        bb_p, bb_s, sma_f, sma_s = key
        cache[key] = compute_indicators(bb_p, bb_s, sma_f, sma_s, closes, volumes, vol_ma20)
    return cache


def run_grid_search(
    combinations: list[dict[str, Any]],
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    closes: pd.DataFrame,
    opens: pd.DataFrame,
    volumes: pd.DataFrame | None,
    returns: pd.DataFrame,
    schedule: dict[pd.Timestamp, pd.Timestamp],
    initial_cash: float,
    cost_rate: float,
    risk_free_annual: float,
    min_volume: float,
    regime_sma: int,
    top_n: int,
    pctb_max: float,
    stop_loss_pct: float,
    membership: dict[pd.Timestamp, set[str]] | None,
    ind_cache: dict[tuple[int, float, int, int], dict[str, pd.DataFrame | None]] | None = None,
    mkt_on: pd.Series | None = None,
    progress_callback=None,
) -> tuple[pd.DataFrame, StrategyConfig]:
    if ind_cache is None:
        ind_cache = precompute_indicator_cache(combinations, closes, volumes)
    if mkt_on is None:
        _, _, mkt_on = compute_market_series(returns, regime_sma)

    rows = []
    total = len(combinations)
    best_sharpe = -np.inf
    best_cfg = StrategyConfig(top_n=top_n, pctb_max=pctb_max)

    for i, p in enumerate(combinations):
        cfg = StrategyConfig(
            bb_period=p["bb_period"],
            bb_std=p["bb_std"],
            sma_fast=p["sma_pair"][0],
            sma_slow=p["sma_pair"][1],
            pctb_min=p["pctb_min"],
            pctb_max=pctb_max,
            weight_bb=p["weight_bb"],
            top_n=top_n,
            max_weight=p["max_weight"],
            lookback=p["lookback"],
        )
        key = (cfg.bb_period, cfg.bb_std, cfg.sma_fast, cfg.sma_slow)
        curve, _ = run_backtest(
            cfg,
            train_start,
            train_end,
            closes,
            opens,
            volumes,
            returns,
            schedule,
            initial_cash,
            cost_rate,
            min_volume,
            method="min_variance",
            filter_regime=True,
            regime_sma=regime_sma,
            stop_loss_pct=stop_loss_pct,
            membership=membership,
            precomputed_ind=ind_cache[key],
            precomputed_mkt_on=mkt_on,
        )
        m = evaluate_metrics(curve, initial_cash, risk_free_annual)
        sharpe_val = m["Sharpe"] if np.isfinite(m["Sharpe"]) else -np.inf
        if sharpe_val > best_sharpe:
            best_sharpe = sharpe_val
            best_cfg = cfg

        rows.append(
            {
                "bb_period": cfg.bb_period,
                "bb_std": cfg.bb_std,
                "sma_fast": cfg.sma_fast,
                "sma_slow": cfg.sma_slow,
                "sma_pair": f"{cfg.sma_fast}/{cfg.sma_slow}",
                "pctb_min": cfg.pctb_min,
                "weight_bb": cfg.weight_bb,
                "max_weight": cfg.max_weight,
                "lookback": cfg.lookback,
                "Return": m["Return"],
                "CAGR": m["CAGR"],
                "Volatility": m["Volatility"],
                "Sharpe": m["Sharpe"],
                "MaxDrawdown": m["MaxDrawdown"],
                "AvgHoldings": m["AvgHoldings"],
                "InvestedDays": m["InvestedDays"],
            }
        )
        if progress_callback is not None:
            progress_callback((i + 1) / total, i + 1, total)

    df_res = pd.DataFrame(rows).sort_values("Sharpe", ascending=False).reset_index(drop=True)
    return df_res, best_cfg


def run_walk_forward_analysis(
    combinations: list[dict[str, Any]],
    closes: pd.DataFrame,
    opens: pd.DataFrame,
    volumes: pd.DataFrame | None,
    returns: pd.DataFrame,
    schedule: dict[pd.Timestamp, pd.Timestamp],
    initial_cash: float,
    cost_rate: float,
    risk_free_annual: float,
    min_volume: float,
    regime_sma: int,
    top_n: int,
    pctb_max: float,
    stop_loss_pct: float,
    membership: dict[pd.Timestamp, set[str]] | None,
    window_mode: str = "expanding",
    rolling_years: int = 2,
    progress_callback=None,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Thực nghiệm Walk-Forward Analysis theo từng năm (Expanding hoặc Rolling Window).
    Tối ưu tham số trên dữ liệu quá khứ, sau đó chạy Out-of-Sample liên tục (không reset vị thế cưỡng bức).
    """
    dates = closes.index
    years = sorted(dates.year.unique().tolist())
    if len(years) < 2:
        raise ValueError("Cần ít nhất 2 năm dữ liệu để thực hiện Walk-Forward Analysis.")

    ind_cache = precompute_indicator_cache(combinations, closes, volumes)
    _, _, mkt_on = compute_market_series(returns, regime_sma)

    test_years = years[1:]
    rounds: list[dict[str, Any]] = []
    year_to_cfg: dict[int, StrategyConfig] = {}

    for r_idx, ty in enumerate(test_years):
        if window_mode == "rolling":
            tr_start_year = max(years[0], ty - rolling_years)
            tr_dates = dates[(dates.year >= tr_start_year) & (dates.year < ty)]
        else:
            tr_dates = dates[dates.year < ty]
        te_dates = dates[dates.year == ty]
        if tr_dates.empty or te_dates.empty:
            continue

        tr_start, tr_end = tr_dates[0], tr_dates[-1]
        te_start, te_end = te_dates[0], te_dates[-1]

        def _cb(frac: float, done: int, tot: int, ri: int = r_idx, y: int = ty) -> None:
            if progress_callback is not None:
                overall = (ri + frac) / len(test_years)
                progress_callback(overall, f"Vòng {ri + 1}/{len(test_years)} (Test {y}): {done}/{tot}")

        gs_df, best_cfg = run_grid_search(
            combinations=combinations,
            train_start=tr_start,
            train_end=tr_end,
            closes=closes,
            opens=opens,
            volumes=volumes,
            returns=returns,
            schedule=schedule,
            initial_cash=initial_cash,
            cost_rate=cost_rate,
            risk_free_annual=risk_free_annual,
            min_volume=min_volume,
            regime_sma=regime_sma,
            top_n=top_n,
            pctb_max=pctb_max,
            stop_loss_pct=stop_loss_pct,
            membership=membership,
            ind_cache=ind_cache,
            mkt_on=mkt_on,
            progress_callback=_cb,
        )
        year_to_cfg[ty] = best_cfg
        rounds.append(
            {
                "Vòng": f"Vòng {r_idx + 1}",
                "Train": f"{tr_start.date()} → {tr_end.date()}",
                "Test": f"{te_start.date()} → {te_end.date()}",
                "TestYear": ty,
                "Sharpe Train": float(gs_df.iloc[0]["Sharpe"]),
                "BB": f"{best_cfg.bb_period} / {best_cfg.bb_std}",
                "SMA": f"{best_cfg.sma_fast}/{best_cfg.sma_slow}",
                "pctB min": best_cfg.pctb_min,
                "weight_bb": best_cfg.weight_bb,
                "max_weight": best_cfg.max_weight,
                "lookback": best_cfg.lookback,
                "config": best_cfg,
            }
        )

    # Chạy Out-of-Sample liên tục xuyên suốt các năm Test, đổi bộ tham số tại đầu mỗi năm
    wfa_dates = dates[dates.year.isin(year_to_cfg.keys())]
    closes_ffill = closes.ffill()
    cash = float(initial_cash)
    holdings = pd.Series(dtype=float)
    entry_prices: dict[str, float] = {}
    daily: list[dict[str, Any]] = []
    rebal_logs: list[dict[str, Any]] = []

    for day in wfa_dates:
        cfg = year_to_cfg[day.year]
        ind = ind_cache[(cfg.bb_period, cfg.bb_std, cfg.sma_fast, cfg.sma_slow)]
        day_cost, turnover, blocked = 0.0, 0.0, False

        if day in schedule:
            if volumes is not None and len(holdings):
                blocked = bool(
                    volumes.loc[day].reindex(holdings.index).fillna(0).le(0).any()
                )
            if (not blocked) and len(holdings):
                blocked = bool(opens.loc[day].reindex(holdings.index).isna().any())

        if day in schedule and not blocked:
            signal_day = schedule[day]
            regime_is_on = bool(mkt_on.get(signal_day, False))
            if not regime_is_on:
                selected = pd.DataFrame(columns=["ticker", "score"])
            else:
                selected = select_stocks_v3(
                    signal_day, cfg, ind, closes, returns, min_volume, membership
                )
            weights = optimize_portfolio_weights(signal_day, selected, cfg, returns)

            op = opens.loc[day]
            weights = weights.where(op.reindex(weights.index).notna(), 0.0)
            all_names = holdings.index.union(weights.index)
            old_val = holdings.reindex(all_names, fill_value=0.0) * op.reindex(
                all_names
            ).fillna(0.0)
            w = weights.reindex(all_names, fill_value=0.0)
            before = cash + float(old_val.sum())

            if before > 0.0:
                net = _solve_net_equity(before, w, old_val, cost_rate)
                target = net * w
                trade_val = target - old_val
                day_cost = cost_rate * float(trade_val.abs().sum())
                cash = max(float(before - day_cost - target.sum()), 0.0)
                active = target[target > 1e-9]
                new_holdings = active / op.reindex(active.index)

                new_entries: dict[str, float] = {}
                for tkr in new_holdings.index:
                    exec_price = float(op.loc[tkr])
                    if tkr in entry_prices and tkr in holdings.index:
                        old_sh = float(holdings.loc[tkr])
                        new_sh = float(new_holdings.loc[tkr])
                        if new_sh > old_sh + 1e-9:
                            new_entries[tkr] = (
                                entry_prices[tkr] * old_sh
                                + exec_price * (new_sh - old_sh)
                            ) / new_sh
                        else:
                            new_entries[tkr] = entry_prices[tkr]
                    else:
                        new_entries[tkr] = exec_price
                holdings = new_holdings
                entry_prices = new_entries
                turnover = float(trade_val.abs().sum() / before)
                w_dict = {
                    str(k): float(v)
                    for k, v in weights[weights > 1e-9].sort_values(ascending=False).items()
                }
                rebal_logs.append(
                    {
                        "exec_date": day,
                        "signal_date": signal_day,
                        "regime_on": regime_is_on,
                        "blocked": False,
                        "tickers": ", ".join(w_dict.keys()) if w_dict else "100% Tiền mặt",
                        "turnover": turnover,
                        "cost": day_cost,
                    }
                )

        if stop_loss_pct > 0.0 and len(holdings):
            day_close = closes_ffill.loc[day]
            to_drop = []
            for tkr, shares in holdings.items():
                ep = entry_prices.get(tkr, np.nan)
                cp = float(day_close.get(tkr, np.nan))
                if np.isfinite(ep) and ep > 0 and np.isfinite(cp):
                    if (cp / ep - 1.0) <= -stop_loss_pct:
                        gross = shares * cp
                        fee = gross * cost_rate
                        cash += max(gross - fee, 0.0)
                        day_cost += fee
                        to_drop.append(tkr)
            if to_drop:
                holdings = holdings.drop(labels=to_drop)
                for tkr in to_drop:
                    entry_prices.pop(tkr, None)

        marks = closes_ffill.loc[day].reindex(holdings.index)
        equity = cash + float((holdings * marks).sum())
        daily.append(
            {
                "date": day,
                "equity": equity,
                "cash": cash,
                "cost": day_cost,
                "turnover": turnover,
                "holdings": len(holdings),
                "blocked": blocked,
            }
        )

    wfa_curve = pd.DataFrame(daily).set_index("date")
    wfa_curve["return"] = wfa_curve["equity"].pct_change().fillna(0.0)
    wfa_curve["drawdown"] = wfa_curve["equity"] / wfa_curve["equity"].cummax() - 1.0

    # Bổ sung hiệu năng Out-of-Sample từng năm vào bảng rounds
    for r in rounds:
        sub = wfa_curve[wfa_curve.index.year == r["TestYear"]].copy()
        if not sub.empty:
            sub_init = float(sub["equity"].iloc[0])
            sub["drawdown"] = sub["equity"] / sub["equity"].cummax() - 1.0
            sm = evaluate_metrics(sub, sub_init, risk_free_annual)
            r["Return Test"] = sm["Return"]
            r["Sharpe Test"] = sm["Sharpe"]
            r["MDD Test"] = sm["MaxDrawdown"]
        else:
            r["Return Test"] = np.nan
            r["Sharpe Test"] = np.nan
            r["MDD Test"] = np.nan

    return wfa_curve, rounds, rebal_logs


# ==============================================================================
# HÀM ĐỊNH DẠNG & VẼ BIỂU ĐỒ PLOTLY
# ==============================================================================
def format_metrics_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    pct_cols = ["Return", "CAGR", "Volatility", "MaxDrawdown", "Return Test", "MDD Test"]
    for c in pct_cols:
        if c in out.columns:
            out[c] = out[c].apply(lambda x: f"{x * 100:.2f}%" if pd.notna(x) else "-")
    for c in ["Sharpe", "Sortino", "Calmar", "Sharpe Train", "Sharpe Test"]:
        if c in out.columns:
            out[c] = out[c].apply(lambda x: f"{x:.3f}" if pd.notna(x) else "-")
    if "TotalCost" in out.columns:
        out["TotalCost"] = out["TotalCost"].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "-")
    if "TotalTurnover" in out.columns:
        out["TotalTurnover"] = out["TotalTurnover"].apply(
            lambda x: f"{x:.2f}x" if pd.notna(x) else "-"
        )
    if "AvgHoldings" in out.columns:
        out["AvgHoldings"] = out["AvgHoldings"].apply(
            lambda x: f"{x:.2f}" if pd.notna(x) else "-"
        )
    return out


def plot_equity_and_drawdown(
    curves: dict[str, tuple[pd.DataFrame, str, str]],
    initial_cash: float,
    title: str,
    split_date: pd.Timestamp | None = None,
) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.65, 0.35],
        subplot_titles=(f"{title} (Base 100)", "Mức sụt giảm tài sản (Drawdown %)"),
    )
    for name, (curve, color, dash) in curves.items():
        if curve.empty:
            continue
        base_val = float(curve["equity"].iloc[0]) if initial_cash <= 0 else float(initial_cash)
        fig.add_trace(
            go.Scatter(
                x=curve.index,
                y=curve["equity"] / base_val * 100.0,
                name=name,
                mode="lines",
                line=dict(color=color, width=2.2 if dash == "solid" else 1.7, dash=dash),
                hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}<extra>" + name + "</extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=curve.index,
                y=curve["drawdown"] * 100.0,
                name=name,
                mode="lines",
                line=dict(color=color, width=1.6, dash=dash),
                showlegend=False,
                hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}%<extra>" + name + "</extra>",
            ),
            row=2,
            col=1,
        )

    if split_date is not None:
        sd_str = pd.Timestamp(split_date).strftime("%Y-%m-%d")
        fig.add_shape(
            type="line",
            x0=sd_str,
            x1=sd_str,
            y0=0,
            y1=1,
            xref="x",
            yref="paper",
            line=dict(color="#64748b", width=1.5, dash="dot"),
        )
        fig.add_annotation(
            x=sd_str,
            y=1.02,
            xref="x",
            yref="paper",
            text="Ranh giới Train | Test",
            showarrow=False,
            font=dict(size=11, color="#475569"),
        )

    fig.update_yaxes(title_text="Chỉ số (Base 100)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    fig.update_layout(
        height=640,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=70, b=20),
    )
    return fig


def build_excel_bytes(
    summary_df: pd.DataFrame,
    cfg: StrategyConfig,
    settings_meta: dict[str, Any],
    sheets: dict[str, pd.DataFrame],
) -> bytes:
    buf = io.BytesIO()
    config_df = pd.DataFrame([{**asdict(cfg), **settings_meta}])
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        config_df.to_excel(writer, sheet_name="Config", index=False)
        for sheet_name, df in sheets.items():
            if df is not None and not df.empty:
                safe_name = sheet_name[:31]
                write_idx = not isinstance(df.index, pd.RangeIndex)
                df.to_excel(writer, sheet_name=safe_name, index=write_idx)
    return buf.getvalue()


# ==============================================================================
# GIAO DIỆN CHÍNH & SIDEBAR
# ==============================================================================
st.markdown(
    """
    <div class="app-banner">
        <h1>📈 BB & SMA Portfolio Optimizer</h1>
        <p>Hệ thống tối ưu hóa danh mục đầu tư định lượng kết hợp <b>Bollinger Bands</b>, bộ lọc xu hướng <b>SMA</b>, thanh khoản thực chiến, bộ lọc vĩ mô <b>Market Regime</b>, mô hình <b>Minimum Variance (Ledoit-Wolf)</b> và kiểm định động <b>Walk-Forward Analysis (WFA)</b>.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Khởi tạo session state
if "active_cfg" not in st.session_state:
    st.session_state["active_cfg"] = NOTEBOOK_BEST_CONFIG
if "grid_results" not in st.session_state:
    st.session_state["grid_results"] = None
if "grid_best_cfg" not in st.session_state:
    st.session_state["grid_best_cfg"] = None
if "wfa_output" not in st.session_state:
    st.session_state["wfa_output"] = None

# ---- SIDEBAR ----
with st.sidebar:
    st.header("⚙️ Cấu hình hệ thống")

    with st.expander("1. Nguồn dữ liệu", expanded=True):
        uploaded_csv = st.file_uploader(
            "Tải lên file CSV dữ liệu giá (HOSE...)",
            type=["csv"],
            help="Yêu cầu các cột: date, ticker, open, close (hoặc adj_open, adj_close) và khuyến nghị có volume.",
        )
        uploaded_membership = st.file_uploader(
            "Tải lên file Membership (tùy chọn)",
            type=["csv"],
            help="Danh sách thành viên Universe theo thời gian (cột date, ticker) để hạn chế thiên lệch sống sót.",
        )
        date_fmt_label = st.selectbox(
            "Định dạng ngày",
            options=["auto", "%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y"],
            index=0,
        )
        use_adjusted = st.checkbox("Sử dụng giá điều chỉnh (adj_*)", value=True)
        exclude_vnindex = st.checkbox(
            "Loại bỏ mã VNINDEX khỏi rổ giao dịch",
            value=True,
            help="File HOSE_2020_2023.csv có chứa mã VNINDEX. Bỏ chọn nếu muốn tái lập chính xác 100% kết quả gốc trong notebook.",
        )

    # Nạp dữ liệu ngay sau khối 1
    file_bytes: bytes | None = None
    data_source_label = ""
    if uploaded_csv is not None:
        file_bytes = uploaded_csv.getvalue()
        data_source_label = f"File tải lên: `{uploaded_csv.name}`"
    elif DEFAULT_CSV_PATH.exists():
        file_bytes = DEFAULT_CSV_PATH.read_bytes()
        data_source_label = f"Dữ liệu mặc định: `{DEFAULT_CSV_NAME}`"

    if file_bytes is None:
        st.info("Vui lòng tải lên file CSV dữ liệu giá ở thanh bên trái để bắt đầu.")
        st.stop()

    try:
        loaded = load_and_pivot_csv(file_bytes, date_fmt_label, use_adjusted)
    except Exception as exc:
        st.error(f"Lỗi khi đọc dữ liệu CSV: {exc}")
        st.stop()

    membership: dict[pd.Timestamp, set[str]] | None = None
    if uploaded_membership is not None:
        try:
            membership = parse_membership(pd.read_csv(uploaded_membership))
            st.success(f"Đã nạp membership ({len(membership)} mốc ngày).")
        except Exception as exc:
            st.error(f"Lỗi đọc file membership: {exc}")

    closes_all: pd.DataFrame = loaded["closes_all"]
    opens_all: pd.DataFrame = loaded["opens_all"]
    volumes_all: pd.DataFrame | None = loaded["volumes_all"]
    has_vnindex: bool = loaded["has_vnindex"]

    if exclude_vnindex and has_vnindex:
        trade_cols = [c for c in closes_all.columns if c != "VNINDEX"]
    else:
        trade_cols = list(closes_all.columns)

    closes = closes_all[trade_cols]
    opens = opens_all[trade_cols]
    volumes = volumes_all[trade_cols] if volumes_all is not None else None
    dates = closes.index
    returns = closes.pct_change(fill_method=None)
    schedule = build_rebalance_schedule(dates)

    vnindex_level: pd.Series | None = None
    if has_vnindex:
        vnindex_level = closes_all["VNINDEX"].dropna()

    with st.expander("2. Vốn, chi phí & bộ lọc", expanded=True):
        initial_cash = float(
            st.number_input(
                "Vốn ban đầu",
                min_value=10_000,
                max_value=100_000_000_000,
                value=1_000_000,
                step=100_000,
                format="%d",
            )
        )
        cost_rate_pct = st.number_input(
            "Phí giao dịch mỗi chiều (%)",
            min_value=0.0,
            max_value=2.0,
            value=0.15,
            step=0.01,
            format="%.2f",
        )
        cost_rate = float(cost_rate_pct) / 100.0
        risk_free_pct = st.number_input(
            "Lãi suất phi rủi ro năm (%)",
            min_value=0.0,
            max_value=15.0,
            value=0.0,
            step=0.5,
            format="%.2f",
        )
        risk_free_annual = float(risk_free_pct) / 100.0
        train_ratio_pct = st.slider(
            "Tỷ lệ tập Training (%)", min_value=50, max_value=85, value=70, step=5
        )
        train_ratio = train_ratio_pct / 100.0
        min_volume = float(
            st.number_input(
                "Thanh khoản tối thiểu (Vol MA20)",
                min_value=0,
                max_value=10_000_000,
                value=100_000,
                step=10_000,
                format="%d",
                help="Khối lượng giao dịch trung bình 20 phiên tối thiểu (CP/phiên).",
            )
        )
        regime_sma = int(
            st.select_slider(
                "Chu kỳ SMA bộ lọc thị trường",
                options=[50, 100, 120, 150, 200, 250],
                value=200,
            )
        )
        stop_loss_pct = (
            st.slider(
                "Cắt lỗ từng vị thế (%) — tùy chọn",
                min_value=0.0,
                max_value=20.0,
                value=0.0,
                step=1.0,
                help="Mặc định 0% (tắt) để khớp notebook. Khuyến nghị thử nghiệm 7%–10% để giảm Drawdown.",
            )
            / 100.0
        )

    with st.expander("3. Tham số chiến lược BB & SMA", expanded=True):
        param_mode = st.radio(
            "Chế độ tham số",
            options=["Dùng cấu hình đang kích hoạt", "Tùy chỉnh thủ công"],
            index=0,
            help="Bạn có thể chạy Grid Search ở Tab 2 và nhấn áp dụng trực tiếp làm cấu hình đang kích hoạt.",
        )
        cur_cfg: StrategyConfig = st.session_state["active_cfg"]
        if param_mode == "Tùy chỉnh thủ công":
            bb_period = int(st.slider("Chu kỳ Bollinger Bands", 10, 40, cur_cfg.bb_period, 1))
            bb_std = float(st.slider("Độ lệch chuẩn BB", 1.0, 3.5, float(cur_cfg.bb_std), 0.1))
            sma_fast = int(st.slider("SMA nhanh", 5, 40, cur_cfg.sma_fast, 1))
            sma_slow = int(
                st.slider("SMA chậm", max(sma_fast + 5, 20), 200, max(cur_cfg.sma_slow, sma_fast + 5), 5)
            )
            pctb_min = float(st.slider("%B tối thiểu", 0.0, 1.0, float(cur_cfg.pctb_min), 0.05))
            pctb_max = float(
                st.slider("%B tối đa", max(pctb_min + 0.05, 0.5), 1.5, max(float(cur_cfg.pctb_max), pctb_min + 0.05), 0.05)
            )
            weight_bb = float(st.slider("Trọng số điểm BB (phần còn lại là Trend)", 0.0, 1.0, float(cur_cfg.weight_bb), 0.05))
            top_n = int(st.slider("Số cổ phiếu tối đa (top_n)", 1, 15, cur_cfg.top_n, 1))
            max_weight = float(
                st.slider(
                    "Tỷ trọng tối đa / mã",
                    round(max(0.10, 1.0 / max(top_n, 1)), 2),
                    1.0,
                    float(max(cur_cfg.max_weight, 1.0 / max(top_n, 1))),
                    0.05,
                )
            )
            lookback = int(st.select_slider("Lookback tính hiệp biến (phiên)", options=[42, 63, 84, 126, 189, 252], value=cur_cfg.lookback if cur_cfg.lookback in [42, 63, 84, 126, 189, 252] else 126))
            active_cfg = StrategyConfig(
                bb_period=bb_period,
                bb_std=bb_std,
                sma_fast=sma_fast,
                sma_slow=sma_slow,
                pctb_min=pctb_min,
                pctb_max=pctb_max,
                weight_bb=weight_bb,
                top_n=top_n,
                max_weight=max_weight,
                lookback=lookback,
            )
            st.session_state["active_cfg"] = active_cfg
        else:
            active_cfg = cur_cfg
            st.caption(
                f"BB({active_cfg.bb_period}, {active_cfg.bb_std}) | "
                f"SMA({active_cfg.sma_fast}/{active_cfg.sma_slow}) | "
                f"%B [{active_cfg.pctb_min}, {active_cfg.pctb_max}] | "
                f"w_BB={active_cfg.weight_bb} | top_n={active_cfg.top_n} | "
                f"max_w={active_cfg.max_weight} | lookback={active_cfg.lookback}"
            )
            if st.button("Khôi phục tối ưu mặc định (Notebook)", use_container_width=True):
                st.session_state["active_cfg"] = NOTEBOOK_BEST_CONFIG
                st.rerun()

# Phân chia Train / Test
split_idx = max(1, min(len(dates) - 2, int(len(dates) * train_ratio)))
train_dates = dates[:split_idx]
test_dates = dates[split_idx:]
train_start, train_end = train_dates[0], train_dates[-1]
test_start, test_end = test_dates[0], test_dates[-1]

# Thanh thông tin tổng quan dữ liệu
info_cols = st.columns(5)
info_cols[0].metric("Số phiên giao dịch", f"{len(dates):,}")
info_cols[1].metric("Số mã giao dịch", f"{closes.shape[1]}")
info_cols[2].metric("Tập Train", f"{train_start.date()} → {train_end.date()}")
info_cols[3].metric("Tập Test", f"{test_start.date()} → {test_end.date()}")
info_cols[4].metric("Thanh khoản tối thiểu", f"{int(min_volume):,} CP")

cap_notes = [data_source_label]
cap_notes.append("Giá điều chỉnh" if loaded["used_adjusted"] else "Giá gốc (chưa điều chỉnh)")
if has_vnindex and exclude_vnindex:
    cap_notes.append("Đã loại `VNINDEX` khỏi rổ giao dịch (dùng làm benchmark)")
elif has_vnindex and not exclude_vnindex:
    cap_notes.append("Bao gồm `VNINDEX` trong rổ giao dịch (khớp notebook gốc)")
if stop_loss_pct > 0:
    cap_notes.append(f"Cắt lỗ bật: **{stop_loss_pct*100:.0f}%**")
st.caption(" • ".join(cap_notes))

# Tính trước chỉ báo & đường cong cho cấu hình đang kích hoạt
active_ind = compute_indicators(
    active_cfg.bb_period,
    active_cfg.bb_std,
    active_cfg.sma_fast,
    active_cfg.sma_slow,
    closes,
    volumes,
)
mkt_level, mkt_sma, mkt_on = compute_market_series(returns, regime_sma)

# Chạy backtest trên toàn giai đoạn, Train và Test
def _evaluate_period(start: pd.Timestamp, end: pd.Timestamp, label: str):
    scenarios = [
        ("v3 + bộ lọc (MV)", "min_variance", True, COLOR_MV_FILTER, "solid"),
        ("v3 không lọc (MV)", "min_variance", False, COLOR_MV_NOFILTER, "dash"),
        ("v3 + bộ lọc (EW)", "equal", True, COLOR_EW_FILTER, "solid"),
    ]
    rows = []
    curves = {}
    logs_mv_filter: list[dict[str, Any]] = []
    for name, method, use_flt, color, dash in scenarios:
        curve, logs = run_backtest(
            active_cfg,
            start,
            end,
            closes,
            opens,
            volumes,
            returns,
            schedule,
            initial_cash,
            cost_rate,
            min_volume,
            method=method,
            filter_regime=use_flt,
            regime_sma=regime_sma,
            stop_loss_pct=stop_loss_pct,
            membership=membership,
            precomputed_ind=active_ind,
            precomputed_mkt_on=mkt_on,
            record_logs=(name == "v3 + bộ lọc (MV)"),
        )
        if name == "v3 + bộ lọc (MV)":
            logs_mv_filter = logs
        m = evaluate_metrics(curve, initial_cash, risk_free_annual)
        m["Giai đoạn"] = label
        m["Phương án"] = name
        rows.append(m)
        curves[name] = (curve, color, dash)

    ew_bench = build_benchmark_curve(mkt_level, start, end, initial_cash, closes.shape[1])
    if not ew_bench.empty:
        mb = evaluate_metrics(ew_bench, initial_cash, risk_free_annual)
        mb["Giai đoạn"] = label
        mb["Phương án"] = "Chỉ số EW (Toàn rổ)"
        rows.append(mb)
        curves["Chỉ số EW (Toàn rổ)"] = (ew_bench, COLOR_EW_BENCH, "dot")

    if vnindex_level is not None:
        vni_bench = build_benchmark_curve(vnindex_level, start, end, initial_cash, 1)
        if not vni_bench.empty:
            mv = evaluate_metrics(vni_bench, initial_cash, risk_free_annual)
            mv["Giai đoạn"] = label
            mv["Phương án"] = "VNINDEX"
            rows.append(mv)
            curves["VNINDEX"] = (vni_bench, COLOR_VNINDEX, "dot")

    cols = [
        "Giai đoạn",
        "Phương án",
        "Return",
        "CAGR",
        "Volatility",
        "Sharpe",
        "Sortino",
        "MaxDrawdown",
        "Calmar",
        "TotalCost",
        "TotalTurnover",
        "AvgHoldings",
        "InvestedDays",
        "BlockedRebalances",
    ]
    return pd.DataFrame(rows)[cols], curves, logs_mv_filter


with st.spinner("Đang chạy mô phỏng Backtest..."):
    train_summary, train_curves, train_logs = _evaluate_period(
        train_start, train_end, "Training (In-Sample)"
    )
    test_summary, test_curves, test_logs = _evaluate_period(
        test_start, test_end, "Testing (Out-of-Sample)"
    )
    full_summary, full_curves, full_logs = _evaluate_period(
        dates[0], dates[-1], "Toàn chu kỳ"
    )

complete_summary = pd.concat([train_summary, test_summary], ignore_index=True)

# ==============================================================================
# CÁC TAB CHỨC NĂNG
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📊 Tổng quan & Backtest",
        "🔍 Tối ưu hóa (Grid Search)",
        "🔄 Walk-Forward (WFA)",
        "💼 Phân bổ & Tín hiệu",
        "📥 Dữ liệu & Xuất báo cáo",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: TỔNG QUAN & BACKTEST
# ------------------------------------------------------------------------------
with tab1:
    view_period = st.radio(
        "Chọn giai đoạn xem biểu đồ & KPI",
        options=["Toàn chu kỳ (Train + Test)", "Training (In-Sample)", "Testing (Out-of-Sample)"],
        horizontal=True,
    )
    if view_period == "Training (In-Sample)":
        sel_summary, sel_curves, sel_split = train_summary, train_curves, None
        sel_title = "Hiệu năng tăng trưởng tài sản — Training (In-Sample)"
    elif view_period == "Testing (Out-of-Sample)":
        sel_summary, sel_curves, sel_split = test_summary, test_curves, None
        sel_title = "Hiệu năng tăng trưởng tài sản — Testing (Out-of-Sample)"
    else:
        sel_summary, sel_curves, sel_split = full_summary, full_curves, test_start
        sel_title = "Hiệu năng tăng trưởng tài sản — Toàn chu kỳ"

    mv_row = sel_summary[sel_summary["Phương án"] == "v3 + bộ lọc (MV)"].iloc[0]
    ew_row = sel_summary[sel_summary["Phương án"] == "Chỉ số EW (Toàn rổ)"].iloc[0]

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(
        "Lợi nhuận (MV + lọc)",
        f"{mv_row['Return'] * 100:.2f}%",
        delta=f"{(mv_row['Return'] - ew_row['Return']) * 100:.2f}% vs EW",
    )
    k2.metric("CAGR", f"{mv_row['CAGR'] * 100:.2f}%")
    k3.metric("Sharpe Ratio", f"{mv_row['Sharpe']:.3f}" if pd.notna(mv_row["Sharpe"]) else "-")
    k4.metric("Volatility (năm)", f"{mv_row['Volatility'] * 100:.2f}%")
    k5.metric("Max Drawdown", f"{mv_row['MaxDrawdown'] * 100:.2f}%")
    k6.metric("Tổng chi phí GD", f"{mv_row['TotalCost']:,.0f}")

    st.plotly_chart(
        plot_equity_and_drawdown(sel_curves, initial_cash, sel_title, split_date=sel_split),
        use_container_width=True,
    )

    st.subheader("📋 Bảng so sánh hiệu năng chi tiết (In-Sample & Out-of-Sample)")
    st.dataframe(
        format_metrics_df(complete_summary),
        use_container_width=True,
        hide_index=True,
    )

    # Biểu đồ Market Regime Filter
    with st.expander(f"🛡️ Diễn biến bộ lọc thị trường (EW Market Index vs SMA {regime_sma})", expanded=False):
        reg_fig = go.Figure()
        reg_fig.add_trace(
            go.Scatter(
                x=mkt_level.index,
                y=mkt_level,
                name="Chỉ số EW (Toàn rổ)",
                line=dict(color="#1d4ed8", width=2),
            )
        )
        reg_fig.add_trace(
            go.Scatter(
                x=mkt_sma.index,
                y=mkt_sma,
                name=f"SMA {regime_sma}",
                line=dict(color="#dc2626", width=1.8, dash="dash"),
            )
        )
        on_pct = float(mkt_on.dropna().mean() * 100.0) if mkt_on.notna().any() else 0.0
        reg_fig.update_layout(
            height=340,
            hovermode="x unified",
            title=f"Trạng thái Risk-On: {on_pct:.1f}% số phiên có thể tính SMA {regime_sma}",
            yaxis_title="Mức chỉ số (Base 100)",
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(reg_fig, use_container_width=True)

    # Kiểm thử tự động (Assert Tests)
    with st.expander("✅ Kiểm thử ràng buộc kỹ thuật tự động (Assert Tests)", expanded=False):
        checks = run_assert_checks(
            train_curves["v3 + bộ lọc (MV)"][0],
            train_start,
            active_cfg.top_n,
            volumes is not None,
        )
        checks_test = run_assert_checks(
            test_curves["v3 + bộ lọc (MV)"][0],
            test_start,
            active_cfg.top_n,
            volumes is not None,
        )
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Tập Training**")
            for ck in checks:
                icon = "✅" if ck["Đạt"] else "❌"
                st.write(f"{icon} **{ck['Kiểm tra']}** — `{ck['Chi tiết']}`")
        with c_right:
            st.markdown("**Tập Testing**")
            for ck in checks_test:
                icon = "✅" if ck["Đạt"] else "❌"
                st.write(f"{icon} **{ck['Kiểm tra']}** — `{ck['Chi tiết']}`")

# ------------------------------------------------------------------------------
# TAB 2: TỐI ƯU HÓA (GRID SEARCH)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("🔍 Tìm bộ tham số tối ưu trên tập Training (Grid Search)")
    st.write(
        "Quét lưới tham số giống notebook (`PARAM_GRID`: BB Period, BB Std, cặp SMA, %B min, trọng số BB, max weight, lookback) để tối đa hóa **Sharpe Ratio** trên tập Training."
    )

    gc1, gc2, gc3 = st.columns([2, 1, 1])
    with gc1:
        grid_mode = st.radio(
            "Phạm vi quét lưới tham số",
            options=["Đầy đủ (128 tổ hợp — như Cell 22)", "Nhanh (16 tổ hợp đầu — như Cell 13)", "Tùy chỉnh lưới"],
            horizontal=False,
        )
    with gc2:
        gs_top_n = int(st.number_input("top_n khi tối ưu", 1, 15, active_cfg.top_n))
    with gc3:
        gs_pctb_max = float(st.number_input("%B tối đa khi tối ưu", 0.6, 1.5, float(active_cfg.pctb_max), 0.05))

    if grid_mode == "Tùy chỉnh lưới":
        cc1, cc2, cc3, cc4 = st.columns(4)
        bb_periods = cc1.multiselect("bb_period", [10, 14, 20, 30], default=[14, 20])
        bb_stds = cc1.multiselect("bb_std", [1.5, 2.0, 2.5, 3.0], default=[2.0, 2.5])
        sma_pairs_str = cc2.multiselect("sma_pair", ["10/50", "20/50", "20/100"], default=["20/50", "10/50"])
        pctb_mins = cc2.multiselect("pctb_min", [0.3, 0.5, 0.7, 0.8], default=[0.5, 0.8])
        weight_bbs = cc3.multiselect("weight_bb", [0.3, 0.5, 0.7], default=[0.3, 0.7])
        max_weights = cc3.multiselect("max_weight", [0.20, 0.25, 0.30, 0.40], default=[0.25, 0.30])
        lookbacks = cc4.multiselect("lookback", [63, 126, 252], default=[63, 126])
        custom_grid = {
            "bb_period": bb_periods or [14],
            "bb_std": bb_stds or [2.0],
            "sma_pair": [tuple(map(int, s.split("/"))) for s in (sma_pairs_str or ["20/50"])],
            "pctb_min": pctb_mins or [0.5],
            "weight_bb": weight_bbs or [0.5],
            "max_weight": max_weights or [0.25],
            "lookback": lookbacks or [126],
        }
        gs_combinations = build_combinations(custom_grid)
    elif grid_mode.startswith("Nhanh"):
        gs_combinations = build_combinations(DEFAULT_PARAM_GRID)[:16]
    else:
        gs_combinations = build_combinations(DEFAULT_PARAM_GRID)

    st.caption(f"Số tổ hợp sẽ đánh giá: **{len(gs_combinations)}** tổ hợp (tối ưu trên `{train_start.date()} → {train_end.date()}`).")

    if st.button("🚀 Chạy Grid Search trên tập Train", type="primary"):
        prog = st.progress(0.0, text="Đang khởi tạo chỉ báo và chạy Grid Search...")

        def _gs_prog(frac: float, done: int, total: int) -> None:
            prog.progress(frac, text=f"Đang đánh giá {done}/{total} tổ hợp tham số...")

        gs_df, best_cfg = run_grid_search(
            combinations=gs_combinations,
            train_start=train_start,
            train_end=train_end,
            closes=closes,
            opens=opens,
            volumes=volumes,
            returns=returns,
            schedule=schedule,
            initial_cash=initial_cash,
            cost_rate=cost_rate,
            risk_free_annual=risk_free_annual,
            min_volume=min_volume,
            regime_sma=regime_sma,
            top_n=gs_top_n,
            pctb_max=gs_pctb_max,
            stop_loss_pct=stop_loss_pct,
            membership=membership,
            mkt_on=mkt_on,
            progress_callback=_gs_prog,
        )
        prog.empty()
        st.session_state["grid_results"] = gs_df
        st.session_state["grid_best_cfg"] = best_cfg
        st.success(
            f"Hoàn tất! Sharpe tốt nhất trên tập Train: **{gs_df.iloc[0]['Sharpe']:.4f}**"
        )

    if st.session_state["grid_results"] is not None:
        gs_df: pd.DataFrame = st.session_state["grid_results"]
        best_cfg: StrategyConfig = st.session_state["grid_best_cfg"]

        b1, b2 = st.columns([3, 1])
        with b1:
            st.info(
                f"**Cấu hình tối ưu tìm được:** BB({best_cfg.bb_period}, {best_cfg.bb_std}) | "
                f"SMA({best_cfg.sma_fast}/{best_cfg.sma_slow}) | %B [{best_cfg.pctb_min}, {best_cfg.pctb_max}] | "
                f"weight_bb={best_cfg.weight_bb} | max_weight={best_cfg.max_weight} | lookback={best_cfg.lookback} | top_n={best_cfg.top_n}"
            )
        with b2:
            if st.button("✅ Áp dụng cấu hình này", use_container_width=True):
                st.session_state["active_cfg"] = best_cfg
                st.rerun()

        st.markdown("**Top 15 tổ hợp tham số tốt nhất (theo Sharpe Train)**")
        st.dataframe(
            format_metrics_df(gs_df.head(15)),
            use_container_width=True,
            hide_index=True,
        )

        # Biểu đồ Risk-Return của tất cả tổ hợp
        col_sc, col_hm = st.columns(2)
        with col_sc:
            scat = px.scatter(
                gs_df,
                x=gs_df["Volatility"] * 100.0,
                y=gs_df["CAGR"] * 100.0,
                color="Sharpe",
                hover_data=["bb_period", "bb_std", "sma_pair", "pctb_min", "weight_bb", "max_weight", "lookback"],
                color_continuous_scale="Viridis",
                title="Phân bố Rủi ro – Lợi nhuận các tổ hợp (Train)",
                labels={"x": "Volatility năm (%)", "y": "CAGR (%)"},
            )
            scat.update_layout(height=400, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(scat, use_container_width=True)

        with col_hm:
            piv = gs_df.pivot_table(
                index="bb_std", columns="weight_bb", values="Sharpe", aggfunc="mean"
            )
            hm = px.imshow(
                piv,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="Blues",
                title="Sharpe trung bình theo (bb_std × weight_bb)",
                labels=dict(x="weight_bb", y="bb_std", color="Sharpe"),
            )
            hm.update_layout(height=400, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(hm, use_container_width=True)

    # So sánh độ nhạy bộ lọc Market Regime (như Cell 25: SMA 100 vs SMA 200)
    st.divider()
    st.subheader("🧪 So sánh độ nhạy bộ lọc Market Regime trên tập Test")
    if st.button("Chạy so sánh SMA 100 vs SMA 200 vs Không lọc"):
        comp_rows = []
        comp_curves = {}
        for lbl, use_f, sma_p, color, dash in [
            ("MV + bộ lọc SMA 100", True, 100, "#059669", "solid"),
            ("MV + bộ lọc SMA 200", True, 200, "#1d4ed8", "solid"),
            ("MV không lọc Regime", False, 200, "#dc2626", "dash"),
        ]:
            c, _ = run_backtest(
                active_cfg,
                test_start,
                test_end,
                closes,
                opens,
                volumes,
                returns,
                schedule,
                initial_cash,
                cost_rate,
                min_volume,
                method="min_variance",
                filter_regime=use_f,
                regime_sma=sma_p,
                stop_loss_pct=stop_loss_pct,
                membership=membership,
                precomputed_ind=active_ind,
            )
            m = evaluate_metrics(c, initial_cash, risk_free_annual)
            m["Phương án"] = lbl
            comp_rows.append(m)
            comp_curves[lbl] = (c, color, dash)

        ew_b = build_benchmark_curve(mkt_level, test_start, test_end, initial_cash, closes.shape[1])
        if not ew_b.empty:
            mb = evaluate_metrics(ew_b, initial_cash, risk_free_annual)
            mb["Phương án"] = "Chỉ số EW (Toàn rổ)"
            comp_rows.append(mb)
            comp_curves["Chỉ số EW (Toàn rổ)"] = (ew_b, COLOR_EW_BENCH, "dot")

        comp_df = pd.DataFrame(comp_rows)[
            ["Phương án", "Return", "CAGR", "Volatility", "Sharpe", "MaxDrawdown", "TotalCost", "TotalTurnover", "AvgHoldings", "InvestedDays"]
        ]
        st.dataframe(format_metrics_df(comp_df), use_container_width=True, hide_index=True)
        st.plotly_chart(
            plot_equity_and_drawdown(comp_curves, initial_cash, "So sánh bộ lọc Market Regime (Out-of-Sample)"),
            use_container_width=True,
        )

# ------------------------------------------------------------------------------
# TAB 3: WALK-FORWARD ANALYSIS (WFA)
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("🔄 Kiểm định động chống quá khớp: Walk-Forward Analysis (WFA)")
    st.write(
        "Mỗi năm kiểm định, hệ thống chỉ dùng dữ liệu quá khứ để tối ưu bộ tham số (`Sharpe Train` cao nhất), sau đó áp dụng sang năm kế tiếp hoàn toàn **Out-of-Sample** để đánh giá hiệu suất thực chiến."
    )

    wc1, wc2, wc3 = st.columns(3)
    wfa_grid_choice = wc1.selectbox(
        "Số tổ hợp tối ưu mỗi vòng",
        options=["Đầy đủ (128 tổ hợp)", "Nhanh (16 tổ hợp đầu)"],
        index=0,
    )
    wfa_mode = wc2.selectbox(
        "Kiểu cửa sổ huấn luyện",
        options=["expanding", "rolling"],
        format_func=lambda x: "Expanding Window (mở rộng — như notebook)" if x == "expanding" else "Rolling Window (cuộn cố định)",
        index=0,
    )
    wfa_rolling_years = int(
        wc3.number_input("Số năm Rolling (khi chọn Rolling)", 1, 5, 2, disabled=(wfa_mode != "rolling"))
    )

    if st.button("🚀 Khởi chạy Walk-Forward Analysis", type="primary"):
        wfa_combos = (
            build_combinations(DEFAULT_PARAM_GRID)
            if wfa_grid_choice.startswith("Đầy đủ")
            else build_combinations(DEFAULT_PARAM_GRID)[:16]
        )
        prog = st.progress(0.0, text="Đang chạy Walk-Forward Analysis...")

        def _wfa_prog(frac: float, msg: str) -> None:
            prog.progress(min(max(frac, 0.0), 1.0), text=msg)

        try:
            wfa_curve, wfa_rounds, wfa_logs = run_walk_forward_analysis(
                combinations=wfa_combos,
                closes=closes,
                opens=opens,
                volumes=volumes,
                returns=returns,
                schedule=schedule,
                initial_cash=initial_cash,
                cost_rate=cost_rate,
                risk_free_annual=risk_free_annual,
                min_volume=min_volume,
                regime_sma=regime_sma,
                top_n=active_cfg.top_n,
                pctb_max=active_cfg.pctb_max,
                stop_loss_pct=stop_loss_pct,
                membership=membership,
                window_mode=wfa_mode,
                rolling_years=wfa_rolling_years,
                progress_callback=_wfa_prog,
            )
            prog.empty()
            st.session_state["wfa_output"] = {
                "curve": wfa_curve,
                "rounds": wfa_rounds,
                "logs": wfa_logs,
            }
            st.success("Đã hoàn tất kiểm định động Walk-Forward Analysis!")
        except Exception as exc:
            prog.empty()
            st.error(f"Lỗi khi chạy WFA: {exc}")

    if st.session_state["wfa_output"] is not None:
        wfa_curve: pd.DataFrame = st.session_state["wfa_output"]["curve"]
        wfa_rounds: list[dict[str, Any]] = st.session_state["wfa_output"]["rounds"]

        wfa_start, wfa_end = wfa_curve.index.min(), wfa_curve.index.max()
        static_curve, _ = run_backtest(
            active_cfg,
            wfa_start,
            wfa_end,
            closes,
            opens,
            volumes,
            returns,
            schedule,
            initial_cash,
            cost_rate,
            min_volume,
            method="min_variance",
            filter_regime=True,
            regime_sma=regime_sma,
            stop_loss_pct=stop_loss_pct,
            membership=membership,
            precomputed_ind=active_ind,
            precomputed_mkt_on=mkt_on,
        )
        m_wfa = evaluate_metrics(wfa_curve, initial_cash, risk_free_annual)
        m_stat = evaluate_metrics(static_curve, initial_cash, risk_free_annual)

        m_list = [
            {**m_wfa, "Phương pháp": "Walk-Forward (Động) + Lọc Liquidity"},
            {**m_stat, "Phương pháp": "Static Grid Search (Tĩnh) + Lọc Liquidity"},
        ]
        comp_wfa_curves = {
            "Walk-Forward Analysis (Động)": (wfa_curve, COLOR_WFA, "solid"),
            "Static Grid Search (Tĩnh)": (static_curve, COLOR_MV_NOFILTER, "dash"),
        }
        ew_wfa = build_benchmark_curve(mkt_level, wfa_start, wfa_end, initial_cash, closes.shape[1])
        if not ew_wfa.empty:
            m_list.append({**evaluate_metrics(ew_wfa, initial_cash, risk_free_annual), "Phương pháp": "Chỉ số EW (Toàn rổ)"})
            comp_wfa_curves["Chỉ số EW (Toàn rổ)"] = (ew_wfa, COLOR_EW_BENCH, "dot")
        if vnindex_level is not None:
            vni_wfa = build_benchmark_curve(vnindex_level, wfa_start, wfa_end, initial_cash, 1)
            if not vni_wfa.empty:
                m_list.append({**evaluate_metrics(vni_wfa, initial_cash, risk_free_annual), "Phương pháp": "VNINDEX"})
                comp_wfa_curves["VNINDEX"] = (vni_wfa, COLOR_VNINDEX, "dot")

        wfa_summary_df = pd.DataFrame(m_list)[
            ["Phương pháp", "Return", "CAGR", "Volatility", "Sharpe", "MaxDrawdown", "TotalCost", "TotalTurnover", "AvgHoldings"]
        ]
        st.markdown("**So sánh hiệu năng Out-of-Sample (WFA vs Static)**")
        st.dataframe(format_metrics_df(wfa_summary_df), use_container_width=True, hide_index=True)

        st.plotly_chart(
            plot_equity_and_drawdown(
                comp_wfa_curves,
                initial_cash,
                f"So sánh Walk-Forward vs Static ({wfa_start.year}–{wfa_end.year})",
            ),
            use_container_width=True,
        )

        st.markdown("**Chi tiết bộ tham số tối ưu qua từng vòng Walk-Forward**")
        rounds_df = pd.DataFrame(
            [{k: v for k, v in r.items() if k not in ("config", "TestYear")} for r in wfa_rounds]
        )
        st.dataframe(format_metrics_df(rounds_df), use_container_width=True, hide_index=True)
    else:
        st.info("Nhấn **Khởi chạy Walk-Forward Analysis** để bắt đầu kiểm định động qua từng năm.")

# ------------------------------------------------------------------------------
# TAB 4: PHÂN BỔ DANH MỤC & TÍN HIỆU
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("💼 Phân bổ danh mục Ledoit-Wolf & Bộ lọc tín hiệu")
    signal_dates = sorted(set(schedule.values()))
    if not signal_dates:
        st.warning("Chưa có ngày tín hiệu tái cân bằng nào trong dữ liệu.")
    else:
        chosen_signal = st.selectbox(
            "Chọn ngày tín hiệu cuối tháng",
            options=signal_dates,
            index=len(signal_dates) - 1,
            format_func=lambda d: d.strftime("%Y-%m-%d"),
        )
        regime_is_on_sel = bool(mkt_on.get(chosen_signal, False))
        if regime_is_on_sel:
            st.success(f"Trạng thái thị trường ngày `{chosen_signal.date()}`: **RISK-ON** (EW Index > SMA {regime_sma}) — Cho phép giải ngân.")
        else:
            st.warning(f"Trạng thái thị trường ngày `{chosen_signal.date()}`: **RISK-OFF** (EW Index ≤ SMA {regime_sma}) — Chiến lược ưu tiên **100% tiền mặt**.")

        screen_df = screen_stocks(
            chosen_signal, active_cfg, active_ind, closes, returns, min_volume, membership
        )
        sel_df = select_stocks_v3(
            chosen_signal, active_cfg, active_ind, closes, returns, min_volume, membership
        )
        opt_w = optimize_portfolio_weights(chosen_signal, sel_df, active_cfg, returns)

        if not sel_df.empty and not opt_w.empty:
            alloc_df = screen_df[screen_df["ticker"].isin(opt_w.index)].copy()
            alloc_df["weight_mv"] = alloc_df["ticker"].map(opt_w)
            alloc_df["weight_ew"] = 1.0 / len(opt_w)
            alloc_df["capital_alloc"] = alloc_df["weight_mv"] * initial_cash
            alloc_df = alloc_df.sort_values("weight_mv", ascending=False)

            ca1, ca2 = st.columns([1.2, 1])
            with ca1:
                st.markdown("**Danh mục tối ưu (Ledoit-Wolf Min-Variance)**")
                disp_alloc = alloc_df[
                    ["ticker", "close", "pctb", "spread", "vol_ma20", "score", "weight_mv", "capital_alloc"]
                ].copy()
                disp_alloc["pctb"] = disp_alloc["pctb"].map(lambda x: f"{x:.3f}")
                disp_alloc["spread"] = disp_alloc["spread"].map(lambda x: f"{x * 100:.2f}%")
                disp_alloc["vol_ma20"] = disp_alloc["vol_ma20"].map(
                    lambda x: f"{x:,.0f}" if np.isfinite(x) else "N/A"
                )
                disp_alloc["score"] = disp_alloc["score"].map(lambda x: f"{x:.3f}")
                disp_alloc["weight_mv"] = disp_alloc["weight_mv"].map(lambda x: f"{x * 100:.2f}%")
                disp_alloc["capital_alloc"] = disp_alloc["capital_alloc"].map(lambda x: f"{x:,.0f}")
                st.dataframe(disp_alloc, use_container_width=True, hide_index=True)
                cash_rem = max(0.0, 1.0 - float(opt_w.sum()))
                if cash_rem > 1e-4:
                    st.caption(f"Tỷ trọng tiền mặt còn lại (do ràng buộc `max_weight`): **{cash_rem * 100:.2f}%** ({cash_rem * initial_cash:,.0f})")

            with ca2:
                pie_df = alloc_df[["ticker", "weight_mv"]].copy()
                if cash_rem > 1e-4:
                    pie_df = pd.concat(
                        [pie_df, pd.DataFrame([{"ticker": "TIỀN MẶT", "weight_mv": cash_rem}])],
                        ignore_index=True,
                    )
                pie = px.pie(
                    pie_df,
                    names="ticker",
                    values="weight_mv",
                    hole=0.42,
                    title="Cơ cấu phân bổ vốn (%)",
                )
                pie.update_layout(height=340, margin=dict(l=10, r=10, t=50, b=10))
                st.plotly_chart(pie, use_container_width=True)

            # So sánh MV vs EW
            bar_df = pd.melt(
                alloc_df[["ticker", "weight_mv", "weight_ew"]],
                id_vars="ticker",
                var_name="Mô hình",
                value_name="Tỷ trọng",
            )
            bar_df["Mô hình"] = bar_df["Mô hình"].map(
                {"weight_mv": "Min-Variance (Ledoit-Wolf)", "weight_ew": "Equal Weight (Đều)"}
            )
            bar_fig = px.bar(
                bar_df,
                x="ticker",
                y=bar_df["Tỷ trọng"] * 100.0,
                color="Mô hình",
                barmode="group",
                title="So sánh tỷ trọng Min-Variance và Equal Weight",
                labels={"y": "Tỷ trọng (%)"},
            )
            bar_fig.update_layout(height=320, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(bar_fig, use_container_width=True)
        else:
            st.info("Không có cổ phiếu nào vượt qua đầy đủ bộ lọc tại ngày tín hiệu này.")

        with st.expander("🔎 Xem toàn bộ bảng sàng lọc cổ phiếu ngày tín hiệu", expanded=False):
            only_pass = st.checkbox("Chỉ hiện các mã đạt đầy đủ điều kiện lọc", value=False)
            show_scr = screen_df[screen_df["qualified"]] if only_pass else screen_df
            st.dataframe(
                show_scr.sort_values(["qualified", "score"], ascending=[False, False]),
                use_container_width=True,
                hide_index=True,
            )

        with st.expander("📜 Nhật ký tái cân bằng (Rebalance Log — toàn chu kỳ)", expanded=False):
            if full_logs:
                log_df = pd.DataFrame(
                    [
                        {
                            "Ngày thực hiện": r["exec_date"].strftime("%Y-%m-%d"),
                            "Ngày tín hiệu": r["signal_date"].strftime("%Y-%m-%d"),
                            "Regime": "ON" if r["regime_on"] else "OFF",
                            "Bị chặn": "Có" if r["blocked"] else "Không",
                            "Danh mục": r["tickers"],
                            "Turnover": f"{r['turnover'] * 100:.1f}%",
                            "Phí GD": f"{r['cost']:,.0f}",
                            "Ghi chú": r["note"],
                        }
                        for r in full_logs
                    ]
                )
                st.dataframe(log_df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB 5: DỮ LIỆU & XUẤT BÁO CÁO
# ------------------------------------------------------------------------------
with tab5:
    st.subheader("📈 Biểu đồ kỹ thuật từng cổ phiếu")
    all_tickers = sorted(closes_all.columns.tolist())
    default_tkr = "FPT" if "FPT" in all_tickers else all_tickers[0]
    sel_tkr = st.selectbox("Chọn mã cổ phiếu", options=all_tickers, index=all_tickers.index(default_tkr))

    t_close = closes_all[sel_tkr].dropna()
    t_mid = t_close.rolling(active_cfg.bb_period).mean()
    t_sd = t_close.rolling(active_cfg.bb_period).std(ddof=0)
    t_up = t_mid + active_cfg.bb_std * t_sd
    t_lo = t_mid - active_cfg.bb_std * t_sd
    t_sma_f = t_close.rolling(active_cfg.sma_fast).mean()
    t_sma_s = t_close.rolling(active_cfg.sma_slow).mean()

    t_fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.72, 0.28],
        subplot_titles=(f"{sel_tkr} — Giá đóng cửa, Bollinger Bands & SMA", "Khối lượng giao dịch & MA20"),
    )
    t_fig.add_trace(go.Scatter(x=t_up.index, y=t_up, name="BB Upper", line=dict(color="rgba(100,116,139,0.5)", width=1)), row=1, col=1)
    t_fig.add_trace(
        go.Scatter(
            x=t_lo.index,
            y=t_lo,
            name="BB Lower",
            line=dict(color="rgba(100,116,139,0.5)", width=1),
            fill="tonexty",
            fillcolor="rgba(148,163,184,0.12)",
        ),
        row=1,
        col=1,
    )
    t_fig.add_trace(go.Scatter(x=t_close.index, y=t_close, name="Close", line=dict(color="#1d4ed8", width=2)), row=1, col=1)
    t_fig.add_trace(go.Scatter(x=t_sma_f.index, y=t_sma_f, name=f"SMA {active_cfg.sma_fast}", line=dict(color="#059669", width=1.4)), row=1, col=1)
    t_fig.add_trace(go.Scatter(x=t_sma_s.index, y=t_sma_s, name=f"SMA {active_cfg.sma_slow}", line=dict(color="#dc2626", width=1.4, dash="dash")), row=1, col=1)

    if volumes_all is not None and sel_tkr in volumes_all.columns:
        t_vol = volumes_all[sel_tkr].reindex(t_close.index).fillna(0)
        t_vma = t_vol.rolling(20).mean()
        t_fig.add_trace(go.Bar(x=t_vol.index, y=t_vol, name="Volume", marker_color="rgba(59,130,246,0.4)"), row=2, col=1)
        t_fig.add_trace(go.Scatter(x=t_vma.index, y=t_vma, name="Vol MA20", line=dict(color="#f59e0b", width=1.6)), row=2, col=1)
        t_fig.add_hline(y=min_volume, line_dash="dot", line_color="#dc2626", row=2, col=1)

    t_fig.update_layout(height=540, hovermode="x unified", margin=dict(l=20, r=20, t=55, b=20))
    st.plotly_chart(t_fig, use_container_width=True)

    st.divider()
    st.subheader("📥 Xuất báo cáo Excel đa sheet & cấu hình")

    log_export_df = pd.DataFrame(
        [
            {
                "exec_date": r["exec_date"],
                "signal_date": r["signal_date"],
                "regime_on": r["regime_on"],
                "blocked": r["blocked"],
                "tickers": r["tickers"],
                "turnover": r["turnover"],
                "cost": r["cost"],
                "note": r["note"],
            }
            for r in full_logs
        ]
    )
    excel_sheets = {
        "Train_Equity_MV_Filter": train_curves["v3 + bộ lọc (MV)"][0],
        "Train_Equity_MV_NoFilter": train_curves["v3 không lọc (MV)"][0],
        "Train_Equity_EW_Filter": train_curves["v3 + bộ lọc (EW)"][0],
        "Test_Equity_MV_Filter": test_curves["v3 + bộ lọc (MV)"][0],
        "Rebalance_Log": log_export_df,
    }
    if st.session_state["wfa_output"] is not None:
        excel_sheets["WFA_Equity"] = st.session_state["wfa_output"]["curve"]

    settings_meta = {
        "initial_cash": initial_cash,
        "cost_rate": cost_rate,
        "risk_free_annual": risk_free_annual,
        "regime_sma": regime_sma,
        "min_volume": min_volume,
        "stop_loss_pct": stop_loss_pct,
        "exclude_vnindex": exclude_vnindex,
        "train_start": str(train_start.date()),
        "train_end": str(train_end.date()),
        "test_start": str(test_start.date()),
        "test_end": str(test_end.date()),
    }

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        excel_bytes = build_excel_bytes(complete_summary, active_cfg, settings_meta, excel_sheets)
        st.download_button(
            label="📊 Tải báo cáo Excel (.xlsx)",
            data=excel_bytes,
            file_name="BB_SMA_Portfolio_Results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="📄 Tải bảng chỉ số (.csv)",
            data=complete_summary.to_csv(index=False).encode("utf-8-sig"),
            file_name="BB_SMA_Summary.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl3:
        cfg_json = json.dumps({**asdict(active_cfg), **settings_meta}, indent=2, ensure_ascii=False)
        st.download_button(
            label="⚙️ Tải cấu hình tối ưu (.json)",
            data=cfg_json.encode("utf-8"),
            file_name="strategy_config.json",
            mime="application/json",
            use_container_width=True,
        )

    with st.expander("Xem trước dữ liệu thô đã chuẩn hóa (100 dòng đầu)", expanded=False):
        st.dataframe(loaded["data"].head(100), use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Lưu ý: Kết quả mô phỏng từ dữ liệu lịch sử chỉ phục vụ mục đích nghiên cứu định lượng, không phải khuyến nghị đầu tư tài chính."
)
