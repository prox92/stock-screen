"""
AI 주식 차트·재무 팩트 분석기 (초보자 직관형 Streamlit 웹 대시보드)

- 백그라운드에서 4대 분석 방법론(성승현·김태성·라이프닥터·테스타)을 항상 전부 계산해
  종합 매수 적합 확률(0~100%)과 핵심 가격 3종(권장 매수가 / 1차 목표 매도가 / 손절가)을 직관적으로 제시합니다.
- 상세 지표와 근거는 '🔎 왜 이런 결과가 나왔나요?' 접이식(expander)에 정리해 화면을 단순하게 유지합니다.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import math
import os
import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from analyzer import (
    calculate_buy_probability,
    calculate_indicators,
    evaluate_signals,
    fetch_dart_financials,
    fetch_investor_trading,
    fetch_market_overview,
    fetch_price_data,
    fetch_top_trading_value,
    fetch_usd_krw_rate,
    fetch_usd_krw_rate_with_status,
    load_fundamental_picks,
    resolve_symbol,
)
from kr_sector_filter import run_kr_sector_filter
from sector_filter import run_sector_filter

# 1. 페이지 설정
st.set_page_config(
    page_title="AI 주식 스크리너",
    page_icon="📊",
    layout="wide",
)


# ---------------------------------------------------------------------------
# 'AI 주식 스크리너' 다크 모드 핀테크 커스텀 CSS 테마
# ---------------------------------------------------------------------------

def inject_custom_css() -> None:
    """딥 네이비(#0F172A)·슬레이트 카드(#1E293B)·반투명 알약 배지·tabular-nums 다크 모드 테마 CSS를 주입합니다."""
    css = """
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/variable/pretendardvariable-dynamic-subset.min.css');
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Sans+KR:wght@400;500;600;700&display=swap');

:root {
    --ss-font: "Pretendard Variable", "Inter", "Noto Sans KR", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    --ss-bg: #0F172A;
    --ss-surface: #1E293B;
    --ss-surface-muted: #162032;
    --ss-border: #334155;
    --ss-border-strong: #475569;
    --ss-text: #F8FAFC;
    --ss-text-sub: #CBD5E1;
    --ss-text-muted: #94A3B8;
    --ss-shadow: 0 4px 14px rgba(2, 6, 23, 0.35), 0 1px 3px rgba(2, 6, 23, 0.25);
    --ss-shadow-hover: 0 8px 24px rgba(2, 6, 23, 0.50);
    --ss-green: #10B981;
    --ss-amber: #F59E0B;
    --ss-red: #EF4444;
    --ss-blue: #3B82F6;
    --ss-slate: #94A3B8;
}

html, body, [class*="css"], .stApp, button, input, select, textarea {
    font-family: var(--ss-font) !important;
}

/* 전체 다크 모드 캔버스 (#0F172A) */
.stApp, [data-testid="stAppViewContainer"] {
    background-color: var(--ss-bg) !important;
    color: var(--ss-text) !important;
}
[data-testid="stHeader"] {
    background-color: rgba(15, 23, 42, 0.85) !important;
    backdrop-filter: blur(8px);
}
[data-testid="stSidebar"] {
    background-color: #111C33 !important;
    border-right: 1px solid var(--ss-border) !important;
}
[data-testid="stSidebar"] * {
    color: var(--ss-text);
}

/* 불필요한 상단 여백 축소 */
.block-container {
    padding-top: 1.35rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1380px;
}

/* 페이지 상단 헤더 */
.ss-page-header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px 16px;
    margin-bottom: 0.9rem;
}
.ss-page-title {
    font-size: 1.60rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: var(--ss-text);
    margin: 0;
    line-height: 1.25;
}
.ss-page-subtitle {
    font-size: 0.84rem;
    color: var(--ss-text-muted);
    font-weight: 500;
}

/* 숫자 가독성 (자릿수 정렬) */
.ss-num {
    font-variant-numeric: tabular-nums;
    font-feature-settings: "tnum" 1;
}

/* 공통 다크 핀테크 카드 (#1E293B) */
.ss-card {
    background: var(--ss-surface);
    color: var(--ss-text);
    border: 1px solid var(--ss-border);
    border-radius: 12px;
    padding: 16px 18px;
    box-shadow: var(--ss-shadow);
    margin-bottom: 12px;
    transition: border-color 0.16s ease, box-shadow 0.16s ease;
}
.ss-card:hover {
    border-color: var(--ss-border-strong);
    box-shadow: var(--ss-shadow-hover);
}
.ss-card-muted {
    background: var(--ss-surface-muted);
    color: var(--ss-text);
    border: 1px solid var(--ss-border);
    border-radius: 12px;
    padding: 15px 18px;
    box-shadow: var(--ss-shadow);
    margin-bottom: 12px;
}

/* 시장 방향성 다크 미니 카드 */
.ss-market-card {
    padding: 12px 14px;
    margin-bottom: 4px;
}
.ss-market-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 8px;
}
.ss-market-name {
    font-size: 0.84rem;
    font-weight: 700;
    color: var(--ss-text-sub);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.ss-market-bottom {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
}
.ss-market-price {
    font-size: 1.18rem;
    font-weight: 800;
    color: var(--ss-text);
    letter-spacing: -0.02em;
}
.ss-market-diff {
    font-size: 0.80rem;
    font-weight: 700;
}
.ss-diff-up { color: #34D399; }
.ss-diff-down { color: #F87171; }
.ss-diff-flat { color: var(--ss-text-muted); }

/* 다크 모드용 반투명 알약형 배지 (.ss-badge) */
.ss-badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 10px;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 700;
    line-height: 1.35;
    border: 1px solid transparent;
    white-space: nowrap;
}
.ss-badge-green {
    background: rgba(16, 185, 129, 0.16);
    color: #34D399;
    border-color: rgba(16, 185, 129, 0.38);
}
.ss-badge-amber {
    background: rgba(245, 158, 11, 0.16);
    color: #FBBF24;
    border-color: rgba(245, 158, 11, 0.38);
}
.ss-badge-red {
    background: rgba(239, 68, 68, 0.16);
    color: #F87171;
    border-color: rgba(239, 68, 68, 0.38);
}
.ss-badge-blue {
    background: rgba(59, 130, 246, 0.18);
    color: #60A5FA;
    border-color: rgba(59, 130, 246, 0.42);
}
.ss-badge-slate {
    background: rgba(148, 163, 184, 0.15);
    color: #CBD5E1;
    border-color: rgba(148, 163, 184, 0.32);
}

.ss-badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    margin-top: 12px;
    padding-top: 11px;
    border-top: 1px solid var(--ss-border);
}

/* 종합 확률 히어로 카드 */
.ss-hero-card {
    padding: 20px 22px;
}
.ss-hero-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    flex-wrap: wrap;
    gap: 10px 18px;
    margin-bottom: 14px;
}
.ss-hero-title {
    font-size: 1.38rem;
    font-weight: 800;
    color: var(--ss-text);
    letter-spacing: -0.02em;
    line-height: 1.25;
}
.ss-hero-meta {
    font-size: 0.80rem;
    color: var(--ss-text-muted);
    margin-top: 3px;
}
.ss-hero-price-box {
    text-align: right;
}
.ss-hero-price {
    font-size: 1.38rem;
    font-weight: 800;
    color: var(--ss-text);
    letter-spacing: -0.02em;
    line-height: 1.25;
}
.ss-hero-mdd {
    font-size: 0.80rem;
    color: var(--ss-text-muted);
    margin-top: 3px;
}

.ss-prob-row {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px 14px;
    margin-bottom: 8px;
}
.ss-prob-left {
    display: flex;
    align-items: baseline;
    gap: 10px;
    flex-wrap: wrap;
}
.ss-prob-label {
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--ss-text-sub);
}
.ss-prob-value {
    font-size: 2.15rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.05;
}
.ss-prob-green { color: #34D399; }
.ss-prob-amber { color: #FBBF24; }
.ss-prob-slate { color: #CBD5E1; }
.ss-prob-red { color: #F87171; }

/* 슬림 커스텀 HTML 프로그레스 바 */
.ss-progress-track {
    width: 100%;
    height: 10px;
    background: #0F172A;
    border: 1px solid var(--ss-border);
    border-radius: 9999px;
    overflow: hidden;
}
.ss-progress-fill {
    height: 100%;
    border-radius: 9999px;
    transition: width 0.35s ease;
}
.ss-fill-green { background: linear-gradient(90deg, #10B981, #34D399); }
.ss-fill-amber { background: linear-gradient(90deg, #D97706, #FBBF24); }
.ss-fill-slate { background: linear-gradient(90deg, #475569, #94A3B8); }
.ss-fill-red { background: linear-gradient(90deg, #DC2626, #F87171); }

/* 핵심 가격 3종 카드 */
.ss-price-card {
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    border-top-width: 3px;
}
.ss-accent-blue { border-top-color: #3B82F6; }
.ss-accent-amber { border-top-color: #F59E0B; }
.ss-accent-green { border-top-color: #10B981; }
.ss-accent-red { border-top-color: #EF4444; }

.ss-price-label-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    margin-bottom: 6px;
}
.ss-price-label {
    font-size: 0.82rem;
    font-weight: 700;
    color: var(--ss-text-sub);
}
.ss-tip {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 17px;
    height: 17px;
    border-radius: 9999px;
    background: #0F172A;
    color: var(--ss-text-muted);
    font-size: 0.70rem;
    font-weight: 700;
    cursor: help;
    flex-shrink: 0;
    border: 1px solid var(--ss-border);
}
.ss-tip:hover {
    background: #334155;
    color: var(--ss-text);
    border-color: var(--ss-blue);
}
.ss-price-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: var(--ss-text);
    letter-spacing: -0.025em;
    line-height: 1.2;
    margin-bottom: 6px;
}
.ss-price-delta {
    font-size: 0.80rem;
    font-weight: 600;
    margin-bottom: 4px;
}
.ss-price-subline {
    font-size: 0.76rem;
    color: var(--ss-text-muted);
    margin-bottom: 8px;
    line-height: 1.35;
}
.ss-price-note {
    font-size: 0.77rem;
    color: var(--ss-text-muted);
    line-height: 1.48;
    padding-top: 8px;
    border-top: 1px solid var(--ss-border);
}

/* 행동 가이드 카드 */
.ss-guide-title {
    font-size: 0.92rem;
    font-weight: 800;
    color: var(--ss-text);
    margin-bottom: 6px;
}
.ss-guide-body {
    font-size: 0.90rem;
    color: #E2E8F0;
    line-height: 1.62;
}
.ss-guide-body strong {
    color: #F8FAFC;
    font-weight: 700;
}
.ss-guide-exit {
    margin-top: 9px;
    padding-top: 9px;
    border-top: 1px dashed var(--ss-border);
    font-size: 0.81rem;
    color: var(--ss-text-muted);
    line-height: 1.5;
}
.ss-guide-exit strong {
    color: var(--ss-text-sub);
}

/* Streamlit Tabs 다크 모던 스타일 */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    border-bottom: 1px solid var(--ss-border);
    padding-bottom: 0;
    margin-bottom: 0.95rem;
}
.stTabs [data-baseweb="tab"] {
    height: 40px;
    padding: 0 16px;
    border-radius: 10px 10px 0 0;
    font-weight: 600;
    font-size: 0.90rem;
    color: var(--ss-text-muted) !important;
    background-color: transparent;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--ss-text) !important;
    background-color: rgba(148, 163, 184, 0.08);
}
.stTabs [aria-selected="true"] {
    color: #60A5FA !important;
    font-weight: 700 !important;
    background-color: rgba(59, 130, 246, 0.14) !important;
}

/* Streamlit Expander 다크 모던 스타일 */
[data-testid="stExpander"] {
    background-color: var(--ss-surface) !important;
    border: 1px solid var(--ss-border) !important;
    border-radius: 12px !important;
    box-shadow: var(--ss-shadow);
    overflow: hidden;
    margin-bottom: 10px;
}
[data-testid="stExpander"] summary {
    font-weight: 600 !important;
    font-size: 0.90rem !important;
    color: var(--ss-text) !important;
}

/* Streamlit 기본 metric 숫자 정렬 */
[data-testid="stMetricValue"], [data-testid="stMetricDelta"] {
    font-variant-numeric: tabular-nums;
    font-feature-settings: "tnum" 1;
}
</style>
"""
    st.markdown(css, unsafe_allow_html=True)


inject_custom_css()


# ---------------------------------------------------------------------------
# 안전한 포맷팅 헬퍼 (None / NaN / inf 방어)
# ---------------------------------------------------------------------------

def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def fmt_price(val: Any, market: str, fallback: str = "산출 불가") -> str:
    num = _to_float(val)
    if num is None:
        return fallback
    return f"{num:,.0f}원" if market == "KR" else f"${num:,.2f}"


def fmt_number(val: Any, decimals: int = 2, signed: bool = False, fallback: str = "조회 불가") -> str:
    num = _to_float(val)
    if num is None:
        return fallback
    sign = "+" if signed else ""
    return f"{num:{sign},.{decimals}f}"


def fmt_percent(val: Any, decimals: int = 1, signed: bool = False, fallback: str = "조회 불가") -> str:
    num = _to_float(val)
    if num is None:
        return fallback
    sign = "+" if signed else ""
    return f"{num:{sign}.{decimals}f}%"


def fmt_eok(val: Any, signed: bool = False, fallback: str = "조회 불가") -> str:
    num = _to_float(val)
    if num is None:
        return fallback
    sign = "+" if signed else ""
    return f"{num / 1e8:{sign},.1f}억 원"


def fmt_krw_raw(val: Any, signed: bool = False, fallback: str = "해당 없음") -> str:
    num = _to_float(val)
    if num is None:
        return fallback
    sign = "+" if signed else ""
    return f"{num:{sign},.0f}원"


# ---------------------------------------------------------------------------
# 관심종목(watchlist.json) 파일 관리
# ---------------------------------------------------------------------------

WATCHLIST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "watchlist.json")
DEFAULT_WATCHLIST: list[str] = [
    "SK하이닉스",
    "삼성전자",
    "원익IPS",
    "현대차",
    "NVDA",
    "TQQQ",
    "SCHD",
    "MSFT",
]


def parse_watchlist_input(raw: str | list[str]) -> list[str]:
    """쉼표·줄바꿈 입력에서 공백을 제거하고 순서를 유지해 중복을 제거합니다."""
    if isinstance(raw, str):
        raw_list = [raw]
    elif isinstance(raw, list):
        raw_list = [str(item) for item in raw if item is not None]
    else:
        return []

    tokens: list[str] = []
    for entry in raw_list:
        for line in entry.splitlines():
            for tok in line.split(","):
                cleaned = tok.strip()
                if cleaned:
                    tokens.append(cleaned)
    return list(dict.fromkeys(tokens))


def load_watchlist() -> list[str]:
    if not os.path.exists(WATCHLIST_PATH):
        return list(DEFAULT_WATCHLIST)
    try:
        with open(WATCHLIST_PATH, "r", encoding="utf-8") as f:
            content = f.read().strip()
        if not content:
            return list(DEFAULT_WATCHLIST)
        data = json.loads(content)
        if not isinstance(data, list):
            return list(DEFAULT_WATCHLIST)
        cleaned = parse_watchlist_input(data)
        return cleaned if cleaned else list(DEFAULT_WATCHLIST)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return list(DEFAULT_WATCHLIST)


def save_watchlist(tickers: list[str] | str) -> list[str]:
    cleaned = parse_watchlist_input(tickers)
    with open(WATCHLIST_PATH, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, indent=2, ensure_ascii=False)
    return cleaned


# ---------------------------------------------------------------------------
# 데이터 로드 (캐싱)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def load_market_overview() -> list[dict[str, Any]]:
    """코스피·코스닥·나스닥 월봉 10이평선 기반 시장 방향성을 1시간 캐싱합니다."""
    return fetch_market_overview()


@st.cache_data(ttl=1800, show_spinner=False)
def load_usd_krw_rate() -> tuple[float, bool]:
    """실시간 원/달러 환율(KRW=X)을 30분간 캐싱해 반환합니다."""
    return fetch_usd_krw_rate_with_status(default_rate=1400.0)


@st.cache_data(ttl=300, show_spinner=False)
def load_top_trading_stocks(market: str, top_n: int) -> list[dict[str, Any]]:
    """당일(최근 영업일) 거래대금 상위 종목 목록을 5분간 캐싱합니다."""
    return fetch_top_trading_value(market=market, top_n=top_n, exclude_preferred=True)


@st.cache_data(ttl=300, show_spinner=False)
def load_stock_bundle(query: str) -> tuple[dict[str, Any], pd.DataFrame]:
    """analyzer.py 전체 분석(4대 방법론 종합 확률 포함)과 3년치 일봉 DataFrame을 반환합니다."""
    symbol_info = resolve_symbol(query)
    price_df = fetch_price_data(symbol_info["yf_ticker"], period="3y")
    indicators = calculate_indicators(price_df, market=symbol_info["market"])
    investor_trading = fetch_investor_trading(
        symbol_info["ticker"],
        symbol_info["market"],
        trading_days=20,
    )
    dart_financials = fetch_dart_financials(
        symbol_info["ticker"],
        symbol_info["market"],
        name=symbol_info["name"],
    )

    analysis: dict[str, Any] = {
        "symbol": symbol_info,
        "indicators": indicators,
        "investor_trading": investor_trading,
        "dart_financials": dart_financials,
    }
    analysis["signals"] = evaluate_signals(analysis)
    prob = calculate_buy_probability(analysis)
    analysis["probability"] = prob
    analysis["is_downtrend_wait"] = prob["is_downtrend_wait"]
    analysis["early_buy_price"] = prob["early_buy_price"]
    analysis["final_trend_price"] = prob["final_trend_price"]
    analysis["is_early_turn_ready"] = prob["is_early_turn_ready"]
    analysis["buy_label"] = prob["buy_label"]
    analysis["buy_condition_note"] = prob["buy_condition_note"]
    return analysis, price_df


# ---------------------------------------------------------------------------
# Plotly 초보자 직관형 차트 (캔들 + 10이평선 + 목표가 + 손절가 + 매물대 POC)
# ---------------------------------------------------------------------------

def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    return df.resample(rule).agg(agg).dropna(subset=["Open", "High", "Low", "Close"])


def compute_volume_profile(df_plot: pd.DataFrame, bins: int = 25) -> dict[str, Any]:
    """표시 구간(df_plot)의 가격대별 거래량 매물대(Volume Profile)와 최대 매물대(POC)를 계산합니다."""
    empty_res: dict[str, Any] = {
        "available": False,
        "bin_centers": [],
        "bin_volumes": [],
        "bin_lows": [],
        "bin_highs": [],
        "poc_price": None,
        "poc_volume": None,
        "poc_idx": None,
    }
    if df_plot is None or df_plot.empty:
        return empty_res

    try:
        highs = pd.to_numeric(df_plot["High"], errors="coerce")
        lows = pd.to_numeric(df_plot["Low"], errors="coerce")
        closes = pd.to_numeric(df_plot["Close"], errors="coerce")
        vols = pd.to_numeric(df_plot["Volume"], errors="coerce").fillna(0.0)

        valid_mask = highs.notna() & lows.notna() & closes.notna() & (vols > 0)
        if not valid_mask.any():
            return empty_res

        v_high = highs[valid_mask].to_numpy(dtype=float)
        v_low = lows[valid_mask].to_numpy(dtype=float)
        v_close = closes[valid_mask].to_numpy(dtype=float)
        v_vol = vols[valid_mask].to_numpy(dtype=float)

        price_min = float(np.nanmin(v_low))
        price_max = float(np.nanmax(v_high))
        if not (math.isfinite(price_min) and math.isfinite(price_max)):
            return empty_res
        if price_max <= price_min:
            eps = max(abs(price_min) * 0.001, 1e-6)
            price_min -= eps
            price_max += eps

        typical_price = (v_high + v_low + v_close) / 3.0
        counts, bin_edges = np.histogram(
            typical_price,
            bins=bins,
            range=(price_min, price_max),
            weights=v_vol,
        )
        counts = np.nan_to_num(counts, nan=0.0, posinf=0.0, neginf=0.0)
        if float(counts.sum()) <= 0.0:
            return empty_res

        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
        poc_idx = int(np.argmax(counts))
        return {
            "available": True,
            "bin_centers": bin_centers.tolist(),
            "bin_volumes": counts.tolist(),
            "bin_lows": bin_edges[:-1].tolist(),
            "bin_highs": bin_edges[1:].tolist(),
            "poc_price": float(bin_centers[poc_idx]),
            "poc_volume": float(counts[poc_idx]),
            "poc_idx": poc_idx,
        }
    except Exception:
        return empty_res


def build_clean_plotly_chart(
    price_df: pd.DataFrame,
    timeframe_label: str,
    symbol_info: dict[str, Any],
    buy_price: float | None = None,
    is_downtrend_wait: bool = False,
    target_sell_price: float | None = None,
    stop_loss_price: float | None = None,
    early_buy_price: float | None = None,
    final_trend_price: float | None = None,
) -> tuple[go.Figure, dict[str, Any]]:
    """
    초보자 친화 인터랙티브 차트:
    - (row=1, col=1): 캔들 + 선택한 봉의 핵심 10이평선(파란선) + 목표가(초록 점선) + 손절가(빨간 점선) + POC(주황 점선)
    - (row=1, col=2): 가격대별 매물대(Volume Profile) 가로 막대 차트
    - (row=2, col=1): 하단 거래량 막대 차트
    """
    market = symbol_info.get("market", "KR")
    currency_unit = "원" if market == "KR" else "USD ($)"

    daily_df = price_df.copy()
    if timeframe_label.startswith("월봉"):
        chart_df = _resample_ohlcv(daily_df, "ME")
        chart_df["MA10"] = chart_df["Close"].rolling(window=10).mean()
        display_df = chart_df.tail(36)
        ma10_name = "월봉 10이평선"
    elif timeframe_label.startswith("주봉"):
        chart_df = _resample_ohlcv(daily_df, "W-FRI")
        chart_df["MA10"] = chart_df["Close"].rolling(window=10).mean()
        display_df = chart_df.tail(104)
        ma10_name = "주봉 10이평선"
    else:
        chart_df = daily_df.copy()
        chart_df["MA10"] = chart_df["Close"].rolling(window=10).mean()
        display_df = chart_df.tail(180)
        ma10_name = "일봉 10이평선"

    vp = compute_volume_profile(display_df, bins=25)

    fig = make_subplots(
        rows=2,
        cols=2,
        shared_xaxes=True,
        shared_yaxes=True,
        column_widths=[0.82, 0.18],
        row_heights=[0.72, 0.28],
        horizontal_spacing=0.01,
        vertical_spacing=0.05,
        specs=[[{}, {}], [{}, None]],
    )

    # 1) 캔들차트
    fig.add_trace(
        go.Candlestick(
            x=display_df.index,
            open=display_df["Open"],
            high=display_df["High"],
            low=display_df["Low"],
            close=display_df["Close"],
            name="캔들",
            increasing_line_color="#10B981",
            increasing_fillcolor="#10B981",
            decreasing_line_color="#EF4444",
            decreasing_fillcolor="#EF4444",
        ),
        row=1,
        col=1,
    )

    # 2) 핵심 10이평선 (파란선)
    fig.add_trace(
        go.Scatter(
            x=display_df.index,
            y=display_df["MA10"],
            mode="lines",
            name=ma10_name,
            line=dict(color="#60A5FA", width=2.4),
        ),
        row=1,
        col=1,
    )

    # 2-1) 매수 기준가 / (하락 추세 시) 1차 조기 전환가 + 최종 월봉 10이평선 점선
    if is_downtrend_wait:
        e_px = _to_float(early_buy_price) or _to_float(buy_price)
        f_px = _to_float(final_trend_price)
        if e_px is not None:
            fig.add_hline(
                y=e_px,
                line_dash="dash",
                line_color="#F59E0B",
                line_width=1.8,
                annotation_text=f"1차 조기 전환가: {fmt_price(e_px, market)}",
                annotation_position="bottom left",
                annotation_font=dict(color="#FBBF24", size=11),
                row=1,
                col=1,
            )
        if f_px is not None and (e_px is None or abs(f_px - e_px) > 1e-6):
            fig.add_hline(
                y=f_px,
                line_dash="dot",
                line_color="#94A3B8",
                line_width=1.5,
                annotation_text=f"최종 월봉10이평: {fmt_price(f_px, market)}",
                annotation_position="top left",
                annotation_font=dict(color="#CBD5E1", size=11),
                row=1,
                col=1,
            )
    else:
        b_px = _to_float(buy_price)
        if b_px is not None:
            fig.add_hline(
                y=b_px,
                line_dash="dash",
                line_color="#38BDF8",
                line_width=1.6,
                annotation_text=f"권장 매수가: {fmt_price(b_px, market)}",
                annotation_position="bottom left",
                annotation_font=dict(color="#38BDF8", size=11),
                row=1,
                col=1,
            )

    # 3) 목표 매도가 (초록 점선)
    t_sell = _to_float(target_sell_price)
    if t_sell is not None:
        fig.add_hline(
            y=t_sell,
            line_dash="dash",
            line_color="#10B981",
            line_width=1.8,
            annotation_text=f"목표 매도가: {fmt_price(t_sell, market)}",
            annotation_position="top right",
            annotation_font=dict(color="#34D399", size=11),
            row=1,
            col=1,
        )

    # 4) 손절가 (빨간 점선)
    t_stop = _to_float(stop_loss_price)
    if t_stop is not None:
        fig.add_hline(
            y=t_stop,
            line_dash="dash",
            line_color="#EF4444",
            line_width=1.8,
            annotation_text=f"손절가: {fmt_price(t_stop, market)}",
            annotation_position="bottom right",
            annotation_font=dict(color="#F87171", size=11),
            row=1,
            col=1,
        )

    # 5) 매물대(Volume Profile) + 최대 매물대(POC)
    if vp["available"] and vp["poc_price"] is not None:
        poc_price = vp["poc_price"]
        poc_idx = vp["poc_idx"]
        fig.add_hline(
            y=poc_price,
            line_dash="dot",
            line_color="#FB923C",
            line_width=1.5,
            annotation_text=f"최대 매물대(POC): {fmt_price(poc_price, market)}",
            annotation_position="top left",
            annotation_font=dict(color="#FDBA74", size=11),
            row=1,
            col=1,
        )

        bar_colors = [
            "rgba(251, 146, 60, 0.85)" if i == poc_idx else "rgba(148, 163, 184, 0.30)"
            for i in range(len(vp["bin_centers"]))
        ]
        hover_labels = [
            f"{fmt_price(lo, market)} ~ {fmt_price(hi, market)}"
            for lo, hi in zip(vp["bin_lows"], vp["bin_highs"])
        ]
        fig.add_trace(
            go.Bar(
                x=vp["bin_volumes"],
                y=vp["bin_centers"],
                orientation="h",
                name="매물대",
                marker_color=bar_colors,
                customdata=hover_labels,
                hovertemplate="가격대: %{customdata}<br>거래량 합계: %{x:,.0f}<extra>매물대</extra>",
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    # 6) 하단 거래량 막대 차트
    vol_colors = [
        "rgba(16, 185, 129, 0.55)" if c >= o else "rgba(239, 68, 68, 0.55)"
        for o, c in zip(display_df["Open"], display_df["Close"])
    ]
    fig.add_trace(
        go.Bar(
            x=display_df.index,
            y=display_df["Volume"],
            name="거래량",
            marker_color=vol_colors,
        ),
        row=2,
        col=1,
    )

    price_tickformat = ",.0f" if market == "KR" else ",.2f"
    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=f"{symbol_info.get('name', '')} ({symbol_info.get('ticker', '')}) — {timeframe_label}",
            font=dict(size=15, color="#F8FAFC"),
            x=0.01,
        ),
        height=600,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Pretendard Variable, Inter, Noto Sans KR, sans-serif", color="#CBD5E1", size=12),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#1E293B",
            bordercolor="#475569",
            font=dict(color="#F8FAFC", size=12),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(15,23,42,0.55)",
        ),
        margin=dict(l=20, r=20, t=55, b=20),
    )
    fig.update_yaxes(
        title_text=f"가격 ({currency_unit})",
        tickformat=price_tickformat,
        showgrid=True,
        gridcolor="#334155",
        zerolinecolor="#334155",
        row=1,
        col=1,
    )
    fig.update_yaxes(showticklabels=False, showgrid=False, row=1, col=2)
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, title_text="", row=1, col=2)
    fig.update_yaxes(
        title_text="거래량",
        tickformat=",.0f",
        showgrid=True,
        gridcolor="#334155",
        zerolinecolor="#334155",
        row=2,
        col=1,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#334155", linecolor="#334155", row=1, col=1)
    fig.update_xaxes(showgrid=True, gridcolor="#334155", linecolor="#334155", row=2, col=1)

    return fig, vp


# ---------------------------------------------------------------------------
# 상세 근거 표 (접이식 내부용)
# ---------------------------------------------------------------------------

def build_raw_evidence_table(analysis: dict[str, Any]) -> pd.DataFrame:
    sym = analysis.get("symbol") or {}
    ind = analysis.get("indicators") or {}
    inv = analysis.get("investor_trading") or {}
    fin = analysis.get("dart_financials") or {}
    market = sym.get("market", "KR")

    if market == "KR" and inv.get("available"):
        f_n = _to_float(inv.get("foreign"))
        i_n = _to_float(inv.get("institutional"))
        r_n = _to_float(inv.get("retail"))
        smart_s = fmt_eok((f_n or 0.0) + (i_n or 0.0), signed=True) if (f_n is not None and i_n is not None) else "조회 불가"
        supply_detail = f"외인 {fmt_eok(f_n, signed=True)} / 기관 {fmt_eok(i_n, signed=True)} / 개인 {fmt_eok(r_n, signed=True)}"
    elif market != "KR":
        smart_s = "해당 없음"
        supply_detail = "미국 종목은 투자자별 수급 미지원 (점수 정규화 제외)"
    else:
        smart_s = "조회 불가"
        supply_detail = str(inv.get("note") or "조회 실패")

    if market == "KR" and fin.get("available"):
        op_s = fmt_eok(fin.get("operating_income"))
        debt_s = fmt_percent(fin.get("debt_ratio"), 2)
        fin_detail = f"{fin.get('bsns_year', '')}년 {fin.get('reprt_name', '')} [{fin.get('fs_div', '')}]"
    elif market != "KR":
        op_s = "해당 없음"
        debt_s = "해당 없음"
        fin_detail = "미국 종목은 OpenDART 미지원 (점수 정규화 제외)"
    else:
        op_s = "조회 불가"
        debt_s = "조회 불가"
        fin_detail = str(fin.get("note") or "조회 실패")

    rr_val = _to_float(ind.get("rr_ratio"))
    rr_str = f"1 : {rr_val:.2f}" if rr_val is not None else "산출 불가"

    rs_bench = ind.get("rs_benchmark") or "시장"
    rs_ex20 = _to_float(ind.get("rs_excess_20d"))
    rs_ex60 = _to_float(ind.get("rs_excess_60d"))
    rs_val_str = f"20일 {fmt_percent(rs_ex20, 1, signed=True)} / 60일 {fmt_percent(rs_ex60, 1, signed=True)}"
    rs_detail = (
        f"판정: {ind.get('rs_status') or '조회 불가'} "
        f"(종목 20일 {fmt_percent(ind.get('rs_stock_20d'), 1, signed=True)} vs {rs_bench} {fmt_percent(ind.get('rs_bench_20d'), 1, signed=True)})"
    )

    div_status = ind.get("rsi_bear_div_label") or "정상 (다이버전스 없음)"
    div_detail = ind.get("rsi_div_detail") or "최근 30거래일 고점 비교"
    rev_status = ind.get("key_reversal_label") or "정상 (고점 대량 음봉 없음)"
    rev_detail = f"발생일: {ind.get('key_reversal_date')}" if ind.get("key_reversal_date") else "최근 3거래일 기준"

    tv_str = str(ind.get("trading_value_str") or "조회 불가")
    tv_ratio = _to_float(ind.get("trading_value_ratio_pct"))
    tv_detail = f"20일 평균 거래대금 대비 {tv_ratio:,.1f}%" if tv_ratio is not None else "20일 평균 대비 조회 불가"

    rsi2_val = _to_float(ind.get("rsi_2"))
    ma200_val = _to_float(ind.get("ma200"))
    rsi2_detail = (
        f"MA200 {fmt_price(ma200_val, market)} · "
        + (ind.get("rsi2_dip_label") or "단기 급락 신호 없음 (200일선 위 & RSI(2)<5 조건)")
    )

    candle_tags = [
        t
        for t in (ind.get("hammer_label"), ind.get("marubozu_label"), ind.get("shooting_star_label"))
        if t
    ]
    candle_str = " / ".join(candle_tags) if candle_tags else "특이 반전·강세 캔들 없음"
    gap_str = str(ind.get("gap_signal") or "보통")
    kulla_str = ind.get("kullamagi_label") or "미충족"
    atr_val = _to_float(ind.get("atr_14"))
    atr_pct = _to_float(ind.get("atr_14_pct"))
    atr_mult = _to_float(ind.get("atr_risk_mult"))
    atr_str = f"{fmt_price(atr_val, market)} ({fmt_percent(atr_pct, 2)})" if atr_val is not None else "조회 불가"
    atr_detail = (
        f"손절폭/ATR 배수 {atr_mult:.2f}배" + (" (⚠️ 2.5배 이상 과다)" if ind.get("is_risk_too_wide") else " (적정 범위)")
        if atr_mult is not None
        else "ATR 대비 손절폭 비교 불가"
    )
    ma10_exit_val = _to_float(ind.get("ma10_exit_price"))

    rows = [
        {
            "항목": f"시장 대비 상대강도 RS ({rs_bench})",
            "수치": rs_val_str,
            "쉬운 뜻": "시장 지수보다 주가가 얼마나 더 강한지(+5%↑ 주도주)",
            "세부 참고": rs_detail,
        },
        {
            "항목": "거래대금 (당일 / 20일 평균 대비)",
            "수치": tv_str,
            "쉬운 뜻": "하루 동안 실제로 몰린 자금 규모",
            "세부 참고": tv_detail,
        },
        {
            "항목": "캔들 패턴 / 갭 강도",
            "수치": f"{candle_str} | 갭: {gap_str}",
            "쉬운 뜻": "저점 반전(망치형)·고점 경고(유성형)·강한 매수세 캔들",
            "세부 참고": f"쿨라매기 10·20일선 서핑: {kulla_str}",
        },
        {
            "항목": "ATR(14) 변동성 / 10일선 청산가",
            "수치": f"ATR {atr_str} / 10일선 {fmt_price(ma10_exit_val, market)}",
            "쉬운 뜻": "하루 평균 흔들림 폭과 추세 이탈 청산 기준선",
            "세부 참고": atr_detail,
        },
        {
            "항목": "RSI(2) / 200일선 단기 급락",
            "수치": fmt_number(rsi2_val, 2),
            "쉬운 뜻": "상승장(200일선 위) 속 일시적 과매도 반등 기회",
            "세부 참고": rsi2_detail,
        },
        {
            "항목": "RSI 하락 다이버전스 / 일중 전환",
            "수치": f"{div_status} | {rev_status}",
            "쉬운 뜻": "고점에서 힘이 빠지거나 대량 매도가 나온 경고 신호",
            "세부 참고": f"{div_detail} · {rev_detail}",
        },
        {
            "항목": "RSI(14)",
            "수치": fmt_number(ind.get("rsi_14"), 2),
            "쉬운 뜻": "최근 14일 매수·매도 과열 정도 (30↓ 침체 / 70↑ 과열)",
            "세부 참고": "30 이하 과매도 / 70 이상 과매수",
        },
        {
            "항목": "MACD 히스토그램",
            "수치": fmt_number(ind.get("macd_hist"), 4, signed=True),
            "쉬운 뜻": "단기·장기 추세의 가속 방향 (+ 상승 / - 하락)",
            "세부 참고": f"MACD {fmt_number(ind.get('macd'), 4)} / Signal {fmt_number(ind.get('macd_signal'), 4)}",
        },
        {
            "항목": "최근 20일 외인+기관 순매수",
            "수치": smart_s,
            "쉬운 뜻": "큰손(외국인·기관)의 최근 한 달 순유입 자금",
            "세부 참고": supply_detail,
        },
        {
            "항목": "영업이익 / 부채비율 (OpenDART)",
            "수치": f"{op_s} / {debt_s}",
            "쉬운 뜻": "기업의 실제 돈 버는 힘(흑자)과 재무 안전성(200%↓)",
            "세부 참고": fin_detail,
        },
        {
            "항목": "이평선 배열 / 수렴도(%)",
            "수치": f"{ind.get('ma_alignment') or '판별 불가'} / {fmt_percent(ind.get('ma_convergence_pct'), 2)}",
            "쉬운 뜻": "정배열 여부 및 이평선이 뭉친 정도(10%↓ 에너지 응축)",
            "세부 참고": f"정배열 초입: {'예' if ind.get('is_early_golden') else '아니오'} · 20일 평균 대비 거래량 {fmt_percent(ind.get('vol_ma20_ratio_pct'), 1)}",
        },
        {
            "항목": "최근 20일 파동 리듬",
            "수치": str(ind.get("rhythm_20_text") or "조회 불가"),
            "쉬운 뜻": "최근 한 달간 오른 날과 내린 날의 비율",
            "세부 참고": f"상승 비율 {fmt_percent(ind.get('up_ratio_20_pct'), 1)}",
        },
        {
            "항목": "손익비 (Risk / Reward)",
            "수치": rr_str,
            "쉬운 뜻": "손절 위험 1 대비 기대 수익 배수 (1:1.5 이상 매력)",
            "세부 참고": f"{ind.get('rr_judgment') or '-'} (기대수익 {fmt_percent(ind.get('reward_pct'), 1, signed=True)} / 리스크 -{fmt_percent(ind.get('risk_pct'), 1)})",
        },
        {
            "항목": "52주 MDD / 고점 대비 낙폭",
            "수치": f"{fmt_percent(ind.get('mdd_52w'), 2)} / {fmt_percent(ind.get('drawdown_from_52w_high'), 2, signed=True)}",
            "쉬운 뜻": "최근 1년 최대 하락 폭과 현재 고점 대비 떨어진 비율",
            "세부 참고": f"52주 최고가 {fmt_price(ind.get('high_52w'), market)} · 장기선 기울기(75/120일): {ind.get('ma75_slope') or '-'}/{ind.get('ma120_slope') or '-'}",
        },
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# UI 렌더링: 시장 신호등 / 탭 1 (초보자 한눈에 보기) / 탭 2 (일괄 스크리닝)
# ---------------------------------------------------------------------------

def render_market_overview_banner() -> None:
    """최상단 코스피·코스닥·나스닥·필라델피아 반도체 시장 방향성 4개 미니 카드(.ss-card) 배너."""
    overview_list = load_market_overview()
    cols = st.columns(max(len(overview_list), 4))

    for col, item in zip(cols, overview_list):
        name = html.escape(str(item.get("name") or "-"))
        curr_price = _to_float(item.get("curr_price"))
        ma10 = _to_float(item.get("ma10"))
        diff_pct = _to_float(item.get("diff_pct"))
        is_bullish = item.get("is_bullish")

        if curr_price is None or ma10 is None or diff_pct is None or is_bullish is None:
            badge_html = '<span class="ss-badge ss-badge-slate">⚪ 조회 불가</span>'
            price_text = "-"
            diff_html = '<span class="ss-market-diff ss-diff-flat ss-num">월봉 10MA -</span>'
            tip_text = "시장 지수 데이터를 불러오지 못했습니다."
        elif is_bullish:
            badge_html = '<span class="ss-badge ss-badge-green">🟢 상승 지지</span>'
            price_text = f"{curr_price:,.2f}"
            diff_html = f'<span class="ss-market-diff ss-diff-up ss-num">10MA {diff_pct:+.2f}%</span>'
            tip_text = f"월봉 10이평선({ma10:,.2f}) 위 상승 추세 지지 중"
        else:
            badge_html = '<span class="ss-badge ss-badge-red">🔴 하락 이탈</span>'
            price_text = f"{curr_price:,.2f}"
            diff_html = f'<span class="ss-market-diff ss-diff-down ss-num">10MA {diff_pct:+.2f}%</span>'
            tip_text = f"월봉 10이평선({ma10:,.2f}) 아래 하락 구간 — 리스크 관리 필요"

        card_html = (
            f'<div class="ss-card ss-market-card" title="{html.escape(tip_text)}">'
            f'<div class="ss-market-top">'
            f'<span class="ss-market-name">{name}</span>'
            f'{badge_html}'
            f'</div>'
            f'<div class="ss-market-bottom">'
            f'<span class="ss-market-price ss-num">{price_text}</span>'
            f'{diff_html}'
            f'</div>'
            f'</div>'
        )
        with col:
            st.markdown(card_html, unsafe_allow_html=True)

    st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 쿨라매기 1% 리스크 포지션 사이징 계산기
# ---------------------------------------------------------------------------

def calculate_position_sizing(
    total_capital_krw: float,
    risk_pct: float,
    ref_buy_price: Any,
    stop_loss_price: Any,
    market: str,
    fx_rate: float = 1400.0,
    max_weight_ratio: float = 0.30,
) -> dict[str, Any]:
    """
    손절 시 계좌 전체의 허용 리스크(%)만 잃도록 권장 매수 수량(주)을 계산하고,
    한 종목 최대 비중 30% 상한(쿨라매기 안전장치)을 적용합니다.
    미국(달러) 종목은 원화 총 투자금을 환율(fx_rate)로 나눈 달러 기준으로 계산합니다.
    """
    cap_krw = _to_float(total_capital_krw)
    r_pct = _to_float(risk_pct)
    buy_px = _to_float(ref_buy_price)
    stop_px = _to_float(stop_loss_price)
    fx = _to_float(fx_rate)

    invalid_base: dict[str, Any] = {
        "valid": False,
        "qty": 0,
        "raw_qty_by_risk": 0,
        "max_qty_by_weight": 0,
        "weight_cap_applied": False,
        "max_loss_krw": 0.0,
        "max_loss_ccy": 0.0,
        "risk_per_share": None,
        "invest_amount_ccy": 0.0,
        "invest_amount_krw": 0.0,
        "account_weight_pct": 0.0,
        "actual_loss_krw": 0.0,
        "actual_risk_pct": 0.0,
        "market": market,
        "fx_rate": fx or 1400.0,
        "reason": "기준 매수가가 손절가보다 높지 않거나 가격이 유효하지 않아 수량을 계산할 수 없습니다 (0주).",
    }

    if cap_krw is None or cap_krw <= 0 or r_pct is None or r_pct <= 0:
        invalid_base["reason"] = "총 투자금과 허용 리스크(%)는 0보다 커야 합니다."
        return invalid_base
    if buy_px is None or stop_px is None or buy_px <= 0 or stop_px <= 0 or buy_px <= stop_px:
        return invalid_base
    if market != "KR" and (fx is None or fx <= 0):
        invalid_base["reason"] = "참고 환율(원/달러)은 0보다 커야 합니다."
        return invalid_base

    use_fx = 1.0 if market == "KR" else float(fx)
    cap_ccy = cap_krw / use_fx
    max_loss_krw = cap_krw * (r_pct / 100.0)
    max_loss_ccy = cap_ccy * (r_pct / 100.0)
    risk_per_share = buy_px - stop_px

    raw_qty_by_risk = int(max_loss_ccy // risk_per_share)
    max_qty_by_weight = int((cap_ccy * max_weight_ratio) // buy_px)
    final_qty = max(0, min(raw_qty_by_risk, max_qty_by_weight))
    weight_cap_applied = bool(raw_qty_by_risk > max_qty_by_weight)

    invest_amount_ccy = final_qty * buy_px
    invest_amount_krw = invest_amount_ccy * use_fx
    account_weight_pct = round((invest_amount_krw / cap_krw) * 100.0, 1)

    actual_loss_ccy = final_qty * risk_per_share
    actual_loss_krw = actual_loss_ccy * use_fx
    actual_risk_pct = round((actual_loss_krw / cap_krw) * 100.0, 2)

    return {
        "valid": True,
        "qty": final_qty,
        "raw_qty_by_risk": raw_qty_by_risk,
        "max_qty_by_weight": max_qty_by_weight,
        "weight_cap_applied": weight_cap_applied,
        "max_loss_krw": round(max_loss_krw),
        "max_loss_ccy": round(max_loss_ccy, 2),
        "risk_per_share": round(risk_per_share, 2),
        "invest_amount_ccy": round(invest_amount_ccy, 2),
        "invest_amount_krw": round(invest_amount_krw),
        "account_weight_pct": account_weight_pct,
        "actual_loss_krw": round(actual_loss_krw),
        "actual_risk_pct": actual_risk_pct,
        "market": market,
        "fx_rate": use_fx,
        "reason": None,
    }


def render_single_stock_tab(
    target_query: str,
    timeframe_option: str,
    total_capital_krw: float = 10_000_000.0,
    risk_pct: float = 1.0,
    fx_rate: float = 1400.0,
) -> None:
    """탭 1: 초보자 한눈에 보기 화면 + 접이식 상세 근거."""
    try:
        with st.spinner(f"'{target_query}' 데이터를 분석하는 중입니다..."):
            analysis, price_df = load_stock_bundle(target_query)
    except Exception as exc:
        st.error(f"'{target_query}' 분석 중 오류가 발생했습니다: {exc}")
        return

    sym = analysis.get("symbol") or {}
    ind = analysis.get("indicators") or {}
    prob = analysis.get("probability") or calculate_buy_probability(analysis)
    market = sym.get("market", "KR")

    name = str(sym.get("name") or target_query)
    ticker = str(sym.get("ticker") or "-")
    curr_price = _to_float(ind.get("current_price"))
    buy_prob = _to_float(prob.get("buy_prob")) or 0.0
    action_label = str(prob.get("action_label") or "판정 불가")
    action_level = str(prob.get("action_level") or "warning")

    # ------------------------------------------------------------------
    # 1) 종합 확률 히어로 카드 (.ss-card + 커스텀 슬림 프로그레스 바 + 인라인 알약 배지)
    # ------------------------------------------------------------------
    if buy_prob >= 75.0:
        prob_tone = "green"
    elif buy_prob >= 55.0:
        prob_tone = "amber"
    elif buy_prob >= 40.0:
        prob_tone = "slate"
    else:
        prob_tone = "red"

    dd_52w = _to_float(ind.get("drawdown_from_52w_high"))
    mdd_52w = _to_float(ind.get("mdd_52w"))
    if dd_52w is not None:
        mdd_text = f"52주 고점 대비 {dd_52w:+.1f}%"
    elif mdd_52w is not None:
        mdd_text = f"52주 MDD {mdd_52w:.1f}%"
    else:
        mdd_text = "52주 고점 대비 조회 불가"

    # 특이 신호 알약 배지 (.ss-badge) 수집 — 켜진 신호만 한 줄에 깔끔하게 정렬
    signal_pills: list[tuple[str, str, str]] = []
    if prob.get("is_early_turn_ready"):
        signal_pills.append(
            ("blue", "🌱 초기 반등 신호 포착", "5일선 상회·RSI(14) 30~45 반등 또는 저점 망치형 돌파가 확인되었습니다. 1차 조기 전환가에서 비중 30% 분할 진입을 검토하세요.")
        )
    if prob.get("is_rs_strong") or ind.get("is_rs_strong"):
        signal_pills.append(
            ("green", "🏆 시장 대비 강한 주도주", "최근 20거래일 시장 지수 대비 +5% 이상 초과 성과를 기록 중입니다.")
        )
    if prob.get("is_kullamagi_setup") or ind.get("is_kullamagi_setup"):
        signal_pills.append(
            ("green", "🌊 10·20일선 서핑 (돌파 준비)", "강한 상승 후 변동성이 축소되며 10·20일선 위에서 에너지를 응축 중입니다.")
        )
    if prob.get("is_rsi2_dip") or ind.get("is_rsi2_dip"):
        signal_pills.append(
            ("blue", "⚡ RSI(2)<5 단기 급락 기회", "200일선 위 상승 추세 중 단기 급락입니다. 5일선 회복 시 청산, 10거래일 내 미회복 시 정리하세요.")
        )
    if prob.get("is_hammer_confirmed") or ind.get("is_hammer_confirmed"):
        signal_pills.append(
            ("blue", "🔨 저점 망치형 고가 돌파", "저점 반전 캔들(망치형)의 고가를 위로 돌파해 반등 신뢰도가 높습니다.")
        )
    if prob.get("is_rsi_bear_div") or ind.get("is_rsi_bear_div"):
        signal_pills.append(
            ("amber", "⚠️ 고점 힘 빠짐 (하락 다이버전스)", "주가는 높지만 RSI 상승 에너지가 약화되고 있어 추격 매수에 주의하세요.")
        )
    if prob.get("is_shooting_star_warn") or ind.get("is_shooting_star_warn"):
        signal_pills.append(
            ("amber", "🌠 고점 유성형 윗꼬리 경고", "최근 20일 고점 부근에서 긴 윗꼬리가 발생했습니다. 추격 매수를 주의하세요.")
        )
    if prob.get("is_risk_too_wide") or ind.get("is_risk_too_wide"):
        signal_pills.append(
            ("amber", "⚠️ 변동성 대비 손절폭 과다", "평소 일평균 변동폭(ATR) 대비 손절 거리가 멉니다. 비중을 줄여 대응하세요.")
        )
    if prob.get("is_key_reversal") or ind.get("is_key_reversal"):
        signal_pills.append(
            ("red", "🚨 고점 대량거래 음봉 (1차 매도 경고)", "고점에서 대량 거래 장대음봉이 발생했습니다. 1차 익절 또는 비중 축소를 검토하세요.")
        )

    pills_html = ""
    if signal_pills:
        pills_inner = "".join(
            f'<span class="ss-badge ss-badge-{tone}" title="{html.escape(tip)}">{html.escape(label)}</span>'
            for tone, label, tip in signal_pills
        )
        pills_html = f'<div class="ss-badge-row">{pills_inner}</div>'

    clamped_prob = max(0.0, min(100.0, buy_prob))
    hero_html = (
        f'<div class="ss-card ss-hero-card">'
        f'<div class="ss-hero-head">'
        f'<div>'
        f'<div class="ss-hero-title">{html.escape(name)}</div>'
        f'<div class="ss-hero-meta">{html.escape(ticker)} · {html.escape(str(sym.get("sub_market", market)))} · 기준일 {html.escape(str(ind.get("as_of_date", "-")))}</div>'
        f'</div>'
        f'<div class="ss-hero-price-box">'
        f'<div class="ss-hero-price ss-num">{html.escape(fmt_price(curr_price, market))}</div>'
        f'<div class="ss-hero-mdd ss-num">{html.escape(mdd_text)}</div>'
        f'</div>'
        f'</div>'
        f'<div class="ss-prob-row">'
        f'<div class="ss-prob-left">'
        f'<span class="ss-prob-label">종합 매수 적합 확률</span>'
        f'<span class="ss-prob-value ss-prob-{prob_tone} ss-num">{buy_prob:.1f}%</span>'
        f'</div>'
        f'<span class="ss-badge ss-badge-{prob_tone}">{html.escape(action_label)}</span>'
        f'</div>'
        f'<div class="ss-progress-track">'
        f'<div class="ss-progress-fill ss-fill-{prob_tone}" style="width: {clamped_prob:.1f}%;"></div>'
        f'</div>'
        f'{pills_html}'
        f'</div>'
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # 2) 핵심 가격 3종 카드 (매수 기준 / 목표 매도가 / 손절가 — 커스텀 카드 + 툴팁)
    # ------------------------------------------------------------------
    p_col1, p_col2, p_col3 = st.columns(3)

    buy_px = _to_float(prob.get("buy_price"))
    early_px = _to_float(prob.get("early_buy_price")) or buy_px
    final_px = _to_float(prob.get("final_trend_price"))
    target_px = _to_float(prob.get("target_sell_price"))
    stop_px = _to_float(prob.get("stop_loss_price"))
    gain_pct = _to_float(prob.get("target_gain_pct"))
    loss_pct = _to_float(prob.get("stop_loss_pct"))
    is_wait = bool(prob.get("is_downtrend_wait"))

    if is_wait:
        buy_metric_label = "⏳ 1차 조기 매수 전환가"
        display_buy_px = early_px
        buy_subline = f"(최종 추세 확인가: {fmt_price(final_px, market)} / 비중 30% 분할 권장)"
        buy_tooltip = (
            "하락 추세에서 월봉 10이평선보다 빠르게 초기 반등을 잡는 1차 전환가"
            "(일봉 20일선·최근 10일 고점·전일 망치형 고가 중 현재가 위 최단 가격)입니다."
        )
        buy_delta_text = f"현재가 {fmt_price(curr_price, market)} · {prob.get('early_buy_basis') or '조기 돌파 기준'}"
    else:
        buy_metric_label = str(prob.get("buy_label") or analysis.get("buy_label") or "🛒 권장 매수 기준가")
        display_buy_px = buy_px
        buy_subline = ""
        buy_tooltip = "월봉 10이평선 지지 및 5일선 눌림목 재돌파를 반영한 권장 매수 기준가입니다."
        buy_delta_text = f"현재가 {fmt_price(curr_price, market)}"

    buy_note = str(prob.get("buy_condition_note") or analysis.get("buy_condition_note") or "")
    buy_accent = "ss-accent-amber" if is_wait else "ss-accent-blue"

    target_tooltip = "최근 60·120일 전고점과 위쪽 최대 매물대(POC) 저항 기준 1차 절반 익절 목표가입니다 (조기 전환가 대비 최소 +10~15% 이상 확보)."
    target_delta_text = (
        f"기대 수익 {fmt_percent(gain_pct, 1, signed=True)}" if gain_pct is not None else "목표가 산출 불가"
    )
    target_delta_cls = "ss-diff-up" if (gain_pct is not None and gain_pct > 0) else "ss-diff-flat"
    target_note = f"기준: {prob.get('target_sell_basis') or '저항선'} 도달 시 절반 수익 실현"

    stop_tooltip = "직전 15거래일 저점 추적 손절매와 하드 스탑 -10% 상한 보호가 적용된 위험 관리 가격입니다."
    stop_delta_text = (
        f"최대 감수 리스크 -{fmt_percent(loss_pct, 1)}" if loss_pct is not None else "손절가 산출 불가"
    )
    stop_delta_cls = "ss-diff-down" if (loss_pct is not None and loss_pct > 0) else "ss-diff-flat"
    stop_note = f"기준: {prob.get('stop_loss_basis') or '이탈 시 대응'}"
    if prob.get("is_hard_stop_applied"):
        stop_note += " (최대 -10% 보호 적용)"

    def _price_card_html(
        label: str,
        tooltip: str,
        price_str: str,
        delta_str: str,
        delta_cls: str,
        note_str: str,
        accent_cls: str,
        subline_str: str = "",
    ) -> str:
        subline_html = (
            f'<div class="ss-price-subline ss-num">{html.escape(subline_str)}</div>'
            if subline_str
            else ""
        )
        return (
            f'<div class="ss-card ss-price-card {accent_cls}">'
            f'<div>'
            f'<div class="ss-price-label-row">'
            f'<span class="ss-price-label">{html.escape(label)}</span>'
            f'<span class="ss-tip" title="{html.escape(tooltip)}">ⓘ</span>'
            f'</div>'
            f'<div class="ss-price-value ss-num">{html.escape(price_str)}</div>'
            f'{subline_html}'
            f'<div class="ss-price-delta {delta_cls} ss-num">{html.escape(delta_str)}</div>'
            f'</div>'
            f'<div class="ss-price-note">{html.escape(note_str)}</div>'
            f'</div>'
        )

    with p_col1:
        st.markdown(
            _price_card_html(
                buy_metric_label,
                buy_tooltip,
                fmt_price(display_buy_px, market),
                buy_delta_text,
                "ss-diff-flat",
                buy_note,
                buy_accent,
                subline_str=buy_subline,
            ),
            unsafe_allow_html=True,
        )

    with p_col2:
        st.markdown(
            _price_card_html(
                "💰 1차 목표 매도가 (절반 익절)",
                target_tooltip,
                fmt_price(target_px, market),
                target_delta_text,
                target_delta_cls,
                target_note,
                "ss-accent-green",
            ),
            unsafe_allow_html=True,
        )

    with p_col3:
        st.markdown(
            _price_card_html(
                "🛡️ 손절 / 위험관리 가격",
                stop_tooltip,
                fmt_price(stop_px, market),
                stop_delta_text,
                stop_delta_cls,
                stop_note,
                "ss-accent-red",
            ),
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------
    # 3) 쉬운 말로 요약한 핵심 행동 가이드 (2~3줄 카드)
    # ------------------------------------------------------------------
    easy_guide_escaped = html.escape(str(prob.get("easy_guide") or "")).replace("\n", "<br>")
    easy_guide_html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", easy_guide_escaped)
    exit_guide_raw = str(prob.get("exit_guide") or "").strip()
    exit_guide_html = (
        f'<div class="ss-guide-exit">📌 <strong>청산 원칙:</strong> {html.escape(exit_guide_raw)}</div>'
        if exit_guide_raw
        else ""
    )
    guide_card_html = (
        f'<div class="ss-card-muted">'
        f'<div class="ss-guide-title">💬 한눈에 보는 행동 가이드</div>'
        f'<div class="ss-guide-body">{easy_guide_html}</div>'
        f'{exit_guide_html}'
        f'</div>'
    )
    st.markdown(guide_card_html, unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # 3-1) 접이식 적정 수량 계산기 (기본 접힘 -> 초보자 화면 단순성 100% 유지)
    # ------------------------------------------------------------------
    with st.expander("🧮 얼마만큼 사야 할까? (1% 리스크 적정 수량 계산기)", expanded=False):
        ps = calculate_position_sizing(
            total_capital_krw=total_capital_krw,
            risk_pct=risk_pct,
            ref_buy_price=prob.get("ref_buy_price") or buy_px,
            stop_loss_price=stop_px,
            market=market,
            fx_rate=fx_rate,
            max_weight_ratio=0.30,
        )
        if not ps["valid"]:
            st.warning(str(ps["reason"]))
        else:
            q1, q2, q3, q4 = st.columns(4)
            with q1:
                loss_delta = (
                    f"약 ${ps['max_loss_ccy']:,.2f} (환율 {fx_rate:,.0f}원)"
                    if market != "KR"
                    else f"총 투자금 {total_capital_krw:,.0f}원의 {risk_pct:g}%"
                )
                st.metric(
                    label="1회 최대 손실금",
                    value=f"{ps['max_loss_krw']:,.0f}원",
                    delta=loss_delta,
                    delta_color="off",
                )
            with q2:
                st.metric(
                    label="최종 권장 매수 수량",
                    value=f"{ps['qty']:,}주",
                    delta=f"1주당 위험 {fmt_price(ps['risk_per_share'], market)}",
                    delta_color="off",
                )
            with q3:
                inv_val = (
                    f"{ps['invest_amount_krw']:,.0f}원"
                    if market == "KR"
                    else f"${ps['invest_amount_ccy']:,.2f}"
                )
                inv_delta = (
                    f"계좌 비중 {ps['account_weight_pct']:.1f}%"
                    if market == "KR"
                    else f"약 {ps['invest_amount_krw']:,.0f}원 / 비중 {ps['account_weight_pct']:.1f}%"
                )
                st.metric(
                    label="총 매수 필요 금액 / 비중",
                    value=inv_val,
                    delta=inv_delta,
                    delta_color="off",
                )
            with q4:
                cap_val = "안전장치(30% 한도) 적용됨" if ps["weight_cap_applied"] else "정상 범위 (30% 이내)"
                st.metric(
                    label="비중 30% 상한 안전장치",
                    value=cap_val,
                    delta=f"30% 상한 {ps['max_qty_by_weight']:,}주 · 리스크 계산 {ps['raw_qty_by_risk']:,}주",
                    delta_color="off",
                )

            if ps["qty"] == 0:
                st.info(
                    f"1주당 손절 위험금({fmt_price(ps['risk_per_share'], market)})이 1회 최대 허용 손실금"
                    f"({ps['max_loss_krw']:,.0f}원)보다 크거나 30% 비중 한도 미만이어서 **0주**로 산출되었습니다. "
                    "좌측 사이드바 `⚙️ 내 투자금 설정`에서 총 투자금이나 허용 리스크(%)를 조정해 보세요."
                )

            st.caption(
                f"이 수량대로 매수하고 **{fmt_price(stop_px, market)}**에서 손절하면, "
                f"잃는 돈은 총 투자금의 약 **{risk_pct:g}%** "
                f"(실제 예상 손실 {ps['actual_loss_krw']:,.0f}원, {ps['actual_risk_pct']:.2f}%)로 제한됩니다."
            )
            if market != "KR":
                st.caption(f"(적용 환율: 1달러 = {fx_rate:,.1f}원)")

    # ------------------------------------------------------------------
    # 4) 인터랙티브 차트 (Plotly 캔들 + 10이평선 + 매수/돌파 확인가 + 목표가 + 손절가 + 매물대 POC)
    # ------------------------------------------------------------------
    st.subheader(f"📈 핵심 가격 차트 ({timeframe_option})")
    fig, vp = build_clean_plotly_chart(
        price_df,
        timeframe_option,
        sym,
        buy_price=buy_px,
        is_downtrend_wait=bool(prob.get("is_downtrend_wait")),
        target_sell_price=target_px,
        stop_loss_price=stop_px,
        early_buy_price=early_px,
        final_trend_price=final_px,
    )
    st.plotly_chart(fig, width="stretch")

    if vp.get("available") and vp.get("poc_price") is not None:
        st.caption(
            f"💡 오른쪽 가로 막대는 거래가 가장 많이 몰린 가격대(매물대)입니다. "
            f"현재가 위쪽은 저항, 아래쪽은 지지 역할을 합니다. (최대 매물대 POC: {fmt_price(vp['poc_price'], market)})"
        )

    # ------------------------------------------------------------------
    # 5) 상세 근거 보기 (기본 접힘)
    # ------------------------------------------------------------------
    with st.expander("🔎 왜 이런 결과가 나왔나요? (4대 분석 방법론 상세 근거 보기)", expanded=False):
        st.caption(
            f"가용 점수 **{prob.get('total_earned', 0):.1f} / {prob.get('total_available', 0):.1f}점**을 "
            f"100점 만점으로 정규화해 **{buy_prob:.1f}%**를 산출했습니다."
        )

        # (1) 방법론별 기여 점수 표
        st.markdown("**1. 4대 방법론별 기여 점수**")
        score_rows = []
        for row in prob.get("methodology_scores") or []:
            rate = _to_float(row.get("달성률(%)"))
            score_rows.append(
                {
                    "방법론": row.get("방법론", "-"),
                    "획득 / 가용 만점": f"{row.get('획득 점수', 0):.1f} / {row.get('가용 만점', 0):.1f}점",
                    "달성률(%)": round(rate, 1) if rate is not None else None,
                    "핵심 기준": row.get("비고", ""),
                }
            )
        st.dataframe(
            pd.DataFrame(score_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "방법론": st.column_config.TextColumn("방법론", help="성승현·김태성·라이프닥터·테스타 4대 핵심 영역"),
                "획득 / 가용 만점": st.column_config.TextColumn("획득 / 가용 만점", help="미국 종목 등 미지원 항목은 가용 만점에서 자동 제외"),
                "달성률(%)": st.column_config.ProgressColumn(
                    "달성률(%)",
                    help="각 방법론별 가용 만점 대비 달성률 (0~100%)",
                    min_value=0,
                    max_value=100,
                    format="%.1f%%",
                ),
                "핵심 기준": st.column_config.TextColumn("핵심 기준", help="해당 방법론의 주요 체크 포인트"),
            },
        )

        # (2) 각 기준별 통과(✅) / 미통과(❌) 사유 리스트
        st.markdown("**2. 항목별 통과 / 미통과 사유**")
        for item in prob.get("reasons") or []:
            st.markdown(f"- {item.get('icon', '⚪')} **[{item.get('method', '')}]** {item.get('text', '')}")

        # (3) 원천 데이터 표
        st.markdown("**3. 상세 원천 데이터**")
        raw_df = build_raw_evidence_table(analysis)
        st.dataframe(
            raw_df,
            width="stretch",
            hide_index=True,
            column_config={
                "항목": st.column_config.TextColumn("지표 항목", help="분석에 사용된 핵심 차트·수급·재무 지표"),
                "수치": st.column_config.TextColumn("현재 수치", help="가장 최근 기준일의 측정값"),
                "쉬운 뜻": st.column_config.TextColumn("쉬운 뜻", help="초보자를 위한 지표 의미 요약"),
                "세부 참고": st.column_config.TextColumn("세부 참고", help="판정 근거 및 비교 수치"),
            },
        )


def build_screening_row(analysis: dict[str, Any]) -> dict[str, Any]:
    """관심종목 일괄 스크리닝 표의 1개 행(종합 확률·한 줄 결론 최우선 배치)을 생성합니다."""
    sym = analysis.get("symbol") or {}
    ind = analysis.get("indicators") or {}
    inv = analysis.get("investor_trading") or {}
    fin = analysis.get("dart_financials") or {}
    prob = analysis.get("probability") or calculate_buy_probability(analysis)
    market = sym.get("market", "KR")

    curr_price = _to_float(ind.get("current_price"))
    ma10_m = _to_float(ind.get("ma10_monthly"))
    buy_prob = _to_float(prob.get("buy_prob")) or 0.0
    trend_status = "지지" if (curr_price is not None and ma10_m is not None and curr_price >= ma10_m) else "이탈"

    if market == "KR" and inv.get("available"):
        f_n = _to_float(inv.get("foreign"))
        i_n = _to_float(inv.get("institutional"))
        smart_eok = f"{(f_n + i_n) / 1e8:+,.1f}" if (f_n is not None and i_n is not None) else "조회 불가"
    elif market != "KR":
        smart_eok = "해당 없음"
    else:
        smart_eok = "조회 불가"

    if market == "KR" and fin.get("available"):
        op_n = _to_float(fin.get("operating_income"))
        debt_n = _to_float(fin.get("debt_ratio"))
        op_eok = f"{op_n / 1e8:,.1f}" if op_n is not None else "조회 불가"
        debt_s = f"{debt_n:.1f}%" if debt_n is not None else "조회 불가"
    elif market != "KR":
        op_eok = "해당 없음"
        debt_s = "해당 없음"
    else:
        op_eok = "조회 불가"
        debt_s = "조회 불가"

    buy_px_cell = fmt_price(prob.get("buy_price"), market)
    if prob.get("is_downtrend_wait"):
        buy_px_cell = f"{buy_px_cell} (돌파대기)"

    rs_ex20 = _to_float(ind.get("rs_excess_20d"))
    if rs_ex20 is None:
        rs_20_cell = "조회 불가"
    elif ind.get("is_rs_strong"):
        rs_20_cell = f"🏆 {rs_ex20:+.1f}%"
    else:
        rs_20_cell = f"{rs_ex20:+.1f}%"

    return {
        "종합 확률(%)": round(buy_prob, 1),
        "한 줄 결론": str(prob.get("action_label") or "-"),
        "종목명": str(sym.get("name") or sym.get("query") or "-"),
        "티커": str(sym.get("ticker") or "-"),
        "RS(20일)": rs_20_cell,
        "거래대금": str(ind.get("trading_value_str") or "조회 불가"),
        "현재가": fmt_price(curr_price, market),
        "매수 기준가": buy_px_cell,
        "1차 목표가": fmt_price(prob.get("target_sell_price"), market),
        "손절가": fmt_price(prob.get("stop_loss_price"), market),
        "월봉 10MA": trend_status,
        "RSI(14)": fmt_number(ind.get("rsi_14"), 1),
        "20일 외인+기관(억원)": smart_eok,
        "영업이익(억원)": op_eok,
        "부채비율(%)": debt_s,
        "_buy_prob": buy_prob,
    }


def build_dart_combined_row(pick: dict[str, Any], analysis: dict[str, Any]) -> dict[str, Any]:
    """DART 펀더멘털(종합점수·등급·안전마진·RIM적정가)과 차트 매수 확률/신호를 결합한 1개 행을 생성합니다."""
    base = build_screening_row(analysis)
    total_score = _to_float(pick.get("total_score"))
    mos = _to_float(pick.get("margin_of_safety"))
    rim_px = _to_float(pick.get("rim_price"))

    return {
        "종목명": str(pick.get("corp_name") or base["종목명"]),
        "종목코드": str(pick.get("stock_code") or base["티커"]),
        "GICS 섹터": str(pick.get("sector") or "기타"),
        "DART 종합점수": round(total_score, 1) if total_score is not None else None,
        "DART 등급": str(pick.get("grade") or "-"),
        "RIM 적정가": fmt_price(rim_px, "KR", fallback="산출 불가"),
        "안전마진(%)": fmt_percent(mos, 1, signed=True, fallback="산출 불가"),
        "차트 매수확률(%)": base["종합 확률(%)"],
        "차트 결론/신호": base["한 줄 결론"],
        "현재가": base["현재가"],
        "매수 기준가": base["매수 기준가"],
        "1차 목표가": base["1차 목표가"],
        "손절가": base["손절가"],
        "월봉 10MA": base["월봉 10MA"],
        "RS(20일)": base["RS(20일)"],
        "20일 외인+기관(억원)": base["20일 외인+기관(억원)"],
        "전달일": str(pick.get("updated_at") or "-"),
        "_buy_prob": base["_buy_prob"],
        "_dart_score": total_score if total_score is not None else -1.0,
    }


def _render_dart_picks_section(watchlist_text: str) -> None:
    """관심종목 탭 내부: company-analysis의 passed_stocks.json(DART S/A 우량주) 연동 섹션."""
    with st.container(border=True):
        st.markdown("#### 🧬 DART 펀더멘털 우량주(S/A등급) × 차트 타이밍 연동")
        st.caption(
            "`company-analysis`에서 전달된 `passed_stocks.json` 종목을 불러와 "
            "펀더멘털(종합점수·등급·안전마진)과 차트 매수 확률/신호를 한눈에 점검합니다."
        )

        d_col1, d_col2 = st.columns([1.8, 2.2], vertical_alignment="center")
        with d_col1:
            load_dart_clicked = st.button(
                "📥 DART 우량주(S/A등급) 불러오기",
                type="primary",
                width="stretch",
                key="btn_load_dart_picks",
            )
        with d_col2:
            sync_to_watchlist = st.checkbox(
                "불러올 때 관심종목 목록(watchlist.json)에도 중복 없이 추가",
                value=True,
                key="chk_sync_dart_watchlist",
            )

        if load_dart_clicked:
            picks, msg = load_fundamental_picks()
            if not picks:
                st.info(msg)
                st.session_state["dart_picks_rows"] = []
                st.session_state["dart_picks_errors"] = []
                st.session_state.pop("dart_picks_notice", None)
            else:
                if sync_to_watchlist:
                    current_wl = parse_watchlist_input(watchlist_text)
                    added_names = [str(p.get("corp_name") or p.get("stock_code")).strip() for p in picks]
                    merged_wl = list(dict.fromkeys(current_wl + added_names))
                    save_watchlist(merged_wl)
                    st.session_state.pop("watchlist_input", None)

                rows: list[dict[str, Any]] = []
                errors: list[dict[str, str]] = []
                total = len(picks)
                progress_bar = st.progress(0.0, text=f"DART 우량주 차트 분석 준비 중... (0/{total})")
                with st.status(f"DART 우량주 {total}개 종목의 차트 매수 타이밍을 점검합니다...", expanded=True) as status_box:
                    for idx, pick in enumerate(picks, start=1):
                        code = str(pick.get("stock_code") or "").strip()
                        nm = str(pick.get("corp_name") or code).strip()
                        status_box.update(label=f"[{idx}/{total}] '{nm}' ({code}) 차트·수급 분석 중...")
                        progress_bar.progress((idx - 1) / total, text=f"[{idx}/{total}] '{nm}' 분석 중...")
                        try:
                            analysis, _ = load_stock_bundle(code or nm)
                            rows.append(build_dart_combined_row(pick, analysis))
                            st.write(f"✅ [{idx}/{total}] `{nm}` ({pick.get('grade', '-')}) 완료")
                        except Exception as exc:
                            errors.append({"종목명": nm, "종목코드": code, "오류 내용": str(exc)})
                            st.write(f"⚠️ [{idx}/{total}] `{nm}` 조회 실패: {exc}")
                        progress_bar.progress(idx / total, text=f"[{idx}/{total}] 완료")

                    status_box.update(
                        label=f"DART 우량주 차트 점검 완료: 성공 {len(rows)}건 / 실패 {len(errors)}건",
                        state="complete",
                        expanded=False,
                    )

                st.session_state["dart_picks_rows"] = rows
                st.session_state["dart_picks_errors"] = errors
                st.session_state["dart_picks_notice"] = (
                    f"{msg} (관심종목 목록에도 중복 없이 반영되었습니다.)" if sync_to_watchlist else msg
                )
                if sync_to_watchlist:
                    st.rerun()

        if st.session_state.get("dart_picks_notice"):
            st.success(st.session_state["dart_picks_notice"])

        dart_rows: list[dict[str, Any]] = st.session_state.get("dart_picks_rows") or []
        dart_errors: list[dict[str, str]] = st.session_state.get("dart_picks_errors") or []

        if dart_rows:
            f_d1, f_d2 = st.columns(2)
            with f_d1:
                only_dart_buy = st.checkbox(
                    "차트 매수 관심 종목만 보기 (60% 이상)",
                    value=False,
                    key="chk_dart_only_buy_60",
                )
            with f_d2:
                only_dart_ma10 = st.checkbox(
                    "월봉 10이평선 지지 종목만 보기 (DART)",
                    value=False,
                    key="chk_dart_only_ma10",
                )

            df_dart = pd.DataFrame(dart_rows).sort_values(
                by=["_buy_prob", "_dart_score"],
                ascending=[False, False],
            ).reset_index(drop=True)

            df_dart_filtered = df_dart.copy()
            if only_dart_buy:
                df_dart_filtered = df_dart_filtered[df_dart_filtered["_buy_prob"] >= 60.0]
            if only_dart_ma10:
                df_dart_filtered = df_dart_filtered[df_dart_filtered["월봉 10MA"] == "지지"]

            dart_cols = [
                "종목명",
                "종목코드",
                "GICS 섹터",
                "DART 종합점수",
                "DART 등급",
                "RIM 적정가",
                "안전마진(%)",
                "차트 매수확률(%)",
                "차트 결론/신호",
                "현재가",
                "매수 기준가",
                "1차 목표가",
                "손절가",
                "월봉 10MA",
                "RS(20일)",
                "20일 외인+기관(억원)",
            ]
            st.caption(
                f"DART 우량주 분석 완료 **{len(df_dart)}개** 중 조건 충족 **{len(df_dart_filtered)}개** "
                f"(차트 매수확률 → DART 종합점수 높은 순)"
            )
            if df_dart_filtered.empty:
                st.info("선택한 차트 조건을 충족하는 DART 우량주가 없습니다. 필터를 해제해 전체 목록을 확인해 보세요.")
            else:
                df_dart_show = df_dart_filtered[dart_cols]
                st.dataframe(
                    df_dart_show,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "DART 종합점수": st.column_config.NumberColumn(
                            "DART 종합점수",
                            help="company-analysis 펀더멘털 종합점수",
                            format="%.1f점",
                        ),
                        "안전마진(%)": st.column_config.TextColumn(
                            "안전마진(%)",
                            help="RIM 적정가 대비 현재가의 저평가 여유 폭",
                        ),
                        "차트 매수확률(%)": st.column_config.ProgressColumn(
                            "차트 매수확률(%)",
                            help="4대 분석 방법론과 특이 신호를 합산한 0~100% 매수 적합도",
                            min_value=0,
                            max_value=100,
                            format="%.1f%%",
                        ),
                        "매수 기준가": st.column_config.TextColumn(
                            "매수 기준가",
                            help="상승 추세는 권장 매수가, 하락 추세는 월봉 10이평선 돌파 확인가",
                        ),
                        "RS(20일)": st.column_config.TextColumn(
                            "RS(20일)",
                            help="최근 20거래일 시장 지수 대비 초과 수익률 (+5%↑ 주도주)",
                        ),
                    },
                )
                dart_csv = df_dart_show.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="📥 DART×차트 통합 스크리닝 CSV 다운로드",
                    data=dart_csv,
                    file_name=f"dart_chart_screening_{dt.date.today().strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    key="btn_download_dart_csv",
                )

        if dart_errors:
            with st.expander(f"⚠️ DART 우량주 차트 조회 실패 ({len(dart_errors)}건)"):
                st.dataframe(pd.DataFrame(dart_errors), width="stretch", hide_index=True)


def render_batch_screening_tab() -> None:
    """탭 2: 관심종목 일괄 스크리닝 (watchlist.json 연동 + DART 우량주 연동 + 종합 확률 내림차순 정렬 + CSV 다운로드)."""
    st.subheader("🔍 관심종목 일괄 스크리닝")
    st.caption("관심종목을 한 번에 분석해 종합 매수 적합 확률(%)이 높은 순서대로 정렬합니다.")

    watchlist_text = st.text_area(
        "관심종목 목록 (쉼표로 구분)",
        value=", ".join(load_watchlist()),
        height=90,
        key="watchlist_input",
        help="국내 기업명(예: SK하이닉스), 6자리 코드(예: 005930), 미국 티커(예: NVDA, SCHD)를 함께 입력할 수 있습니다.",
    )

    _render_dart_picks_section(watchlist_text)
    st.divider()

    b_col1, b_col2, b_col3 = st.columns([1, 1, 2])
    with b_col1:
        save_clicked = st.button("💾 관심종목 저장", width="stretch")
    with b_col2:
        reset_clicked = st.button("🔄 기본 목록으로 초기화", width="stretch")
    with b_col3:
        scan_clicked = st.button("🔍 전체 스캔 실행", type="primary", width="stretch")

    if save_clicked:
        targets_to_save = parse_watchlist_input(watchlist_text)
        if not targets_to_save:
            st.warning("저장할 종목을 1개 이상 입력해 주세요.")
        else:
            saved = save_watchlist(targets_to_save)
            st.success(f"watchlist.json에 저장되었습니다 (총 {len(saved)}개 종목)")

    if reset_clicked:
        save_watchlist(DEFAULT_WATCHLIST)
        st.session_state.pop("watchlist_input", None)
        st.rerun()

    f_col1, f_col2 = st.columns(2)
    with f_col1:
        only_buy_candidates = st.checkbox(
            "매수·분할매수 관심 종목만 보기 (55% 이상)",
            value=True,
        )
    with f_col2:
        only_ma10_support = st.checkbox(
            "월봉 10이평선 지지 종목만 보기",
            value=False,
        )

    if scan_clicked:
        targets = parse_watchlist_input(watchlist_text)
        if not targets:
            st.warning("스캔할 종목을 1개 이상 입력해 주세요.")
        else:
            save_watchlist(targets)
            rows: list[dict[str, Any]] = []
            errors: list[dict[str, str]] = []
            total = len(targets)

            progress_bar = st.progress(0.0, text=f"스캔 준비 중... (0/{total})")
            with st.status(f"총 {total}개 관심종목 일괄 스캔을 시작합니다...", expanded=True) as status_box:
                for idx, query in enumerate(targets, start=1):
                    status_box.update(label=f"[{idx}/{total}] '{query}' 분석 중...")
                    progress_bar.progress((idx - 1) / total, text=f"[{idx}/{total}] '{query}' 분석 중...")
                    try:
                        analysis, _ = load_stock_bundle(query)
                        rows.append(build_screening_row(analysis))
                        st.write(f"✅ [{idx}/{total}] `{query}` 완료")
                    except Exception as exc:
                        errors.append({"입력값": query, "상태": "오류/조회실패", "오류 내용": str(exc)})
                        st.write(f"⚠️ [{idx}/{total}] `{query}` 오류/조회실패: {exc}")
                    progress_bar.progress(idx / total, text=f"[{idx}/{total}] 완료")

                status_box.update(
                    label=f"스캔 완료: 성공 {len(rows)}건 / 오류·조회실패 {len(errors)}건",
                    state="complete",
                    expanded=False,
                )

            st.session_state["scan_results"] = rows
            st.session_state["scan_errors"] = errors

    if "scan_results" not in st.session_state:
        st.info("위 관심종목 목록을 확인한 뒤 **'🔍 전체 스캔 실행'** 버튼을 클릭해 일괄 분석을 시작하세요.")
        return

    all_rows: list[dict[str, Any]] = st.session_state.get("scan_results") or []
    error_rows: list[dict[str, str]] = st.session_state.get("scan_errors") or []

    display_columns = [
        "종합 확률(%)",
        "한 줄 결론",
        "종목명",
        "티커",
        "RS(20일)",
        "거래대금",
        "현재가",
        "매수 기준가",
        "1차 목표가",
        "손절가",
        "월봉 10MA",
        "RSI(14)",
        "20일 외인+기관(억원)",
        "영업이익(억원)",
        "부채비율(%)",
    ]

    if all_rows:
        df_all = pd.DataFrame(all_rows)
        # 종합 확률(%) 높은 순서대로 자동 정렬
        df_all = df_all.sort_values(by="_buy_prob", ascending=False).reset_index(drop=True)

        df_filtered = df_all.copy()
        if only_buy_candidates:
            df_filtered = df_filtered[df_filtered["_buy_prob"] >= 55.0]
        if only_ma10_support:
            df_filtered = df_filtered[df_filtered["월봉 10MA"] == "지지"]

        st.caption(
            f"스캔 성공 **{len(df_all)}개** 중 조건 충족 **{len(df_filtered)}개** "
            f"(오류/조회실패 **{len(error_rows)}개**)"
        )

        if df_filtered.empty:
            st.warning("현재 매수 또는 분할 매수 관심 조건(55% 이상)을 충족하는 종목이 없습니다.")
        else:
            df_show = df_filtered[display_columns]
            st.dataframe(
                df_show,
                width="stretch",
                hide_index=True,
                column_config={
                    "종합 확률(%)": st.column_config.ProgressColumn(
                        "종합 확률(%)",
                        help="4대 분석 방법론(추세·재무/수급·이평선 배열·타점/손익비)과 특이 신호를 합산한 0~100% 매수 적합도",
                        min_value=0,
                        max_value=100,
                        format="%.1f%%",
                    ),
                    "한 줄 결론": st.column_config.TextColumn(
                        "한 줄 결론",
                        help="종합 확률 구간별 행동 결론 (75%↑ 적극 / 55~74% 분할·관심 / 40~54% 관망 / 40%↓ 보류)",
                    ),
                    "RS(20일)": st.column_config.TextColumn(
                        "RS(20일)",
                        help="최근 20거래일 시장 지수(코스피/나스닥) 대비 초과 수익률. +5% 이상은 주도주 후보",
                    ),
                    "거래대금": st.column_config.TextColumn(
                        "거래대금",
                        help="당일 체결된 실제 거래금액 (자금 유입 규모)",
                    ),
                    "현재가": st.column_config.TextColumn(
                        "현재가",
                        help="최근 종가 기준 (국내 원화 / 미국 달러)",
                    ),
                    "매수 기준가": st.column_config.TextColumn(
                        "매수 기준가",
                        help="상승 추세는 권장 매수가, 하락 추세는 월봉 10이평선 돌파 대기 확인가",
                    ),
                    "1차 목표가": st.column_config.TextColumn(
                        "1차 목표가",
                        help="전고점·매물대 저항 기준 1차 절반 익절 목표가",
                    ),
                    "손절가": st.column_config.TextColumn(
                        "손절가",
                        help="직전 15일 저점 추적 손절매 및 최대 -10% 하드 스탑이 반영된 위험 관리 가격",
                    ),
                    "월봉 10MA": st.column_config.TextColumn(
                        "월봉 10MA",
                        help="장기 상승 추세(지지) vs 하락 추세(이탈) 기준",
                    ),
                    "RSI(14)": st.column_config.TextColumn(
                        "RSI(14)",
                        help="14일 상대강도지수 (30 이하 과매도 / 70 이상 과매수)",
                    ),
                    "20일 외인+기관(억원)": st.column_config.TextColumn(
                        "20일 외인+기관(억원)",
                        help="최근 20거래일 외국인·기관 합산 순매수 금액 (국내 종목)",
                    ),
                    "영업이익(억원)": st.column_config.TextColumn(
                        "영업이익(억원)",
                        help="OpenDART 최근 보고서 기준 영업이익 (국내 종목)",
                    ),
                    "부채비율(%)": st.column_config.TextColumn(
                        "부채비율(%)",
                        help="OpenDART 최근 보고서 기준 부채비율 (200% 미만 양호)",
                    ),
                },
            )

            csv_bytes = df_show.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="📥 스캔 결과 CSV 다운로드 (필터 적용)",
                data=csv_bytes,
                file_name=f"stock_screening_{dt.date.today().strftime('%Y%m%d')}.csv",
                mime="text/csv",
            )

        if len(df_filtered) < len(df_all):
            all_csv_bytes = df_all[display_columns].to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="📥 전체 스캔 원본 CSV 다운로드 (필터 미적용)",
                data=all_csv_bytes,
                file_name=f"stock_screening_all_{dt.date.today().strftime('%Y%m%d')}.csv",
                mime="text/csv",
            )
    else:
        st.warning("정상적으로 조회된 종목이 없습니다. 아래 오류 내역을 확인해 주세요.")

    if error_rows:
        st.error(f"오류/조회실패 종목 ({len(error_rows)}건)")
        st.dataframe(pd.DataFrame(error_rows), width="stretch", hide_index=True)


def render_leading_stocks_tab() -> None:
    """탭 3: 당일 코스피·코스닥 거래대금 상위 종목 자동 발굴 및 종합 확률 랭킹."""
    st.subheader("🔥 거래대금 상위 주도주 자동 발굴")
    st.caption(
        "시장 자금이 가장 많이 몰린 거래대금 상위 종목(ETF·스팩·리츠·우선주 제외)을 자동으로 분석해 "
        "종합 매수 적합 확률(%)이 높은 순으로 보여줍니다."
    )

    c_mkt, c_cnt, c_btn = st.columns([1.2, 1, 1.5])
    with c_mkt:
        market_choice = st.selectbox(
            "시장 선택",
            options=["전체(코스피+코스닥)", "코스피", "코스닥"],
            index=0,
        )
    with c_cnt:
        top_n = st.slider("스캔 종목 수", min_value=10, max_value=30, value=20, step=1)
    with c_btn:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        start_scan = st.button("🔥 주도주 스캔 시작", type="primary", width="stretch")

    market_map = {
        "전체(코스피+코스닥)": "ALL",
        "코스피": "KOSPI",
        "코스닥": "KOSDAQ",
    }
    market_code = market_map[market_choice]

    if start_scan:
        with st.spinner(f"{market_choice} 거래대금 상위 {top_n}종목 목록을 불러오는 중입니다..."):
            top_list = load_top_trading_stocks(market_code, top_n)

        if not top_list:
            st.warning("거래대금 상위 종목을 불러오지 못했습니다. 잠시 후 다시 시도해 주세요.")
            return

        rows: list[dict[str, Any]] = []
        failed_names: list[str] = []
        total = len(top_list)

        progress_bar = st.progress(0.0, text=f"주도주 스캔 준비 중... (0/{total})")
        with st.status(f"{market_choice} 거래대금 상위 {total}종목 분석을 시작합니다...", expanded=True) as status_box:
            for idx, item in enumerate(top_list, start=1):
                code = str(item.get("ticker") or "")
                nm = str(item.get("name") or code)
                mkt_kr = str(item.get("market") or "코스피")
                tv_krw = _to_float(item.get("trading_value")) or 0.0
                suffix = ".KS" if mkt_kr == "코스피" else ".KQ"
                query_sym = f"{code}{suffix}" if code else nm

                status_box.update(label=f"[{idx}/{total}] '{nm}' ({code}) 분석 중...")
                progress_bar.progress((idx - 1) / total, text=f"[{idx}/{total}] '{nm}' 분석 중...")
                try:
                    analysis, _ = load_stock_bundle(query_sym)
                    ind = analysis.get("indicators") or {}
                    prob = analysis.get("probability") or calculate_buy_probability(analysis)
                    bp = _to_float(prob.get("buy_prob")) or 0.0

                    buy_cell = fmt_price(prob.get("buy_price"), "KR")
                    if prob.get("is_downtrend_wait"):
                        buy_cell = f"{buy_cell} (돌파대기)"

                    rs_ex20 = _to_float(ind.get("rs_excess_20d"))
                    if rs_ex20 is None:
                        rs_cell = "조회 불가"
                    elif ind.get("is_rs_strong"):
                        rs_cell = f"🏆 {rs_ex20:+.1f}%"
                    else:
                        rs_cell = f"{rs_ex20:+.1f}%"

                    rows.append(
                        {
                            "종목명": nm,
                            "시장": mkt_kr,
                            "거래대금(억 원)": int(round(tv_krw / 1e8)),
                            "종합 확률(%)": round(bp, 1),
                            "한 줄 결론": str(prob.get("action_label") or "-"),
                            "매수 기준(또는 돌파대기)": buy_cell,
                            "목표 매도가": fmt_price(prob.get("target_sell_price"), "KR"),
                            "손절가": fmt_price(prob.get("stop_loss_price"), "KR"),
                            "RS": rs_cell,
                            "_buy_prob": bp,
                            "_trading_value": tv_krw,
                        }
                    )
                    st.write(f"✅ [{idx}/{total}] `{nm}` ({mkt_kr}) — 종합 확률 {bp:.1f}%")
                except Exception as exc:
                    failed_names.append(f"{nm}({code})")
                    st.write(f"⚠️ [{idx}/{total}] `{nm}` 건너뜀: {exc}")

                progress_bar.progress(idx / total, text=f"[{idx}/{total}] 완료")

            status_box.update(
                label=f"주도주 스캔 완료: 분석 성공 {len(rows)}종목 / 건너뜀 {len(failed_names)}종목",
                state="complete",
                expanded=False,
            )

        st.session_state["leading_scan_results"] = rows
        st.session_state["leading_scan_failed"] = failed_names
        st.session_state["leading_scan_meta"] = f"{market_choice} 상위 {total}종목"

    if "leading_scan_results" not in st.session_state:
        st.info("시장과 종목 수를 선택한 뒤 **'🔥 주도주 스캔 시작'** 버튼을 클릭하세요.")
        return

    lead_rows: list[dict[str, Any]] = st.session_state.get("leading_scan_results") or []
    lead_failed: list[str] = st.session_state.get("leading_scan_failed") or []
    lead_meta: str = st.session_state.get("leading_scan_meta") or ""

    if not lead_rows:
        st.warning("분석 완료된 종목이 없습니다. 잠시 후 다시 시도해 주세요.")
        return

    df_lead = pd.DataFrame(lead_rows)
    df_lead = df_lead.sort_values(by=["_buy_prob", "_trading_value"], ascending=[False, False]).reset_index(drop=True)
    df_lead.insert(0, "순위", range(1, len(df_lead) + 1))

    display_cols = [
        "순위",
        "종목명",
        "시장",
        "거래대금(억 원)",
        "종합 확률(%)",
        "한 줄 결론",
        "매수 기준(또는 돌파대기)",
        "목표 매도가",
        "손절가",
        "RS",
    ]
    df_show = df_lead[display_cols]

    st.caption(f"기준: **{lead_meta}** · 분석 완료 **{len(df_show)}종목** (종합 확률 높은 순 자동 정렬)")
    st.dataframe(
        df_show,
        width="stretch",
        hide_index=True,
        column_config={
            "순위": st.column_config.NumberColumn(
                "순위",
                help="종합 매수 적합 확률 기준 순위",
                format="%d",
            ),
            "거래대금(억 원)": st.column_config.NumberColumn(
                "거래대금(억 원)",
                help="당일(최근 영업일) 체결된 실제 거래금액 (억 원 단위)",
                format="%,d억",
            ),
            "종합 확률(%)": st.column_config.ProgressColumn(
                "종합 확률(%)",
                help="4대 분석 방법론과 특이 신호를 합산한 0~100% 매수 적합도",
                min_value=0,
                max_value=100,
                format="%.1f%%",
            ),
            "한 줄 결론": st.column_config.TextColumn(
                "한 줄 결론",
                help="종합 확률 구간별 행동 결론",
            ),
            "매수 기준(또는 돌파대기)": st.column_config.TextColumn(
                "매수 기준",
                help="상승 추세는 권장 매수가, 하락 추세는 월봉 10이평선 돌파 대기 확인가",
            ),
            "목표 매도가": st.column_config.TextColumn(
                "목표 매도가",
                help="전고점·매물대 저항 기준 1차 절반 익절가",
            ),
            "손절가": st.column_config.TextColumn(
                "손절가",
                help="추적 손절매 및 최대 -10% 하드 스탑이 적용된 위험 관리 가격",
            ),
            "RS": st.column_config.TextColumn(
                "RS(20일)",
                help="최근 20거래일 코스피 대비 초과 수익률 (+5% 이상 주도주)",
            ),
        },
    )

    csv_bytes = df_show.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="📥 주도주 스캔 결과 CSV 다운로드",
        data=csv_bytes,
        file_name=f"leading_stocks_{dt.date.today().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )

    if lead_failed:
        st.caption(f"※ 조회 오류로 건너뛴 종목 ({len(lead_failed)}건): {', '.join(lead_failed)}")


def _traffic_light_style(status_key: str) -> tuple[str, str]:
    badge_cls = {
        "green": "ss-badge-green",
        "amber": "ss-badge-amber",
        "red": "ss-badge-red",
    }.get(status_key, "ss-badge-slate")
    accent_cls = {
        "green": "ss-accent-green",
        "amber": "ss-accent-amber",
        "red": "ss-accent-red",
    }.get(status_key, "ss-accent-blue")
    return badge_cls, accent_cls


def _render_us_traffic_light(tl: dict[str, Any]) -> None:
    """미국 나스닥(^IXIC) 주봉 50주/100주 신호등 다크모드 카드."""
    badge_cls, accent_cls = _traffic_light_style(str(tl.get("status") or "slate"))
    diff50 = float(tl["diff_ma50_pct"])
    diff100 = float(tl["diff_ma100_pct"])
    diff50_cls = "ss-diff-up" if diff50 >= 0 else "ss-diff-down"
    diff100_cls = "ss-diff-up" if diff100 >= 0 else "ss-diff-down"
    diff50_pos = "50주선 위" if diff50 >= 0 else "50주선 아래"
    diff100_pos = "100주선 위" if diff100 >= 0 else "100주선 아래"

    traffic_header_html = (
        f'<div class="ss-card ss-price-card {accent_cls}" style="margin-top: 8px;">'
        f'<div class="ss-hero-head" style="margin-bottom: 6px;">'
        f'<div>'
        f'<div class="ss-hero-title">🚦 1. 미국 시장의 신호등 (나스닥 종합지수 ^IXIC 주봉)</div>'
        f'<div class="ss-hero-meta">기준일: {html.escape(str(tl["last_date"]))} · 주봉 50주/100주 이동평균선 판정</div>'
        f'</div>'
        f'<span class="ss-badge {badge_cls}" style="font-size: 0.86rem; padding: 6px 14px;">'
        f'{html.escape(str(tl["signal_label"]))} · {html.escape(str(tl["signal_detail"]))}'
        f'</span>'
        f'</div>'
        f'</div>'
    )
    st.markdown(traffic_header_html, unsafe_allow_html=True)

    c_px, c_ma50, c_ma100 = st.columns(3)
    with c_px:
        st.markdown(
            f'<div class="ss-card ss-price-card ss-accent-blue">'
            f'<div class="ss-price-label-row"><span class="ss-price-label">나스닥 주봉 종가 (^IXIC)</span></div>'
            f'<div class="ss-price-value ss-num">{float(tl["last_price"]):,.2f}</div>'
            f'<div class="ss-price-note">기준일: {html.escape(str(tl["last_date"]))}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with c_ma50:
        st.markdown(
            f'<div class="ss-card ss-price-card {accent_cls}">'
            f'<div class="ss-price-label-row"><span class="ss-price-label">50주 이동평균선</span></div>'
            f'<div class="ss-price-value ss-num">{float(tl["ma50"]):,.2f}</div>'
            f'<div class="ss-price-delta {diff50_cls} ss-num">종가 대비 {diff50:+.2f}% ({diff50_pos})</div>'
            f'<div class="ss-price-note">초록불 기준선 (종가 &gt; 50주선)</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with c_ma100:
        st.markdown(
            f'<div class="ss-card ss-price-card {"ss-accent-green" if diff100 >= 0 else "ss-accent-red"}">'
            f'<div class="ss-price-label-row"><span class="ss-price-label">100주 이동평균선</span></div>'
            f'<div class="ss-price-value ss-num">{float(tl["ma100"]):,.2f}</div>'
            f'<div class="ss-price-delta {diff100_cls} ss-num">종가 대비 {diff100:+.2f}% ({diff100_pos})</div>'
            f'<div class="ss-price-note">노란불 하단 방어선 (50주선 ~ 100주선)</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


def _render_kr_traffic_lights(traffic_lights: list[dict[str, Any]]) -> None:
    """한국 코스피(^KS11) · 코스닥(^KQ11) 주봉 50주/100주 신호등 다크모드 카드."""
    st.markdown(
        '<div class="ss-card-muted" style="margin-top: 8px; padding: 12px 16px;">'
        '<div class="ss-guide-title" style="margin-bottom: 2px;">🚦 1. 국내 시장의 신호등 (코스피 ^KS11 · 코스닥 ^KQ11 주봉)</div>'
        '<div class="ss-hero-meta">주봉 50주 이동평균선(초록불 기준) · 100주 이동평균선(노란불 방어선) 판정</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    cols = st.columns(max(len(traffic_lights), 2))
    for col, tl in zip(cols, traffic_lights):
        badge_cls, accent_cls = _traffic_light_style(str(tl.get("status") or "slate"))
        diff50 = float(tl["diff_ma50_pct"])
        diff100 = float(tl["diff_ma100_pct"])
        diff50_cls = "ss-diff-up" if diff50 >= 0 else "ss-diff-down"
        diff100_cls = "ss-diff-up" if diff100 >= 0 else "ss-diff-down"
        diff50_pos = "위" if diff50 >= 0 else "아래"
        diff100_pos = "위" if diff100 >= 0 else "아래"

        card_html = (
            f'<div class="ss-card ss-price-card {accent_cls}">'
            f'<div class="ss-hero-head" style="margin-bottom: 10px;">'
            f'<div>'
            f'<div class="ss-price-label" style="font-size: 0.95rem; color: var(--ss-text);">'
            f'{html.escape(str(tl["name"]))} ({html.escape(str(tl["symbol"]))})'
            f'</div>'
            f'<div class="ss-hero-meta">기준일: {html.escape(str(tl["last_date"]))}</div>'
            f'</div>'
            f'<span class="ss-badge {badge_cls}">'
            f'{html.escape(str(tl["signal_label"]))} · {html.escape(str(tl["signal_detail"]))}'
            f'</span>'
            f'</div>'
            f'<div class="ss-price-value ss-num" style="margin-bottom: 10px;">{float(tl["last_price"]):,.2f}</div>'
            f'<div class="ss-price-note ss-num" style="display: flex; flex-direction: column; gap: 4px;">'
            f'<div>50주 이평선: <strong style="color: var(--ss-text);">{float(tl["ma50"]):,.2f}</strong> '
            f'<span class="{diff50_cls}">({diff50:+.2f}%, 50주선 {diff50_pos})</span></div>'
            f'<div>100주 이평선: <strong style="color: var(--ss-text);">{float(tl["ma100"]):,.2f}</strong> '
            f'<span class="{diff100_cls}">({diff100:+.2f}%, 100주선 {diff100_pos})</span></div>'
            f'</div>'
            f'</div>'
        )
        with col:
            st.markdown(card_html, unsafe_allow_html=True)


def render_sector_filter_tab() -> None:
    """탭 4: 미국(나스닥·50개 산업 ETF) / 한국(코스피·코스닥·30개 섹터 ETF) 주도 섹터 필터."""
    st.subheader("🧭 글로벌 주도 섹터 ETF 필터 (미국 · 한국)")
    st.caption(
        "주봉 50주·100주 이평선으로 시장 신호등을 판정하고, "
        "4대 정량 조건(200일선 추세 · 3M 상대강도 · 저점 방어 · 반등 탄력)을 통과한 주도 섹터 ETF를 선별합니다."
    )

    market_choice = st.radio(
        "시장 선택",
        options=["🇺🇸 미국", "🇰🇷 한국"],
        horizontal=True,
        key="sector_filter_market",
    )
    is_us = market_choice == "🇺🇸 미국"
    state_key = "sector_filter_result_US" if is_us else "sector_filter_result_KR"
    btn_label = "🇺🇸 미국 주도 섹터 필터 실행" if is_us else "🇰🇷 한국 주도 섹터 필터 실행"

    c_btn, c_meta = st.columns([1.6, 3.4], vertical_alignment="center")
    with c_btn:
        run_filter = st.button(
            btn_label,
            key="run_sector_filter_btn",
            type="primary",
            width="stretch",
        )
    with c_meta:
        prev_res: dict[str, Any] | None = st.session_state.get(state_key)
        if prev_res and prev_res.get("ran_at"):
            st.caption(f"마지막 실행 시각: {prev_res['ran_at']} · 버튼을 다시 누르면 최신 데이터로 갱신합니다.")
        elif is_us:
            st.caption("버튼을 클릭하면 나스닥 주봉 및 미국 50개 산업 ETF(벤치마크: SPY)를 실시간 조회해 필터링합니다.")
        else:
            st.caption("버튼을 클릭하면 코스피·코스닥 주봉 및 국내 30개 대표 섹터 ETF(벤치마크: KODEX 200)를 실시간 조회해 필터링합니다.")

    if run_filter:
        spinner_msg = (
            "나스닥 주봉 및 미국 50개 산업 ETF 데이터를 수집·계산하는 중입니다..."
            if is_us
            else "코스피·코스닥 주봉 및 국내 30개 대표 섹터 ETF 데이터를 수집·계산하는 중입니다..."
        )
        with st.spinner(spinner_msg):
            try:
                st.session_state[state_key] = run_sector_filter() if is_us else run_kr_sector_filter()
            except Exception as exc:
                st.error(f"주도 섹터 필터 실행 중 오류가 발생했습니다: {exc}")
                return

    result: dict[str, Any] | None = st.session_state.get(state_key)
    if not result:
        st.info(
            f"상단의 **'{btn_label}'** 버튼을 클릭해 "
            f"{'나스닥 신호등과 미국 주도 산업 ETF' if is_us else '코스피·코스닥 신호등과 국내 주도 섹터 ETF'} "
            "필터링 결과를 확인하세요."
        )
        return

    # ------------------------------------------------------------------
    # 1) 시장 신호등 상태 (미국: 나스닥 / 한국: 코스피·코스닥)
    # ------------------------------------------------------------------
    if is_us:
        _render_us_traffic_light(result["traffic_light"])
    else:
        _render_kr_traffic_lights(result["traffic_lights"])

    # ------------------------------------------------------------------
    # 2) 통과한 산업 ETF 표 (기존 다크모드 디자인 유지)
    # ------------------------------------------------------------------
    sc: dict[str, Any] = result["screening"]
    all_df: pd.DataFrame = sc["all_df"]
    top_df: pd.DataFrame = sc["top_df"]
    last_date = str(sc["last_date"])

    if is_us:
        bm_name = "SPY"
        bm_ret_3m = float(sc["spy_ret_3m"])
        bm_avg_up = float(sc["spy_avg_up"])
        bm_low_status = str(sc["spy_low_status"])
        bm_lower_low = bool(sc.get("spy_made_lower_low"))
        bench_title = f"📊 2. 미국 {len(all_df)}개 산업 ETF 벤치마크 기준 (SPY)"
        view_options = ["통과 산업만 보기", f"전체 {len(all_df)}개 보기"]
        view_key = "sector_filter_view_mode_US"
        alt_passed = "4대 정량 조건을 통과한 미국 주도 산업 ETF 필터링 결과 표"
        alt_all = f"미국 {len(all_df)}개 산업 ETF 전체 정량 필터링 결과 표"
    else:
        bm_name = str(sc.get("benchmark_name") or "KODEX 200")
        bm_ret_3m = float(sc["bm_ret_3m"])
        bm_avg_up = float(sc["bm_avg_up"])
        bm_low_status = str(sc["bm_low_status"])
        bm_lower_low = bool(sc.get("bm_made_lower_low"))
        bench_title = f"📊 2. 국내 {len(all_df)}개 대표 섹터 ETF 벤치마크 기준 ({bm_name})"
        view_options = ["통과 섹터만 보기", f"전체 {len(all_df)}개 보기"]
        view_key = "sector_filter_view_mode_KR"
        alt_passed = "4대 정량 조건을 통과한 국내 주도 섹터 ETF 필터링 결과 표"
        alt_all = f"국내 {len(all_df)}개 대표 섹터 ETF 전체 정량 필터링 결과 표"

    bm_ret_cls = "ss-diff-up" if bm_ret_3m >= 0 else "ss-diff-down"
    low_badge_cls = "ss-badge-red" if bm_lower_low else "ss-badge-green"

    bench_html = (
        f'<div class="ss-card-muted" style="margin-top: 6px;">'
        f'<div class="ss-hero-head" style="margin-bottom: 0; align-items: center;">'
        f'<div>'
        f'<div class="ss-guide-title" style="margin-bottom: 4px;">{html.escape(bench_title)}</div>'
        f'<div class="ss-hero-meta ss-num">'
        f'기준일: <strong>{html.escape(last_date)}</strong> · '
        f'{html.escape(bm_name)} 3M 수익률: <span class="{bm_ret_cls}"><strong>{bm_ret_3m:+.2f}%</strong></span> · '
        f'{html.escape(bm_name)} 상승일 평균: <span class="ss-diff-up"><strong>+{bm_avg_up:.2f}%</strong></span>'
        f'</div>'
        f'</div>'
        f'<div style="display: flex; flex-wrap: wrap; gap: 6px; align-items: center;">'
        f'<span class="ss-badge {low_badge_cls}">{html.escape(bm_name)} 최근 저점: {html.escape(bm_low_status)}</span>'
        f'<span class="ss-badge ss-badge-blue">4개 통과 {int(sc["pass_4_count"])}개</span>'
        f'<span class="ss-badge ss-badge-slate">3개 이상 통과 {int(sc["pass_3_plus_count"])}개 / 전체 {len(all_df)}개</span>'
        f'</div>'
        f'</div>'
        f'</div>'
    )
    st.markdown(bench_html, unsafe_allow_html=True)

    c_title, c_view = st.columns([2.6, 1.4], vertical_alignment="bottom")
    with c_title:
        sector_word = "산업" if is_us else "섹터"
        if not sc["used_fallback_3"]:
            st.markdown(f"**🔥 4가지 조건 모두 통과한 주도 {sector_word} ({len(top_df)}개)**")
        else:
            st.markdown(f"**🔥 4개 통과가 3개 미만이어서 3개 이상 통과 {sector_word}까지 표시 ({len(top_df)}개)**")
    with c_view:
        view_mode = st.segmented_control(
            "표시 범위",
            options=view_options,
            default=view_options[0],
            key=view_key,
        )

    show_all = view_mode == view_options[1]
    if show_all:
        df_show = all_df.copy()
        table_alt = alt_all
    else:
        display_cols = [c for c in sc["display_cols"] if c in top_df.columns]
        df_show = top_df[display_cols].copy()
        table_alt = alt_passed

    if df_show.empty:
        st.warning(f"조건을 통과한 ETF가 없습니다. '{view_options[1]}'로 전환해 전체 순위를 확인하세요.")
    else:
        col_cfg: dict[str, Any] = {
            "티커": st.column_config.TextColumn("티커", pinned=True),
            "산업명": st.column_config.TextColumn("산업명"),
            "통과개수": st.column_config.ProgressColumn(
                "통과개수",
                help="4대 정량 조건(추세·강도·저점방어·반등탄력) 중 통과한 개수",
                min_value=0,
                max_value=4,
                format="%d / 4",
                color="auto",
            ),
            "추세(200일선)": st.column_config.TextColumn(
                "추세(200일선)",
                help="현재가 > 200일선 AND 현재 200일선 > 20거래일 전 200일선",
            ),
            "강도(3M초과)": st.column_config.TextColumn(
                "강도(3M초과)",
                help=f"최근 3개월(63거래일) 수익률 > {bm_name} 3개월 수익률",
            ),
            "저점방어": st.column_config.TextColumn(
                "저점방어",
                help="최근 30거래일 저점 >= 직전 30거래일 저점 (Higher Low)",
            ),
            "반등탄력": st.column_config.TextColumn(
                "반등탄력",
                help=f"최근 3개월 중 {bm_name} 상승일 평균 수익률 > {bm_name} 평균 상승률",
            ),
            "3M수익률(%)": st.column_config.NumberColumn("3M수익률(%)", format="%.2f%%"),
            "SPY대비(%p)": st.column_config.NumberColumn("SPY대비(%p)", format="%.2f%%p"),
            "KODEX200대비(%p)": st.column_config.NumberColumn("KODEX200대비(%p)", format="%.2f%%p"),
            "52주고점대비(%)": st.column_config.NumberColumn("52주고점대비(%)", format="%.2f%%"),
            "200일선이격(%)": st.column_config.NumberColumn("200일선이격(%)", format="%.2f%%"),
            "SPY상승일평균(%)": st.column_config.NumberColumn("SPY상승일평균(%)", format="%.2f%%"),
            "KODEX200상승일평균(%)": st.column_config.NumberColumn("KODEX200상승일평균(%)", format="%.2f%%"),
            "현재가($)": st.column_config.NumberColumn("현재가($)", format="$%.2f"),
            "현재가(원)": st.column_config.NumberColumn("현재가(원)", format="%,d원"),
        }
        st.dataframe(
            df_show,
            width="stretch",
            hide_index=True,
            column_config=col_cfg,
            alt=table_alt,
        )

    # ------------------------------------------------------------------
    # 3) 시장별 전체 결과 CSV 다운로드 버튼
    # ------------------------------------------------------------------
    us_res: dict[str, Any] | None = st.session_state.get("sector_filter_result_US")
    kr_res: dict[str, Any] | None = st.session_state.get("sector_filter_result_KR")

    with st.container(horizontal=True):
        if us_res:
            us_df: pd.DataFrame = us_res["screening"]["all_df"]
            us_date = str(us_res["screening"]["last_date"])
            st.download_button(
                label=f"📥 🇺🇸 미국 전체 {len(us_df)}개 결과 CSV 다운로드",
                data=us_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"sector_filter_{us_date}.csv",
                mime="text/csv",
                key="download_sector_filter_csv_US",
            )
        if kr_res:
            kr_df: pd.DataFrame = kr_res["screening"]["all_df"]
            kr_date = str(kr_res["screening"]["last_date"])
            st.download_button(
                label=f"📥 🇰🇷 한국 전체 {len(kr_df)}개 결과 CSV 다운로드",
                data=kr_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"kr_sector_filter_{kr_date}.csv",
                mime="text/csv",
                key="download_sector_filter_csv_KR",
            )


def main() -> None:
    st.markdown(
        '<div class="ss-page-header">'
        '<h1 class="ss-page-title">📊 AI 주식 스크리너</h1>'
        '<span class="ss-page-subtitle">4대 분석 방법론 종합 확률 · 다크 모드 핀테크 대시보드</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    # 최상단 시장 신호등 배너 (코스피·코스닥·나스닥·필라델피아 반도체 4개 미니 카드)
    render_market_overview_banner()

    # 초보자용 단순 사이드바 (입력창 + 차트 봉 선택 + 분석하기 버튼만 유지)
    with st.sidebar:
        st.header("🔍 종목 검색")
        query_input = st.text_input(
            "기업명(국내) 또는 티커(미국)",
            value="SK하이닉스",
            placeholder="예: SK하이닉스, 삼성전자, NVDA, MSFT",
        )
        timeframe_option = st.radio(
            "차트 봉 선택",
            options=["월봉", "주봉", "일봉"],
            index=0,
        )
        run_clicked = st.button("분석하기", type="primary", width="stretch")
        st.caption("4가지 핵심 분석(추세·재무/수급·이평선 배열·타점/손익비)을 자동으로 종합해 확률(%)로 안내합니다.")

        with st.expander("⚙️ 내 투자금 설정 (수량 계산용)", expanded=False):
            total_capital_krw = float(
                st.number_input(
                    "총 투자금 (원)",
                    min_value=100_000,
                    value=10_000_000,
                    step=1_000_000,
                    format="%d",
                )
            )
            risk_pct = float(
                st.slider(
                    "1회 허용 리스크 (%)",
                    min_value=0.25,
                    max_value=2.0,
                    value=1.0,
                    step=0.25,
                )
            )
            live_usd_krw, is_live_fx = load_usd_krw_rate()
            fx_rate = float(
                st.number_input(
                    "참고 환율 (원/달러)",
                    min_value=500.0,
                    value=float(live_usd_krw),
                    step=10.0,
                    format="%.1f",
                )
            )
            st.caption(
                "실시간 KRW=X 기준 자동 반영 (30분 갱신)"
                if is_live_fx
                else "기본 환율(1,400원) 적용 중"
            )

    if "active_query" not in st.session_state:
        st.session_state["active_query"] = "SK하이닉스"
    if run_clicked and query_input.strip():
        st.session_state["active_query"] = query_input.strip()

    target_query = st.session_state["active_query"]

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 종목 한눈에 보기",
            "🔍 내 관심종목 스캔",
            "🔥 거래대금 상위 주도주 발굴",
            "🧭 주도 섹터 필터",
        ]
    )
    with tab1:
        render_single_stock_tab(
            target_query,
            timeframe_option,
            total_capital_krw=total_capital_krw,
            risk_pct=risk_pct,
            fx_rate=fx_rate,
        )
    with tab2:
        render_batch_screening_tab()
    with tab3:
        render_leading_stocks_tab()
    with tab4:
        render_sector_filter_tab()


if __name__ == "__main__":
    main()
