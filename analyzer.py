"""
국내/미국 주식 종합 분석 모듈 (analyzer.py)

기능:
1) 가격 및 추세 지표: 현재가, 52주 MDD, 월봉 10이평선, 주봉 10이평선, 일봉 240이평선
2) 기술적 지표: RSI(14), MACD 히스토그램, 볼린저 밴드(20, 2)
3) 수급 지표: 최근 20거래일 외국인·기관·개인 순매수 (국내 실제 금액, 미국 예외 처리)
4) 재무 지표: OpenDART 영업이익·부채비율 (국내, 미국 예외 처리)
5) 종합 판정: evaluate_signals()
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import sys
import tempfile
import time
from typing import Any


def _ensure_ascii_ca_bundle() -> None:
    """
    Windows 환경에서 프로젝트 경로에 한글(예: '문서')이 포함된 경우,
    yfinance 내부의 curl_cffi(libcurl)가 certifi의 cacert.pem 경로를 읽지 못해
    curl(77) SSL 오류가 발생하는 문제를 방지하기 위해 ASCII 경로(Temp)로 CA 번들을 복사합니다.
    """
    try:
        import certifi

        src = certifi.where()
        if src and not src.isascii():
            dst = os.path.join(tempfile.gettempdir(), "stock_screen_cacert.pem")
            if not dst.isascii():
                dst = os.path.join("C:\\Temp", "stock_screen_cacert.pem")
                os.makedirs(os.path.dirname(dst), exist_ok=True)
            if (not os.path.exists(dst)) or (os.path.getmtime(src) > os.path.getmtime(dst)):
                shutil.copyfile(src, dst)
            os.environ["CURL_CA_BUNDLE"] = dst
            os.environ["SSL_CERT_FILE"] = dst
            os.environ["REQUESTS_CA_BUNDLE"] = dst
            # curl_cffi가 certifi.where()를 직접 호출하는 경우까지 대응
            certifi.where = lambda _dst=dst: _dst  # type: ignore[assignment]
    except Exception:
        pass


_ensure_ascii_ca_bundle()

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# 1. 종목 코드 / 시장 판별
# ---------------------------------------------------------------------------

def _get_dart_client():
    """환경변수 DART_API_KEY로 OpenDartReader 인스턴스를 반환합니다."""
    import OpenDartReader

    api_key = os.getenv("DART_API_KEY", "").strip()
    if not api_key:
        raise ValueError("환경변수 DART_API_KEY가 설정되어 있지 않습니다.")
    return OpenDartReader(api_key)


def _lookup_kr_ticker_via_pykrx(query: str) -> tuple[str, str, str] | None:
    """pykrx에서 국내 종목명/코드를 검색해 (6자리코드, 종목명, 시장)을 반환합니다."""
    if not (os.getenv("KRX_ID", "").strip() and os.getenv("KRX_PW", "").strip()):
        return None
    try:
        from pykrx import stock

        today = dt.date.today()
        # 최근 영업일 탐색 (주말/공휴일 대응)
        for offset in range(10):
            date_str = (today - dt.timedelta(days=offset)).strftime("%Y%m%d")
            for market in ("KOSPI", "KOSDAQ"):
                tickers = stock.get_market_ticker_list(date_str, market=market)
                if not tickers:
                    continue
                if query in tickers:
                    name = stock.get_market_ticker_name(query)
                    return query, name, market
                for code in tickers:
                    name = stock.get_market_ticker_name(code)
                    if name and name.strip().lower() == query.strip().lower():
                        return code, name, market
            if tickers:
                break
    except Exception:
        return None
    return None


def _lookup_kr_ticker_via_dart(query: str) -> tuple[str, str] | None:
    """OpenDartReader의 corp_codes 테이블에서 국내 종목명/코드를 검색합니다."""
    try:
        dart = _get_dart_client()
        df = dart.corp_codes
        if df is None or df.empty:
            return None

        listed = df[df["stock_code"].notna() & (df["stock_code"].astype(str).str.strip() != "")]
        q = query.strip()

        if re.fullmatch(r"\d{6}", q):
            matched = listed[listed["stock_code"].astype(str).str.strip() == q]
            if not matched.empty:
                row = matched.iloc[0]
                return str(row["stock_code"]).strip(), str(row["corp_name"]).strip()

        exact = listed[listed["corp_name"].astype(str).str.strip().str.lower() == q.lower()]
        if not exact.empty:
            row = exact.iloc[0]
            return str(row["stock_code"]).strip(), str(row["corp_name"]).strip()

        # 공백 제거 비교
        q_nospace = q.replace(" ", "").lower()
        norm_names = listed["corp_name"].astype(str).str.replace(" ", "", regex=False).str.lower()
        partial = listed[norm_names == q_nospace]
        if not partial.empty:
            row = partial.iloc[0]
            return str(row["stock_code"]).strip(), str(row["corp_name"]).strip()
    except Exception:
        return None
    return None


def _detect_kr_yf_suffix(code: str) -> tuple[str, str]:
    """6자리 국내 종목코드가 코스피(.KS)인지 코스닥(.KQ)인지 yfinance로 판별합니다."""
    for suffix, market_name in ((".KS", "KOSPI"), (".KQ", "KOSDAQ")):
        yf_sym = f"{code}{suffix}"
        try:
            hist = yf.Ticker(yf_sym).history(period="5d")
            if hist is not None and not hist.empty:
                return yf_sym, market_name
        except Exception:
            continue
    return f"{code}.KS", "KOSPI"


def resolve_symbol(query: str) -> dict[str, str]:
    """
    종목명 또는 티커를 입력받아 시장(KR/US), 정규화 티커, yfinance 티커, 종목명을 반환합니다.
    예) 'SK하이닉스' -> market='KR', ticker='000660', yf_ticker='000660.KS', name='SK하이닉스'
    예) 'NVDA'      -> market='US', ticker='NVDA',   yf_ticker='NVDA',      name='NVIDIA Corporation'
    """
    q = query.strip()
    if not q:
        raise ValueError("종목명 또는 티커를 입력해주세요.")

    # 1) 이미 .KS / .KQ 접미사가 붙은 경우 (숫자 6자리 및 영숫자 6자리 신종목코드 대응)
    m_kr_yf = re.fullmatch(r"([0-9A-Z]{6})\.(KS|KQ)", q, flags=re.IGNORECASE)
    if m_kr_yf:
        code, suffix = m_kr_yf.group(1).upper(), m_kr_yf.group(2).upper()
        sub_market = "KOSPI" if suffix == "KS" else "KOSDAQ"
        dart_hit = _lookup_kr_ticker_via_dart(code)
        name = dart_hit[1] if dart_hit else code
        return {
            "query": q,
            "market": "KR",
            "sub_market": sub_market,
            "ticker": code,
            "yf_ticker": f"{code}.{suffix}",
            "name": name,
        }

    # 2) 6자리 숫자 코드 또는 한글 포함 -> 국내 종목
    has_korean = bool(re.search(r"[가-힣]", q))
    is_kr_code = bool(re.fullmatch(r"\d{6}", q))
    if has_korean or is_kr_code:
        # DART corp_codes가 빠르고 안정적이며, pykrx를 보조로 활용
        dart_hit = _lookup_kr_ticker_via_dart(q)
        if dart_hit:
            code, name = dart_hit
            yf_ticker, sub_market = _detect_kr_yf_suffix(code)
            return {
                "query": q,
                "market": "KR",
                "sub_market": sub_market,
                "ticker": code,
                "yf_ticker": yf_ticker,
                "name": name,
            }

        pykrx_hit = _lookup_kr_ticker_via_pykrx(q)
        if pykrx_hit:
            code, name, sub_market = pykrx_hit
            suffix = ".KS" if sub_market == "KOSPI" else ".KQ"
            return {
                "query": q,
                "market": "KR",
                "sub_market": sub_market,
                "ticker": code,
                "yf_ticker": f"{code}{suffix}",
                "name": name,
            }

        if is_kr_code:
            yf_ticker, sub_market = _detect_kr_yf_suffix(q)
            return {
                "query": q,
                "market": "KR",
                "sub_market": sub_market,
                "ticker": q,
                "yf_ticker": yf_ticker,
                "name": q,
            }

        raise ValueError(f"국내 종목 '{q}'에 해당하는 종목코드를 찾을 수 없습니다.")

    # 3) 영문/숫자 티커 -> 미국(해외) 종목
    ticker_upper = q.upper()
    name = ticker_upper
    try:
        info = yf.Ticker(ticker_upper).info or {}
        name = info.get("shortName") or info.get("longName") or ticker_upper
    except Exception:
        pass

    return {
        "query": q,
        "market": "US",
        "sub_market": "US",
        "ticker": ticker_upper,
        "yf_ticker": ticker_upper,
        "name": name,
    }


# ---------------------------------------------------------------------------
# 2. 시세 데이터 조회 및 기술적/추세 지표 계산
# ---------------------------------------------------------------------------

def fetch_price_data(yf_ticker: str, period: str = "3y") -> pd.DataFrame:
    """
    yfinance에서 일봉 OHLCV 데이터를 조회하고 컬럼을 표준화(Open, High, Low, Close, Volume)합니다.
    월봉 10이평선 및 일봉 240이평선을 결측치 없이 계산하기 위해 기본 3년치 데이터를 조회합니다.
    """
    df = yf.Ticker(yf_ticker).history(period=period, interval="1d", auto_adjust=True)
    if df is None or df.empty:
        raise ValueError(f"시세 데이터를 불러오지 못했습니다: {yf_ticker}")

    # 혹시 MultiIndex 컬럼이 반환되는 경우 평탄화
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]

    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise KeyError(f"필수 시세 컬럼이 누락되었습니다: {missing_cols} (현재 컬럼: {list(df.columns)})")

    df = df[required_cols].copy()
    df = df.dropna(subset=["Close"])

    # 타임존 제거하여 일관된 DatetimeIndex 유지
    if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    df = df.sort_index()
    if df.empty:
        raise ValueError(f"유효한 종가 데이터가 없습니다: {yf_ticker}")

    # 일봉 주요 이동평균선 컬럼 추가 (한국식 MA5·10·20·60·120·200 + 테스타식 MA25·75)
    close_s = df["Close"].astype(float)
    df["MA5"] = close_s.rolling(window=5).mean()
    df["MA10"] = close_s.rolling(window=10).mean()
    df["MA20"] = close_s.rolling(window=20).mean()
    df["MA25"] = close_s.rolling(window=25).mean()
    df["MA60"] = close_s.rolling(window=60).mean()
    df["MA75"] = close_s.rolling(window=75).mean()
    df["MA120"] = close_s.rolling(window=120).mean()
    df["MA200"] = close_s.rolling(window=200).mean()
    return df


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _classify_ma_alignment(
    ma5: float | None,
    ma20: float | None,
    ma60: float | None,
    ma120: float | None,
) -> str | None:
    if ma5 is None or ma20 is None or ma60 is None or ma120 is None:
        return None
    if ma5 > ma20 > ma60 > ma120:
        return "정배열"
    if ma5 < ma20 < ma60 < ma120:
        return "역배열"
    return "혼조/전환"


def _find_upper_poc_price(df: pd.DataFrame, curr_close: float | None, bins: int = 25) -> float | None:
    """최근 260거래일 일봉 기준 현재가 위쪽에 위치한 최대 매물대(상단 POC) 중심 가격을 반환합니다."""
    if curr_close is None or df is None or df.empty:
        return None
    try:
        sub = df.tail(260)
        highs = pd.to_numeric(sub["High"], errors="coerce")
        lows = pd.to_numeric(sub["Low"], errors="coerce")
        closes = pd.to_numeric(sub["Close"], errors="coerce")
        vols = pd.to_numeric(sub["Volume"], errors="coerce").fillna(0.0)
        valid = highs.notna() & lows.notna() & closes.notna() & (vols > 0)
        if not valid.any():
            return None

        v_high = highs[valid].to_numpy(dtype=float)
        v_low = lows[valid].to_numpy(dtype=float)
        v_close = closes[valid].to_numpy(dtype=float)
        v_vol = vols[valid].to_numpy(dtype=float)

        p_min = float(np.nanmin(v_low))
        p_max = float(np.nanmax(v_high))
        if not (np.isfinite(p_min) and np.isfinite(p_max)) or p_max <= p_min:
            return None

        typical = (v_high + v_low + v_close) / 3.0
        counts, edges = np.histogram(typical, bins=bins, range=(p_min, p_max), weights=v_vol)
        centers = (edges[:-1] + edges[1:]) / 2.0

        upper_mask = (centers > curr_close) & (counts > 0)
        if not np.any(upper_mask):
            return None
        upper_centers = centers[upper_mask]
        upper_counts = counts[upper_mask]
        best_idx = int(np.argmax(upper_counts))
        return _safe_float(upper_centers[best_idx])
    except Exception:
        return None


def calculate_ma_diagnostics(df: pd.DataFrame) -> dict[str, Any]:
    """
    일봉 OHLCV DataFrame을 기준으로 라이프닥터TV 이평선 분석 핵심 포인트 5가지 +
    테스타 3줄 차트 핵심 기법 4가지를 계산합니다.
    [라이프닥터TV 5대 지표]
    1) 정배열 / 역배열 / 혼조 상태 및 정배열 초입(is_early_golden)
    2) MA20·MA60·MA120 수렴도(%) 및 거래량 급증 돌파 여부
    3) 단기(MA20)·중기(MA60)·장기(MA120) 기준선 지지/이탈 여부
    4) 최근 20거래일 상승·하락 파동 일수 및 비율(리듬)
    5) 최근 60거래일 전·후반부 저점 연결 대각선 추세선 근사치 및 현재가 위치
    [테스타 4대 포인트]
    6) 5일선 눌림목 재돌파 타점 (is_ma5_rebreak)
    7) 장기 기준선(MA60·MA75·MA120) 5거래일 기울기 및 가짜 반등 주의 (fake_bounce_warning)
    8) 1차 분할 익절가(resist_target) & 추적 손절매(trailing_stop)
    9) 손익비(rr_ratio, rr_judgment)
    """
    work = df.copy()
    close = work["Close"].astype(float)
    open_s = work["Open"].astype(float)
    high = work["High"].astype(float)
    low = work["Low"].astype(float)
    vol = pd.to_numeric(work["Volume"], errors="coerce").fillna(0.0).astype(float)

    for w, col in ((5, "MA5"), (20, "MA20"), (25, "MA25"), (60, "MA60"), (75, "MA75"), (120, "MA120")):
        if col not in work.columns:
            work[col] = close.rolling(window=w).mean()

    curr_close = _safe_float(close.iloc[-1])
    curr_open = _safe_float(open_s.iloc[-1])
    ma5 = _safe_float(work["MA5"].iloc[-1])
    ma20 = _safe_float(work["MA20"].iloc[-1])
    ma25 = _safe_float(work["MA25"].iloc[-1])
    ma60 = _safe_float(work["MA60"].iloc[-1])
    ma75 = _safe_float(work["MA75"].iloc[-1])
    ma120 = _safe_float(work["MA120"].iloc[-1])

    # 1) 정배열 / 역배열 / 혼조 판별 + 최근 5거래일 이내 정배열 초입(is_early_golden)
    ma_alignment = _classify_ma_alignment(ma5, ma20, ma60, ma120)
    is_golden_3_now = (
        ma5 is not None and ma20 is not None and ma60 is not None and (ma5 > ma20 > ma60)
    )
    is_early_golden = False
    if (ma_alignment == "정배열" or is_golden_3_now) and len(work) >= 2:
        lookback = work.iloc[max(0, len(work) - 6) : -1]
        for _, row in lookback.iterrows():
            p5 = _safe_float(row.get("MA5"))
            p20 = _safe_float(row.get("MA20"))
            p60 = _safe_float(row.get("MA60"))
            p120 = _safe_float(row.get("MA120"))
            if ma_alignment == "정배열":
                prev_state = _classify_ma_alignment(p5, p20, p60, p120)
                if prev_state in ("역배열", "혼조/전환"):
                    is_early_golden = True
                    break
            elif is_golden_3_now:
                if p5 is not None and p20 is not None and p60 is not None and not (p5 > p20 > p60):
                    is_early_golden = True
                    break

    # 2) 이평선 수렴도(%) 및 거래량 급증 돌파 여부
    ma_trio = [v for v in (ma20, ma60, ma120) if v is not None]
    if len(ma_trio) == 3 and min(ma_trio) > 0:
        ma_convergence_pct = round(((max(ma_trio) - min(ma_trio)) / min(ma_trio)) * 100.0, 2)
    else:
        ma_convergence_pct = None

    vol_today = _safe_float(vol.iloc[-1])
    vol_prev = _safe_float(vol.iloc[-2]) if len(vol) >= 2 else None
    vol_ma20 = _safe_float(vol.rolling(window=20).mean().iloc[-1]) if len(vol) >= 20 else None

    vol_prev_ratio_pct = (
        round((vol_today / vol_prev) * 100.0, 2)
        if (vol_today is not None and vol_prev is not None and vol_prev > 0)
        else None
    )
    vol_ma20_ratio_pct = (
        round((vol_today / vol_ma20) * 100.0, 2)
        if (vol_today is not None and vol_ma20 is not None and vol_ma20 > 0)
        else None
    )

    is_bullish_candle = (
        curr_close is not None and curr_open is not None and curr_close > curr_open
    )
    is_convergence_breakout = bool(
        ma_convergence_pct is not None
        and ma_convergence_pct <= 10.0
        and vol_ma20_ratio_pct is not None
        and vol_ma20_ratio_pct >= 200.0
        and is_bullish_candle
    )

    # 3) 투자 시계열별 기준선(단기 MA20 / 중기 MA60 / 장기 MA120) 지지·이탈 여부
    def _line_status(line_val: float | None) -> str | None:
        if curr_close is None or line_val is None:
            return None
        return "지지" if curr_close >= line_val else "이탈"

    ma20_status = _line_status(ma20)
    ma60_status = _line_status(ma60)
    ma120_status = _line_status(ma120)
    baseline_status = {
        "short": {"label": "단기 (MA20)", "price": round(ma20, 2) if ma20 is not None else None, "status": ma20_status},
        "mid": {"label": "중기 (MA60)", "price": round(ma60, 2) if ma60 is not None else None, "status": ma60_status},
        "long": {"label": "장기 (MA120)", "price": round(ma120, 2) if ma120 is not None else None, "status": ma120_status},
    }

    # 4) 최근 20거래일 상승·하락 파동 기간 비율(리듬)
    diff_20 = close.diff().tail(20).dropna()
    up_days_20 = int((diff_20 > 0).sum())
    down_days_20 = int((diff_20 < 0).sum())
    flat_days_20 = int((diff_20 == 0).sum())
    active_days = up_days_20 + down_days_20
    up_ratio_20_pct = round((up_days_20 / active_days) * 100.0, 1) if active_days > 0 else None
    down_ratio_20_pct = round((down_days_20 / active_days) * 100.0, 1) if active_days > 0 else None

    # 5) 최근 60거래일 전·후반부 저점 연결 대각선 추세선(단순 근사치)
    trendline_60d: dict[str, Any] = {
        "available": False,
        "start_date": None,
        "start_price": None,
        "mid_date": None,
        "mid_price": None,
        "end_date": None,
        "end_price": None,
        "slope_per_bar": None,
        "direction": None,
        "is_uptrend": None,
        "above_trendline": None,
    }
    df_60 = work.tail(60)
    if len(df_60) >= 20 and curr_close is not None:
        half = len(df_60) // 2
        first_half = df_60.iloc[:half]
        second_half = df_60.iloc[half:]
        first_lows = pd.to_numeric(first_half["Low"], errors="coerce").to_numpy(dtype=float)
        second_lows = pd.to_numeric(second_half["Low"], errors="coerce").to_numpy(dtype=float)
        if not np.all(np.isnan(first_lows)) and not np.all(np.isnan(second_lows)):
            rel_pos1 = int(np.nanargmin(first_lows))
            rel_pos2 = int(np.nanargmin(second_lows))
            pos1 = rel_pos1
            pos2 = half + rel_pos2
            date1 = first_half.index[rel_pos1]
            date2 = second_half.index[rel_pos2]
            low1 = _safe_float(first_lows[rel_pos1])
            low2 = _safe_float(second_lows[rel_pos2])
            if low1 is not None and low2 is not None and pos2 > pos1:
                slope = (low2 - low1) / float(pos2 - pos1)
                last_pos = len(df_60) - 1
                proj_end = low1 + slope * float(last_pos - pos1)
                trendline_60d = {
                    "available": True,
                    "start_date": pd.Timestamp(date1).strftime("%Y-%m-%d"),
                    "start_price": round(low1, 2),
                    "mid_date": pd.Timestamp(date2).strftime("%Y-%m-%d"),
                    "mid_price": round(low2, 2),
                    "end_date": pd.Timestamp(df_60.index[-1]).strftime("%Y-%m-%d"),
                    "end_price": round(proj_end, 2),
                    "slope_per_bar": round(slope, 4),
                    "direction": "상승 추세선" if slope > 0 else "하락 추세선",
                    "is_uptrend": bool(slope > 0),
                    "above_trendline": bool(curr_close >= proj_end),
                }

    # ------------------------------------------------------------------
    # 테스타 3줄 차트 핵심 기법 4가지
    # ------------------------------------------------------------------

    # 6) 5일선 눌림목 재돌파 타점
    prev_close = _safe_float(close.iloc[-2]) if len(close) >= 2 else None
    prev_ma5 = _safe_float(work["MA5"].iloc[-2]) if len(work) >= 2 else None
    is_ma5_rebreak = bool(
        prev_close is not None
        and prev_ma5 is not None
        and curr_close is not None
        and ma5 is not None
        and (prev_close < prev_ma5)
        and (curr_close > ma5)
        and is_bullish_candle
        and (ma_alignment == "정배열" or (ma20 is not None and ma5 > ma20))
    )

    # 7) 장기 기준선 기울기 (MA60·MA75·MA120: 5거래일 전 대비 우상향/우하향) + 가짜 반등 필터
    def _ma_slope_5d(col_name: str) -> str | None:
        if len(work) < 6 or col_name not in work.columns:
            return None
        cur_v = _safe_float(work[col_name].iloc[-1])
        prev5_v = _safe_float(work[col_name].iloc[-6])
        if cur_v is None or prev5_v is None:
            return None
        return "우상향" if cur_v > prev5_v else "우하향"

    ma60_slope = _ma_slope_5d("MA60")
    ma75_slope = _ma_slope_5d("MA75")
    ma120_slope = _ma_slope_5d("MA120")
    # 주가가 양봉이더라도 장기선(MA75 또는 MA120)이 우하향이면 가짜 반등 주의
    fake_bounce_warning = bool(ma75_slope == "우하향" or ma120_slope == "우하향")

    # 8) 1차 분할 익절가(resist_target) & 추적 손절매(trailing_stop) 기초 후보 계산
    high_60d = _safe_float(high.tail(60).max()) if not high.empty else None
    high_120d = _safe_float(high.tail(120).max()) if not high.empty else None
    upper_poc = _find_upper_poc_price(work, curr_close, bins=25)

    resist_target: float | None = None
    resist_target_basis: str | None = None
    if curr_close is not None:
        if upper_poc is not None and upper_poc > curr_close and (high_60d is None or upper_poc <= high_60d):
            resist_target = round(upper_poc, 2)
            resist_target_basis = "상단 최대 매물대(POC)"
        elif high_60d is not None and high_60d > curr_close:
            resist_target = round(high_60d, 2)
            resist_target_basis = "최근 60거래일 전고점"
        elif upper_poc is not None and upper_poc > curr_close:
            resist_target = round(upper_poc, 2)
            resist_target_basis = "상단 최대 매물대(POC)"
        elif high_60d is not None:
            resist_target = round(high_60d, 2)
            resist_target_basis = "최근 60거래일 전고점 (신고가 구간)"

    low_15d = _safe_float(low.tail(15).min()) if not low.empty else None
    trailing_stop = round(low_15d * 0.99, 2) if (low_15d is not None and low_15d > 0) else None

    # 9) 손익비(Risk/Reward Ratio) 자동 계산
    reward: float | None = None
    risk: float | None = None
    reward_pct: float | None = None
    risk_pct: float | None = None
    rr_ratio: float | None = None
    rr_judgment = "손익비 부족"
    is_rr_attractive = False

    if curr_close is not None and resist_target is not None:
        reward = round(resist_target - curr_close, 2)
        if curr_close > 0:
            reward_pct = round((reward / curr_close) * 100.0, 2)

    if curr_close is not None and trailing_stop is not None:
        risk = round(curr_close - trailing_stop, 2)
        if curr_close > 0:
            risk_pct = round((risk / curr_close) * 100.0, 2)

    if reward is not None and risk is not None and risk > 0:
        rr_ratio = round(reward / risk, 2)
        if rr_ratio >= 1.5:
            rr_judgment = f"진입 매력 (1:{rr_ratio:.2f})"
            is_rr_attractive = True
        else:
            rr_judgment = "손익비 부족"
            is_rr_attractive = False
    else:
        rr_ratio = None
        rr_judgment = "손익비 부족"
        is_rr_attractive = False

    return {
        "ma5": round(ma5, 2) if ma5 is not None else None,
        "ma20": round(ma20, 2) if ma20 is not None else None,
        "ma25": round(ma25, 2) if ma25 is not None else None,
        "ma60": round(ma60, 2) if ma60 is not None else None,
        "ma75": round(ma75, 2) if ma75 is not None else None,
        "ma120": round(ma120, 2) if ma120 is not None else None,
        "ma_alignment": ma_alignment,
        "is_early_golden": is_early_golden,
        "ma_convergence_pct": ma_convergence_pct,
        "vol_prev_ratio_pct": vol_prev_ratio_pct,
        "vol_ma20_ratio_pct": vol_ma20_ratio_pct,
        "is_convergence_breakout": is_convergence_breakout,
        "ma20_status": ma20_status,
        "ma60_status": ma60_status,
        "ma120_status": ma120_status,
        "baseline_status": baseline_status,
        "up_days_20": up_days_20,
        "down_days_20": down_days_20,
        "flat_days_20": flat_days_20,
        "up_ratio_20_pct": up_ratio_20_pct,
        "down_ratio_20_pct": down_ratio_20_pct,
        "rhythm_20_text": f"상승 {up_days_20}일 / 하락 {down_days_20}일",
        "trendline_60d": trendline_60d,
        # 테스타 4대 포인트
        "is_ma5_rebreak": is_ma5_rebreak,
        "ma60_slope": ma60_slope,
        "ma75_slope": ma75_slope,
        "ma120_slope": ma120_slope,
        "fake_bounce_warning": fake_bounce_warning,
        "high_60d": round(high_60d, 2) if high_60d is not None else None,
        "high_120d": round(high_120d, 2) if high_120d is not None else None,
        "upper_poc": round(upper_poc, 2) if upper_poc is not None else None,
        "resist_target": resist_target,
        "resist_target_basis": resist_target_basis,
        "low_15d": round(low_15d, 2) if low_15d is not None else None,
        "trailing_stop": trailing_stop,
        "reward": reward,
        "risk": risk,
        "reward_pct": reward_pct,
        "risk_pct": risk_pct,
        "rr_ratio": rr_ratio,
        "rr_judgment": rr_judgment,
        "is_rr_attractive": is_rr_attractive,
    }


_BENCHMARK_CACHE: dict[str, tuple[float, pd.Series]] = {}
_BENCHMARK_CACHE_TTL = 1800.0  # 30분


def _fetch_benchmark_close(ticker: str) -> pd.Series | None:
    """코스피(^KS11) / 나스닥(^IXIC) 최근 1년 일봉 종가를 메모리에 캐싱해 반환합니다."""
    now = time.time()
    cached = _BENCHMARK_CACHE.get(ticker)
    if cached is not None and (now - cached[0]) < _BENCHMARK_CACHE_TTL:
        return cached[1]

    try:
        df = yf.Ticker(ticker).history(period="1y", interval="1d", auto_adjust=True)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
        if "Close" not in df.columns:
            return None
        s = pd.to_numeric(df["Close"], errors="coerce").dropna()
        if s.empty:
            return None
        if isinstance(s.index, pd.DatetimeIndex) and s.index.tz is not None:
            s.index = s.index.tz_localize(None)
        s = s.sort_index()
        _BENCHMARK_CACHE[ticker] = (now, s)
        return s
    except Exception:
        return None


def _calc_period_return(series: pd.Series, lookback: int) -> float | None:
    """최근 lookback 거래일 수익률(%)을 안전하게 계산합니다."""
    if series is None or len(series) <= lookback:
        return None
    curr = _safe_float(series.iloc[-1])
    base = _safe_float(series.iloc[-(lookback + 1)])
    if curr is None or base is None or base <= 0:
        return None
    return round(((curr - base) / base) * 100.0, 2)


def calculate_relative_strength(price_df: pd.DataFrame, market: str) -> dict[str, Any]:
    """
    시장 대비 상대강도(RS): 국내는 코스피(^KS11), 미국은 나스닥(^IXIC)과
    최근 20거래일·60거래일 수익률을 비교해 초과 성과(%)와 주도주 여부를 판별합니다.
    """
    bench_ticker = "^KS11" if market == "KR" else "^IXIC"
    bench_name = "코스피" if market == "KR" else "나스닥"
    empty = {
        "rs_benchmark": bench_name,
        "rs_stock_20d": None,
        "rs_bench_20d": None,
        "rs_excess_20d": None,
        "rs_stock_60d": None,
        "rs_bench_60d": None,
        "rs_excess_60d": None,
        "rs_status": None,
        "is_rs_strong": False,
    }
    try:
        if price_df is None or price_df.empty or "Close" not in price_df.columns:
            return empty
        stock_close = pd.to_numeric(price_df["Close"], errors="coerce").dropna()
        bench_close = _fetch_benchmark_close(bench_ticker)
        if stock_close.empty or bench_close is None or bench_close.empty:
            return empty

        last_dt = stock_close.index[-1]
        bench_aligned = bench_close[bench_close.index <= last_dt]
        if bench_aligned.empty:
            bench_aligned = bench_close

        s_20 = _calc_period_return(stock_close, 20)
        b_20 = _calc_period_return(bench_aligned, 20)
        s_60 = _calc_period_return(stock_close, 60)
        b_60 = _calc_period_return(bench_aligned, 60)

        ex_20 = round(s_20 - b_20, 2) if (s_20 is not None and b_20 is not None) else None
        ex_60 = round(s_60 - b_60, 2) if (s_60 is not None and b_60 is not None) else None

        if ex_20 is None:
            status = None
            is_strong = False
        elif ex_20 >= 5.0:
            status = "시장 대비 강함 (주도주 후보)"
            is_strong = True
        elif ex_20 <= -5.0:
            status = "시장 대비 약함"
            is_strong = False
        else:
            status = "시장 유사"
            is_strong = False

        return {
            "rs_benchmark": bench_name,
            "rs_stock_20d": s_20,
            "rs_bench_20d": b_20,
            "rs_excess_20d": ex_20,
            "rs_stock_60d": s_60,
            "rs_bench_60d": b_60,
            "rs_excess_60d": ex_60,
            "rs_status": status,
            "is_rs_strong": is_strong,
        }
    except Exception:
        return empty


def _format_trading_value(val: float | None, market: str | None) -> str:
    """거래대금을 국내는 '억 원(조/억)', 미국은 '백만 달러($M)' 단위로 포맷팅합니다."""
    if val is None or np.isnan(val) or np.isinf(val) or val <= 0:
        return "조회 불가"
    if market == "KR":
        eok = val / 1e8
        if eok >= 10000.0:
            jo = int(eok // 10000)
            rem_eok = eok % 10000.0
            return f"{jo:,}조 {rem_eok:,.0f}억 원"
        if eok >= 100.0:
            return f"{eok:,.0f}억 원"
        return f"{eok:,.1f}억 원"
    million = val / 1e6
    return f"${million:,.1f}M"


def calculate_indicators(df: pd.DataFrame, market: str | None = None) -> dict[str, Any]:
    """
    일봉 OHLCV DataFrame으로부터 추세 및 기술적 지표를 계산합니다.
    - 현재가, 기준일
    - 52주 최고가, 52주 MDD(기간 내 최대 낙폭), 52주 고점 대비 현재 낙폭
    - 월봉 10이평선, 주봉 10이평선, 일봉 240이평선
    - RSI(14), MACD (선, 시그널, 히스토그램, 직전 히스토그램)
    - 볼린저 밴드(20, 2): 상단, 중단, 하단, %B
    """
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    last_date = df.index[-1]
    current_price = float(close.iloc[-1])

    # --- 52주 MDD (최근 365일 기준) ---
    cutoff_52w = last_date - dt.timedelta(days=365)
    df_52w = df[df.index >= cutoff_52w]
    if df_52w.empty:
        df_52w = df.tail(252)

    close_52w = df_52w["Close"].astype(float)
    high_52w_series = df_52w["High"].astype(float)
    high_52w = float(high_52w_series.max())

    # 기간 내 최대 낙폭 (MDD): 누적 고점 대비 하락률의 최소값 (음수 %)
    cum_max_52w = close_52w.cummax()
    dd_series = (close_52w - cum_max_52w) / cum_max_52w * 100.0
    mdd_52w = float(dd_series.min())

    # 52주 최고가 대비 현재 낙폭 (음수 %)
    drawdown_from_52w_high = (current_price - high_52w) / high_52w * 100.0 if high_52w > 0 else 0.0

    # --- 이동평균선 (월봉 10MA, 주봉 10MA, 일봉 240MA) ---
    monthly_close = close.resample("ME").last().dropna()
    ma10_monthly_series = monthly_close.rolling(window=10).mean()
    ma10_monthly = _safe_float(ma10_monthly_series.iloc[-1]) if len(ma10_monthly_series) >= 10 else None

    weekly_close = close.resample("W-FRI").last().dropna()
    ma10_weekly_series = weekly_close.rolling(window=10).mean()
    ma10_weekly = _safe_float(ma10_weekly_series.iloc[-1]) if len(ma10_weekly_series) >= 10 else None

    ma240_daily_series = close.rolling(window=240).mean()
    ma240_daily = _safe_float(ma240_daily_series.iloc[-1]) if len(close) >= 240 else None

    # --- RSI(14) (Wilder Smoothing) ---
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi_series = 100.0 - (100.0 / (1.0 + rs))
    # avg_loss가 0이고 avg_gain > 0이면 RSI = 100
    rsi_series = rsi_series.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)
    rsi_14 = _safe_float(rsi_series.iloc[-1])
    rsi_14_prev = _safe_float(rsi_series.iloc[-2]) if len(rsi_series) >= 2 else None

    # --- RSI 하락 다이버전스 경고 (최근 30거래일 전반부 vs 후반부) ---
    is_rsi_bear_div = False
    rsi_bear_div_label: str | None = None
    rsi_div_detail: str | None = None
    if len(df) >= 30:
        high_30 = high.tail(30)
        rsi_30 = rsi_series.tail(30)
        first_high_max = _safe_float(high_30.iloc[:15].max())
        second_high_max = _safe_float(high_30.iloc[15:].max())
        first_rsi_max = _safe_float(rsi_30.iloc[:15].max())
        second_rsi_max = _safe_float(rsi_30.iloc[15:].max())
        if (
            first_high_max is not None
            and second_high_max is not None
            and first_high_max > 0
            and first_rsi_max is not None
            and second_rsi_max is not None
        ):
            if (second_high_max >= first_high_max * 0.99) and (second_rsi_max <= first_rsi_max - 5.0):
                is_rsi_bear_div = True
                rsi_bear_div_label = "⚠️ 고점 힘 빠짐(하락 다이버전스) 주의"
            rsi_div_detail = f"RSI 고점 {first_rsi_max:.1f} → {second_rsi_max:.1f}"

    # --- 고점 '일중 전환' 1차 매도 경고 (최근 3거래일 이내) ---
    is_key_reversal = False
    key_reversal_date: str | None = None
    key_reversal_label: str | None = None
    open_series = df["Open"].astype(float)
    vol_series = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0).astype(float)
    if len(df) >= 4:
        start_idx = max(1, len(df) - 3)
        for i in range(start_idx, len(df)):
            win_start = max(0, i - 19)
            high_20d_i = _safe_float(high.iloc[win_start : i + 1].max())
            d_high = _safe_float(high.iloc[i])
            d_open = _safe_float(open_series.iloc[i])
            d_close = _safe_float(close.iloc[i])
            d_vol = _safe_float(vol_series.iloc[i])
            p_vol = _safe_float(vol_series.iloc[i - 1])
            if (
                high_20d_i is not None
                and high_20d_i > 0
                and d_high is not None
                and d_open is not None
                and d_open > 0
                and d_close is not None
                and d_vol is not None
                and p_vol is not None
                and p_vol > 0
                and (d_high >= high_20d_i * 0.98)
                and (d_close < d_open * 0.97)
                and (d_vol >= p_vol * 1.5)
            ):
                is_key_reversal = True
                key_reversal_date = pd.Timestamp(df.index[i]).strftime("%Y-%m-%d")
                key_reversal_label = "🚨 고점 대량거래 음봉(1차 매도 경고)"
                break

    # --- MA200 및 RSI(2) < 5 단기 급락 눌림목 기회 신호 (래리 코너스, 200일선 위 필수) ---
    ma200_series = df["MA200"].astype(float) if "MA200" in df.columns else close.rolling(window=200).mean()
    ma200 = _safe_float(ma200_series.iloc[-1]) if len(close) >= 200 else None

    avg_gain_2 = gain.ewm(alpha=1 / 2, min_periods=2, adjust=False).mean()
    avg_loss_2 = loss.ewm(alpha=1 / 2, min_periods=2, adjust=False).mean()
    rs_2 = avg_gain_2 / avg_loss_2.replace(0, np.nan)
    rsi2_series = 100.0 - (100.0 / (1.0 + rs_2))
    rsi2_series = rsi2_series.where(~((avg_loss_2 == 0) & (avg_gain_2 > 0)), 100.0)
    rsi2_series = rsi2_series.where(~((avg_loss_2 == 0) & (avg_gain_2 == 0)), 50.0)
    rsi_2 = _safe_float(rsi2_series.iloc[-1])

    # 반드시 종가 > MA200(상승 추세) AND RSI(2) < 5 동시 충족 시에만 True
    is_rsi2_dip = bool(
        ma200 is not None
        and rsi_2 is not None
        and (current_price > ma200)
        and (rsi_2 < 5.0)
    )
    rsi2_dip_label = "⚡ 상승 추세 중 단기 급락 기회 (RSI(2) < 5)" if is_rsi2_dip else None
    rsi2_time_stop_note = (
        "단기 반등 진입 시 5일선 위로 회복하면 청산하고, 10거래일 내에 못 올라오면 정리(시간 손절)를 권장합니다."
        if is_rsi2_dip
        else None
    )

    # --- 거래대금 (Close * Volume) 및 20일 평균 대비 비율(%) ---
    tv_series = (close * vol_series).replace([np.inf, -np.inf], np.nan)
    tv_today = _safe_float(tv_series.iloc[-1])
    tv_ma20 = _safe_float(tv_series.rolling(window=20).mean().iloc[-1]) if len(tv_series) >= 20 else None
    trading_value_ratio_pct = (
        round((tv_today / tv_ma20) * 100.0, 2)
        if (tv_today is not None and tv_ma20 is not None and tv_ma20 > 0)
        else None
    )
    trading_value_str = _format_trading_value(tv_today, market)

    # ------------------------------------------------------------------
    # 신규 7대 실전 포인트 (캔들 3가지 + 추세·돌파·청산·갭·ATR 4가지)
    # ------------------------------------------------------------------
    low_series = df["Low"].astype(float)
    ma10_daily_series = df["MA10"].astype(float) if "MA10" in df.columns else close.rolling(window=10).mean()
    ma20_daily_series = df["MA20"].astype(float) if "MA20" in df.columns else close.rolling(window=20).mean()
    ma10_daily = _safe_float(ma10_daily_series.iloc[-1]) if len(close) >= 10 else None
    ma20_daily = _safe_float(ma20_daily_series.iloc[-1]) if len(close) >= 20 else None

    c_open = _safe_float(open_series.iloc[-1])
    c_high = _safe_float(high.iloc[-1])
    c_low = _safe_float(low_series.iloc[-1])
    c_close = _safe_float(close.iloc[-1])

    # 1) 저점 망치형(해머) / 잠자리형 도지 + 다음 날 고가 돌파 확인
    is_hammer_confirmed = False
    hammer_label: str | None = None
    prev_hammer_high: float | None = None
    if len(df) >= 2 and c_close is not None:
        p_o = _safe_float(open_series.iloc[-2])
        p_h = _safe_float(high.iloc[-2])
        p_l = _safe_float(low_series.iloc[-2])
        p_c = _safe_float(close.iloc[-2])
        win_start_prev = max(0, len(df) - 21)
        low_20_prev = _safe_float(low_series.iloc[win_start_prev : len(df) - 1].min())
        if (
            p_o is not None
            and p_h is not None
            and p_l is not None
            and p_c is not None
            and low_20_prev is not None
            and low_20_prev > 0
            and p_h >= p_l
        ):
            p_range = p_h - p_l
            p_body = abs(p_c - p_o)
            p_lower_wick = min(p_o, p_c) - p_l
            near_low_20 = p_l <= low_20_prev * 1.03
            is_prev_hammer = False
            if p_range > 0:
                if p_body == 0:
                    is_prev_hammer = (p_lower_wick / p_range) >= 0.70
                else:
                    is_prev_hammer = p_lower_wick >= (p_body * 2.0)
            if near_low_20 and is_prev_hammer:
                prev_hammer_high = round(p_h, 2)
                if c_close > p_h:
                    is_hammer_confirmed = True
                    hammer_label = "🔨 저점 반전 확인(망치형 고가 돌파)"

    high_10d = _safe_float(high.tail(10).max()) if not high.empty else None

    # 2) 고점 유성형(슈팅스타) / 비석형 도지 경고
    is_shooting_star_warn = False
    shooting_star_label: str | None = None
    high_20_curr = _safe_float(high.tail(20).max())
    if (
        c_open is not None
        and c_high is not None
        and c_low is not None
        and c_close is not None
        and high_20_curr is not None
        and high_20_curr > 0
        and c_high >= c_low
    ):
        c_range = c_high - c_low
        c_body = abs(c_close - c_open)
        c_upper_wick = c_high - max(c_open, c_close)
        near_high_20 = c_high >= high_20_curr * 0.98
        is_shooting_shape = False
        if c_range > 0:
            if c_body == 0:
                is_shooting_shape = (c_upper_wick / c_range) >= 0.70
            else:
                is_shooting_shape = c_upper_wick >= (c_body * 2.0)
        if near_high_20 and is_shooting_shape:
            is_shooting_star_warn = True
            shooting_star_label = "🌠 고점 윗꼬리 반전 경고(유성형)"

    # 3) 상승형 마루보즈 (꼬리 짧은 강한 양봉)
    is_bull_marubozu = False
    marubozu_label: str | None = None
    if c_open is not None and c_high is not None and c_low is not None and c_close is not None:
        c_range = c_high - c_low
        if c_close > c_open and c_range > 0 and ((c_close - c_open) / c_range) >= 0.80:
            is_bull_marubozu = True
            marubozu_label = "💪 강한 매수세 마감(마루보즈)"

    # 4) 쿨라매기 '10·20일선 서핑 + 변동성 축소' 돌파 필터
    is_kullamagi_setup = False
    kullamagi_label: str | None = None
    if len(df) >= 20 and c_close is not None and ma10_daily is not None and ma20_daily is not None:
        df_60_k = df.tail(60)
        low_60_k = _safe_float(df_60_k["Low"].astype(float).min())
        high_60_k = _safe_float(df_60_k["High"].astype(float).max())
        recent_10 = df.tail(10)
        prev_10 = df.iloc[-20:-10]
        rec_low = _safe_float(recent_10["Low"].astype(float).min())
        prv_low = _safe_float(prev_10["Low"].astype(float).min())
        rec_rng = _safe_float((recent_10["High"].astype(float) - recent_10["Low"].astype(float)).mean())
        prv_rng = _safe_float((prev_10["High"].astype(float) - prev_10["Low"].astype(float)).mean())
        if (
            low_60_k is not None
            and low_60_k > 0
            and high_60_k is not None
            and rec_low is not None
            and prv_low is not None
            and rec_rng is not None
            and prv_rng is not None
        ):
            rally_60_pct = ((high_60_k - low_60_k) / low_60_k) * 100.0
            if (
                rally_60_pct >= 30.0
                and rec_low > prv_low
                and rec_rng < prv_rng
                and c_close > ma10_daily
                and c_close > ma20_daily
            ):
                is_kullamagi_setup = True
                kullamagi_label = "🌊 10·20일선 서핑(돌파 준비 완료)"

    # 5) 종가 < 10일선 이탈 청산 기준가
    if ma10_daily is not None:
        ma10_exit_price: float | None = float(round(ma10_daily)) if market == "KR" else round(ma10_daily, 2)
    else:
        ma10_exit_price = None

    # 6) 갭상승 양봉 / 갭하락 음봉 강도 판별
    gap_signal = "보통"
    if len(df) >= 2 and c_open is not None and c_close is not None:
        prev_c_gap = _safe_float(close.iloc[-2])
        if prev_c_gap is not None and prev_c_gap > 0:
            if c_open > prev_c_gap * 1.005 and c_close > c_open:
                gap_signal = "🚀 갭상승 양봉(강한 매수세)"
            elif c_open < prev_c_gap * 0.995 and c_close < c_open:
                gap_signal = "📉 갭하락 음봉(약한 흐름)"

    # 7) ATR(14) 및 일평균 변동폭 비율(%)
    prev_close_s = close.shift(1)
    tr_s = pd.concat(
        [
            (high - low_series),
            (high - prev_close_s).abs(),
            (low_series - prev_close_s).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = _safe_float(tr_s.rolling(window=14).mean().iloc[-1]) if len(tr_s) >= 14 else None
    atr_14_pct = round((atr_14 / current_price) * 100.0, 2) if (atr_14 is not None and current_price > 0) else None

    # --- MACD(12, 26, 9) ---
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal

    macd_val = _safe_float(macd_line.iloc[-1])
    macd_sig_val = _safe_float(macd_signal.iloc[-1])
    macd_hist_val = _safe_float(macd_hist.iloc[-1])
    macd_hist_prev = _safe_float(macd_hist.iloc[-2]) if len(macd_hist) >= 2 else None

    # --- 볼린저 밴드(20, 2) ---
    bb_mid_series = close.rolling(window=20).mean()
    bb_std_series = close.rolling(window=20).std(ddof=0)
    bb_upper_series = bb_mid_series + 2.0 * bb_std_series
    bb_lower_series = bb_mid_series - 2.0 * bb_std_series

    bb_upper = _safe_float(bb_upper_series.iloc[-1])
    bb_mid = _safe_float(bb_mid_series.iloc[-1])
    bb_lower = _safe_float(bb_lower_series.iloc[-1])
    if bb_upper is not None and bb_lower is not None and (bb_upper - bb_lower) > 0:
        bb_pct_b = (current_price - bb_lower) / (bb_upper - bb_lower)
    else:
        bb_pct_b = None

    ma_diag = calculate_ma_diagnostics(df)

    result = {
        "as_of_date": last_date.strftime("%Y-%m-%d"),
        "data_points": len(df),
        "current_price": round(current_price, 2),
        "high_52w": round(high_52w, 2),
        "mdd_52w": round(mdd_52w, 2),
        "drawdown_from_52w_high": round(drawdown_from_52w_high, 2),
        "ma10_monthly": round(ma10_monthly, 2) if ma10_monthly is not None else None,
        "ma10_weekly": round(ma10_weekly, 2) if ma10_weekly is not None else None,
        "ma200": round(ma200, 2) if ma200 is not None else None,
        "ma240_daily": round(ma240_daily, 2) if ma240_daily is not None else None,
        "rsi_14": round(rsi_14, 2) if rsi_14 is not None else None,
        "rsi_14_prev": round(rsi_14_prev, 2) if rsi_14_prev is not None else None,
        "high_10d": round(high_10d, 2) if high_10d is not None else None,
        "prev_hammer_high": prev_hammer_high,
        "rsi_2": round(rsi_2, 2) if rsi_2 is not None else None,
        "is_rsi2_dip": is_rsi2_dip,
        "rsi2_dip_label": rsi2_dip_label,
        "rsi2_time_stop_note": rsi2_time_stop_note,
        "trading_value": round(tv_today, 2) if tv_today is not None else None,
        "trading_value_str": trading_value_str,
        "trading_value_ratio_pct": trading_value_ratio_pct,
        "macd": round(macd_val, 4) if macd_val is not None else None,
        "macd_signal": round(macd_sig_val, 4) if macd_sig_val is not None else None,
        "macd_hist": round(macd_hist_val, 4) if macd_hist_val is not None else None,
        "macd_hist_prev": round(macd_hist_prev, 4) if macd_hist_prev is not None else None,
        "bb_upper": round(bb_upper, 2) if bb_upper is not None else None,
        "bb_mid": round(bb_mid, 2) if bb_mid is not None else None,
        "bb_lower": round(bb_lower, 2) if bb_lower is not None else None,
        "bb_pct_b": round(bb_pct_b, 4) if bb_pct_b is not None else None,
        "is_rsi_bear_div": is_rsi_bear_div,
        "rsi_bear_div_label": rsi_bear_div_label,
        "rsi_div_detail": rsi_div_detail,
        "is_key_reversal": is_key_reversal,
        "key_reversal_date": key_reversal_date,
        "key_reversal_label": key_reversal_label,
        # 신규 7대 포인트 (캔들 3 + 추세·청산·갭·ATR 4)
        "ma10_daily": round(ma10_daily, 2) if ma10_daily is not None else None,
        "ma10_exit_price": ma10_exit_price,
        "is_hammer_confirmed": is_hammer_confirmed,
        "hammer_label": hammer_label,
        "is_shooting_star_warn": is_shooting_star_warn,
        "shooting_star_label": shooting_star_label,
        "is_bull_marubozu": is_bull_marubozu,
        "marubozu_label": marubozu_label,
        "is_kullamagi_setup": is_kullamagi_setup,
        "kullamagi_label": kullamagi_label,
        "gap_signal": gap_signal,
        "atr_14": round(atr_14, 2) if atr_14 is not None else None,
        "atr_14_pct": atr_14_pct,
    }
    result.update(ma_diag)
    if market is not None:
        result.update(calculate_relative_strength(df, market))
    return result


# ---------------------------------------------------------------------------
# 2-1. 글로벌·국내 대표 지수 월봉 10이평선 기반 시장 방향성
# ---------------------------------------------------------------------------

def fetch_market_overview() -> list[dict[str, Any]]:
    """
    코스피(^KS11), 코스닥(^KQ11), 나스닥(^IXIC), 필라델피아 반도체(^SOX)의 최근 2년치 일봉 데이터를
    yfinance로 조회한 뒤 월봉('ME') 리샘플링 및 월봉 10이평선(MA10)을 계산합니다.
    개별 지수 단위로 try-except 처리하여 일부 지수 오류 시에도 전체 흐름이 중단되지 않습니다.
    """
    indices = [
        ("코스피", "^KS11"),
        ("코스닥", "^KQ11"),
        ("나스닥", "^IXIC"),
        ("필라델피아 반도체", "^SOX"),
    ]
    results: list[dict[str, Any]] = []

    for name, ticker in indices:
        try:
            df = yf.Ticker(ticker).history(period="2y", interval="1d", auto_adjust=True)
            if df is None or df.empty:
                raise ValueError(f"지수 시세 데이터가 비어 있습니다: {ticker}")

            # yfinance 최신 버전 MultiIndex 컬럼 평탄화
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]

            if "Close" not in df.columns:
                raise KeyError(f"'Close' 컬럼이 존재하지 않습니다: {list(df.columns)}")

            close_series = pd.to_numeric(df["Close"], errors="coerce").dropna()
            if close_series.empty:
                raise ValueError(f"유효한 종가 데이터가 없습니다: {ticker}")

            if isinstance(close_series.index, pd.DatetimeIndex) and close_series.index.tz is not None:
                close_series.index = close_series.index.tz_localize(None)
            close_series = close_series.sort_index()

            monthly_close = close_series.resample("ME").last().dropna()
            if len(monthly_close) < 10:
                raise ValueError(f"월봉 10이평선 계산에 필요한 월봉 데이터가 부족합니다 ({len(monthly_close)}개월)")

            ma10_series = monthly_close.rolling(window=10).mean()
            curr_price = _safe_float(monthly_close.iloc[-1])
            ma10 = _safe_float(ma10_series.iloc[-1])

            if curr_price is None or ma10 is None or ma10 == 0:
                raise ValueError(f"현재가 또는 월봉 10이평선 계산 결과가 유효하지 않습니다: {ticker}")

            diff_pct = ((curr_price - ma10) / ma10) * 100.0
            results.append(
                {
                    "name": name,
                    "ticker": ticker,
                    "curr_price": round(curr_price, 2),
                    "ma10": round(ma10, 2),
                    "diff_pct": round(diff_pct, 2),
                    "is_bullish": bool(curr_price >= ma10),
                    "as_of_date": close_series.index[-1].strftime("%Y-%m-%d"),
                    "error": None,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "name": name,
                    "ticker": ticker,
                    "curr_price": None,
                    "ma10": None,
                    "diff_pct": None,
                    "is_bullish": None,
                    "as_of_date": None,
                    "error": str(exc),
                }
            )

    return results


# ---------------------------------------------------------------------------
# 2-1-1. 실시간 원/달러 환율 조회 (KRW=X)
# ---------------------------------------------------------------------------

def fetch_usd_krw_rate_with_status(default_rate: float = 1400.0) -> tuple[float, bool]:
    """
    yfinance 'KRW=X' 티커로 최근 5일 기준 실시간 원/달러 환율 종가를 조회합니다.
    반환값: (환율 소수점 1자리 float, 실시간 조회 성공 여부 bool)
    """
    try:
        df = yf.Ticker("KRW=X").history(period="5d")
        if df is None or df.empty:
            return round(float(default_rate), 1), False
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
        if "Close" not in df.columns:
            return round(float(default_rate), 1), False
        close_s = pd.to_numeric(df["Close"], errors="coerce").dropna()
        if close_s.empty:
            return round(float(default_rate), 1), False
        rate = _safe_float(close_s.iloc[-1])
        if rate is None or rate <= 0:
            return round(float(default_rate), 1), False
        return round(rate, 1), True
    except Exception:
        return round(float(default_rate), 1), False


def fetch_usd_krw_rate(default_rate: float = 1400.0) -> float:
    """
    yfinance 'KRW=X' 티커로 실시간 원/달러 환율(소수점 첫째 자리 반올림)을 반환합니다.
    네트워크 오류·휴장일·빈 데이터 시 default_rate(1400.0)를 반환합니다.
    """
    rate, _ = fetch_usd_krw_rate_with_status(default_rate=default_rate)
    return rate


# ---------------------------------------------------------------------------
# 2-2. 코스피·코스닥 거래대금 상위 종목 조회 (주도주 자동 발굴용)
# ---------------------------------------------------------------------------

_NOISE_KEYWORDS: tuple[str, ...] = (
    "KODEX",
    "TIGER",
    "KBSTAR",
    "ACE",
    "SOL",
    "PLUS",
    "RISE",
    "ETN",
    "스팩",
    "리츠",
    "인버스",
    "레버리지",
)


def _is_noise_or_preferred(ticker: str, name: str, exclude_preferred: bool = True) -> bool:
    """ETF/ETN/스팩/리츠/인버스/레버리지 및 우선주 노이즈 종목 여부를 판별합니다."""
    if not name or not ticker:
        return True
    upper_name = name.upper()
    for kw in _NOISE_KEYWORDS:
        if kw.upper() in upper_name:
            return True

    if exclude_preferred:
        stripped = name.strip()
        if stripped.endswith("우") or stripped.endswith("우B") or stripped.endswith("우선주"):
            return True
        if re.fullmatch(r"[0-9A-Z]{6}", ticker.strip(), flags=re.IGNORECASE) and not ticker.strip().endswith("0"):
            return True

    return False


def _fetch_top_tv_via_pykrx(markets: list[str], exclude_preferred: bool = True) -> list[dict[str, Any]]:
    """KRX_ID/KRX_PW 설정 시 pykrx로 최근 영업일 전 종목 거래대금 상위 목록을 조회합니다."""
    if not (os.getenv("KRX_ID", "").strip() and os.getenv("KRX_PW", "").strip()):
        return []

    from pykrx import stock

    biz_day = stock.get_nearest_business_day_in_a_week()
    items: list[dict[str, Any]] = []
    for mkt in markets:
        df = stock.get_market_ohlcv_by_ticker(biz_day, market=mkt)
        if df is None or df.empty or "거래대금" not in df.columns:
            continue
        df_sorted = df.sort_values(by="거래대금", ascending=False)
        mkt_kr = "코스피" if mkt == "KOSPI" else "코스닥"
        for ticker, row in df_sorted.iterrows():
            code = str(ticker).strip()
            name = str(stock.get_market_ticker_name(code) or "").strip()
            if _is_noise_or_preferred(code, name, exclude_preferred=exclude_preferred):
                continue
            tv = _safe_float(row.get("거래대금"))
            chg = _safe_float(row.get("등락률"))
            if tv is None or tv <= 0:
                continue
            items.append(
                {
                    "ticker": code,
                    "name": name,
                    "market": mkt_kr,
                    "trading_value": round(tv, 2),
                    "change_pct": round(chg, 2) if chg is not None else 0.0,
                }
            )
    return items


def _fetch_top_tv_via_naver(markets: list[str], top_n: int, exclude_preferred: bool = True) -> list[dict[str, Any]]:
    """pykrx 미인증/장애 시 네이버 금융 거래대금 상위(priceTop) API로 대체 조회합니다."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    }
    items: list[dict[str, Any]] = []
    # 노이즈/우선주 제외를 감안해 시장당 넉넉히 조회
    page_size = min(max(top_n * 4, 80), 100)

    for mkt in markets:
        mkt_kr = "코스피" if mkt == "KOSPI" else "코스닥"
        url = f"https://m.stock.naver.com/api/stocks/priceTop/{mkt}?page=1&pageSize={page_size}"
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code != 200:
            continue
        payload = resp.json()
        stocks = payload.get("stocks") if isinstance(payload, dict) else None
        if not isinstance(stocks, list):
            continue

        for entry in stocks:
            if not isinstance(entry, dict):
                continue
            end_type = str(entry.get("stockEndType") or "").lower()
            if end_type and end_type != "stock":
                continue
            code = str(entry.get("itemCode") or "").strip()
            name = str(entry.get("stockName") or "").strip()
            if _is_noise_or_preferred(code, name, exclude_preferred=exclude_preferred):
                continue

            tv_raw = entry.get("accumulatedTradingValueRaw")
            tv = _safe_float(tv_raw)
            if tv is None:
                tv_million = _safe_float(str(entry.get("accumulatedTradingValue") or "").replace(",", ""))
                tv = tv_million * 1e6 if tv_million is not None else None
            if tv is None or tv <= 0:
                continue

            chg = _safe_float(str(entry.get("fluctuationsRatio") or "").replace(",", ""))
            items.append(
                {
                    "ticker": code,
                    "name": name,
                    "market": mkt_kr,
                    "trading_value": round(tv, 2),
                    "change_pct": round(chg, 2) if chg is not None else 0.0,
                }
            )
    return items


def fetch_top_trading_value(
    market: str = "KOSPI",
    top_n: int = 20,
    exclude_preferred: bool = True,
) -> list[dict[str, Any]]:
    """
    최근 영업일 기준 코스피/코스닥(또는 ALL 합산) 거래대금 상위 top_n 종목을 반환합니다.
    ETF·ETN·스팩·리츠·인버스·레버리지 및 우선주(옵션) 노이즈 종목은 자동 제외합니다.
    네트워크 오류나 휴장일 예외 시 빈 리스트([])를 반환합니다.
    """
    try:
        mkt_key = (market or "KOSPI").strip().upper()
        if mkt_key == "ALL":
            markets = ["KOSPI", "KOSDAQ"]
        elif mkt_key in ("KOSPI", "KOSDAQ"):
            markets = [mkt_key]
        else:
            markets = ["KOSPI"]

        items: list[dict[str, Any]] = []
        try:
            items = _fetch_top_tv_via_pykrx(markets, exclude_preferred=exclude_preferred)
        except Exception:
            items = []

        if not items:
            items = _fetch_top_tv_via_naver(markets, top_n=top_n, exclude_preferred=exclude_preferred)

        if not items:
            return []

        # 종목코드 중복 제거 후 거래대금 내림차순 정렬
        dedup: dict[str, dict[str, Any]] = {}
        for item in items:
            tkr = item["ticker"]
            if tkr not in dedup or item["trading_value"] > dedup[tkr]["trading_value"]:
                dedup[tkr] = item

        ranked = sorted(dedup.values(), key=lambda x: x["trading_value"], reverse=True)
        return ranked[: max(1, int(top_n))]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# 3. 수급 데이터 (최근 20거래일 외국인·기관·개인 순매수)
# ---------------------------------------------------------------------------

def _fetch_investor_via_pykrx(ticker: str, trading_days: int = 20) -> dict[str, Any] | None:
    """pykrx로 최근 N거래일 외국인·기관·개인 순매수 금액(원)을 조회합니다."""
    from pykrx import stock

    end_date = dt.date.today()
    # 휴장일을 감안해 넉넉히 60일 구간 조회
    start_date = end_date - dt.timedelta(days=max(trading_days * 3, 60))
    df = stock.get_market_trading_value_by_date(
        start_date.strftime("%Y%m%d"),
        end_date.strftime("%Y%m%d"),
        ticker,
    )
    if df is None or df.empty:
        return None

    recent = df.tail(trading_days)
    # pykrx 컬럼명 대응 ('외국인합계' vs '외국인', '기관합계' vs '기관', '개인')
    def _pick_col(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str:
        for c in candidates:
            if c in frame.columns:
                return c
        raise KeyError(f"투자자 컬럼을 찾을 수 없습니다. 후보={candidates}, 실제={list(frame.columns)}")

    col_foreign = _pick_col(recent, ("외국인합계", "외국인"))
    col_inst = _pick_col(recent, ("기관합계", "기관"))
    col_retail = _pick_col(recent, ("개인",))

    foreign_sum = float(recent[col_foreign].sum())
    inst_sum = float(recent[col_inst].sum())
    retail_sum = float(recent[col_retail].sum())

    return {
        "available": True,
        "source": "pykrx",
        "trading_days": len(recent),
        "start_date": pd.to_datetime(recent.index[0]).strftime("%Y-%m-%d"),
        "end_date": pd.to_datetime(recent.index[-1]).strftime("%Y-%m-%d"),
        "unit": "KRW",
        "foreign": foreign_sum,
        "institutional": inst_sum,
        "retail": retail_sum,
        "note": None,
    }


def _fetch_investor_via_naver(ticker: str, trading_days: int = 20) -> dict[str, Any] | None:
    """
    pykrx가 KRX 로그인 정책 등으로 사용 불가할 때 네이버 금융 투자자별 매매동향에서
    최근 N거래일 외국인·기관·개인 순매수 금액(원)을 조회합니다.
    네이버 금융 모바일 API 및 웹 페이지를 순차 시도합니다.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Referer": f"https://finance.naver.com/item/frgn.naver?code={ticker}",
    }

    # 1) 네이버 모바일 증권 API (일별 외국인/기관 순매수 수량 + 종가 -> 금액 계산, 개인 = -(외국인+기관))
    # 먼저 네이버 증권 dealTrend API 확인
    try:
        rows: list[dict[str, Any]] = []
        page = 1
        while len(rows) < trading_days and page <= 5:
            url = f"https://m.stock.naver.com/api/stock/{ticker}/trend?pageSize=20&page={page}"
            resp = requests.get(url, headers=headers, timeout=10)
            if resp.status_code != 200:
                break
            data = resp.json()
            if not isinstance(data, list) or not data:
                break
            rows.extend(data)
            page += 1

        if rows:
            recent = rows[:trading_days]

            def _parse_num(v: Any) -> float:
                if v is None:
                    return 0.0
                s = str(v).replace(",", "").replace("+", "").strip()
                return float(s) if s else 0.0

            foreign_krw = 0.0
            inst_krw = 0.0
            retail_krw = 0.0
            used_direct_amount = False
            has_individual = False
            dates: list[str] = []

            for item in recent:
                bizdate = str(item.get("bizdate", ""))
                if len(bizdate) == 8:
                    dates.append(f"{bizdate[:4]}-{bizdate[4:6]}-{bizdate[6:8]}")
                close_px = _parse_num(item.get("closePrice"))
                f_vol = _parse_num(item.get("foreignerPureBuyQuant"))
                i_vol = _parse_num(item.get("organPureBuyQuant"))
                # 금액 필드가 직접 있으면 우선 사용, 없으면 순매수량 * 종가로 원화 환산
                if "foreignerPureBuyAmount" in item and item["foreignerPureBuyAmount"] is not None:
                    f_amt = _parse_num(item["foreignerPureBuyAmount"])
                    used_direct_amount = True
                else:
                    f_amt = f_vol * close_px

                if "organPureBuyAmount" in item and item["organPureBuyAmount"] is not None:
                    i_amt = _parse_num(item["organPureBuyAmount"])
                else:
                    i_amt = i_vol * close_px

                if "individualPureBuyAmount" in item and item["individualPureBuyAmount"] is not None:
                    r_amt = _parse_num(item["individualPureBuyAmount"])
                    has_individual = True
                elif "individualPureBuyQuant" in item and item["individualPureBuyQuant"] is not None:
                    r_amt = _parse_num(item["individualPureBuyQuant"]) * close_px
                    has_individual = True
                else:
                    r_amt = -(f_amt + i_amt)

                foreign_krw += f_amt
                inst_krw += i_amt
                retail_krw += r_amt

            if used_direct_amount:
                note = "네이버 금융 모바일 API 기준 (순매수 금액)"
            elif has_individual:
                note = "네이버 금융 모바일 API 기준 (일별 순매수 수량 × 일별 종가 원화 환산)"
            else:
                note = "네이버 금융 모바일 API 기준 (순매수 수량 × 일별 종가 환산; 개인은 -(외국인+기관) 추정)"
            return {
                "available": True,
                "source": "naver_mobile_api",
                "trading_days": len(recent),
                "start_date": min(dates) if dates else None,
                "end_date": max(dates) if dates else None,
                "unit": "KRW",
                "foreign": round(foreign_krw),
                "institutional": round(inst_krw),
                "retail": round(retail_krw),
                "note": note,
            }
    except Exception:
        pass

    return None


def fetch_investor_trading(ticker: str, market: str, trading_days: int = 20) -> dict[str, Any]:
    """
    최근 N거래일 외국인·기관·개인 순매수 금액을 조회합니다.
    미국 종목은 투자자별 수급 데이터가 없으므로 안전하게 예외 처리 결과를 반환합니다.
    """
    if market != "KR":
        return {
            "available": False,
            "source": None,
            "trading_days": trading_days,
            "start_date": None,
            "end_date": None,
            "unit": None,
            "foreign": None,
            "institutional": None,
            "retail": None,
            "note": f"미국({market}) 종목은 외국인·기관·개인 투자자별 순매수 데이터를 제공하지 않습니다.",
        }

    errors: list[str] = []
    has_krx_auth = bool(os.getenv("KRX_ID", "").strip() and os.getenv("KRX_PW", "").strip())

    # 1차: KRX 로그인 자격증명이 설정된 경우 pykrx 공식 순매수 거래대금 우선 시도
    if has_krx_auth:
        try:
            res = _fetch_investor_via_pykrx(ticker, trading_days=trading_days)
            if res is not None:
                return res
            errors.append("pykrx 반환 데이터 없음")
        except Exception as exc:
            errors.append(f"pykrx 오류: {exc}")
    else:
        errors.append("KRX_ID/KRX_PW 미설정으로 네이버 금융 API 사용")

    # 2차: 네이버 금융 API fallback
    try:
        res = _fetch_investor_via_naver(ticker, trading_days=trading_days)
        if res is not None:
            if errors:
                prev_note = res.get("note") or ""
                res["note"] = f"{prev_note} ({'; '.join(errors)})".strip()
            return res
        errors.append("네이버 금융 API 반환 데이터 없음")
    except Exception as exc:
        errors.append(f"네이버 금융 API 오류: {exc}")

    return {
        "available": False,
        "source": None,
        "trading_days": trading_days,
        "start_date": None,
        "end_date": None,
        "unit": "KRW",
        "foreign": None,
        "institutional": None,
        "retail": None,
        "note": f"수급 데이터 조회 실패: {'; '.join(errors)}",
    }


# ---------------------------------------------------------------------------
# 4. OpenDART 재무 지표 (영업이익·부채비율)
# ---------------------------------------------------------------------------

def _parse_dart_amount(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).replace(",", "").strip()
    if not s or s == "-":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _extract_account_amount(df: pd.DataFrame, account_names: list[str], account_ids: list[str] | None = None) -> float | None:
    """DART 재무제표 DataFrame에서 지정된 계정명/계정ID의 당기금액(thstrm_amount)을 추출합니다."""
    if df is None or df.empty:
        return None

    # 1) account_id 우선 매칭 (finstate_all 사용 시)
    if account_ids and "account_id" in df.columns:
        for aid in account_ids:
            hit = df[df["account_id"].astype(str).str.strip() == aid]
            if not hit.empty:
                amt = _parse_dart_amount(hit.iloc[0].get("thstrm_amount"))
                if amt is not None:
                    return amt

    # 2) account_nm 정확 매칭
    if "account_nm" in df.columns:
        names_norm = df["account_nm"].astype(str).str.replace(" ", "", regex=False).str.strip()
        for target in account_names:
            t_norm = target.replace(" ", "")
            hit = df[names_norm == t_norm]
            if not hit.empty:
                amt = _parse_dart_amount(hit.iloc[0].get("thstrm_amount"))
                if amt is not None:
                    return amt

        # 3) 부분 포함 매칭 (예: '영업이익(손실)')
        for target in account_names:
            t_norm = target.replace(" ", "")
            hit = df[names_norm.str.contains(re.escape(t_norm), na=False)]
            if not hit.empty:
                amt = _parse_dart_amount(hit.iloc[0].get("thstrm_amount"))
                if amt is not None:
                    return amt

    return None


def fetch_dart_financials(ticker: str, market: str, name: str = "") -> dict[str, Any]:
    """
    OpenDART API에서 최근 사업연도 기준 영업이익(원)과 부채비율(%)을 조회합니다.
    연결재무제표(CFS)를 우선 조회하고, 없으면 별도재무제표(OFS)를 사용합니다.
    미국 종목은 조회 대상이 아니므로 예외 처리 결과를 반환합니다.
    """
    if market != "KR":
        return {
            "available": False,
            "bsns_year": None,
            "reprt_name": None,
            "fs_div": None,
            "operating_income": None,
            "total_liabilities": None,
            "total_equity": None,
            "debt_ratio": None,
            "note": f"미국({market}) 종목은 OpenDART 국내 공시 재무 데이터 대상이 아닙니다.",
        }

    try:
        dart = _get_dart_client()
    except Exception as exc:
        return {
            "available": False,
            "bsns_year": None,
            "reprt_name": None,
            "fs_div": None,
            "operating_income": None,
            "total_liabilities": None,
            "total_equity": None,
            "debt_ratio": None,
            "note": f"OpenDART 초기화 실패: {exc}",
        }

    # 최신 보고서 탐색: 최근 3개년 사업보고서(11011) 우선 -> 없으면 3분기(11014)/반기(11012)
    current_year = dt.date.today().year
    candidates: list[tuple[int, str, str]] = [
        (current_year - 1, "11011", "사업보고서"),
        (current_year - 2, "11011", "사업보고서"),
        (current_year, "11014", "3분기보고서"),
        (current_year, "11012", "반기보고서"),
        (current_year - 3, "11011", "사업보고서"),
    ]

    last_error = None
    for year, reprt_code, reprt_name in candidates:
        try:
            df = dart.finstate(ticker, year, reprt_code=reprt_code)
        except Exception as exc:
            last_error = str(exc)
            continue

        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            continue

        # 연결(CFS) 우선, 없으면 별도(OFS)
        for fs_div in ("CFS", "OFS"):
            sub = df[df["fs_div"] == fs_div] if "fs_div" in df.columns else df
            if sub.empty:
                continue

            op_income = _extract_account_amount(
                sub,
                account_names=["영업이익", "영업이익(손실)"],
                account_ids=["dart_OperatingIncomeLoss"],
            )
            liabilities = _extract_account_amount(
                sub,
                account_names=["부채총계"],
                account_ids=["ifrs-full_Liabilities"],
            )
            equity = _extract_account_amount(
                sub,
                account_names=["자본총계"],
                account_ids=["ifrs-full_Equity"],
            )

            if op_income is not None and liabilities is not None and equity is not None and equity != 0:
                debt_ratio = (liabilities / equity) * 100.0
                return {
                    "available": True,
                    "bsns_year": year,
                    "reprt_name": reprt_name,
                    "fs_div": "연결(CFS)" if fs_div == "CFS" else "별도(OFS)",
                    "operating_income": round(op_income),
                    "total_liabilities": round(liabilities),
                    "total_equity": round(equity),
                    "debt_ratio": round(debt_ratio, 2),
                    "note": None,
                }

    return {
        "available": False,
        "bsns_year": None,
        "reprt_name": None,
        "fs_div": None,
        "operating_income": None,
        "total_liabilities": None,
        "total_equity": None,
        "debt_ratio": None,
        "note": f"OpenDART 재무제표에서 영업이익/부채비율을 찾지 못했습니다. ({last_error or '데이터 없음'})",
    }


# ---------------------------------------------------------------------------
# 5. 종합 시그널 판정: evaluate_signals()
# ---------------------------------------------------------------------------

def evaluate_signals(analysis: dict[str, Any]) -> dict[str, Any]:
    """
    추세, 모멘텀, 변동성, 수급(국내), 재무(국내)를 종합 평가해 최종 판정 결과를 반환합니다.
    """
    ind = analysis["indicators"]
    inv = analysis["investor_trading"]
    fin = analysis["dart_financials"]
    market = analysis["symbol"]["market"]

    price = ind["current_price"]
    checks: list[dict[str, Any]] = []
    score = 0
    max_score = 0

    def add_check(category: str, name: str, passed: bool | None, detail: str, weight: int = 1):
        nonlocal score, max_score
        if passed is None:
            status = "N/A"
        else:
            max_score += weight
            if passed:
                score += weight
                status = "긍정"
            else:
                status = "부정"
        checks.append(
            {
                "category": category,
                "name": name,
                "status": status,
                "weight": weight,
                "detail": detail,
            }
        )

    # 1) 추세 지표 (장기/중기 이평선 상회 여부)
    ma10_m = ind.get("ma10_monthly")
    if ma10_m is not None:
        add_check(
            "추세",
            "월봉 10이평선 상회",
            price > ma10_m,
            f"현재가 {price:,.2f} vs 월봉10MA {ma10_m:,.2f}",
            weight=2,
        )
    else:
        add_check("추세", "월봉 10이평선 상회", None, "데이터 부족")

    ma10_w = ind.get("ma10_weekly")
    if ma10_w is not None:
        add_check(
            "추세",
            "주봉 10이평선 상회",
            price > ma10_w,
            f"현재가 {price:,.2f} vs 주봉10MA {ma10_w:,.2f}",
            weight=1,
        )
    else:
        add_check("추세", "주봉 10이평선 상회", None, "데이터 부족")

    ma240_d = ind.get("ma240_daily")
    if ma240_d is not None:
        add_check(
            "추세",
            "일봉 240이평선 상회",
            price > ma240_d,
            f"현재가 {price:,.2f} vs 일봉240MA {ma240_d:,.2f}",
            weight=2,
        )
    else:
        add_check("추세", "일봉 240이평선 상회", None, "데이터 부족")

    # 2) 리스크: 52주 MDD
    mdd = ind.get("mdd_52w")
    dd_high = ind.get("drawdown_from_52w_high")
    if mdd is not None:
        add_check(
            "리스크",
            "52주 MDD 방어력 (> -40%)",
            mdd > -40.0,
            f"52주 MDD {mdd:.2f}% (52주 고점 대비 현재 {dd_high:.2f}%)",
            weight=1,
        )

    # 3) 모멘텀: RSI(14) & MACD 히스토그램
    rsi = ind.get("rsi_14")
    if rsi is not None:
        # 과매수(70 초과) 회피 및 과매도 탈출/적정 구간(30~70) 선호
        if rsi > 70:
            add_check("모멘텀", "RSI(14) 과열 여부", False, f"RSI {rsi:.2f} (과매수 구간 > 70)", weight=1)
        elif rsi < 30:
            add_check("모멘텀", "RSI(14) 과열 여부", True, f"RSI {rsi:.2f} (과매도 반등 관심 < 30)", weight=1)
        else:
            add_check("모멘텀", "RSI(14) 과열 여부", True, f"RSI {rsi:.2f} (적정 구간 30~70)", weight=1)

    macd_hist = ind.get("macd_hist")
    macd_hist_prev = ind.get("macd_hist_prev")
    if macd_hist is not None:
        rising = macd_hist_prev is not None and macd_hist > macd_hist_prev
        passed_macd = (macd_hist > 0) or rising
        trend_txt = "상승 전환/확대" if rising else "둔화/하락"
        add_check(
            "모멘텀",
            "MACD 히스토그램 추세",
            passed_macd,
            f"MACD Hist {macd_hist:+.4f} ({trend_txt})",
            weight=1,
        )

    # 4) 변동성: 볼린저 밴드 위치
    bb_upper = ind.get("bb_upper")
    bb_lower = ind.get("bb_lower")
    bb_pct_b = ind.get("bb_pct_b")
    if bb_upper is not None and bb_lower is not None and bb_pct_b is not None:
        if price > bb_upper:
            bb_passed = False
            bb_msg = f"상단 돌파 (%B={bb_pct_b:.2f}, 단기 과열 주의)"
        elif price < bb_lower:
            bb_passed = True
            bb_msg = f"하단 이탈 (%B={bb_pct_b:.2f}, 단기 과매도)"
        else:
            bb_passed = True
            bb_msg = f"밴드 내 안정 (%B={bb_pct_b:.2f})"
        add_check("변동성", "볼린저 밴드 위치", bb_passed, bb_msg, weight=1)

    # 5) 수급 (국내 종목)
    if market == "KR" and inv.get("available"):
        f_net = inv.get("foreign") or 0.0
        i_net = inv.get("institutional") or 0.0
        smart_money = f_net + i_net
        add_check(
            "수급",
            "최근 20일 외인+기관 순매수",
            smart_money > 0,
            f"외국인 {f_net/1e8:+,.1f}억 + 기관 {i_net/1e8:+,.1f}억 = {smart_money/1e8:+,.1f}억원",
            weight=2,
        )
    else:
        add_check("수급", "최근 20일 외인+기관 순매수", None, inv.get("note") or "데이터 미지원")

    # 6) 재무 (국내 종목 OpenDART)
    if market == "KR" and fin.get("available"):
        op_inc = fin.get("operating_income")
        debt_r = fin.get("debt_ratio")
        if op_inc is not None:
            add_check(
                "재무",
                "OpenDART 영업이익 흑자",
                op_inc > 0,
                f"영업이익 {op_inc/1e8:,.1f}억원 ({fin.get('bsns_year')}년 {fin.get('reprt_name')})",
                weight=2,
            )
        if debt_r is not None:
            add_check(
                "재무",
                "OpenDART 부채비율 건전 (< 150%)",
                debt_r < 150.0,
                f"부채비율 {debt_r:.2f}%",
                weight=1,
            )
    else:
        add_check("재무", "OpenDART 재무 건전성", None, fin.get("note") or "데이터 미지원")

    score_pct = round((score / max_score * 100.0), 1) if max_score > 0 else 0.0

    if score_pct >= 80.0:
        verdict = "적극 매수 검토 (Strong Buy)"
    elif score_pct >= 60.0:
        verdict = "매수 우위 (Buy)"
    elif score_pct >= 40.0:
        verdict = "관망 / 중립 (Hold)"
    else:
        verdict = "주의 / 매도 우위 (Sell)"

    positive_cnt = sum(1 for c in checks if c["status"] == "긍정")
    negative_cnt = sum(1 for c in checks if c["status"] == "부정")
    na_cnt = sum(1 for c in checks if c["status"] == "N/A")

    return {
        "verdict": verdict,
        "score": score,
        "max_score": max_score,
        "score_pct": score_pct,
        "positive_count": positive_cnt,
        "negative_count": negative_cnt,
        "na_count": na_cnt,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# 5-1. 초보자용 4대 방법론 종합 확률(%) 스코어링 엔진
# ---------------------------------------------------------------------------

def _fmt_price_inline(val: float | None, market: str) -> str:
    if val is None or np.isnan(val) or np.isinf(val):
        return "산출 불가"
    return f"{val:,.0f}원" if market == "KR" else f"${val:,.2f}"


def calculate_buy_probability(analysis: dict[str, Any]) -> dict[str, Any]:
    """
    4대 분석 방법론(성승현·김태성·라이프닥터·테스타)을 백그라운드에서 모두 평가해
    가용 점수 기준 100점 만점으로 정규화한 '매수 적합 확률(buy_prob, 0~100%)'과
    초보자용 한 줄 결론(action_label), 핵심 가격 3종, 쉬운 가이드, 상세 사유(reasons)를 반환합니다.
    """
    sym = analysis.get("symbol") or {}
    ind = analysis.get("indicators") or {}
    inv = analysis.get("investor_trading") or {}
    fin = analysis.get("dart_financials") or {}
    market = sym.get("market", "KR")

    curr_price = _safe_float(ind.get("current_price"))
    ma5 = _safe_float(ind.get("ma5"))
    ma20 = _safe_float(ind.get("ma20"))
    ma10_w = _safe_float(ind.get("ma10_weekly"))
    ma10_m = _safe_float(ind.get("ma10_monthly"))
    high_10d = _safe_float(ind.get("high_10d"))
    prev_hammer_high = _safe_float(ind.get("prev_hammer_high"))
    rsi_14 = _safe_float(ind.get("rsi_14"))
    rsi_14_prev = _safe_float(ind.get("rsi_14_prev"))
    is_hammer_confirmed_pre = bool(ind.get("is_hammer_confirmed"))

    # 바닥권 초기 반등 강도 플래그 (is_early_turn_ready):
    # (종가 > MA5 AND RSI(14)가 30~45 구간에서 전일 대비 상승) OR (저점 망치형 고가 돌파 완료)
    is_early_turn_ready = bool(
        (
            curr_price is not None
            and ma5 is not None
            and curr_price > ma5
            and rsi_14 is not None
            and rsi_14_prev is not None
            and (30.0 <= rsi_14 <= 45.0)
            and (rsi_14 > rsi_14_prev)
        )
        or is_hammer_confirmed_pre
    )

    final_trend_price: float | None = round(ma10_m, 2) if ma10_m is not None else None

    # ------------------------------------------------------------------
    # 핵심 가격 3종 세트 선계산: 항상 [손절가 < 기준 매수가 < 1차 목표 매도가] 보장
    # ------------------------------------------------------------------
    # 1) 권장 매수 기준가 / 1차 조기 매수 전환가(early_buy_price) 및 내부 기준가(ref_buy_price) 확정
    is_downtrend_wait = False
    early_buy_price: float | None = None
    early_buy_basis: str | None = None

    if curr_price is not None and ma10_m is not None and curr_price < ma10_m:
        # 하락 추세(월봉 10이평선 하회):
        # 늦은 월봉 10이평선 대신 [MA20, 최근 10일 최고가, 전일 저점 망치형 고가] 중
        # 현재가보다 위에 있으면서 가장 낮은(가장 먼저 닿는) 가격을 1차 조기 매수 전환가로 선택
        is_downtrend_wait = True
        early_candidates: list[tuple[str, float]] = []
        if ma20 is not None and ma20 > curr_price:
            early_candidates.append(("일봉 20일선 돌파", ma20))
        if high_10d is not None and high_10d > curr_price:
            early_candidates.append(("최근 10거래일 고점 돌파", high_10d))
        if prev_hammer_high is not None and prev_hammer_high > curr_price:
            early_candidates.append(("전일 망치형 고가 돌파", prev_hammer_high))

        if early_candidates:
            early_buy_basis, chosen_early = min(early_candidates, key=lambda item: item[1])
            # 만약 모든 조기 후보가 최종 추세선(월봉 10MA)보다 높다면 월봉 10MA가 가장 먼저 닿는 선
            if chosen_early > ma10_m:
                early_buy_price = round(ma10_m, 2)
                early_buy_basis = "월봉 10이평선 돌파"
            else:
                early_buy_price = round(chosen_early, 2)
        else:
            # 이미 MA20 및 10일 고점을 넘어선 초기 반등 구간 -> 현재가를 1차 조기 전환가로 사용
            early_buy_price = round(curr_price, 2)
            early_buy_basis = "단기 20일선·10일 고점 상회 (1차 분할 구간)"

        ref_buy_price: float | None = early_buy_price
        buy_price: float | None = early_buy_price
        buy_price_label = f"1차 조기 전환가: {_fmt_price_inline(early_buy_price, market)}"
        buy_condition = (
            f"{early_buy_basis}({_fmt_price_inline(early_buy_price, market)}) 기준 비중 30% 분할 진입 검토 / "
            f"최종 추세 확인가({_fmt_price_inline(final_trend_price, market)})"
        )
    elif curr_price is not None and ma10_m is not None and curr_price >= ma10_m:
        # 상승/지지 추세: 5일선 재돌파 시 현재가, 그 외 현재가(또는 5일선) 기준
        if ind.get("is_ma5_rebreak"):
            ref_buy_price = round(curr_price, 2)
            buy_condition = f"5일선({_fmt_price_inline(ma5, market)}) 재돌파 확인 — 현재가 부근 분할 진입"
        else:
            ref_buy_price = round(min(curr_price, ma5) if (ma5 is not None and ma5 > 0) else curr_price, 2)
            buy_condition = f"월봉 10이평선({_fmt_price_inline(ma10_m, market)}) 지지 중 — 현재가/5일선 부근 분할 매수"
        buy_price = ref_buy_price
        early_buy_price = buy_price
        early_buy_basis = "상승 추세 지지 구간"
        buy_price_label = _fmt_price_inline(buy_price, market)
    elif curr_price is not None and ma20 is not None and curr_price >= ma20:
        ref_buy_price = round(min(curr_price, ma5) if (ma5 is not None and ma5 > 0) else curr_price, 2)
        buy_price = ref_buy_price
        early_buy_price = buy_price
        early_buy_basis = "단기 20일선 지지 구간"
        buy_price_label = _fmt_price_inline(buy_price, market)
        buy_condition = f"단기 20일선({_fmt_price_inline(ma20, market)}) 지지 중 — 현재가/5일선 부근 분할 매수"
    else:
        ref_buy_price = round(curr_price, 2) if curr_price is not None else None
        buy_price = ref_buy_price
        early_buy_price = buy_price
        early_buy_basis = "주요 지지선 확인"
        buy_price_label = _fmt_price_inline(buy_price, market)
        buy_condition = "주요 지지선 확인 후 소액 분할 접근"

    # 공통 UI/봇 참조용 라벨 및 안내 문구 분기
    if is_downtrend_wait:
        buy_label = "⏳ 1차 조기 매수 전환가"
        if is_early_turn_ready:
            buy_condition_note = (
                "바닥권 초기 반등 신호 포착! 1차 조기 전환가에서 비중 30% 분할 진입 검토 후, "
                "최종 추세 확인가(월봉 10이평선) 돌파 시 비중을 늘리세요."
            )
        else:
            buy_condition_note = (
                f"하락 추세입니다. {early_buy_basis or '1차 조기 전환가'} 돌파 시 비중 30% 분할 진입을 검토하고, "
                "최종 추세 확인가(월봉 10이평선) 안착 시 비중을 늘리세요."
            )
    else:
        buy_label = "🛒 권장 매수 기준가"
        buy_condition_note = "상승 추세 지지 중입니다. 눌림목 또는 분할 매수 구간으로 활용하세요."

    # 2) 손절가(stop_loss) 보정: 항상 stop_loss < ref_buy_price 보장 + 하드 스탑(-10% 상한선) 보호
    raw_trailing = _safe_float(ind.get("trailing_stop"))
    stop_loss_price: float | None = None
    stop_loss_basis = "산출 불가"
    is_hard_stop_applied = False
    if ref_buy_price is not None and ref_buy_price > 0:
        if raw_trailing is not None and 0 < raw_trailing < ref_buy_price:
            stop_loss_price = round(raw_trailing, 2)
            stop_loss_basis = "최근 15일 저점 × 0.99 (추적 손절매)"
        else:
            stop_loss_price = round(ref_buy_price * 0.93, 2)
            stop_loss_basis = "기준가 대비 -7% 자동 보정 손절선"

        # 하드 스탑(-10% 상한선): 손절가가 기준 매수가 대비 -10%보다 멀리 아래에 있으면 -10%로 보호 보정
        hard_stop_floor = round(ref_buy_price * 0.90, 2)
        if stop_loss_price is not None and stop_loss_price < hard_stop_floor:
            stop_loss_price = hard_stop_floor
            is_hard_stop_applied = True
            stop_loss_basis = "최근 15일 저점 기반 (최대 -10% 하드 스탑 보정)"
    elif raw_trailing is not None and raw_trailing > 0:
        stop_loss_price = round(raw_trailing, 2)
        stop_loss_basis = "최근 15일 저점 × 0.99 (추적 손절매)"

    # 3) 1차 목표 매도가(target_sell_price) 보정:
    #    - 상승 추세: 후보군 [60일 고가, 상단 POC, 120일 고가] 중 ref_buy_price * 1.05 이상인 가장 가까운 가격
    #    - 하락 추세(조기 전환가 기준): 최소 +10% 이상(또는 +15% / 손익비 1:2)이 확보되도록 보정해 넉넉한 기대 수익 확보
    target_sell_price: float | None = None
    target_sell_basis = "산출 불가"
    if ref_buy_price is not None and ref_buy_price > 0:
        min_gain_mult = 1.10 if is_downtrend_wait else 1.05
        min_target = ref_buy_price * min_gain_mult
        candidates: list[tuple[str, float | None]] = [
            ("최근 60거래일 최고가", _safe_float(ind.get("high_60d"))),
            ("상단 최대 매물대(POC)", _safe_float(ind.get("upper_poc"))),
            ("최근 120거래일 최고가", _safe_float(ind.get("high_120d"))),
        ]
        if is_downtrend_wait and final_trend_price is not None:
            candidates.append(("월봉 10이평선 저항(최종 추세선)", final_trend_price))

        valid_targets = [(label, px) for label, px in candidates if px is not None and px >= min_target]
        if valid_targets:
            target_sell_basis, chosen_px = min(valid_targets, key=lambda item: item[1])
            target_sell_price = round(chosen_px, 2)
        else:
            fb_15 = ref_buy_price * 1.15
            if stop_loss_price is not None and stop_loss_price < ref_buy_price:
                fb_rr2 = ref_buy_price + (ref_buy_price - stop_loss_price) * 2.0
                if fb_rr2 >= min_target and fb_rr2 <= ref_buy_price * 1.35:
                    target_sell_price = round(fb_rr2, 2)
                    target_sell_basis = "손익비 1:2 자동 보정 목표가"
                else:
                    target_sell_price = round(fb_15, 2)
                    target_sell_basis = (
                        "조기 전환가 대비 +15% 자동 보정 목표가"
                        if is_downtrend_wait
                        else "기준가 대비 +15% 자동 보정 목표가"
                    )
            else:
                target_sell_price = round(fb_15, 2)
                target_sell_basis = (
                    "조기 전환가 대비 +15% 자동 보정 목표가"
                    if is_downtrend_wait
                    else "기준가 대비 +15% 자동 보정 목표가"
                )

    # 4) 보정된 최종 가격 기준 손익비(rr_ratio) 재계산
    reward_calc: float | None = None
    risk_calc: float | None = None
    target_gain_pct: float | None = None
    stop_loss_pct: float | None = None
    rr_ratio_calc: float | None = None
    rr_judgment_calc = "손익비 부족"
    is_rr_attractive_calc = False

    if ref_buy_price is not None and ref_buy_price > 0 and target_sell_price is not None:
        reward_calc = round(target_sell_price - ref_buy_price, 2)
        target_gain_pct = round((reward_calc / ref_buy_price) * 100.0, 2)

    if ref_buy_price is not None and ref_buy_price > 0 and stop_loss_price is not None:
        risk_calc = round(ref_buy_price - stop_loss_price, 2)
        stop_loss_pct = round((risk_calc / ref_buy_price) * 100.0, 2)

    if reward_calc is not None and risk_calc is not None and risk_calc > 0:
        rr_ratio_calc = round(reward_calc / risk_calc, 2)
        if rr_ratio_calc >= 1.5:
            rr_judgment_calc = f"진입 매력 (1:{rr_ratio_calc:.2f})"
            is_rr_attractive_calc = True
        else:
            rr_judgment_calc = "손익비 부족"
            is_rr_attractive_calc = False

    # indicators 딕셔너리에도 보정된 최종 목표가/손절가/손익비 동기화
    ind["resist_target"] = target_sell_price
    ind["resist_target_basis"] = target_sell_basis
    ind["trailing_stop"] = stop_loss_price
    ind["reward"] = reward_calc
    ind["risk"] = risk_calc
    ind["reward_pct"] = target_gain_pct
    ind["risk_pct"] = stop_loss_pct
    ind["rr_ratio"] = rr_ratio_calc
    ind["rr_judgment"] = rr_judgment_calc
    ind["is_rr_attractive"] = is_rr_attractive_calc

    reasons: list[dict[str, Any]] = []
    method_scores: list[dict[str, Any]] = []

    def add_reason(method: str, passed: bool | None, text: str, pts: float, max_pts: float) -> None:
        if passed is None:
            icon = "⚪"
        elif passed:
            icon = "✅"
        else:
            icon = "❌"
        reasons.append(
            {
                "method": method,
                "passed": passed,
                "icon": icon,
                "points": pts,
                "max_points": max_pts,
                "text": text,
            }
        )

    # ------------------------------------------------------------------
    # 1) 성승현 추세 점수 (25점)
    # ------------------------------------------------------------------
    m1_name = "성승현 추세 (25점)"
    m1_earned = 0.0
    m1_avail = 0.0

    if curr_price is not None and ma10_m is not None:
        m1_avail += 15.0
        ok = curr_price >= ma10_m
        if ok:
            m1_earned += 15.0
            add_reason(m1_name, True, f"월봉 10이평선({_fmt_price_inline(ma10_m, market)}) 위에서 장기 상승 추세 지지 (+15점)", 15, 15)
        else:
            add_reason(m1_name, False, f"월봉 10이평선({_fmt_price_inline(ma10_m, market)}) 아래로 이탈 상태 (0/15점)", 0, 15)
    else:
        add_reason(m1_name, None, "월봉 10이평선 데이터 부족 (평가 제외)", 0, 0)

    if curr_price is not None and ma10_w is not None:
        m1_avail += 10.0
        ok = curr_price >= ma10_w
        if ok:
            m1_earned += 10.0
            add_reason(m1_name, True, f"주봉 10이평선({_fmt_price_inline(ma10_w, market)}) 위에서 중기 흐름 지지 (+10점)", 10, 10)
        else:
            add_reason(m1_name, False, f"주봉 10이평선({_fmt_price_inline(ma10_w, market)}) 아래로 이탈 상태 (0/10점)", 0, 10)
    else:
        add_reason(m1_name, None, "주봉 10이평선 데이터 부족 (평가 제외)", 0, 0)

    method_scores.append(
        {
            "방법론": "1. 성승현 추세",
            "획득 점수": round(m1_earned, 1),
            "가용 만점": round(m1_avail, 1),
            "달성률(%)": round((m1_earned / m1_avail) * 100.0, 1) if m1_avail > 0 else None,
            "비고": "월봉·주봉 10이평선 지지",
        }
    )

    # ------------------------------------------------------------------
    # 2) 김태성 팩트·수급 점수 (25점) — 미국 등 미지원 항목은 가용 만점에서 제외
    # ------------------------------------------------------------------
    m2_name = "김태성 팩트·수급 (25점)"
    m2_earned = 0.0
    m2_avail = 0.0

    if market == "KR" and fin.get("available"):
        op_inc = _safe_float(fin.get("operating_income"))
        if op_inc is not None:
            m2_avail += 10.0
            if op_inc > 0:
                m2_earned += 10.0
                add_reason(m2_name, True, f"OpenDART 영업이익 흑자 ({op_inc / 1e8:,.1f}억 원) (+10점)", 10, 10)
            else:
                add_reason(m2_name, False, f"OpenDART 영업이익 적자 ({op_inc / 1e8:,.1f}억 원) (0/10점)", 0, 10)

        debt_r = _safe_float(fin.get("debt_ratio"))
        if debt_r is not None:
            m2_avail += 5.0
            if debt_r < 200.0:
                m2_earned += 5.0
                add_reason(m2_name, True, f"부채비율 {debt_r:.1f}%로 재무 안정 (200% 미만) (+5점)", 5, 5)
            else:
                add_reason(m2_name, False, f"부채비율 {debt_r:.1f}%로 재무 부담 (200% 이상) (0/5점)", 0, 5)
    else:
        reason_note = "미국 종목은 OpenDART 재무 항목 제외 (나머지 점수로 100% 환산)" if market != "KR" else "OpenDART 재무 데이터 미조회 (평가 제외)"
        add_reason(m2_name, None, reason_note, 0, 0)

    if market == "KR" and inv.get("available"):
        f_net = _safe_float(inv.get("foreign"))
        i_net = _safe_float(inv.get("institutional"))
        if f_net is not None and i_net is not None:
            m2_avail += 10.0
            smart = f_net + i_net
            if smart > 0:
                m2_earned += 10.0
                add_reason(m2_name, True, f"최근 20일 외국인+기관 순매수 유입 ({smart / 1e8:+,.1f}억 원) (+10점)", 10, 10)
            else:
                add_reason(m2_name, False, f"최근 20일 외국인+기관 순매도 ({smart / 1e8:+,.1f}억 원) (0/10점)", 0, 10)
    else:
        reason_note = "미국 종목은 외국인·기관 수급 항목 제외 (나머지 점수로 100% 환산)" if market != "KR" else "수급 데이터 미조회 (평가 제외)"
        add_reason(m2_name, None, reason_note, 0, 0)

    method_scores.append(
        {
            "방법론": "2. 김태성 팩트·수급",
            "획득 점수": round(m2_earned, 1),
            "가용 만점": round(m2_avail, 1),
            "달성률(%)": round((m2_earned / m2_avail) * 100.0, 1) if m2_avail > 0 else None,
            "비고": "영업이익·부채비율·20일 수급" if m2_avail > 0 else "해당 없음 (정규화 제외)",
        }
    )

    # ------------------------------------------------------------------
    # 3) 라이프닥터 배열·에너지 점수 (최대 25점 제한)
    # ------------------------------------------------------------------
    m3_name = "라이프닥터 배열·에너지 (25점)"
    m3_raw_earned = 0.0
    m3_raw_avail = 0.0

    alignment = ind.get("ma_alignment")
    is_early_golden = bool(ind.get("is_early_golden"))
    if alignment is not None:
        m3_raw_avail += 10.0
        if is_early_golden:
            m3_raw_earned += 12.0
            add_reason(m3_name, True, "최근 5일 이내 정배열 초입 전환 신호 포착 (+12점)", 12, 10)
        elif alignment == "정배열":
            m3_raw_earned += 10.0
            add_reason(m3_name, True, "일봉 이평선 정배열 (MA5 > 20 > 60 > 120) 유지 (+10점)", 10, 10)
        elif alignment == "역배열":
            add_reason(m3_name, False, "일봉 이평선 역배열 (하락 추세, 데드캣 바운스 주의) (0/10점)", 0, 10)
        else:
            add_reason(m3_name, False, "일봉 이평선 혼조/전환 구간 (정배열 미완성) (0/10점)", 0, 10)

    conv_pct = _safe_float(ind.get("ma_convergence_pct"))
    if conv_pct is not None:
        m3_raw_avail += 5.0
        if conv_pct <= 10.0:
            m3_raw_earned += 5.0
            add_reason(m3_name, True, f"이평선 수렴도 {conv_pct:.1f}%로 에너지 응축 (10% 이하) (+5점)", 5, 5)
        else:
            add_reason(m3_name, False, f"이평선 수렴도 {conv_pct:.1f}%로 확산 구간 (10% 초과) (0/5점)", 0, 5)

    vol_ma20 = _safe_float(ind.get("vol_ma20_ratio_pct"))
    if vol_ma20 is not None:
        m3_raw_avail += 5.0
        if vol_ma20 >= 150.0:
            m3_raw_earned += 5.0
            add_reason(m3_name, True, f"거래량이 20일 평균 대비 {vol_ma20:.0f}%로 활발 유입 (150% 이상) (+5점)", 5, 5)
        else:
            add_reason(m3_name, False, f"거래량이 20일 평균 대비 {vol_ma20:.0f}%로 폭발 미달 (150% 미만) (0/5점)", 0, 5)

    up_d = ind.get("up_days_20")
    down_d = ind.get("down_days_20")
    if up_d is not None and down_d is not None:
        m3_raw_avail += 5.0
        if up_d > down_d:
            m3_raw_earned += 5.0
            add_reason(m3_name, True, f"최근 20일 파동 리듬 양호 (상승 {up_d}일 > 하락 {down_d}일) (+5점)", 5, 5)
        else:
            add_reason(m3_name, False, f"최근 20일 파동 리듬 약세 (상승 {up_d}일 ≤ 하락 {down_d}일) (0/5점)", 0, 5)

    m3_earned = min(m3_raw_earned, 25.0)
    m3_avail = min(m3_raw_avail, 25.0)
    method_scores.append(
        {
            "방법론": "3. 라이프닥터 배열·에너지",
            "획득 점수": round(m3_earned, 1),
            "가용 만점": round(m3_avail, 1),
            "달성률(%)": round((m3_earned / m3_avail) * 100.0, 1) if m3_avail > 0 else None,
            "비고": "정배열·수렴도·거래량·파동 리듬 (최대 25점)",
        }
    )

    # ------------------------------------------------------------------
    # 4) 테스타 타점·리스크 점수 (25점)
    # ------------------------------------------------------------------
    m4_name = "테스타 타점·리스크 (25점)"
    m4_earned = 0.0
    m4_avail = 0.0

    # 5일선 재돌파 (+8점)
    if curr_price is not None and ma5 is not None:
        m4_avail += 8.0
        if ind.get("is_ma5_rebreak"):
            m4_earned += 8.0
            add_reason(m4_name, True, f"5일선({_fmt_price_inline(ma5, market)}) 눌림목 양봉 재돌파 타점 발생 (+8점)", 8, 8)
        else:
            add_reason(m4_name, False, f"5일선({_fmt_price_inline(ma5, market)}) 눌림목 재돌파 신호 대기 중 (0/8점)", 0, 8)

    # 장기선(75·120일선) 우상향 (+7점)
    s75 = ind.get("ma75_slope")
    s120 = ind.get("ma120_slope")
    if s75 is not None or s120 is not None:
        m4_avail += 7.0
        if s75 == "우상향" and s120 == "우상향":
            m4_earned += 7.0
            add_reason(m4_name, True, "장기 기준선(75일선·120일선) 모두 우상향 추세 확인 (+7점)", 7, 7)
        else:
            add_reason(m4_name, False, f"장기 기준선 기울기 주의 (75일선 {s75 or '-'} / 120일선 {s120 or '-'} — 가짜 반등 주의) (0/7점)", 0, 7)

    # 손익비 1:1.5 이상 (+10점) — 보정된 최종 가격 기준 재계산 rr_ratio_calc 사용
    rr_ratio = rr_ratio_calc
    if rr_ratio is not None:
        m4_avail += 10.0
        if rr_ratio >= 1.5:
            m4_earned += 10.0
            add_reason(m4_name, True, f"손익비 1:{rr_ratio:.2f}로 진입 매력 구간 (1:1.5 이상) (+10점)", 10, 10)
        else:
            add_reason(m4_name, False, f"손익비 1:{rr_ratio:.2f}로 보상 대비 리스크 부족 (1:1.5 미만) (0/10점)", 0, 10)
    else:
        add_reason(m4_name, False, "손익비 산출 불가 (0/10점)", 0, 10)
        m4_avail += 10.0

    method_scores.append(
        {
            "방법론": "4. 테스타 타점·리스크",
            "획득 점수": round(m4_earned, 1),
            "가용 만점": round(m4_avail, 1),
            "달성률(%)": round((m4_earned / m4_avail) * 100.0, 1) if m4_avail > 0 else None,
            "비고": "5일선 재돌파·장기선 우상향·손익비",
        }
    )

    # ------------------------------------------------------------------
    # 종합 확률 정규화 + 3대 차별점 가·감점 반영 (최종 0 ~ 100% 클리핑)
    # ------------------------------------------------------------------
    total_earned = m1_earned + m2_earned + m3_earned + m4_earned
    total_avail = m1_avail + m2_avail + m3_avail + m4_avail
    base_prob = (total_earned / total_avail) * 100.0 if total_avail > 0 else 0.0

    prob_adjustment = 0.0
    is_rs_strong = bool(ind.get("is_rs_strong"))
    is_rsi_bear_div = bool(ind.get("is_rsi_bear_div"))
    is_key_reversal = bool(ind.get("is_key_reversal"))

    if is_rs_strong:
        prob_adjustment += 5.0
        bench_nm = ind.get("rs_benchmark") or "시장"
        ex_20 = _safe_float(ind.get("rs_excess_20d"))
        ex_txt = f"{ex_20:+.1f}%" if ex_20 is not None else "+5%+"
        reasons.append(
            {
                "method": "상대강도 (RS)",
                "passed": True,
                "icon": "🏆",
                "points": 5,
                "max_points": 5,
                "priority_rank": 1,
                "text": f"{bench_nm} 대비 최근 20일 {ex_txt} 초과 상승 — 시장보다 강한 주도주 후보 (+5점 가점)",
            }
        )

    if is_rsi_bear_div:
        prob_adjustment -= 7.0
        div_dtl = f" ({ind.get('rsi_div_detail')})" if ind.get("rsi_div_detail") else ""
        reasons.append(
            {
                "method": "고점 리스크 (다이버전스)",
                "passed": False,
                "icon": "⚠️",
                "points": -7,
                "max_points": 7,
                "priority_rank": 0,
                "text": f"고점 힘 빠짐(하락 다이버전스) 주의{div_dtl} — 추격 매수 자제 (-7점 감점)",
            }
        )

    if is_key_reversal:
        prob_adjustment -= 10.0
        kr_dt = f" ({ind.get('key_reversal_date')})" if ind.get("key_reversal_date") else ""
        reasons.append(
            {
                "method": "고점 리스크 (일중 전환)",
                "passed": False,
                "icon": "🚨",
                "points": -10,
                "max_points": 10,
                "priority_rank": 0,
                "text": f"고점 대량거래 음봉(1차 매도 경고) 발생{kr_dt} — 1차 익절/비중 축소 점검 (-10점 감점)",
            }
        )

    is_rsi2_dip = bool(ind.get("is_rsi2_dip"))
    rsi2_time_stop_note = ind.get("rsi2_time_stop_note")
    if is_rsi2_dip:
        prob_adjustment += 5.0
        reasons.append(
            {
                "method": "단기 급락 기회 (RSI 2)",
                "passed": True,
                "icon": "⚡",
                "points": 5,
                "max_points": 6,
                "priority_rank": 1,
                "text": "상승 추세 중 단기 급락(RSI(2)<5) 반등 기회 (+5점 가점)",
            }
        )

    # --- 신규 7대 실전 포인트 가·감점 및 ATR 손절폭 과다 판정 ---
    is_hammer_confirmed = bool(ind.get("is_hammer_confirmed"))
    is_shooting_star_warn = bool(ind.get("is_shooting_star_warn"))
    is_bull_marubozu = bool(ind.get("is_bull_marubozu"))
    is_kullamagi_setup = bool(ind.get("is_kullamagi_setup"))
    gap_signal = str(ind.get("gap_signal") or "보통")

    ma10_exit_raw = _safe_float(ind.get("ma10_exit_price"))
    if ma10_exit_raw is None:
        ma10_exit_raw = _safe_float(ind.get("ma10_daily"))
    ma10_exit_price: float | None = (
        (float(round(ma10_exit_raw)) if market == "KR" else round(ma10_exit_raw, 2))
        if ma10_exit_raw is not None
        else None
    )
    ma10_exit_str = _fmt_price_inline(ma10_exit_price, market)
    exit_guide = (
        f"1차 목표가 도달 후 절반을 익절했다면, 남은 물량은 본전(매수가) 보호 후 "
        f"종가가 10일선({ma10_exit_str}) 아래로 내려올 때 정리하세요."
    )

    atr_14_pct = _safe_float(ind.get("atr_14_pct"))
    atr_risk_mult = (
        round(stop_loss_pct / atr_14_pct, 2)
        if (stop_loss_pct is not None and atr_14_pct is not None and atr_14_pct > 0)
        else None
    )
    is_risk_too_wide = bool(atr_risk_mult is not None and atr_risk_mult >= 2.5)
    risk_too_wide_label = "⚠️ 변동성 대비 손절폭이 넓어 무리한 진입 주의" if is_risk_too_wide else None

    # indicators에도 ATR 손절폭 과다 여부 동기화
    ind["ma10_exit_price"] = ma10_exit_price
    ind["atr_risk_mult"] = atr_risk_mult
    ind["is_risk_too_wide"] = is_risk_too_wide
    ind["risk_too_wide_label"] = risk_too_wide_label

    if is_hammer_confirmed:
        prob_adjustment += 4.0
        reasons.append(
            {
                "method": "캔들 패턴 (망치형)",
                "passed": True,
                "icon": "🔨",
                "points": 4,
                "max_points": 6,
                "priority_rank": 1,
                "text": "저점 반전 확인(망치형 고가 돌파) — 반등 신뢰도 상승 (+4점 가점)",
            }
        )

    if is_bull_marubozu:
        prob_adjustment += 3.0
        reasons.append(
            {
                "method": "캔들 패턴 (마루보즈)",
                "passed": True,
                "icon": "💪",
                "points": 3,
                "max_points": 3,
                "priority_rank": 2,
                "text": "강한 매수세 마감(상승형 마루보즈) (+3점 가점)",
            }
        )

    if is_kullamagi_setup:
        prob_adjustment += 5.0
        reasons.append(
            {
                "method": "추세·돌파 (쿨라매기)",
                "passed": True,
                "icon": "🌊",
                "points": 5,
                "max_points": 7,
                "priority_rank": 1,
                "text": "10·20일선 서핑(변동성 축소 돌파 준비 완료) (+5점 가점)",
            }
        )

    if gap_signal == "🚀 갭상승 양봉(강한 매수세)":
        prob_adjustment += 3.0
        reasons.append(
            {
                "method": "갭 강도",
                "passed": True,
                "icon": "🚀",
                "points": 3,
                "max_points": 3,
                "priority_rank": 2,
                "text": "갭상승 양봉(강한 매수세) 출현 (+3점 가점)",
            }
        )
    elif gap_signal == "📉 갭하락 음봉(약한 흐름)":
        prob_adjustment -= 3.0
        reasons.append(
            {
                "method": "갭 강도",
                "passed": False,
                "icon": "📉",
                "points": -3,
                "max_points": 3,
                "priority_rank": 2,
                "text": "갭하락 음봉(약한 흐름) 출현 (-3점 감점)",
            }
        )

    if is_shooting_star_warn:
        prob_adjustment -= 6.0
        reasons.append(
            {
                "method": "캔들 경고 (유성형)",
                "passed": False,
                "icon": "🌠",
                "points": -6,
                "max_points": 8,
                "priority_rank": 0,
                "text": "고점 윗꼬리 반전 경고(유성형) — 추격 매수 주의 (-6점 감점)",
            }
        )

    if is_risk_too_wide:
        prob_adjustment -= 4.0
        reasons.append(
            {
                "method": "변동성 리스크 (ATR)",
                "passed": False,
                "icon": "⚠️",
                "points": -4,
                "max_points": 5,
                "priority_rank": 1,
                "text": f"변동성(ATR14 {atr_14_pct:.1f}%) 대비 손절폭({stop_loss_pct:.1f}%, {atr_risk_mult:.1f}배) 과다 — 비중 축소 주의 (-4점 감점)",
            }
        )

    if is_early_turn_ready:
        reasons.append(
            {
                "method": "바닥권 조기 반등",
                "passed": True,
                "icon": "🌱",
                "points": 0,
                "max_points": 5,
                "priority_rank": 0,
                "text": "바닥권 초기 반등 신호 포착 (5일선 상회·RSI 반등 또는 망치형 돌파)",
            }
        )

    buy_prob = round(max(0.0, min(100.0, base_prob + prob_adjustment)), 1)

    if buy_prob >= 75.0:
        action_label = "🟢 적극 매수 고려 (강한 상승 확률)"
        action_level = "success"
    elif buy_prob >= 55.0:
        action_label = "🟡 분할 매수 / 관심 (조건 확인 후 진입)"
        action_level = "info"
    elif buy_prob >= 40.0:
        action_label = "⚪ 관망 (기다리는 것이 유리)"
        action_level = "warning"
    else:
        action_label = "🔴 매수 보류 / 위험 관리 (하락 추세 주의)"
        action_level = "error"

    # 초보자용 쉬운 행동 가이드 문장 (2~3줄)
    buy_px_plain = _fmt_price_inline(buy_price, market)
    early_px_plain = _fmt_price_inline(early_buy_price, market)
    final_px_plain = _fmt_price_inline(final_trend_price, market)
    target_s = _fmt_price_inline(target_sell_price, market)
    stop_s = _fmt_price_inline(stop_loss_price, market)
    if is_downtrend_wait:
        if is_early_turn_ready:
            easy_guide = (
                f"하락 추세이지만 바닥권 초기 반등 신호가 포착되었습니다. "
                f"1차 조기 매수 전환가 **{early_px_plain}**에서 비중 30% 분할 진입을 검토하고, "
                f"최종 추세 확인가 **{final_px_plain}**(월봉 10이평선) 돌파 시 비중을 늘리세요. "
                f"(1차 목표가 **{target_s}** 절반 익절 / **{stop_s}** 이탈 시 손절)"
            )
        else:
            easy_guide = (
                f"지금은 하락 추세 구간입니다. 성급히 진입하기보다 1차 조기 매수 전환가 **{early_px_plain}** 돌파 시 "
                f"비중 30% 분할 진입을 검토하고, 최종 추세 확인가 **{final_px_plain}**(월봉 10이평선) 안착 시 비중을 늘리세요. "
                f"(보유 중이라면 **{stop_s}** 이탈 시 위험 관리, 반등 시 **{target_s}** 부근 분할 매도를 권장합니다.)"
            )
    elif buy_prob >= 75.0:
        easy_guide = (
            f"지금은 4가지 분석 기준을 종합했을 때 **{buy_prob:.1f}%** 확률로 상승 흐름이 강합니다. "
            f"한 번에 몰빵하지 말고 **{buy_px_plain}** 부근에서 나누어 진입한 뒤, "
            f"목표가 **{target_s}**에서 절반을 팔아 수익을 챙기고 **{stop_s}** 아래로 내려가면 손절해 자산을 지키세요."
        )
    elif buy_prob >= 55.0:
        easy_guide = (
            f"지금은 4가지 분석 기준 종합 **{buy_prob:.1f}%**로 분할 매수를 고려할 수 있는 구간입니다. "
            f"**{buy_px_plain}** 기준을 확인하며 소액으로 나누어 접근하시고, "
            f"목표가 **{target_s}**에서 절반 익절·**{stop_s}** 이탈 시 손절 원칙을 미리 정해두세요."
        )
    else:
        easy_guide = (
            f"지금은 4가지 분석 기준 종합 **{buy_prob:.1f}%**로 방향이 확실하지 않아 기다리는 편이 유리합니다. "
            f"성급히 사기보다 **{buy_px_plain}** 안착을 확인한 뒤 진입하시고, "
            f"이미 보유 중이라면 **{stop_s}** 이탈 시 위험 관리·반등 시 **{target_s}** 부근 분할 매도를 권장합니다."
        )

    return {
        "buy_prob": buy_prob,
        "base_prob": round(base_prob, 1),
        "prob_adjustment": round(prob_adjustment, 1),
        "total_earned": round(total_earned, 1),
        "total_available": round(total_avail, 1),
        "action_label": action_label,
        "action_level": action_level,
        "is_downtrend_wait": is_downtrend_wait,
        "early_buy_price": early_buy_price,
        "early_buy_basis": early_buy_basis,
        "final_trend_price": final_trend_price,
        "is_early_turn_ready": is_early_turn_ready,
        "buy_label": buy_label,
        "buy_condition_note": buy_condition_note,
        "ref_buy_price": ref_buy_price,
        "buy_price": buy_price,
        "buy_price_label": buy_price_label,
        "buy_condition": buy_condition,
        "target_sell_price": target_sell_price,
        "target_sell_basis": target_sell_basis,
        "target_gain_pct": target_gain_pct,
        "stop_loss_price": stop_loss_price,
        "stop_loss_basis": stop_loss_basis,
        "stop_loss_pct": stop_loss_pct,
        "is_hard_stop_applied": is_hard_stop_applied,
        "is_rs_strong": is_rs_strong,
        "is_rsi_bear_div": is_rsi_bear_div,
        "is_key_reversal": is_key_reversal,
        "is_rsi2_dip": is_rsi2_dip,
        "rsi2_time_stop_note": rsi2_time_stop_note,
        "ma10_exit_price": ma10_exit_price,
        "exit_guide": exit_guide,
        "is_hammer_confirmed": is_hammer_confirmed,
        "is_shooting_star_warn": is_shooting_star_warn,
        "is_bull_marubozu": is_bull_marubozu,
        "is_kullamagi_setup": is_kullamagi_setup,
        "gap_signal": gap_signal,
        "atr_14": _safe_float(ind.get("atr_14")),
        "atr_14_pct": atr_14_pct,
        "atr_risk_mult": atr_risk_mult,
        "is_risk_too_wide": is_risk_too_wide,
        "risk_too_wide_label": risk_too_wide_label,
        "reward": reward_calc,
        "risk": risk_calc,
        "rr_ratio": rr_ratio_calc,
        "rr_judgment": rr_judgment_calc,
        "easy_guide": easy_guide,
        "methodology_scores": method_scores,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# 6. 통합 실행 함수 및 CLI 출력
# ---------------------------------------------------------------------------

def analyze_stock(query: str) -> dict[str, Any]:
    """종목명 또는 티커를 받아 전체 분석과 최종 시그널·종합 확률 결과를 반환합니다."""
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

    result: dict[str, Any] = {
        "symbol": symbol_info,
        "indicators": indicators,
        "investor_trading": investor_trading,
        "dart_financials": dart_financials,
    }
    result["signals"] = evaluate_signals(result)
    prob = calculate_buy_probability(result)
    result["probability"] = prob
    # 최상위에서도 공통 플래그/라벨 바로 참조 가능하도록 노출
    result["is_downtrend_wait"] = prob["is_downtrend_wait"]
    result["early_buy_price"] = prob["early_buy_price"]
    result["final_trend_price"] = prob["final_trend_price"]
    result["is_early_turn_ready"] = prob["is_early_turn_ready"]
    result["buy_label"] = prob["buy_label"]
    result["buy_condition_note"] = prob["buy_condition_note"]
    return result


def _fmt_price(val: float | None, market: str) -> str:
    if val is None:
        return "N/A"
    return f"{val:,.0f}원" if market == "KR" else f"${val:,.2f}"


def _fmt_krw_eok(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val:,.0f}원 ({val / 1e8:+,.2f}억원)"


def print_analysis_report(result: dict[str, Any]) -> None:
    sym = result["symbol"]
    ind = result["indicators"]
    inv = result["investor_trading"]
    fin = result["dart_financials"]
    sig = result["signals"]
    market = sym["market"]

    sep = "=" * 72
    print(sep)
    print(f"[{sym['name']}] ({sym['ticker']} | yf: {sym['yf_ticker']} | 시장: {sym['sub_market']})")
    print(f"기준일: {ind['as_of_date']} (일봉 {ind['data_points']}거래일 기준)")
    print("-" * 72)

    print("1) 가격 및 추세 지표")
    print(f"   - 현재가           : {_fmt_price(ind['current_price'], market)}")
    print(f"   - 52주 최고가      : {_fmt_price(ind['high_52w'], market)}")
    print(f"   - 52주 MDD         : {ind['mdd_52w']:.2f}% (52주 고점 대비 현재: {ind['drawdown_from_52w_high']:.2f}%)")
    print(f"   - 월봉 10이평선    : {_fmt_price(ind['ma10_monthly'], market)}")
    print(f"   - 주봉 10이평선    : {_fmt_price(ind['ma10_weekly'], market)}")
    print(f"   - 일봉 240이평선   : {_fmt_price(ind['ma240_daily'], market)}")

    print("\n2) 모멘텀 및 변동성 지표")
    print(f"   - RSI(14)          : {ind['rsi_14']}")
    print(
        f"   - MACD 히스토그램  : {ind['macd_hist']} "
        f"(MACD: {ind['macd']}, Signal: {ind['macd_signal']}, 전일 Hist: {ind['macd_hist_prev']})"
    )
    print(
        f"   - 볼린저 밴드(20,2): 상단 {_fmt_price(ind['bb_upper'], market)} | "
        f"중단 {_fmt_price(ind['bb_mid'], market)} | "
        f"하단 {_fmt_price(ind['bb_lower'], market)} (%B: {ind['bb_pct_b']})"
    )

    print("\n3) 최근 20거래일 외국인·기관·개인 순매수")
    if inv["available"]:
        print(f"   - 기간 / 출처      : {inv['start_date']} ~ {inv['end_date']} ({inv['trading_days']}거래일, {inv['source']})")
        print(f"   - 외국인 순매수    : {_fmt_krw_eok(inv['foreign'])}")
        print(f"   - 기관 순매수      : {_fmt_krw_eok(inv['institutional'])}")
        print(f"   - 개인 순매수      : {_fmt_krw_eok(inv['retail'])}")
        if inv.get("note"):
            print(f"   - 비고             : {inv['note']}")
    else:
        print(f"   - 예외 처리됨      : {inv['note']}")

    print("\n4) OpenDART 재무 지표 (영업이익·부채비율)")
    if fin["available"]:
        print(f"   - 보고서 기준      : {fin['bsns_year']}년 {fin['reprt_name']} [{fin['fs_div']}]")
        print(f"   - 영업이익         : {fin['operating_income']:,.0f}원 ({fin['operating_income'] / 1e8:,.2f}억원)")
        print(f"   - 부채총계         : {fin['total_liabilities']:,.0f}원 ({fin['total_liabilities'] / 1e8:,.2f}억원)")
        print(f"   - 자본총계         : {fin['total_equity']:,.0f}원 ({fin['total_equity'] / 1e8:,.2f}억원)")
        print(f"   - 부채비율         : {fin['debt_ratio']:.2f}%")
    else:
        print(f"   - 예외 처리됨      : {fin['note']}")

    print("\n5) evaluate_signals() 최종 판정 결과")
    print(
        f"   - 최종 판정        : {sig['verdict']} "
        f"(점수: {sig['score']}/{sig['max_score']}, {sig['score_pct']:.1f}% | "
        f"긍정 {sig['positive_count']}, 부정 {sig['negative_count']}, 제외 {sig['na_count']})"
    )
    for chk in sig["checks"]:
        print(f"     · [{chk['status']:^2}] ({chk['category']}) {chk['name']}: {chk['detail']}")
    print(sep)


FUNDAMENTAL_PICKS_PATH = r"C:\Users\prox9\OneDrive\문서\company-analysis\data\passed_stocks.json"


def load_fundamental_picks(
    path: str = FUNDAMENTAL_PICKS_PATH,
) -> tuple[list[dict[str, Any]], str]:
    """
    company-analysis 프로젝트가 내보낸 DART 우량주(S/A등급) JSON 파일(passed_stocks.json)을 로드한다.
    파일이 없거나 비어 있거나 형식이 잘못된 경우 예외 없이 빈 리스트와 안내 메시지를 반환한다.
    """
    if not path or not os.path.exists(path):
        return (
            [],
            "DART 연동 파일(passed_stocks.json)을 찾을 수 없습니다. "
            "먼저 company-analysis 대시보드에서 '📤 stock-screen으로 전달 (JSON 저장)'을 실행해 주세요.",
        )

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        if not raw:
            return [], "passed_stocks.json 파일이 비어 있습니다. 먼저 DART 우량주를 내보내 주세요."
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return [], f"passed_stocks.json 파일을 읽지 못했습니다: {exc}"

    if not isinstance(data, list) or not data:
        return [], "passed_stocks.json에 저장된 DART 우량 종목이 없습니다."

    picks: list[dict[str, Any]] = []
    seen_codes: set[str] = set()
    for item in data:
        if not isinstance(item, dict):
            continue
        code = str(item.get("stock_code") or "").strip().zfill(6)
        corp_name = str(item.get("corp_name") or "").strip()
        if not code or code == "000000" or code in seen_codes:
            continue
        seen_codes.add(code)

        def _safe_num(v: Any) -> float | None:
            if v is None or isinstance(v, bool):
                return None
            try:
                fv = float(v)
                return None if (fv != fv) else fv
            except (TypeError, ValueError):
                return None

        picks.append(
            {
                "stock_code": code,
                "corp_name": corp_name or code,
                "sector": str(item.get("sector") or "기타").strip(),
                "total_score": _safe_num(item.get("total_score")),
                "grade": str(item.get("grade") or "-").strip(),
                "rim_price": _safe_num(item.get("rim_price")),
                "margin_of_safety": _safe_num(item.get("margin_of_safety")),
                "updated_at": str(item.get("updated_at") or "").strip(),
            }
        )

    if not picks:
        return [], "passed_stocks.json에 유효한 종목코드가 포함된 DART 우량주가 없습니다."

    return picks, f"DART 우량주(S/A등급) {len(picks)}개 종목을 불러왔습니다."


if __name__ == "__main__":
    # Windows 콘솔 UTF-8 출력 보장
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    targets = sys.argv[1:] if len(sys.argv) > 1 else ["SK하이닉스", "NVDA"]
    for target in targets:
        try:
            res = analyze_stock(target)
            print_analysis_report(res)
        except Exception as exc:
            print(f"[오류] '{target}' 분석 실패: {exc}", file=sys.stderr)
            raise
