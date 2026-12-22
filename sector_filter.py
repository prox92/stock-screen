import os
import shutil
import tempfile
import warnings
from datetime import datetime
import numpy as np
import pandas as pd


def _ensure_ascii_ca_bundle() -> None:
    """Windows 한글 경로('문서')에서 curl_cffi SSL 오류를 방지하기 위해 CA 번들을 ASCII 경로로 복사합니다."""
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
            certifi.where = lambda _dst=dst: _dst  # type: ignore[assignment]
    except Exception:
        pass


_ensure_ascii_ca_bundle()

import yfinance as yf

warnings.filterwarnings("ignore")

# 50개 미국 산업 ETF 매핑
SECTOR_ETFS = {
    "SOXX": "반도체", "XSD": "반도체 동일가중", "IGV": "소프트웨어", "XSW": "소프트웨어 동일가중",
    "SKYY": "클라우드", "CIBR": "사이버보안", "FDN": "인터넷", "IYZ": "통신",
    "XTL": "통신장비", "BOTZ": "로봇과 AI", "ESPO": "게임", "PEJ": "레저와 여행",
    "XRT": "소매", "ITB": "주택건설", "XHB": "주택과 건축자재", "KRE": "지역은행",
    "KBE": "은행", "IAI": "증권", "KCE": "자본시장", "KIE": "보험",
    "IPAY": "결제", "ITA": "항공우주와 방산", "XAR": "방산 동일가중", "UFO": "우주",
    "PAVE": "인프라 건설", "GRID": "전력망", "NLR": "원전", "URA": "우라늄",
    "IYT": "운송", "JETS": "항공", "GDX": "금광", "SIL": "은광",
    "COPX": "구리 광산", "XME": "금속과 광업", "SLX": "철강", "LIT": "리튬과 배터리",
    "REMX": "희토류", "TAN": "태양광", "XOP": "석유와 가스 생산", "OIH": "석유 서비스",
    "PHO": "물", "MOO": "농업", "XBI": "중소형 신약 개발", "IBB": "대형 바이오",
    "XPH": "중소형 제약", "IHE": "대형 제약", "IHI": "의료기기", "XHE": "의료장비",
    "XHS": "헬스케어 서비스", "WGMI": "비트코인 채굴"
}

from typing import Any


def get_market_traffic_light() -> dict[str, Any]:
    """1단계: 나스닥 종합지수(^IXIC) 주봉 50주/100주 이평선 판정 데이터를 반환합니다."""
    # 충분한 주봉 데이터 확보를 위해 3년치 다운로드
    ixic_w = yf.download("^IXIC", period="3y", interval="1wk", auto_adjust=True, progress=False)
    if ixic_w is None or ixic_w.empty:
        raise ValueError("나스닥 종합지수(^IXIC) 주봉 데이터를 불러오지 못했습니다.")

    if isinstance(ixic_w.columns, pd.MultiIndex):
        close = ixic_w["Close"].iloc[:, 0].dropna()
    else:
        close = ixic_w["Close"].dropna()

    if len(close) < 100:
        raise ValueError(f"나스닥 주봉 데이터가 부족합니다 (확보: {len(close)}주 / 최소 100주 필요).")

    ma50 = close.rolling(50).mean()
    ma100 = close.rolling(100).mean()

    last_date = close.index[-1].strftime("%Y-%m-%d")
    last_price = float(close.iloc[-1])
    last_ma50 = float(ma50.iloc[-1])
    last_ma100 = float(ma100.iloc[-1])

    if last_price > last_ma50:
        status = "green"
        signal_label = "🟢 초록불"
        signal_detail = "50주선 위 - 상승 추세 유지"
    elif last_price >= last_ma100:
        status = "amber"
        signal_label = "🟡 노란불"
        signal_detail = "50주선과 100주선 사이 - 조정/관망 구간"
    else:
        status = "red"
        signal_label = "🔴 빨간불"
        signal_detail = "100주선 아래 - 하락 추세 주의"

    return {
        "last_date": last_date,
        "last_price": last_price,
        "ma50": last_ma50,
        "ma100": last_ma100,
        "diff_ma50_pct": (last_price / last_ma50 - 1) * 100,
        "diff_ma100_pct": (last_price / last_ma100 - 1) * 100,
        "status": status,
        "signal_label": signal_label,
        "signal_detail": signal_detail,
        "signal": f"{signal_label} ({signal_detail})",
    }


def check_market_traffic_light() -> dict[str, Any]:
    """1단계: 나스닥 종합지수(^IXIC) 주봉 50주/100주 이평선 판정 (콘솔 출력용)."""
    print("=" * 70)
    print("🚦 1. 시장의 신호등 (나스닥 종합지수 ^IXIC 주봉 기준)")
    print("=" * 70)

    info = get_market_traffic_light()
    print(f"기준일: {info['last_date']}")
    print(f"종가: {info['last_price']:,.2f} | 50주선: {info['ma50']:,.2f} | 100주선: {info['ma100']:,.2f}")
    print(f"판정: {info['signal']}\n")
    return info


def get_sector_etf_screening() -> dict[str, Any]:
    """2단계: 50개 산업 ETF 4대 조건 정량 필터링 결과를 구조화해 반환합니다."""
    tickers = list(SECTOR_ETFS.keys()) + ["SPY"]
    # 200일선 및 20일 전 기울기 계산을 위해 2년치 일봉 데이터 일괄 다운로드
    raw = yf.download(tickers, period="2y", interval="1d", auto_adjust=True, progress=False, threads=True)
    if raw is None or raw.empty:
        raise ValueError("미국 산업 ETF 가격 데이터를 불러오지 못했습니다.")

    close_df = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw

    # 결측치(상장폐지/일시 지연) 처리
    close_df = close_df.ffill()
    if "SPY" not in close_df.columns:
        raise ValueError("벤치마크(SPY) 데이터를 불러오지 못했습니다.")

    spy = close_df["SPY"].dropna()
    last_date = spy.index[-1].strftime("%Y-%m-%d")

    # 공통 기간 인덱스 (최근 63거래일 ≈ 3개월)
    ret_days = 63
    spy_ret_3m = float((spy.iloc[-1] / spy.iloc[-ret_days] - 1) * 100)

    # [저점 조건용] 최근 60거래일 내 SPY가 만든 저점(전반부 30일 vs 후반부 30일) 비교
    spy_prev_window = spy.iloc[-60:-30]
    spy_curr_window = spy.iloc[-30:]
    spy_made_lower_low = bool(spy_curr_window.min() < spy_prev_window.min())

    # [반등 조건용] 최근 63거래일 중 S&P500(SPY)이 상승 마감한 날 필터링
    spy_daily_ret = spy.pct_change().iloc[-ret_days:]
    spy_up_days = spy_daily_ret[spy_daily_ret > 0].index
    spy_avg_up = float(spy_daily_ret.loc[spy_up_days].mean() * 100)

    results = []

    for ticker, name in SECTOR_ETFS.items():
        if ticker not in close_df.columns or close_df[ticker].dropna().shape[0] < 220:
            results.append({
                "티커": ticker,
                "산업명": name,
                "통과개수": 0,
                "추세(200일선)": "❌",
                "강도(3M초과)": "❌",
                "저점방어": "❌",
                "반등탄력": "❌",
                "3M수익률(%)": np.nan,
                "SPY대비(%p)": np.nan,
                "200일선이격(%)": np.nan,
                "52주고점대비(%)": np.nan,
                "SPY상승일평균(%)": np.nan,
                "현재가($)": np.nan,
                "비고": "데이터 부족(확인 불가)",
            })
            continue

        s = close_df[ticker].reindex(spy.index).ffill().dropna()
        if len(s) < 220:
            results.append({
                "티커": ticker,
                "산업명": name,
                "통과개수": 0,
                "추세(200일선)": "❌",
                "강도(3M초과)": "❌",
                "저점방어": "❌",
                "반등탄력": "❌",
                "3M수익률(%)": np.nan,
                "SPY대비(%p)": np.nan,
                "200일선이격(%)": np.nan,
                "52주고점대비(%)": np.nan,
                "SPY상승일평균(%)": np.nan,
                "현재가($)": np.nan,
                "비고": "데이터 부족(확인 불가)",
            })
            continue

        # 1) 추세: 현재가 > 200일선 AND 오늘 200일선 > 20거래일 전 200일선
        ma200 = s.rolling(200).mean()
        curr_price = float(s.iloc[-1])
        curr_ma200 = float(ma200.iloc[-1])
        prev_ma200 = float(ma200.iloc[-21])  # 약 1개월(20거래일) 전

        cond_trend = (curr_price > curr_ma200) and (curr_ma200 > prev_ma200)
        dist_ma200 = (curr_price / curr_ma200 - 1) * 100

        # 2) 강도: 최근 3개월(63거래일) 수익률 > SPY 3개월 수익률
        etf_ret_3m = float((s.iloc[-1] / s.iloc[-ret_days] - 1) * 100)
        cond_rs = etf_ret_3m > spy_ret_3m

        # 3) 저점: 최근 30일 저점이 직전 30일 저점 이상 유지 (Higher Low)
        etf_prev_low = float(s.iloc[-60:-30].min())
        etf_curr_low = float(s.iloc[-30:].min())
        cond_low = etf_curr_low >= etf_prev_low

        # 4) 반등: 최근 3개월 중 SPY가 오른 날 평균 수익률 > SPY 평균 상승률
        etf_daily_ret = s.pct_change()
        common_up_days = spy_up_days.intersection(etf_daily_ret.index)
        etf_avg_up = float(etf_daily_ret.loc[common_up_days].mean() * 100)
        cond_rebound = etf_avg_up > spy_avg_up

        # 52주 신고가 대비 이격도 (프롬프트 3단계 해석 보조용)
        high_52w = float(s.iloc[-252:].max()) if len(s) >= 252 else float(s.max())
        dist_52w_high = (curr_price / high_52w - 1) * 100

        pass_count = sum([cond_trend, cond_rs, cond_low, cond_rebound])

        results.append({
            "티커": ticker,
            "산업명": name,
            "통과개수": pass_count,
            "추세(200일선)": "✅" if cond_trend else "❌",
            "강도(3M초과)": "✅" if cond_rs else "❌",
            "저점방어": "✅" if cond_low else "❌",
            "반등탄력": "✅" if cond_rebound else "❌",
            "3M수익률(%)": round(etf_ret_3m, 2),
            "SPY대비(%p)": round(etf_ret_3m - spy_ret_3m, 2),
            "200일선이격(%)": round(dist_ma200, 2),
            "52주고점대비(%)": round(dist_52w_high, 2),
            "SPY상승일평균(%)": round(etf_avg_up, 2),
            "현재가($)": round(curr_price, 2),
            "비고": "",
        })

    df = pd.DataFrame(results)
    df = df.sort_values(by=["통과개수", "SPY대비(%p)"], ascending=[False, False], na_position="last").reset_index(drop=True)
    if (df["비고"] == "").all():
        df = df.drop(columns=["비고"])

    # 4개 통과 (만약 3개 미만이면 3개 통과까지 표시)
    pass_4 = df[df["통과개수"] == 4].reset_index(drop=True)
    pass_3_plus = df[df["통과개수"] >= 3].reset_index(drop=True)
    used_fallback_3 = len(pass_4) < 3
    top_df = pass_3_plus if used_fallback_3 else pass_4

    display_cols = [
        "티커", "산업명", "통과개수",
        "추세(200일선)", "강도(3M초과)", "저점방어", "반등탄력",
        "3M수익률(%)", "SPY대비(%p)", "52주고점대비(%)",
    ]

    return {
        "last_date": last_date,
        "spy_ret_3m": spy_ret_3m,
        "spy_avg_up": spy_avg_up,
        "spy_made_lower_low": spy_made_lower_low,
        "spy_low_status": "저점 낮춤(하락)" if spy_made_lower_low else "저점 유지/상승",
        "all_df": df,
        "top_df": top_df,
        "pass_4_count": int(len(pass_4)),
        "pass_3_plus_count": int(len(pass_3_plus)),
        "used_fallback_3": used_fallback_3,
        "display_cols": display_cols,
    }


def run_sector_filter() -> dict[str, Any]:
    """시장 신호등 + 50개 산업 ETF 스크리닝을 한 번에 실행해 대시보드용 결과를 반환합니다."""
    traffic_light = get_market_traffic_light()
    screening = get_sector_etf_screening()
    return {
        "traffic_light": traffic_light,
        "screening": screening,
        "ran_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def screen_sector_etfs() -> dict[str, Any]:
    """2단계: 50개 산업 ETF 4대 조건 정량 필터링 (콘솔 출력 및 CSV 저장용)."""
    print("=" * 70)
    print("📊 2. 50개 미국 산업 ETF 데이터 수집 및 계산 중...")
    print("=" * 70)

    res = get_sector_etf_screening()
    df = res["all_df"]
    top_df = res["top_df"]
    last_date = res["last_date"]

    print(
        f"기준일: {last_date} | SPY 3M 수익률: {res['spy_ret_3m']:.2f}% | "
        f"SPY 반등일 평균: +{res['spy_avg_up']:.2f}% | SPY 최근 저점: {res['spy_low_status']}\n"
    )

    if not res["used_fallback_3"]:
        print(f"🔥 4가지 조건 모두 통과한 주도 산업 ({len(top_df)}개):")
    else:
        print(f"🔥 4개 통과가 3개 미만이어서 3개 이상 통과 산업까지 표시 ({len(top_df)}개):")

    print(top_df[res["display_cols"]].to_string(index=False))

    output_file = f"sector_filter_{last_date}.csv"
    df.to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"\n💾 전체 50개 ETF 결과 저장 완료: {output_file}")
    return res


def _fetch_etf_top_holdings(etf_ticker: str, limit: int = 10) -> list[dict[str, Any]] | None:
    """yfinance Ticker(etf).funds_data.top_holdings에서 상위 보유 종목 최대 10개를 가져옵니다."""
    try:
        holdings = yf.Ticker(etf_ticker).funds_data.top_holdings
        if holdings is None or holdings.empty:
            return None

        rows: list[dict[str, Any]] = []
        for rank, (sym, row) in enumerate(holdings.head(limit).iterrows(), start=1):
            symbol = str(sym).strip() if sym is not None else ""
            if symbol.lower() in ("", "none", "nan", "n/a", "--"):
                symbol = ""

            name = str(row.get("Name", "")).strip() if "Name" in holdings.columns else ""
            weight_raw = row.get("Holding Percent", np.nan) if "Holding Percent" in holdings.columns else np.nan
            try:
                weight_pct = round(float(weight_raw) * 100, 2) if pd.notna(weight_raw) else np.nan
            except (TypeError, ValueError):
                weight_pct = np.nan

            rows.append({
                "보유순위": rank,
                "종목티커": symbol,
                "종목명": name,
                "보유비중(%)": weight_pct,
            })

        return rows if rows else None
    except Exception:
        return None


def get_sector_top10_stocks(screening_res: dict[str, Any] | None = None) -> dict[str, Any]:
    """3단계: 2단계 통과 주도 산업 ETF별 보유 비중 상위 10개 종목 정량 분석 결과를 반환합니다."""
    if screening_res is None:
        screening_res = get_sector_etf_screening()

    top_df: pd.DataFrame = screening_res["top_df"]
    last_date = str(screening_res["last_date"])

    etf_holdings_map: list[tuple[dict[str, Any], list[dict[str, Any]] | None]] = []
    failed_etfs: list[str] = []
    valid_stock_tickers: list[str] = []

    for _, etf_row in top_df.iterrows():
        etf_ticker = str(etf_row["티커"])
        etf_meta = {
            "etf_ticker": etf_ticker,
            "industry": str(etf_row["산업명"]),
            "pass_count": int(etf_row["통과개수"]),
            "etf_ret_3m": float(etf_row["3M수익률(%)"]) if pd.notna(etf_row["3M수익률(%)"]) else np.nan,
        }
        holdings = _fetch_etf_top_holdings(etf_ticker, limit=10)
        if not holdings:
            failed_etfs.append(f"{etf_ticker}({etf_meta['industry']})")
        else:
            for item in holdings:
                sym = item["종목티커"]
                if sym and sym not in valid_stock_tickers:
                    valid_stock_tickers.append(sym)
        etf_holdings_map.append((etf_meta, holdings))

    # 모든 상위 종목 일봉 가격 일괄 다운로드 (200일선 및 52주 최고가 계산용 2년치)
    close_df = pd.DataFrame()
    if valid_stock_tickers:
        raw = yf.download(
            valid_stock_tickers,
            period="2y",
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if raw is not None and not raw.empty:
            if isinstance(raw.columns, pd.MultiIndex):
                close_df = raw["Close"] if "Close" in raw.columns.get_level_values(0) else pd.DataFrame()
            elif "Close" in raw.columns:
                close_df = pd.DataFrame({valid_stock_tickers[0]: raw["Close"]})
            else:
                close_df = raw

    ret_days = 63
    records: list[dict[str, Any]] = []

    for etf_meta, holdings in etf_holdings_map:
        etf_ticker = etf_meta["etf_ticker"]
        industry = etf_meta["industry"]
        pass_count = etf_meta["pass_count"]
        etf_ret_3m = etf_meta["etf_ret_3m"]

        if not holdings:
            records.append({
                "기준일": last_date,
                "ETF티커": etf_ticker,
                "산업명": industry,
                "ETF통과개수": pass_count,
                "보유순위": np.nan,
                "종목티커": "확인 불가",
                "종목명": "확인 불가",
                "보유비중(%)": np.nan,
                "200일선상회": "확인 불가",
                "200일선이격(%)": np.nan,
                "3M수익률(%)": np.nan,
                "ETF_3M수익률(%)": round(etf_ret_3m, 2) if pd.notna(etf_ret_3m) else np.nan,
                "ETF대비초과(%p)": np.nan,
                "52주고점대비(%)": np.nan,
                "현재가($)": np.nan,
                "비고": "보유종목 조회 불가(확인 불가)",
            })
            continue

        for item in holdings:
            sym = item["종목티커"]
            name = item["종목명"] or "확인 불가"
            weight_pct = item["보유비중(%)"]
            rank = item["보유순위"]

            if not sym or sym not in close_df.columns:
                records.append({
                    "기준일": last_date,
                    "ETF티커": etf_ticker,
                    "산업명": industry,
                    "ETF통과개수": pass_count,
                    "보유순위": rank,
                    "종목티커": sym or "확인 불가",
                    "종목명": name,
                    "보유비중(%)": weight_pct,
                    "200일선상회": "확인 불가",
                    "200일선이격(%)": np.nan,
                    "3M수익률(%)": np.nan,
                    "ETF_3M수익률(%)": round(etf_ret_3m, 2) if pd.notna(etf_ret_3m) else np.nan,
                    "ETF대비초과(%p)": np.nan,
                    "52주고점대비(%)": np.nan,
                    "현재가($)": np.nan,
                    "비고": "가격 데이터 확인 불가",
                })
                continue

            s = close_df[sym].dropna()
            if s.empty:
                records.append({
                    "기준일": last_date,
                    "ETF티커": etf_ticker,
                    "산업명": industry,
                    "ETF통과개수": pass_count,
                    "보유순위": rank,
                    "종목티커": sym,
                    "종목명": name,
                    "보유비중(%)": weight_pct,
                    "200일선상회": "확인 불가",
                    "200일선이격(%)": np.nan,
                    "3M수익률(%)": np.nan,
                    "ETF_3M수익률(%)": round(etf_ret_3m, 2) if pd.notna(etf_ret_3m) else np.nan,
                    "ETF대비초과(%p)": np.nan,
                    "52주고점대비(%)": np.nan,
                    "현재가($)": np.nan,
                    "비고": "가격 데이터 확인 불가",
                })
                continue

            curr_price = float(s.iloc[-1])
            notes: list[str] = []

            # ① 200일선 상회 여부
            if len(s) >= 200:
                ma200 = float(s.rolling(200).mean().iloc[-1])
                above_200 = "✅" if curr_price > ma200 else "❌"
                dist_ma200 = round((curr_price / ma200 - 1) * 100, 2)
            else:
                above_200 = "확인 불가"
                dist_ma200 = np.nan
                notes.append("200일선 데이터 부족")

            # ② 최근 3개월(63거래일) 수익률 및 자기 산업 ETF 대비 초과수익률
            if len(s) >= ret_days:
                stock_ret_3m = round((curr_price / float(s.iloc[-ret_days]) - 1) * 100, 2)
                excess_vs_etf = round(stock_ret_3m - etf_ret_3m, 2) if pd.notna(etf_ret_3m) else np.nan
            else:
                stock_ret_3m = np.nan
                excess_vs_etf = np.nan
                notes.append("3M 데이터 부족")

            # ③ 52주 최고가 대비 이격률
            high_52w = float(s.iloc[-252:].max()) if len(s) >= 252 else float(s.max())
            dist_52w_high = round((curr_price / high_52w - 1) * 100, 2) if high_52w > 0 else np.nan

            records.append({
                "기준일": last_date,
                "ETF티커": etf_ticker,
                "산업명": industry,
                "ETF통과개수": pass_count,
                "보유순위": rank,
                "종목티커": sym,
                "종목명": name,
                "보유비중(%)": weight_pct,
                "200일선상회": above_200,
                "200일선이격(%)": dist_ma200,
                "3M수익률(%)": stock_ret_3m,
                "ETF_3M수익률(%)": round(etf_ret_3m, 2) if pd.notna(etf_ret_3m) else np.nan,
                "ETF대비초과(%p)": excess_vs_etf,
                "52주고점대비(%)": dist_52w_high,
                "현재가($)": round(curr_price, 2),
                "비고": ", ".join(notes),
            })

    df_top10 = pd.DataFrame(records)
    output_file = f"sector_top10_{last_date}.csv"

    return {
        "last_date": last_date,
        "target_etf_count": int(len(top_df)),
        "top10_df": df_top10,
        "failed_etfs": failed_etfs,
        "output_file": output_file,
    }


def screen_sector_top10_stocks(screening_res: dict[str, Any] | None = None) -> dict[str, Any]:
    """3단계: 주도 산업 ETF별 보유 비중 상위 10개 종목 분석 (콘솔 요약 출력 및 CSV 저장용)."""
    print("\n" + "=" * 70)
    print("🔍 3. 주도 산업 ETF 보유 비중 상위 10개 종목 분석 중...")
    print("=" * 70)

    res = get_sector_top10_stocks(screening_res)
    df_top10: pd.DataFrame = res["top10_df"]
    output_file: str = res["output_file"]
    failed_etfs: list[str] = res["failed_etfs"]

    df_top10.to_csv(output_file, index=False, encoding="utf-8-sig")

    # ETF별 요약 집계
    summary_rows: list[dict[str, Any]] = []
    for (etf_ticker, industry), grp in df_top10.groupby(["ETF티커", "산업명"], sort=False):
        valid_grp = grp[grp["종목티커"] != "확인 불가"]
        if valid_grp.empty:
            summary_rows.append({
                "ETF": etf_ticker,
                "산업명": industry,
                "ETF_3M(%)": grp["ETF_3M수익률(%)"].iloc[0],
                "상위종목": "확인 불가",
                "200일선상회": "-",
                "ETF초과수익": "-",
                "대표선도주(초과%p)": "확인 불가",
            })
            continue

        cnt_above200 = int((valid_grp["200일선상회"] == "✅").sum())
        cnt_beat_etf = int((valid_grp["ETF대비초과(%p)"] > 0).sum())
        leaders = valid_grp[(valid_grp["200일선상회"] == "✅") & (valid_grp["ETF대비초과(%p)"] > 0)].sort_values(
            by="ETF대비초과(%p)", ascending=False
        )
        if not leaders.empty:
            top1 = leaders.iloc[0]
            leader_txt = f"{top1['종목티커']} ({top1['ETF대비초과(%p)']:+.2f}%p)"
        else:
            best = valid_grp.dropna(subset=["ETF대비초과(%p)"]).sort_values(by="ETF대비초과(%p)", ascending=False)
            if not best.empty:
                top1 = best.iloc[0]
                leader_txt = f"{top1['종목티커']} ({top1['ETF대비초과(%p)']:+.2f}%p)"
            else:
                leader_txt = "확인 불가"

        summary_rows.append({
            "ETF": etf_ticker,
            "산업명": industry,
            "ETF_3M(%)": grp["ETF_3M수익률(%)"].iloc[0],
            "상위종목": f"{len(valid_grp)}개",
            "200일선상회": f"{cnt_above200}/{len(valid_grp)}",
            "ETF초과수익": f"{cnt_beat_etf}/{len(valid_grp)}",
            "대표선도주(초과%p)": leader_txt,
        })

    print(f"대상 주도 산업 ETF: {res['target_etf_count']}개 | 기준일: {res['last_date']}")
    if failed_etfs:
        print(f"⚠️ 보유종목 확인 불가 ETF ({len(failed_etfs)}개): {', '.join(failed_etfs)}")

    print("\n📌 ETF별 상위 10개 종목 요약:")
    print(pd.DataFrame(summary_rows).to_string(index=False))

    # 200일선 상회 + 자기 ETF 초과수익 선도 종목 상위 20개 출력
    strong_df = df_top10[
        (df_top10["200일선상회"] == "✅") & (df_top10["ETF대비초과(%p)"] > 0)
    ].sort_values(by=["ETF통과개수", "ETF대비초과(%p)"], ascending=[False, False])

    if not strong_df.empty:
        show_cols = [
            "ETF티커", "산업명", "종목티커", "보유비중(%)",
            "200일선상회", "3M수익률(%)", "ETF대비초과(%p)", "52주고점대비(%)",
        ]
        print(f"\n🏆 200일선 상회 & 자기 산업 ETF 초과수익 핵심 종목 (총 {len(strong_df)}건 중 상위 {min(20, len(strong_df))}건):")
        print(strong_df[show_cols].head(20).to_string(index=False))
    else:
        print("\nℹ️ 200일선 상회 및 ETF 초과수익 조건을 동시 충족한 종목이 없습니다.")

    print(f"\n💾 3단계 상위 10개 종목 결과 저장 완료: {output_file}")
    return res


if __name__ == "__main__":
    check_market_traffic_light()
    screening_res = screen_sector_etfs()
    screen_sector_top10_stocks(screening_res)