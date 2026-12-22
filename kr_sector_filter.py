import os
import shutil
import tempfile
import warnings
from datetime import datetime
from typing import Any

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

# 벤치마크: KODEX 200
BENCHMARK_TICKER = "069500.KS"
BENCHMARK_NAME = "KODEX 200"

# 시장 신호등 지수: 코스피 & 코스닥
KR_MARKET_INDICES: dict[str, str] = {
    "^KS11": "코스피 (KOSPI)",
    "^KQ11": "코스닥 (KOSDAQ)",
}

# 30개 국내 대표 산업/테마 ETF 매핑 (Yahoo Finance 검증 완료)
KR_SECTOR_ETFS: dict[str, str] = {
    # 반도체
    "091160.KS": "반도체 (KODEX 반도체)",
    "396500.KS": "반도체 TOP10 (TIGER Fn반도체TOP10)",
    # 2차전지
    "305720.KS": "2차전지 (KODEX 2차전지산업)",
    "305540.KS": "2차전지 테마 (TIGER 2차전지테마)",
    # 바이오 / 헬스케어
    "244580.KS": "바이오 (KODEX 바이오)",
    "143860.KS": "헬스케어 (TIGER 헬스케어)",
    "261070.KS": "코스닥 바이오 (TIGER 코스닥150바이오테크)",
    # 자동차
    "091180.KS": "자동차 (KODEX 자동차)",
    # 조선 / 중공업
    "494670.KS": "조선 (TIGER 조선TOP10)",
    "466920.KS": "조선 TOP3 (SOL 조선TOP3플러스)",
    "139230.KS": "중공업 (TIGER 200 중공업)",
    # 방산
    "463250.KS": "방산·우주 (TIGER K방산&우주)",
    "449450.KS": "K방산 (PLUS K방산)",
    # 금융 (은행 · 보험 · 증권)
    "091170.KS": "은행 (KODEX 은행)",
    "140700.KS": "보험 (KODEX 보험)",
    "102970.KS": "증권 (KODEX 증권)",
    # 원전
    "0091P0.KS": "원전 (TIGER 코리아원자력)",
    "434730.KS": "원자력 (HANARO 원자력iSelect)",
    # 전력기기
    "487240.KS": "전력기기 (KODEX AI전력핵심설비)",
    # IT / 소프트웨어
    "266370.KS": "IT (KODEX IT)",
    "157490.KS": "소프트웨어 (TIGER 소프트웨어)",
    # 게임
    "300950.KS": "게임 (KODEX 게임산업)",
    # 화장품
    "228790.KS": "화장품 (TIGER 화장품)",
    # 엔터 / 미디어
    "228810.KS": "엔터·미디어 (TIGER 미디어컨텐츠)",
    "266360.KS": "K콘텐츠 (KODEX K콘텐츠)",
    # 리츠
    "329200.KS": "리츠 (TIGER 리츠부동산인프라)",
    # 기타 핵심 국내 산업
    "117680.KS": "철강 (KODEX 철강)",
    "117700.KS": "건설 (KODEX 건설)",
    "140710.KS": "운송 (KODEX 운송)",
    "139250.KS": "에너지·화학 (TIGER 200 에너지화학)",
}


def _evaluate_weekly_traffic_light(symbol: str, label: str) -> dict[str, Any]:
    """단일 지수의 주봉 50주/100주 이평선 신호등 상태를 계산합니다."""
    hist_w = yf.download(symbol, period="3y", interval="1wk", auto_adjust=True, progress=False)
    if hist_w is None or hist_w.empty:
        raise ValueError(f"{label}({symbol}) 주봉 데이터를 불러오지 못했습니다.")

    if isinstance(hist_w.columns, pd.MultiIndex):
        close = hist_w["Close"].iloc[:, 0].dropna()
    else:
        close = hist_w["Close"].dropna()

    if len(close) < 100:
        raise ValueError(f"{label}({symbol}) 주봉 데이터가 부족합니다 (확보: {len(close)}주 / 최소 100주 필요).")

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
        "symbol": symbol,
        "name": label,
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


def get_kr_market_traffic_lights() -> list[dict[str, Any]]:
    """1단계: 코스피(^KS11) 및 코스닥(^KQ11) 주봉 50주/100주 이평선 판정 데이터를 반환합니다."""
    return [
        _evaluate_weekly_traffic_light(symbol, label)
        for symbol, label in KR_MARKET_INDICES.items()
    ]


def check_market_traffic_light() -> list[dict[str, Any]]:
    """1단계: 코스피(^KS11) · 코스닥(^KQ11) 주봉 50주/100주 이평선 판정 (콘솔 출력용)."""
    print("=" * 74)
    print("🚦 1. 국내 시장의 신호등 (코스피 ^KS11 · 코스닥 ^KQ11 주봉 기준)")
    print("=" * 74)

    infos = get_kr_market_traffic_lights()
    for info in infos:
        print(f"[{info['name']} ({info['symbol']})] 기준일: {info['last_date']}")
        print(
            f"  종가: {info['last_price']:,.2f} | "
            f"50주선: {info['ma50']:,.2f} ({info['diff_ma50_pct']:+.2f}%) | "
            f"100주선: {info['ma100']:,.2f} ({info['diff_ma100_pct']:+.2f}%)"
        )
        print(f"  판정: {info['signal']}\n")
    return infos


def get_kr_sector_etf_screening() -> dict[str, Any]:
    """2단계: 국내 30개 대표 섹터 ETF 4대 조건 정량 필터링 결과를 구조화해 반환합니다."""
    tickers = list(KR_SECTOR_ETFS.keys()) + [BENCHMARK_TICKER]
    # 200일선 및 20거래일 전 기울기 계산을 위해 2년치 일봉 데이터 일괄 다운로드
    raw = yf.download(tickers, period="2y", interval="1d", auto_adjust=True, progress=False, threads=True)
    if raw is None or raw.empty:
        raise ValueError("국내 섹터 ETF 가격 데이터를 불러오지 못했습니다.")

    close_df = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    close_df = close_df.ffill()

    if BENCHMARK_TICKER not in close_df.columns:
        raise ValueError(f"벤치마크({BENCHMARK_NAME}, {BENCHMARK_TICKER}) 데이터를 불러오지 못했습니다.")

    bm = close_df[BENCHMARK_TICKER].dropna()
    last_date = bm.index[-1].strftime("%Y-%m-%d")

    # 공통 기간 인덱스 (최근 63거래일 ≈ 3개월)
    ret_days = 63
    bm_ret_3m = float((bm.iloc[-1] / bm.iloc[-ret_days] - 1) * 100)

    # [저점 조건용] 최근 60거래일 내 KODEX 200 저점(전반부 30일 vs 후반부 30일) 비교
    bm_prev_window = bm.iloc[-60:-30]
    bm_curr_window = bm.iloc[-30:]
    bm_made_lower_low = bool(bm_curr_window.min() < bm_prev_window.min())

    # [반등 조건용] 최근 63거래일 중 KODEX 200이 상승 마감한 날 필터링
    bm_daily_ret = bm.pct_change().iloc[-ret_days:]
    bm_up_days = bm_daily_ret[bm_daily_ret > 0].index
    bm_avg_up = float(bm_daily_ret.loc[bm_up_days].mean() * 100)

    results: list[dict[str, Any]] = []

    for ticker, name in KR_SECTOR_ETFS.items():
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
                "KODEX200대비(%p)": np.nan,
                "200일선이격(%)": np.nan,
                "52주고점대비(%)": np.nan,
                "KODEX200상승일평균(%)": np.nan,
                "현재가(원)": np.nan,
                "비고": "데이터 부족(확인 불가)",
            })
            continue

        s = close_df[ticker].reindex(bm.index).ffill().dropna()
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
                "KODEX200대비(%p)": np.nan,
                "200일선이격(%)": np.nan,
                "52주고점대비(%)": np.nan,
                "KODEX200상승일평균(%)": np.nan,
                "현재가(원)": np.nan,
                "비고": "데이터 부족(확인 불가)",
            })
            continue

        # 1) 추세: 현재가 > 200일선 AND 오늘 200일선 > 20거래일 전 200일선
        ma200 = s.rolling(200).mean()
        curr_price = float(s.iloc[-1])
        curr_ma200 = float(ma200.iloc[-1])
        prev_ma200 = float(ma200.iloc[-21])

        cond_trend = (curr_price > curr_ma200) and (curr_ma200 > prev_ma200)
        dist_ma200 = (curr_price / curr_ma200 - 1) * 100

        # 2) 강도: 최근 3개월(63거래일) 수익률 > KODEX 200 3개월 수익률
        etf_ret_3m = float((s.iloc[-1] / s.iloc[-ret_days] - 1) * 100)
        cond_rs = etf_ret_3m > bm_ret_3m

        # 3) 저점: 최근 30일 저점이 직전 30일 저점 이상 유지 (Higher Low)
        etf_prev_low = float(s.iloc[-60:-30].min())
        etf_curr_low = float(s.iloc[-30:].min())
        cond_low = etf_curr_low >= etf_prev_low

        # 4) 반등: 최근 3개월 중 KODEX 200이 오른 날 평균 수익률 > KODEX 200 평균 상승률
        etf_daily_ret = s.pct_change()
        common_up_days = bm_up_days.intersection(etf_daily_ret.index)
        etf_avg_up = float(etf_daily_ret.loc[common_up_days].mean() * 100)
        cond_rebound = etf_avg_up > bm_avg_up

        # 52주 신고가 대비 이격도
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
            "KODEX200대비(%p)": round(etf_ret_3m - bm_ret_3m, 2),
            "200일선이격(%)": round(dist_ma200, 2),
            "52주고점대비(%)": round(dist_52w_high, 2),
            "KODEX200상승일평균(%)": round(etf_avg_up, 2),
            "현재가(원)": int(round(curr_price)),
            "비고": "",
        })

    df = pd.DataFrame(results)
    df = df.sort_values(
        by=["통과개수", "KODEX200대비(%p)"],
        ascending=[False, False],
        na_position="last",
    ).reset_index(drop=True)
    if (df["비고"] == "").all():
        df = df.drop(columns=["비고"])

    # 4개 통과 (3개 미만이면 3개 이상 통과까지 표시)
    pass_4 = df[df["통과개수"] == 4].reset_index(drop=True)
    pass_3_plus = df[df["통과개수"] >= 3].reset_index(drop=True)
    used_fallback_3 = len(pass_4) < 3
    top_df = pass_3_plus if used_fallback_3 else pass_4

    display_cols = [
        "티커", "산업명", "통과개수",
        "추세(200일선)", "강도(3M초과)", "저점방어", "반등탄력",
        "3M수익률(%)", "KODEX200대비(%p)", "52주고점대비(%)",
    ]

    return {
        "last_date": last_date,
        "benchmark_ticker": BENCHMARK_TICKER,
        "benchmark_name": BENCHMARK_NAME,
        "bm_ret_3m": bm_ret_3m,
        "bm_avg_up": bm_avg_up,
        "bm_made_lower_low": bm_made_lower_low,
        "bm_low_status": "저점 낮춤(하락)" if bm_made_lower_low else "저점 유지/상승",
        "all_df": df,
        "top_df": top_df,
        "pass_4_count": int(len(pass_4)),
        "pass_3_plus_count": int(len(pass_3_plus)),
        "used_fallback_3": used_fallback_3,
        "display_cols": display_cols,
    }


def run_kr_sector_filter() -> dict[str, Any]:
    """국내 시장 신호등 + 국내 대표 섹터 ETF 스크리닝을 한 번에 실행해 구조화된 결과를 반환합니다."""
    traffic_lights = get_kr_market_traffic_lights()
    screening = get_kr_sector_etf_screening()
    return {
        "traffic_lights": traffic_lights,
        "screening": screening,
        "ran_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def screen_kr_sector_etfs() -> dict[str, Any]:
    """2단계: 국내 30개 대표 섹터 ETF 4대 조건 정량 필터링 (콘솔 출력 및 CSV 저장용)."""
    print("=" * 74)
    print(f"📊 2. 국내 {len(KR_SECTOR_ETFS)}개 대표 섹터 ETF 데이터 수집 및 계산 중... (벤치마크: {BENCHMARK_NAME})")
    print("=" * 74)

    res = get_kr_sector_etf_screening()
    df = res["all_df"]
    top_df = res["top_df"]
    last_date = res["last_date"]

    print(
        f"기준일: {last_date} | {BENCHMARK_NAME} 3M 수익률: {res['bm_ret_3m']:.2f}% | "
        f"{BENCHMARK_NAME} 반등일 평균: +{res['bm_avg_up']:.2f}% | "
        f"{BENCHMARK_NAME} 최근 저점: {res['bm_low_status']}\n"
    )

    if not res["used_fallback_3"]:
        print(f"🔥 4가지 조건 모두 통과한 국내 주도 섹터 ({len(top_df)}개):")
    else:
        print(f"🔥 4개 통과가 3개 미만이어서 3개 이상 통과 섹터까지 표시 ({len(top_df)}개):")

    print(top_df[res["display_cols"]].to_string(index=False))

    output_file = f"kr_sector_filter_{last_date}.csv"
    df.to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"\n💾 전체 {len(df)}개 국내 섹터 ETF 결과 저장 완료: {output_file}")
    return res


if __name__ == "__main__":
    check_market_traffic_light()
    screen_kr_sector_etfs()
