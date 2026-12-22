"""
Stock-Screen 텔레그램 봇 (telegram_bot.py)

- python-telegram-bot (v20+ 비동기 ApplicationBuilder Polling) 사용
- .env에서 TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID 로드
- TELEGRAM_CHAT_ID 설정 시 해당 chat_id의 메시지만 허용 (타인 접근 차단)
- analyzer.py의 4대 방법론 '종합 매수 적합 확률(%)' 결과를 모바일 3초 요약 양식으로 회신
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import sys
from typing import Any

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from analyzer import (
    analyze_stock,
    calculate_buy_probability,
    fetch_top_trading_value,
    load_fundamental_picks,
)
from kr_sector_filter import run_kr_sector_filter

# Windows 콘솔 UTF-8 출력 보장
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

load_dotenv()

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("stock_screen_bot")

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


# ---------------------------------------------------------------------------
# 환경변수 및 보안 검증
# ---------------------------------------------------------------------------

def _load_allowed_chat_ids() -> set[str]:
    raw = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not raw:
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}


ALLOWED_CHAT_IDS: set[str] = _load_allowed_chat_ids()


def is_authorized(update: Update) -> bool:
    """TELEGRAM_CHAT_ID가 설정된 경우 허용된 chat_id의 메시지만 통과시킵니다."""
    if not ALLOWED_CHAT_IDS:
        return True
    chat = update.effective_chat
    if chat is None:
        return False
    allowed = str(chat.id) in ALLOWED_CHAT_IDS
    if not allowed:
        logger.warning("차단된 chat_id 접근 시도: %s", chat.id)
    return allowed


# ---------------------------------------------------------------------------
# watchlist.json 로드 및 안전 포맷팅 헬퍼
# ---------------------------------------------------------------------------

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
        cleaned: list[str] = []
        for entry in data:
            if entry is None:
                continue
            for token in str(entry).replace("\n", ",").split(","):
                t = token.strip()
                if t:
                    cleaned.append(t)
        deduped = list(dict.fromkeys(cleaned))
        return deduped if deduped else list(DEFAULT_WATCHLIST)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return list(DEFAULT_WATCHLIST)


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _fmt_price(val: Any, market: str, fallback: str = "산출 불가") -> str:
    num = _to_float(val)
    if num is None:
        return fallback
    return f"{num:,.0f}원" if market == "KR" else f"${num:,.2f}"


def _fmt_pct(val: Any, decimals: int = 2, signed: bool = False, fallback: str = "조회 불가") -> str:
    num = _to_float(val)
    if num is None:
        return fallback
    sign = "+" if signed else ""
    return f"{num:{sign}.{decimals}f}%"


def select_top_reasons(reasons: list[dict[str, Any]], buy_prob: float, limit: int = 3) -> list[str]:
    """
    단순 참고/제외 문구(passed is None 또는 max_points == 0)를 걸러내고,
    고점 일중 전환(🚨)·하락 다이버전스(⚠️) 경고가 켜졌다면 최우선(1번 근거)으로 배치하며,
    그 외에는 배점 비중(max_points)이 큰 핵심 항목 우선으로 상위 3개를 추출합니다.
    """
    meaningful = [
        r
        for r in (reasons or [])
        if r.get("passed") is not None and (_to_float(r.get("max_points")) or 0.0) > 0 and r.get("text")
    ]
    if not meaningful:
        return []

    prefer_positive = buy_prob >= 55.0

    def _sort_key(r: dict[str, Any]) -> tuple[int, float, int, float]:
        # priority_rank == 0 (고점 일중 전환 / 하락 다이버전스 경고) 최우선
        # priority_rank == 1 (⚡ RSI(2)<5 급락 기회 max_points=6, 🏆 RS 주도주 max_points=5) 차순위
        p_rank = int(r.get("priority_rank", 2))
        max_pts = _to_float(r.get("max_points")) or 0.0
        pts = _to_float(r.get("points")) or 0.0
        return (
            p_rank,
            -max_pts,
            0 if bool(r.get("passed")) == prefer_positive else 1,
            -abs(pts),
        )

    meaningful.sort(key=_sort_key)

    top_lines: list[str] = []
    for item in meaningful[:limit]:
        icon = str(item.get("icon") or ("✅" if item.get("passed") else "❌"))
        text = str(item.get("text")).strip()
        top_lines.append(f"{icon} {text}")
    return top_lines


# ---------------------------------------------------------------------------
# 모바일 3초 요약 포맷팅 (개별 종목 / /scan)
# ---------------------------------------------------------------------------

def format_analysis_message(analysis: dict[str, Any]) -> str:
    sym = analysis.get("symbol") or {}
    ind = analysis.get("indicators") or {}
    prob = analysis.get("probability") or calculate_buy_probability(analysis)
    market = sym.get("market", "KR")

    name = str(sym.get("name") or sym.get("query") or "-")
    ticker = str(sym.get("ticker") or "-")
    curr_price_str = _fmt_price(ind.get("current_price"), market, fallback="조회 불가")
    dd_52w = _to_float(ind.get("drawdown_from_52w_high"))
    mdd_str = f"{dd_52w:.2f}%" if dd_52w is not None else "조회 불가"

    buy_prob = _to_float(prob.get("buy_prob"))
    buy_prob_str = f"{buy_prob:.1f}%" if buy_prob is not None else "산출 불가"
    action_label = str(prob.get("action_label") or "판정 불가")

    buy_px_str = _fmt_price(prob.get("buy_price"), market)
    early_px_str = _fmt_price(prob.get("early_buy_price") or prob.get("buy_price"), market)
    final_px_str = _fmt_price(prob.get("final_trend_price"), market)
    is_downtrend_wait = bool(prob.get("is_downtrend_wait"))
    is_early_turn_ready = bool(prob.get("is_early_turn_ready"))

    if is_downtrend_wait:
        buy_bullets = [
            f"• 1차 조기 전환가: {early_px_str} (비중 30% 분할)",
            f"• 최종 추세 확인가: {final_px_str} (월봉 10이평선)",
        ]
    else:
        buy_bullets = [f"• 권장 매수 기준가: {buy_px_str}"]

    target_px_str = _fmt_price(prob.get("target_sell_price"), market)
    gain_pct = _to_float(prob.get("target_gain_pct"))
    target_line = (
        f"{target_px_str} ({gain_pct:+.1f}%)" if gain_pct is not None else target_px_str
    )

    stop_px_str = _fmt_price(prob.get("stop_loss_price"), market)
    loss_pct = _to_float(prob.get("stop_loss_pct"))
    stop_line = (
        f"{stop_px_str} (-{loss_pct:.1f}%)" if loss_pct is not None else stop_px_str
    )
    ma10_exit_str = _fmt_price(prob.get("ma10_exit_price") or ind.get("ma10_exit_price"), market)

    if is_early_turn_ready:
        other_reasons = [
            r for r in (prob.get("reasons") or [])
            if "바닥권 초기 반등 신호 포착" not in str(r.get("text") or "")
        ]
        top_reasons = ["🌱 바닥권 초기 반등 신호 포착"] + select_top_reasons(
            other_reasons, buy_prob or 0.0, limit=2
        )
    else:
        top_reasons = select_top_reasons(prob.get("reasons") or [], buy_prob or 0.0, limit=3)

    rs_tag = " [주도주]" if (prob.get("is_rs_strong") or ind.get("is_rs_strong")) else ""

    lines = [
        f"📊 {name} ({ticker}){rs_tag}",
        f"현재가: {curr_price_str} (52주 고점 대비 {mdd_str})",
        "",
        f"🎯 종합 매수 적합 확률: {buy_prob_str}",
        f"결론: {action_label}",
        "",
        "💡 핵심 가격 기준",
        *buy_bullets,
        f"• 목표 매도가: {target_line}",
        f"• 손절/위험관리: {stop_line}",
        f"• 추세 청산선(10일선): {ma10_exit_str}",
        "",
        "🔎 핵심 근거 3줄",
    ]
    if top_reasons:
        for idx, reason in enumerate(top_reasons, start=1):
            lines.append(f"{idx}. {reason}")
    else:
        lines.append("1. 유효한 핵심 근거 데이터가 없습니다.")

    return "\n".join(lines)


def format_scan_summary(results: list[dict[str, Any]], errors: list[str]) -> str:
    """
    watchlist.json 일괄 스캔 결과를 종합 매수 적합 확률(buy_prob) 내림차순으로 정렬하고,
    55% 이상(적극 매수 고려 / 분할 매수·관심) 종목만 한 줄씩 요약해 반환합니다.
    """
    scored: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    for res in results:
        prob = res.get("probability") or calculate_buy_probability(res)
        bp = _to_float(prob.get("buy_prob")) or 0.0
        scored.append((bp, res, prob))

    scored.sort(key=lambda x: x[0], reverse=True)
    candidates = [item for item in scored if item[0] >= 55.0]

    lines = [f"🔍 관심종목 일괄 스캔 (총 {len(results)}종목 분석)"]

    if not candidates:
        lines.append("")
        lines.append("현재 매수 적합(55% 이상) 조건을 충족하는 관심종목이 없습니다.")
    else:
        lines.append("")
        for bp, res, prob in candidates:
            sym = res.get("symbol") or {}
            ind = res.get("indicators") or {}
            mkt = sym.get("market", "KR")
            nm = str(sym.get("name") or sym.get("ticker") or "-")
            rs_tag = " [주도주]" if (prob.get("is_rs_strong") or ind.get("is_rs_strong")) else ""
            emoji = "🟢" if bp >= 75.0 else "🟡"
            buy_s = _fmt_price(prob.get("early_buy_price") or prob.get("buy_price"), mkt)
            buy_part = f"1차조기 {buy_s}(30%분할)" if prob.get("is_downtrend_wait") else f"매수 {buy_s}"
            tgt_s = _fmt_price(prob.get("target_sell_price"), mkt)
            stp_s = _fmt_price(prob.get("stop_loss_price"), mkt)
            lines.append(f"• {emoji} {nm}{rs_tag}: {bp:.1f}% | {buy_part} / 목표 {tgt_s} / 손절 {stp_s}")

    if errors:
        lines.append("")
        lines.append(f"⚠️ 조회 실패 ({len(errors)}건): {', '.join(errors)}")

    return "\n".join(lines)


def format_hot_summary(analyzed_items: list[tuple[dict[str, Any], dict[str, Any]]]) -> str:
    """
    거래대금 상위 20종목 분석 결과 중 buy_prob >= 60%인 주도주만 확률 내림차순으로 요약합니다.
    60% 이상 종목이 없으면 안내 문구와 함께 상위 3개 종목의 이름·확률(%)을 참고용으로 덧붙입니다.
    """
    records: list[dict[str, Any]] = []
    dates: list[str] = []

    for meta, analysis in analyzed_items:
        ind = analysis.get("indicators") or {}
        prob = analysis.get("probability") or calculate_buy_probability(analysis)
        bp = _to_float(prob.get("buy_prob")) or 0.0
        tv_krw = _to_float(meta.get("trading_value")) or _to_float(ind.get("trading_value")) or 0.0
        as_of = str(ind.get("as_of_date") or "").strip()
        if as_of:
            dates.append(as_of)

        records.append(
            {
                "name": str(meta.get("name") or (analysis.get("symbol") or {}).get("name") or "-"),
                "market_kr": str(meta.get("market") or "코스피"),
                "trading_value": tv_krw,
                "buy_prob": bp,
                "ind": ind,
                "prob": prob,
            }
        )

    records.sort(key=lambda r: (r["buy_prob"], r["trading_value"]), reverse=True)
    as_of_date = max(dates) if dates else "-"
    hot_picks = [r for r in records if r["buy_prob"] >= 60.0]

    lines = [
        "🔥 오늘의 주도주 스캔 (거래대금 상위 20종목 중 확률 60%↑)",
        f"기준일: {as_of_date}",
    ]

    if not hot_picks:
        lines.append("")
        lines.append("오늘 거래대금 상위 20종목 중 종합 매수 적합 확률 60% 이상인 종목이 없습니다.")
        if records:
            lines.append("")
            lines.append("📌 참고: 상위 3개 종목")
            for idx, r in enumerate(records[:3], start=1):
                lines.append(f"{idx}. {r['name']} ({r['market_kr']}) — {r['buy_prob']:.1f}%")
        return "\n".join(lines)

    for rank, r in enumerate(hot_picks, start=1):
        ind = r["ind"]
        prob = r["prob"]
        bp = r["buy_prob"]
        emoji = "🟢" if bp >= 75.0 else "🟡"
        curr_s = _fmt_price(ind.get("current_price"), "KR", fallback="조회 불가")
        tv_eok = f"{r['trading_value'] / 1e8:,.0f}" if r["trading_value"] > 0 else "조회 불가"
        buy_label = "1차조기전환" if prob.get("is_downtrend_wait") else "매수"
        buy_s = _fmt_price(prob.get("early_buy_price") or prob.get("buy_price"), "KR")
        tgt_s = _fmt_price(prob.get("target_sell_price"), "KR")
        stp_s = _fmt_price(prob.get("stop_loss_price"), "KR")

        badges: list[str] = []
        if prob.get("is_early_turn_ready"):
            badges.append("🌱 초기 반등 신호")
        if prob.get("is_rs_strong") or ind.get("is_rs_strong"):
            rs_ex = _to_float(ind.get("rs_excess_20d"))
            badges.append(f"🏆 RS 강함({rs_ex:+.1f}%)" if rs_ex is not None else "🏆 RS 강함")
        if prob.get("is_rsi2_dip") or ind.get("is_rsi2_dip"):
            badges.append("⚡ RSI(2)<5 급락 기회")
        if prob.get("is_rsi_bear_div") or ind.get("is_rsi_bear_div"):
            badges.append("⚠️ RSI 하락 다이버전스")
        if prob.get("is_kullamagi_setup") or ind.get("is_kullamagi_setup"):
            badges.append("🌊 10·20일선 서핑")
        if prob.get("is_hammer_confirmed") or ind.get("is_hammer_confirmed"):
            badges.append("🔨 망치형 돌파")
        if prob.get("is_shooting_star_warn") or ind.get("is_shooting_star_warn"):
            badges.append("🌠 유성형 경고")
        if prob.get("is_key_reversal") or ind.get("is_key_reversal"):
            badges.append("🚨 고점 대량음봉 경고")

        lines.append("")
        lines.append(f"{rank}. {emoji} {r['name']} ({r['market_kr']}) — {bp:.1f}%")
        lines.append(f"   • 현재가: {curr_s} | 거래대금: {tv_eok}억 원")
        lines.append(f"   • {buy_label}: {buy_s} / 목표: {tgt_s} / 손절: {stp_s}")
        if badges:
            lines.append(f"   • 특이 신호: {' · '.join(badges)}")

    return "\n".join(lines)


def format_dart_summary(
    analyzed_items: list[tuple[dict[str, Any], dict[str, Any]]],
    errors: list[str] | None = None,
    min_buy_prob: float = 60.0,
) -> str:
    """
    passed_stocks.json(DART S/A 우량주) 차트·수급 분석 결과 중
    매수 확률 >= min_buy_prob(기본 60%) 종목만 간결하게 요약해 반환합니다.
    """
    records: list[dict[str, Any]] = []
    dates: list[str] = []

    for pick, analysis in analyzed_items:
        sym = analysis.get("symbol") or {}
        ind = analysis.get("indicators") or {}
        prob = analysis.get("probability") or calculate_buy_probability(analysis)
        bp = _to_float(prob.get("buy_prob")) or 0.0
        dart_score = _to_float(pick.get("total_score"))
        mos = _to_float(pick.get("margin_of_safety"))
        rim_px = _to_float(pick.get("rim_price"))
        as_of = str(ind.get("as_of_date") or "").strip()
        if as_of:
            dates.append(as_of)

        records.append(
            {
                "name": str(pick.get("corp_name") or sym.get("name") or "-"),
                "code": str(pick.get("stock_code") or sym.get("ticker") or "-"),
                "grade": str(pick.get("grade") or "-"),
                "dart_score": dart_score,
                "mos": mos,
                "rim_px": rim_px,
                "buy_prob": bp,
                "ind": ind,
                "prob": prob,
            }
        )

    records.sort(
        key=lambda r: (r["buy_prob"], r["dart_score"] if r["dart_score"] is not None else -1.0),
        reverse=True,
    )
    as_of_date = max(dates) if dates else "-"
    matched = [r for r in records if r["buy_prob"] >= min_buy_prob]

    lines = [
        f"🧬 DART 우량주(S/A) × 차트 매수 타이밍 (확률 {min_buy_prob:.0f}%↑)",
        f"분석: {len(records)}종목 | 기준일: {as_of_date}",
    ]

    if not matched:
        lines.append("")
        lines.append(
            f"DART 우량주 중 현재 차트·수급 매수 확률 {min_buy_prob:.0f}% 이상 조건을 충족하는 종목이 없습니다."
        )
        if records:
            lines.append("")
            lines.append("📌 참고: 차트 확률 상위 3개 종목")
            for idx, r in enumerate(records[:3], start=1):
                ds_str = f"{r['dart_score']:.1f}점" if r["dart_score"] is not None else "-"
                lines.append(
                    f"{idx}. {r['name']} ({r['code']}) — 차트 {r['buy_prob']:.1f}% | DART {r['grade']}({ds_str})"
                )
    else:
        for rank, r in enumerate(matched, start=1):
            ind = r["ind"]
            prob = r["prob"]
            bp = r["buy_prob"]
            emoji = "🟢" if bp >= 75.0 else "🟡"
            ds_str = f"{r['dart_score']:.1f}점" if r["dart_score"] is not None else "-"
            curr_s = _fmt_price(ind.get("current_price"), "KR", fallback="조회 불가")
            mos_s = _fmt_pct(r["mos"], 1, signed=True, fallback="-")
            rim_s = _fmt_price(r["rim_px"], "KR", fallback="-")
            buy_label = "1차조기전환" if prob.get("is_downtrend_wait") else "매수"
            buy_s = _fmt_price(prob.get("early_buy_price") or prob.get("buy_price"), "KR")
            tgt_s = _fmt_price(prob.get("target_sell_price"), "KR")
            stp_s = _fmt_price(prob.get("stop_loss_price"), "KR")

            badges: list[str] = []
            if prob.get("is_early_turn_ready"):
                badges.append("🌱 초기 반등 신호")
            if prob.get("is_rs_strong") or ind.get("is_rs_strong"):
                rs_ex = _to_float(ind.get("rs_excess_20d"))
                badges.append(f"🏆 RS({rs_ex:+.1f}%)" if rs_ex is not None else "🏆 RS 강함")
            if prob.get("is_kullamagi_setup") or ind.get("is_kullamagi_setup"):
                badges.append("🌊 10·20일선 서핑")
            if prob.get("is_rsi2_dip") or ind.get("is_rsi2_dip"):
                badges.append("⚡ RSI(2)<5")
            if prob.get("is_hammer_confirmed") or ind.get("is_hammer_confirmed"):
                badges.append("🔨 망치형 돌파")
            if prob.get("is_key_reversal") or ind.get("is_key_reversal"):
                badges.append("🚨 고점 음봉 경고")

            lines.append("")
            lines.append(f"{rank}. {emoji} {r['name']} ({r['code']}) — 차트 {bp:.1f}% | DART {r['grade']}({ds_str})")
            lines.append(f"   • 현재가: {curr_s} | 안전마진: {mos_s} (RIM {rim_s})")
            lines.append(f"   • {buy_label}: {buy_s} / 목표: {tgt_s} / 손절: {stp_s}")
            if badges:
                lines.append(f"   • 신호: {' · '.join(badges)}")

    if errors:
        lines.append("")
        lines.append(f"⚠️ 조회 실패 ({len(errors)}건): {', '.join(errors)}")

    return "\n".join(lines)


def format_ksector_summary(res: dict[str, Any]) -> str:
    """/ksector 명령어용 코스피·코스닥 신호등 + 국내 주도 섹터 ETF 모바일 요약 포맷."""
    traffic_lights: list[dict[str, Any]] = res.get("traffic_lights") or []
    sc: dict[str, Any] = res.get("screening") or {}
    all_df = sc.get("all_df")
    top_df = sc.get("top_df")
    last_date = str(sc.get("last_date") or "-")
    bm_name = str(sc.get("benchmark_name") or "KODEX 200")
    bm_ret_3m = _to_float(sc.get("bm_ret_3m"))
    bm_avg_up = _to_float(sc.get("bm_avg_up"))
    bm_low_status = str(sc.get("bm_low_status") or "-")

    lines: list[str] = [
        "🇰🇷 [국내 주도 섹터 필터 요약]",
        "",
        "🚦 1. 국내 시장 신호등 (주봉 50주/100주)",
    ]
    for tl in traffic_lights:
        lines.append(f"• {tl['name']} ({tl['last_date']})")
        lines.append(
            f"  종가 {float(tl['last_price']):,.2f} | "
            f"50주 {float(tl['ma50']):,.2f} ({float(tl['diff_ma50_pct']):+.2f}%) | "
            f"100주 {float(tl['ma100']):,.2f} ({float(tl['diff_ma100_pct']):+.2f}%)"
        )
        lines.append(f"  판정: {tl['signal']}")

    bm_ret_str = f"{bm_ret_3m:+.2f}%" if bm_ret_3m is not None else "-"
    bm_up_str = f"+{bm_avg_up:.2f}%" if bm_avg_up is not None else "-"
    total_cnt = len(all_df) if all_df is not None else 0

    lines.append("")
    lines.append(f"📊 2. 국내 주도 섹터 ETF (기준일: {last_date}, 총 {total_cnt}개)")
    lines.append(f"• {bm_name} 3M: {bm_ret_str} | 반등일 평균: {bm_up_str} | 저점: {bm_low_status}")

    passed_cnt = len(top_df) if top_df is not None else 0
    lines.append("")
    if passed_cnt == 0:
        lines.append("🔥 3개 이상 조건을 통과한 국내 섹터 ETF가 없습니다.")
    else:
        if not sc.get("used_fallback_3"):
            lines.append(f"🔥 4가지 조건 모두 통과한 국내 주도 섹터 ({passed_cnt}개)")
        else:
            lines.append(f"🔥 4개 통과가 3개 미만 → 3개 이상 통과 섹터 ({passed_cnt}개)")

        for rank, (_, row) in enumerate(top_df.iterrows(), start=1):
            ticker = str(row["티커"]).replace(".KS", "")
            industry = str(row["산업명"])
            cnt = int(row["통과개수"])
            ret3m = _to_float(row.get("3M수익률(%)"))
            ex_bm = _to_float(row.get("KODEX200대비(%p)"))
            dist52 = _to_float(row.get("52주고점대비(%)"))

            ret3m_s = f"{ret3m:+.2f}%" if ret3m is not None else "-"
            ex_bm_s = f"{ex_bm:+.2f}%p" if ex_bm is not None else "-"
            dist52_s = f"{dist52:.2f}%" if dist52 is not None else "-"

            lines.append(f"{rank}. {industry} ({ticker}) — {cnt}/4 통과")
            lines.append(
                f"   • 추세{row['추세(200일선)']} 강도{row['강도(3M초과)']} "
                f"저점{row['저점방어']} 반등{row['반등탄력']}"
            )
            lines.append(f"   • 3M {ret3m_s} ({bm_name} 대비 {ex_bm_s}) | 52주고점 {dist52_s}")

    if all_df is not None and not all_df.empty and passed_cnt < 3:
        passed_tickers = set(top_df["티커"].tolist()) if (top_df is not None and not top_df.empty) else set()
        runners_up = all_df[~all_df["티커"].isin(passed_tickers)].head(3)
        if not runners_up.empty:
            lines.append("")
            lines.append("📌 참고: 차순위 상위 섹터 (상위 3개)")
            for _, row in runners_up.iterrows():
                ticker = str(row["티커"]).replace(".KS", "")
                ex_bm = _to_float(row.get("KODEX200대비(%p)"))
                ex_bm_s = f"{ex_bm:+.2f}%p" if ex_bm is not None else "-"
                lines.append(
                    f"• {row['산업명']} ({ticker}) — {int(row['통과개수'])}/4 | "
                    f"3M {float(row['3M수익률(%)']):+.2f}% (KODEX200 {ex_bm_s})"
                )

    return "\n".join(lines)


async def _reply_text_chunked(update: Update, text: str, max_len: int = 4000) -> None:
    """Telegram 4096자 제한을 초과하지 않도록 줄 단위로 분할 전송합니다."""
    if update.message is None:
        return
    if len(text) <= max_len:
        await update.message.reply_text(text)
        return

    chunks: list[str] = []
    buf: list[str] = []
    cur_len = 0
    for line in text.splitlines(keepends=True):
        if cur_len + len(line) > max_len and buf:
            chunks.append("".join(buf))
            buf = [line]
            cur_len = len(line)
        else:
            buf.append(line)
            cur_len += len(line)
    if buf:
        chunks.append("".join(buf))

    for chunk in chunks:
        await update.message.reply_text(chunk)


# ---------------------------------------------------------------------------
# 텔레그램 명령어 및 메시지 핸들러
# ---------------------------------------------------------------------------

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update) or update.message is None:
        return
    await update.message.reply_text(
        "안녕하세요! 분석할 국내 기업명(예: SK하이닉스) 또는 미국 티커(예: NVDA)를 입력하세요.\n\n"
        "• /scan - 내 관심종목(watchlist.json) 일괄 스캔\n"
        "• /hot - 오늘 거래대금 상위 20종목 중 확률 60%↑ 주도주 스캔\n"
        "• /dart - DART 우량주(S/A등급) 중 차트 매수 확률 60%↑ 종목 스캔\n"
        "• /ksector - 코스피·코스닥 신호등 및 국내 주도 섹터 ETF 필터"
    )


async def cmd_ksector(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update) or update.message is None:
        return

    await update.message.reply_text(
        "🇰🇷 코스피·코스닥 신호등 및 국내 30개 섹터 ETF를 분석 중입니다... (잠시만 기다려 주세요)"
    )

    try:
        res = await asyncio.to_thread(run_kr_sector_filter)
        summary_text = format_ksector_summary(res)
        await _reply_text_chunked(update, summary_text)
    except Exception as exc:
        logger.warning("/ksector 실행 실패: %s", exc)
        await update.message.reply_text(f"국내 주도 섹터 필터 실행 중 오류가 발생했습니다: {exc}")


async def cmd_dart(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update) or update.message is None:
        return

    picks, msg = await asyncio.to_thread(load_fundamental_picks)
    if not picks:
        await update.message.reply_text(msg)
        return

    await update.message.reply_text(
        f"🧬 DART 우량주(S/A등급) {len(picks)}개 종목의 차트·수급 매수 타이밍을 스캔 중입니다... (잠시만 기다려 주세요)"
    )

    analyzed_items: list[tuple[dict[str, Any], dict[str, Any]]] = []
    errors: list[str] = []

    for pick in picks:
        code = str(pick.get("stock_code") or "").strip()
        name = str(pick.get("corp_name") or code).strip()
        query_sym = code or name
        if not query_sym:
            continue
        try:
            analysis = await asyncio.to_thread(analyze_stock, query_sym)
            analyzed_items.append((pick, analysis))
        except Exception as exc:
            logger.warning("/dart 종목 분석 건너뜀 (%s): %s", query_sym, exc)
            errors.append(name)

    if not analyzed_items:
        await update.message.reply_text("DART 우량주 종목의 차트 데이터를 불러오지 못했습니다.")
        return

    summary_text = format_dart_summary(analyzed_items, errors=errors, min_buy_prob=60.0)
    await _reply_text_chunked(update, summary_text)


async def cmd_hot(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update) or update.message is None:
        return

    await update.message.reply_text(
        "🔥 코스피·코스닥 거래대금 상위 20종목을 스캔 중입니다... (잠시만 기다려 주세요)"
    )

    try:
        top_list = await asyncio.to_thread(fetch_top_trading_value, "ALL", 20)
    except Exception as exc:
        logger.warning("/hot 거래대금 상위 조회 실패: %s", exc)
        top_list = []

    if not top_list:
        await update.message.reply_text("거래대금 상위 종목 데이터를 불러오지 못했습니다.")
        return

    analyzed_items: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for item in top_list:
        code = str(item.get("ticker") or "").strip()
        mkt_kr = str(item.get("market") or "코스피")
        suffix = ".KS" if mkt_kr == "코스피" else ".KQ"
        query_sym = f"{code}{suffix}" if code else str(item.get("name") or "")
        if not query_sym:
            continue
        try:
            analysis = await asyncio.to_thread(analyze_stock, query_sym)
            analyzed_items.append((item, analysis))
        except Exception as exc:
            logger.warning("/hot 종목 분석 건너뜀 (%s): %s", query_sym, exc)
            continue

    if not analyzed_items:
        await update.message.reply_text("거래대금 상위 종목 데이터를 불러오지 못했습니다.")
        return

    summary_text = format_hot_summary(analyzed_items)
    await _reply_text_chunked(update, summary_text)


async def cmd_scan(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update) or update.message is None:
        return

    targets = load_watchlist()
    await update.message.reply_text(
        f"🔍 관심종목 총 {len(targets)}개 일괄 스캔 중입니다... 잠시만 기다려 주세요."
    )

    results: list[dict[str, Any]] = []
    errors: list[str] = []

    for query in targets:
        try:
            analysis = await asyncio.to_thread(analyze_stock, query)
            results.append(analysis)
        except Exception as exc:
            logger.warning("/scan 종목 조회 실패 (%s): %s", query, exc)
            errors.append(query)

    summary_text = format_scan_summary(results, errors)
    await _reply_text_chunked(update, summary_text)


async def handle_stock_query(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update) or update.message is None or not update.message.text:
        return

    query = update.message.text.strip()
    if not query:
        return

    await update.message.reply_text(f"🔍 '{query}' 분석 중입니다...")

    try:
        analysis = await asyncio.to_thread(analyze_stock, query)
        report_text = format_analysis_message(analysis)
        await _reply_text_chunked(update, report_text)
    except Exception as exc:
        logger.warning("종목 분석 실패 (%s): %s", query, exc)
        await update.message.reply_text("조회에 실패했습니다. 정확한 종목명을 입력해 주세요.")


async def handle_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("텔레그램 봇 예외 발생: %s", context.error, exc_info=context.error)


def build_application():
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise ValueError(".env 파일에 TELEGRAM_BOT_TOKEN이 설정되어 있지 않습니다.")

    app = ApplicationBuilder().token(token).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("scan", cmd_scan))
    app.add_handler(CommandHandler("hot", cmd_hot))
    app.add_handler(CommandHandler("dart", cmd_dart))
    app.add_handler(CommandHandler("ksector", cmd_ksector))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_stock_query))
    app.add_error_handler(handle_error)
    return app


def main() -> None:
    app = build_application()
    if ALLOWED_CHAT_IDS:
        logger.info("허용된 TELEGRAM_CHAT_ID 보안 모드 활성화 (%d개 ID)", len(ALLOWED_CHAT_IDS))
    else:
        logger.warning("TELEGRAM_CHAT_ID가 미설정 상태입니다. 모든 채팅의 요청을 허용합니다.")
    logger.info("Stock-Screen 텔레그램 봇 Polling을 시작합니다... (종료: Ctrl + C)")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
