import os
import glob
import subprocess
import sys
import requests
import pandas as pd
from datetime import datetime

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")


def run_script(script_name: str) -> str:
    """파이썬 스크립트를 실행하고 콘솔 출력 결과를 반환합니다."""
    if not os.path.exists(script_name):
        return f"⚠️ {script_name} 파일을 찾을 수 없습니다."
    try:
        result = subprocess.run(
            [sys.executable, script_name],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
        )
        return result.stdout.strip()
    except Exception as e:
        return f"❌ {script_name} 실행 오류: {e}"


def summarize_csv(pattern: str, title: str) -> str:
    """가장 최근 생성된 CSV 파일에서 통과한 주도 섹터를 요약합니다."""
    files = sorted(glob.glob(pattern))
    if not files:
        return f"<b>{title}</b>\n- 결과 CSV 파일 없음\n"

    latest_file = files[-1]
    try:
        df = pd.read_csv(latest_file)
    except Exception as e:
        return f"<b>{title}</b>\n- CSV 읽기 오류: {e}\n"

    lines = [f"<b>{title}</b> ({os.path.basename(latest_file)})"]

    if "통과개수" in df.columns:
        pass_4 = df[df["통과개수"] == 4]
        top_df = pass_4 if len(pass_4) >= 3 else df[df["통과개수"] >= 3]

        if top_df.empty:
            lines.append("• 3개 이상 조건 통과 섹터 없음")
        else:
            for _, row in top_df.head(10).iterrows():
                ticker = row.get("티커", "")
                name = row.get("산업명", "")
                cnt = row.get("통과개수", "")
                ret_3m = row.get("3M수익률(%)", "")
                rs = row.get("SPY대비(%p)", row.get("벤치마크대비(%p)", ""))
                lines.append(
                    f"• <b>{name}</b> ({ticker}) | {cnt}/4통과 | 3M {ret_3m}% (대비 {rs}%p)"
                )
    else:
        lines.append("• '통과개수' 컬럼을 찾을 수 없습니다.")

    return "\n".join(lines) + "\n"


def send_telegram_message(text: str):
    """텔레그램 봇 API로 메시지를 전송합니다. (4096자 초과 시 분할)"""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("❌ TELEGRAM_BOT_TOKEN 또는 TELEGRAM_CHAT_ID 환경변수가 없습니다.")
        print("전송 예정 내용:\n", text)
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    max_len = 4000
    chunks = [text[i : i + max_len] for i in range(0, len(text), max_len)]

    for chunk in chunks:
        resp = requests.post(
            url,
            json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": chunk,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=30,
        )
        if resp.status_code != 200:
            print(f"❌ 텔레그램 전송 실패: {resp.status_code} {resp.text}")
        else:
            print("✅ 텔레그램 전송 성공")


def main():
    today_str = datetime.now().strftime("%Y-%m-%d")
    print(f"=== 주간 섹터 필터 리포트 시작 ({today_str}) ===")

    # 1. 미국 & 한국 스크립트 실행
    us_out = run_script("sector_filter.py")
    kr_out = run_script("kr_sector_filter.py")

    # 2. 시장 신호등 라인 추출
    us_signal = [l for l in us_out.splitlines() if "판정:" in l or "초록불" in l or "노란불" in l or "빨간불" in l]
    kr_signal = [l for l in kr_out.splitlines() if "판정:" in l or "초록불" in l or "노란불" in l or "빨간불" in l]

    msg_parts = [
        f"📊 <b>주간 한·미 주도 섹터 리포트</b> ({today_str})",
        "",
        "<b>[🇺🇸 미국 시장 신호등]</b>",
        "\n".join(us_signal[:2]) if us_signal else "• 확인 불가",
        "",
        summarize_csv("sector_filter_*.csv", "🇺🇸 미국 주도 섹터 (Top 10)"),
        "<b>[🇰🇷 한국 시장 신호등]</b>",
        "\n".join(kr_signal[:3]) if kr_signal else "• 확인 불가",
        "",
        summarize_csv("kr_sector_filter_*.csv", "🇰🇷 한국 주도 섹터 (Top 10)"),
    ]

    full_message = "\n".join(msg_parts)
    send_telegram_message(full_message)


if __name__ == "__main__":
    main()