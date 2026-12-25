#!/usr/bin/env python3
"""每日复盘概览 HTML 生成器。

表头不写策略标签，不做是否适合开仓的判断。

用法: python3 generate_report.py
"""

from __future__ import annotations

import json
import os
import re
import shutil
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

BASE = Path(__file__).resolve().parent
DOCS_DIR = BASE / "docs"
NEWS_FILE = BASE / "market_news.json"
EVENT_CATALOG_FILE = BASE / "event_catalog.json"

# 2026-11-26 用户暂关：页面不渲染模块4（未来2周·事件）/ 模块5（政策与公告）；
# 日常生成也不再强制联网补 seed / 精选盘后。改回 True 即恢复。
SHOW_EVENT_AND_POST_MODULES = False

# 2026-12-04 用户暂关：页面不渲染模块2（涨停板块逻辑）/ 模块3（资金深度介入·板块跟踪）；
# 日常只更表头+模块1，跳过开盘啦涨停文案、资金认可度重算/核心个股、韭研 reason。
# 改回 True 即恢复（须同时按原流程补文案与资金数据）。
SHOW_SECTOR_AND_FUND_MODULES = False

try:
    from trend_strength import (
        compute_trend_strength,
        ensure_count_series_120d,
        ensure_count_series_30d,  # 兼容别名
        ensure_means_200d,
        RESULT_DIR as TREND_RESULT_DIR,
    )
except ImportError:  # pragma: no cover
    compute_trend_strength = None  # type: ignore
    ensure_means_200d = None  # type: ignore
    ensure_count_series_120d = None  # type: ignore
    ensure_count_series_30d = None  # type: ignore
    TREND_RESULT_DIR = BASE / "trend_strength_results"

try:
    from fund_recognition import compute_fund_recognition
except ImportError:  # pragma: no cover
    compute_fund_recognition = None  # type: ignore

try:
    from chase_sentiment import compute_chase_sentiment
except ImportError:  # pragma: no cover
    compute_chase_sentiment = None  # type: ignore

try:
    from index_downtrend import load_index_downtrend
except ImportError:  # pragma: no cover
    load_index_downtrend = None  # type: ignore

try:
    from index_ma60_macro import load_macro_bias
except ImportError:  # pragma: no cover
    load_macro_bias = None  # type: ignore

WEEKDAY = "一二三四五六日"
TZ_CN = timezone(timedelta(hours=8))
WSCN_CAL_URL = "https://api-one-wscn.awtmt.com/apiv1/finance/macrodatas"


def parse_date(v):
    if isinstance(v, datetime):
        return v
    if isinstance(v, str):
        s = re.sub(r"[-\u4e00-\u9fff]+$", "", v.strip()).replace("/", "-")
        try:
            return pd.to_datetime(s)
        except Exception:
            return pd.NaT
    return pd.NaT


def load_market_data() -> pd.DataFrame:
    """已废弃：报表不再读大盘表。保留空实现以免旧脚本 import 报错。"""
    raise RuntimeError(
        "load_market_data 已废弃：报表不依赖大盘数据.numbers。"
        "百日新高序列见 new_high_count_results/series.json；交易日见 trading_calendar.py。"
    )


def hist_pct(series: pd.Series, val: float) -> float:
    if pd.isna(val):
        return 50.0
    return float((series.dropna() < val).mean() * 100)


HIST_WINDOW = 300

# 大盘量能：规则阈值（成交额，单位与表格一致）
VOL_TWO_DAY_SHRINK = -0.15  # 连续2日缩量时，两日合计较前一日起点缩量超 15%
VOL_RISK_SHRINK = -1.0  # 大盘数据「风险值」< -1 视为连续2日大幅缩量
VOL_NEUTRAL_BAND = (42, 58)  # 震荡场景分数区间
VOL_GOOD_BAND = (65, 85)
VOL_BAD_BAND = (15, 35)


def hist_tail(df: pd.DataFrame, n: int = HIST_WINDOW) -> pd.DataFrame:
    """近 n 个交易日窗口（含当日），用于六维历史分位。"""
    return df.tail(n)


def hybrid_hist_score(series: pd.Series, val: float, *, lower_better: bool = False) -> dict:
    """近300日：分位×50% + 均值偏离度×50%。

    绝对平均偏离值 = Σ|每日值 − 均值| / 交易日数
    均值偏离值 = clamp((当日值 − 均值) / 绝对平均偏离值 × 25, −25, +25)
    均值偏离度 = 均值偏离值 + 25
    分位 = 分位百分比 × 0.5（lower_better 时对分位做 100−pct 翻转）
    总评分 = clamp(分位 + 均值偏离度)
    """
    s = series.dropna()
    if pd.isna(val) or s.empty:
        return {
            "score": 50,
            "pct": 50.0,
            "pct_part": 25.0,
            "dev_part": 25.0,
            "dev_raw": 0.0,
            "mean": float("nan"),
            "mad": float("nan"),
        }

    mean = float(s.mean())
    n = len(s)
    mad = float((s - mean).abs().sum() / n) if n else float("nan")

    pct = hist_pct(s, val)
    if lower_better:
        pct = 100.0 - pct
    pct_part = pct * 0.5

    if pd.isna(mad) or mad < 1e-12:
        mean_dev = 0.0
    else:
        mean_dev = (float(val) - mean) / mad * 25.0
    mean_dev = max(-25.0, min(25.0, mean_dev))
    dev_part = mean_dev + 25.0
    score = clamp100(pct_part + dev_part)
    return {
        "score": score,
        "pct": pct,
        "pct_part": pct_part,
        "dev_part": dev_part,
        "dev_raw": mean_dev,
        "mean": mean,
        "mad": mad,
        "n": n,
    }


def hybrid_note(h: dict, val_fmt: str, mean_fmt: str | None = None) -> str:
    """生成维度脚注：分位/偏离度为评分贡献；偏离值为可验算指标（−25~+25）。"""
    if pd.isna(h["mean"]):
        return "数据不足"
    mean_s = mean_fmt if mean_fmt is not None else f"均值{h['mean']:.2f}"
    return (
        f"分位{int(round(h['pct']))}%（+{h['pct_part']:.0f}），"
        f"{val_fmt}，{mean_s}（偏离值{h['dev_raw']:+.1f}，偏离度{h['dev_part']:.0f}）"
    )


def score_bar(v: int) -> str:
    """环境评分数字/进度条颜色：A股红强绿弱（好=红、中=橙、不好=绿）。"""
    if v >= 60:
        return "#E53935"  # 偏强 · 红
    if v >= 40:
        return "#FF9500"  # 一般 · 橙
    return "#34C759"  # 偏弱 · 绿


def score_badge(v: int) -> tuple[str, str]:
    if v >= 60:
        return "ok", "偏强"
    if v >= 40:
        return "warn", "一般"
    return "bad", "偏弱"


def clamp100(v: float) -> int:
    return max(0, min(100, int(round(v))))


def _day_vol_change(df: pd.DataFrame, i: int) -> float | None:
    """第 i 日相对前一交易日的成交额变化率（优先用表格「增量」列）。"""
    if i <= 0:
        return None
    day = df.iloc[i]
    inc = day.get("增量")
    if pd.notna(inc):
        return float(inc)
    cur, prev = day.get("成交额"), df.iloc[i - 1].get("成交额")
    if pd.notna(cur) and pd.notna(prev) and prev:
        return float(cur) / float(prev) - 1
    return None


def _vol_streaks(df: pd.DataFrame) -> tuple[int, int]:
    """连续缩量日数、连续放量日数（均含当日）。"""
    shrink, expand = 0, 0
    for i in range(len(df) - 1, 0, -1):
        chg = _day_vol_change(df, i)
        if chg is None:
            break
        if chg < 0:
            if expand > 0:
                break
            shrink += 1
        elif chg > 0:
            if shrink > 0:
                break
            expand += 1
        else:
            break
    return shrink, expand


def _two_day_total_shrink(df: pd.DataFrame) -> tuple[bool, float | None]:
    """连续2日缩量，且两日合计较第1日前一日缩量超 15%。"""
    if len(df) < 3:
        return False, None
    chg1 = _day_vol_change(df, len(df) - 1)
    chg0 = _day_vol_change(df, len(df) - 2)
    if chg1 is None or chg0 is None or chg1 >= 0 or chg0 >= 0:
        return False, None
    v_start = float(df.iloc[-3].get("成交额") or 0)
    v_end = float(df.iloc[-1].get("成交额") or 0)
    if v_start <= 0:
        return False, None
    cum = v_end / v_start - 1
    return cum <= VOL_TWO_DAY_SHRINK, cum


def _vol_prev3(df: pd.DataFrame) -> tuple[float, float]:
    """前三个交易日成交额均值与最大值（不含当日）。"""
    if len(df) >= 4:
        prev = df.iloc[-4:-1]["成交额"].astype(float)
    elif len(df) >= 2:
        prev = df.iloc[:-1]["成交额"].astype(float)
    else:
        v = float(df.iloc[-1].get("成交额") or 0)
        return v, v
    prev = prev.dropna()
    if prev.empty:
        v = float(df.iloc[-1].get("成交额") or 0)
        return v, v
    return float(prev.mean()), float(prev.max())


def _vol_oscillating(df: pd.DataFrame, n: int = 4) -> bool:
    """近 n 日成交额方向反复（震荡），非单边缩/放。"""
    if len(df) < 3:
        return True
    signs: list[int] = []
    for i in range(max(1, len(df) - n + 1), len(df)):
        chg = _day_vol_change(df, i)
        if chg is None or chg == 0:
            continue
        signs.append(1 if chg > 0 else -1)
    if len(signs) < 2:
        return True
    flips = sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1])
    return flips >= 1 and not (all(s < 0 for s in signs) or all(s > 0 for s in signs))


def volume_metrics(row: pd.Series, df: pd.DataFrame) -> dict:
    """大盘成交金额规则评分：差 / 好 / 中性（震荡）。

    差：连续2日总缩量>15%，或连续3日缩量，或缩量且低于前三日均
    好：连续2日放量，或成交额突破前三日最大
    中性：其余震荡，分数随近3日均比偏移
    """
    vol = float(row.get("成交额") or 0)
    inc = _day_vol_change(df, len(df) - 1)
    shrink_streak, expand_streak = _vol_streaks(df)
    two_day_sharp, two_day_cum = _two_day_total_shrink(df)
    prev3_mean, prev3_max = _vol_prev3(df)
    ratio3 = vol / prev3_mean if prev3_mean else 1.0
    above_prev3_max = vol > prev3_max if prev3_max else False
    shrink_below_mean = inc is not None and inc < 0 and vol < prev3_mean

    bad = two_day_sharp or shrink_streak >= 3 or shrink_below_mean
    good = expand_streak >= 2 or above_prev3_max
    oscillating = _vol_oscillating(df)

    reasons: list[str] = []
    if bad:
        regime = "bad"
        score = VOL_BAD_BAND[1]
        if shrink_streak >= 3:
            score -= 8 + min(6, (shrink_streak - 3) * 2)
            reasons.append(f"连续缩量{shrink_streak}日")
        if two_day_sharp:
            score -= 6
            pct = abs(two_day_cum or 0)
            reasons.append(f"连续2日总缩量{pct:.0%}")
        if shrink_below_mean:
            score -= 5
            reasons.append("缩量且低于前三日均")
        score = clamp100(max(VOL_BAD_BAND[0], score))
        if shrink_streak >= 3:
            tag = f"连续缩量{shrink_streak}日"
        elif two_day_sharp:
            tag = "2日总缩量超15%"
        else:
            tag = "缩量偏弱"
    elif good:
        regime = "good"
        score = VOL_GOOD_BAND[0]
        if expand_streak >= 2:
            score += min(10, 4 + expand_streak * 2)
            reasons.append(f"连续放量{expand_streak}日")
        if above_prev3_max:
            score += 8
            reasons.append("突破前三日最大量")
        score = clamp100(min(VOL_GOOD_BAND[1], score))
        if above_prev3_max and expand_streak >= 2:
            tag = "放量突破"
        elif above_prev3_max:
            tag = "突破前三日高量"
        elif expand_streak >= 2:
            tag = f"连续放量{expand_streak}日"
        else:
            tag = "放量"
    else:
        regime = "neutral"
        bias = (ratio3 - 1.0) * 30
        if oscillating:
            bias *= 0.55
        score = clamp100(50 + bias)
        lo, hi = VOL_NEUTRAL_BAND
        score = max(lo, min(hi, score))
        tag = "量能震荡"
        if ratio3 >= 1.03:
            reasons.append("较近3日均略高")
        elif ratio3 <= 0.97:
            reasons.append("较近3日均略低")
        else:
            reasons.append("较近3日均持平")

    vol_wy = vol / 10000
    inc_s = f"，较前日{inc:+.1%}" if inc is not None else ""
    # 说明只写量能数字，不把标签理由再抄一遍
    note = f"{vol_wy:.2f}万亿，近3日均{prev3_mean / 10000:.2f}万亿（{ratio3:.0%}）{inc_s}"

    # 展示标签：差/好各留互不重叠的短信号（有则展示）；中性不打标签
    tags: list[str] = []
    if regime == "bad":
        # 连续缩量天数优先；否则用「2日总缩量」；再否则「缩量低于前三日均」
        if shrink_streak >= 3:
            tags.append(f"连续缩量{shrink_streak}日")
        elif two_day_sharp:
            pct = abs(two_day_cum or 0)
            tags.append(f"连续2日总缩量{pct:.0%}")
        elif shrink_below_mean:
            tags.append("缩量低于前三日均")
    elif regime == "good":
        # 放量+破前高合并为「放量突破」；否则二选一
        if expand_streak >= 2 and above_prev3_max:
            tags.append("放量突破")
        elif expand_streak >= 2:
            tags.append(f"连续放量{expand_streak}日")
        elif above_prev3_max:
            tags.append("突破前三日高量")

    return {
        "score": score,
        "regime": regime,
        "ratio3": ratio3,
        "ratio5": ratio3,
        "ratio2": ratio3,
        "inc": inc,
        "shrink_streak": shrink_streak,
        "expand_streak": expand_streak,
        "two_day_sharp": two_day_sharp,
        "two_day_cum": two_day_cum,
        "prev3_mean": prev3_mean,
        "prev3_max": prev3_max,
        "above_prev3_max": above_prev3_max,
        "oscillating": oscillating,
        "tag": tag,
        "tags": tags,
        "reasons": reasons,
        "note": note,
        "vol": vol,
    }


def emotion_index(row: pd.Series) -> int:
    zt = row.get("涨停", 0) or 0
    dt = row.get("跌停", 0) or 0
    fb = row.get("封板率", 0.5) or 0.5
    zb = row.get("炸板率", 0.3) or 0.3
    xg = row.get("新高", 0) or 0
    md = row.get("主赚差", 0) or 0
    mb = row.get("主爆赚率", 0) or 0
    parts = [
        min(100, zt / 150 * 100),
        min(100, zt / max(dt, 1) / 8 * 100),
        fb * 100,
        max(0, min(100, 50 + md * 200)),
        mb * 100 if pd.notna(mb) else 50,
        min(100, xg / 120 * 100),
        max(0, 100 - dt * 5),
        max(0, 100 - zb * 100),
    ]
    return int(sum(parts) / len(parts))


def empty_trading_modes() -> dict:
    """表头模式结论占位：逻辑待定，先空着。"""
    return {
        "summary": "",
        "primary_label": "待定",
        "active": False,
        "status": "—",
        "pill": "warn",
        "pos": "",
        "entry": "",
        "add": "",
        "stop": "",
        "carry_score": 0,
        "mode_score": 0,
        "carry_reasons": [],
        "trend_reasons": [],
    }


def kpl_to_volume_df(kpl_rows: list[dict]) -> pd.DataFrame:
    """开盘啦量能 → 仅含 date/成交额 的 DataFrame，供量能标签/说明。"""
    rows: list[dict] = []
    for r in kpl_rows or []:
        ds = str(r.get("date") or "")[:10]
        if len(ds) < 10:
            continue
        try:
            amt = float(r.get("amount_yi") or 0)
        except (TypeError, ValueError):
            continue
        rows.append({"date": pd.Timestamp(ds), "成交额": amt})
    if not rows:
        return pd.DataFrame(columns=["date", "成交额"])
    return pd.DataFrame(rows).drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)


def next_trading_day(d: datetime) -> datetime:
    """下一交易日（交易日日历 ∪ 法定休市推算；不依赖大盘表，禁止仅跳周末）。"""
    from trading_calendar import next_trading_day_after

    base = d.date() if hasattr(d, "date") else d
    nd = next_trading_day_after(base, refresh=False)
    return datetime(nd.year, nd.month, nd.day)

def apply_kpl_volume_to_df(df: pd.DataFrame, kpl_rows: list[dict]) -> pd.DataFrame:
    """用开盘啦实际量能（亿元）覆盖/补全「成交额」，供量能标签/说明与八维大盘量能。"""
    if df is None or df.empty or not kpl_rows:
        return df
    by_d = {
        str(r.get("date") or "")[:10]: float(r.get("amount_yi") or 0)
        for r in kpl_rows
        if r.get("date") and r.get("amount_yi") is not None
    }
    if not by_d:
        return df
    out = df.copy()
    if "成交额" not in out.columns:
        out["成交额"] = pd.NA

    def _key(v: Any) -> str | None:
        if hasattr(v, "date") and not isinstance(v, date):
            try:
                v = v.date()
            except Exception:
                return None
        if isinstance(v, datetime):
            v = v.date()
        if isinstance(v, date):
            return v.isoformat()
        if pd.isna(v):
            return None
        return str(v)[:10]

    for i, row in out.iterrows():
        k = _key(row.get("date"))
        if k and k in by_d:
            out.at[i, "成交额"] = by_d[k]
    return out


def fmt_md(d: datetime) -> str:
    return f"{d.month:02d}/{d.day:02d}"


def fmt_pct(v: float) -> str:
    return "—" if pd.isna(v) else f"{v:+.1%}"


def fmt_ratio(v: float) -> str:
    return "—" if pd.isna(v) else f"{v:.0%}"


def safe_int(v, default: int = 0) -> int:
    if pd.isna(v):
        return default
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def normalize_ratio(v) -> float:
    """表格中的回落占比：支持 0–1 或 0–100。"""
    if pd.isna(v):
        return float("nan")
    x = float(v)
    return x / 100.0 if x > 1 else x


def build_env_callout(row: pd.Series, df: pd.DataFrame, dim: dict, dims_3d: list) -> dict:
    """环境区单一结论文案：结论先行 + 关键依据（一句）。"""
    synth = env_synthesis(dim, dims_3d)
    md = float(row.get("主赚差") or 0)
    cd = float(row.get("创赚差") or 0)
    zj = int(row.get("主追高数") or 0)
    hist = hist_tail(df)
    zj_med = float(hist["主追高数"].median()) if len(hist) else zj
    main_money = dim["main_money"]
    main_act = dim["main_act"]
    mc = dim["main_close"]["score"]
    cc = dim["chuang_close"]["score"]
    depth = dim["depth"]
    main_streak = payoff_streak(df, "main")
    vm = dim["vm"]

    if "偏弱" in synth or "防守" in synth:
        tag = "bad"
    elif "观望" in synth or "轻仓" in synth:
        tag = "warn"
    else:
        tag = "ok"

    parts: list[str] = []
    if main_money < 40 and main_act >= 50:
        parts.append(f"主追{zj}家仍热，昨追难兑现（{fmt_pct(md)}/{fmt_pct(cd)}）")
    elif main_money <= 43 or md < -0.05:
        parts.append(f"昨追赚钱效应 {fmt_pct(md)}/{fmt_pct(cd)}")
    if main_streak >= 2:
        parts.append(f"连续{main_streak}日偏弱")
    elif md < -0.05 and zj > zj_med and main_money < 40:
        parts.append("主追仍热")

    if mc >= 55 and cc >= 55 and main_money < 45:
        parts.append(f"今追效应偏强（主{mc}/创{cc}）")
    elif mc < 50 or cc < 50:
        parts.append(f"今追效应一般（主{mc}/创{cc}）")

    if depth < 35:
        parts.append(f"新高{safe_int(row.get('新高'))}家，趋势偏弱")
    if vm.get("regime") == "bad":
        parts.append("大盘量能偏弱")

    detail = "；".join(parts[:3])
    text = f"<strong>{synth}</strong>"
    if detail:
        text += f" {detail}。"

    return {"text": text, "tag": tag, "synth": synth}


def chase_close_quality(row: pd.Series, df: pd.DataFrame, board: str) -> dict:
    """当日今追赚钱效应：取表格「冲高未回落占比」，占比越高越好。"""
    if board == "main":
        ratio_col, cnt_col = "主冲高未回落占比", "主冲高回落"
        label = "主板"
    else:
        ratio_col, cnt_col = "创冲高未回落占比", "创冲高回落"
        label = "创板"

    ratio_raw = row.get(ratio_col)
    if pd.isna(ratio_raw):
        return {
            "score": 50,
            "tag": "—",
            "note": f"{label}暂无今追数据",
            "ratio": None,
            "count": None,
        }

    ratio = normalize_ratio(ratio_raw)
    hist = hist_tail(df)
    valid = (
        hist[ratio_col].dropna().map(normalize_ratio)
        if ratio_col in hist.columns
        else pd.Series(dtype=float)
    )
    h = hybrid_hist_score(valid, ratio)
    score = h["score"]
    hist_mean_ratio = float(valid.mean()) if len(valid) else float("nan")

    tag = score_badge(score)[1]
    cnt = int(row.get(cnt_col)) if cnt_col in row.index and pd.notna(row.get(cnt_col)) else None
    val_fmt = f"冲高未回落占比{fmt_ratio(ratio)}"
    if cnt is not None:
        val_fmt += f"（{cnt}家）"
    if len(valid) >= 5:
        note = hybrid_note(h, val_fmt, f"均值{fmt_ratio(hist_mean_ratio)}")
    else:
        note = f"{val_fmt}（历史样本少）"
    return {"score": score, "tag": tag, "note": note, "ratio": ratio, "count": cnt, "hist": h}


def payoff_streak(df: pd.DataFrame, board: str = "main", threshold: int = 40) -> int:
    """截至最新日，昨日追高赚钱效应连续低于阈值的天数。"""
    col = "主赚差" if board == "main" else "创赚差"
    streak = 0
    for i in range(len(df) - 1, -1, -1):
        sub = df.iloc[: i + 1]
        hist = hist_tail(sub)
        sc = hybrid_hist_score(hist[col], df.iloc[i][col])["score"]
        if sc < threshold:
            streak += 1
        else:
            break
    return streak


TREND_SCORE_KEYS = (
    "vol",
    "depth",
    "main_act",
    "chuang_act",
    "main_yday",
    "chuang_yday",
    "main_today",
    "chuang_today",
)


# 主追/创追合成权重（模式分析等仍可用；10日表已拆为昨追/今追八维）
CHASE_YDAY_W = 0.4
CHASE_TODAY_W = 0.6


def day_trend_scores(row: pd.Series, full_df: pd.DataFrame) -> dict[str, int]:
    """单日 10 日趋势用八维评分（与原环境八维同一套算法）。"""
    sub = full_df[full_df["date"] <= row["date"]]
    dim = compute_six_dim(row, sub)
    return {
        "vol": int(dim["vol_score"]),
        "depth": int(dim["depth"]),
        "main_act": int(dim["main_act"]),
        "chuang_act": int(dim["chuang_act"]),
        "main_yday": int(dim["main_money"]),
        "chuang_yday": int(dim["chuang_money"]),
        "main_today": int(dim["main_close"]["score"]),
        "chuang_today": int(dim["chuang_close"]["score"]),
    }


def coalesce_trend_row(raw: pd.Series, prev: pd.Series | None) -> pd.Series:
    """10日趋势：缺失/半行数据用前一日补全（如 07/03 仅填部分列）。"""
    row = coalesce_row(raw, prev)
    if prev is None:
        return row
    incomplete = any(pd.isna(raw.get(c)) for c in ("主赚差", "新高", "主冲高未回落占比"))
    if not incomplete:
        return row
    for col in ("创活跃", "主追高数", "主冲高未回落占比", "创冲高未回落占比", "新高"):
        if col not in prev.index or pd.isna(prev[col]):
            continue
        cur = row.get(col)
        if pd.isna(cur) or (col == "创活跃" and float(cur or 0) == 0):
            row[col] = prev[col]
    return row


def analyze_10d(last10: pd.DataFrame, full_df: pd.DataFrame) -> tuple[list[dict], str]:
    """近10个交易日：八维环境评分。"""
    days: list[dict] = []
    coalesced_rows: list[pd.Series] = []

    for i in range(len(last10)):
        raw = last10.iloc[i]
        gidx = full_df.index.get_loc(last10.index[i])
        prev_full = full_df.iloc[gidx - 1] if gidx > 0 else None
        row = coalesce_trend_row(raw, prev_full)
        coalesced_rows.append(row)
        scores = day_trend_scores(row, full_df)
        dt_py = row["date"].to_pydatetime() if hasattr(row["date"], "to_pydatetime") else row["date"]
        item: dict = {
            "date": fmt_md(dt_py),
            "weekday": WEEKDAY[dt_py.weekday()],
            "is_latest": i == len(last10) - 1,
        }
        for key in TREND_SCORE_KEYS:
            val = scores[key]
            item[key] = val
            item[f"{key}_tag"] = score_badge(val)[0]
        days.append(item)

    if days:
        days[-1]["is_latest"] = True

    first, last = coalesced_rows[0], coalesced_rows[-1]
    d0_py = first["date"].to_pydatetime() if hasattr(first["date"], "to_pydatetime") else first["date"]
    d1_py = last["date"].to_pydatetime() if hasattr(last["date"], "to_pydatetime") else last["date"]
    md0 = float(first["主赚差"]) if pd.notna(first.get("主赚差")) else 0.0
    md1 = float(last["主赚差"]) if pd.notna(last.get("主赚差")) else 0.0
    md_trend = md1 - md0
    xg0, xg1 = float(first.get("新高") or 0), float(last.get("新高") or 0)
    xg_ratio = xg1 / xg0 if xg0 else 1.0

    if md1 < -0.08:
        summary, position = "昨追赚钱效应偏弱", "退潮/弱势段"
    elif xg_ratio < 0.6:
        summary, position = "新高指标明显回落", "趋势退潮段"
    elif md_trend > 0.05:
        summary, position = "昨追赚钱效应修复", "情绪修复段"
    elif md_trend < -0.05:
        summary, position = "昨追赚钱效应走弱", "震荡防守"
    else:
        summary, position = "涨跌互现，结构分化", "震荡轮动"

    headline = f"{fmt_md(d0_py)}→{fmt_md(d1_py)}：{summary}。当前处于<strong>{position}</strong>。"
    return days, headline


def build_vol20_bars(df: pd.DataFrame, n: int = 30) -> list[dict]:
    """近 n 个交易日大盘成交金额柱状图数据（单位：表格原值亿元，展示换算为万亿）。

    柱高纵轴：下限 = 近 n 日最小值 × 0.85，上限 = 近 n 日最大值，放大波动可见度。
    首日颜色：与窗口前一交易日成交额对比（放量红 / 缩量绿）。
    """
    tail = df.tail(n)
    bars: list[dict] = []
    vols = [float(r.get("成交额") or 0) for _, r in tail.iterrows()]
    vmax = max(vols) if vols else 0.0
    vmin = min(vols) if vols else 0.0
    y_min = vmin * 0.85  # 纵轴下限：最小值 × 0.85
    span = vmax - y_min

    # 窗口前一交易日，用于首日红绿着色
    if len(df) > len(tail):
        prior_vol = float(df.iloc[-(len(tail) + 1)].get("成交额") or 0)
        prev_vol: float | None = prior_vol if prior_vol > 0 else None
    else:
        prev_vol = None

    n_bars = len(tail)
    # 底部日期轴稀疏刻度：首 / 末；≥8 加约 1/3、2/3；≥60 再加中点
    tick_idxs = {0, n_bars - 1} if n_bars else set()
    if n_bars >= 8:
        tick_idxs.add(n_bars // 3)
        tick_idxs.add((2 * n_bars) // 3)
    if n_bars >= 60:
        tick_idxs.add(n_bars // 2)

    for i, (_, row) in enumerate(tail.iterrows()):
        vol = float(row.get("成交额") or 0)
        dt = row["date"].to_pydatetime() if hasattr(row["date"], "to_pydatetime") else row["date"]
        if prev_vol is None or prev_vol <= 0:
            tag = "flat"
        elif vol > prev_vol:
            tag = "up"  # 放量 · A股红
        elif vol < prev_vol:
            tag = "down"  # 缩量 · A股绿
        else:
            tag = "flat"
        if span > 0:
            pct = (vol - y_min) / span * 100.0
        else:
            pct = 50.0
        bars.append({
            "date": fmt_md(dt),
            "weekday": WEEKDAY[dt.weekday()],
            "vol": vol,
            "vol_wy": vol / 10000.0,
            "label": f"{vol / 10000.0:.2f}",
            "height_pct": round(max(pct, 2.0 if vol > 0 else 0.0), 1),
            "tag": tag,
            "is_latest": i == n_bars - 1,
            "show_tick": i in tick_idxs,
        })
        prev_vol = vol
    return bars


def _ma_amount_rows(rows: list[dict], days: int) -> list[dict]:
    """整段序列的近 days 日成交额均值，供量能均值图按柱高本身判断周期。"""
    amts = [float(r.get("amount_yi") or 0) for r in rows]
    out: list[dict] = []
    for i, row in enumerate(rows):
        vals = [v for v in amts[max(0, i - days + 1) : i + 1] if v > 0]
        if not vals:
            continue
        out.append({
            "date": row.get("date"),
            "amount_yi": sum(vals) / len(vals),
        })
    return out


def _slice_vol_bars_avg_nd(rows: list[dict], n: int, *, days: int = 2) -> list[dict]:
    """近 n 日量能柱：柱高为近 days 个交易日成交额均值（含当日）；不足则天数内有多少算多少。"""
    if not rows or days < 1:
        return []
    need = n + days - 1
    if len(rows) >= need:
        chunk = rows[-need:]
        start = days - 1
    else:
        chunk = rows
        start = 0
    smoothed: list[dict] = []
    for i in range(start, len(chunk)):
        vals: list[float] = []
        for k in range(days):
            j = i - k
            if j < 0:
                break
            vals.append(float(chunk[j].get("amount_yi") or 0))
        if not vals:
            continue
        avg = sum(vals) / len(vals)
        cur = float(chunk[i].get("amount_yi") or 0)
        smoothed.append({
            "date": chunk[i].get("date"),
            "amount_yi": avg,
            "amount_yi_raw": cur,
        })
    prior = None
    if start > 0 and len(chunk) >= start:
        # 窗口首根的「较前日」用再往前一天的同窗口均值（着色关闭时仅影响内部 tag，页面不展示）
        i0 = start - 1
        vals0: list[float] = []
        for k in range(days):
            j = i0 - k
            if j < 0:
                break
            vals0.append(float(chunk[j].get("amount_yi") or 0))
        if vals0:
            prior = sum(vals0) / len(vals0)
    # 柱高是近 days 日均值；颜色也按这列均值判断，不拿单日成交额套过来
    bars = build_vol_bars_from_amounts(
        smoothed, prior_amount=prior, color_mode="vs_prev"
    )
    ma_rows = _ma_amount_rows(rows, days)
    # 量能120日趋势均值图：图下固定「大周期·增量 / 大周期·缩量」
    _apply_held_cycle_tags(
        bars, smoothed, ma_rows,
        expand_label="大周期·增量",
        shrink_label="大周期·缩量",
    )
    return bars


def _retag_bars_by_streak(
    bars: list[dict],
    *,
    prior_vol: float | None = None,
) -> list[dict]:
    """按连续涨跌着色：同向连续≥2 根 → 红/绿；单次变动 / 持平 → 灰。"""
    if not bars:
        return bars
    dirs: list[int] = []
    prev: float | None = prior_vol if prior_vol and prior_vol > 0 else None
    for b in bars:
        vol = float(b.get("vol") or 0)
        if prev is None or prev <= 0:
            dirs.append(0)
        elif vol > prev:
            dirs.append(1)
        elif vol < prev:
            dirs.append(-1)
        else:
            dirs.append(0)
        prev = vol
    tags = ["flat"] * len(bars)
    i = 0
    while i < len(dirs):
        d = dirs[i]
        if d == 0:
            tags[i] = "flat"
            i += 1
            continue
        j = i + 1
        while j < len(dirs) and dirs[j] == d:
            j += 1
        if j - i >= 2:
            tag = "up" if d > 0 else "down"
            for k in range(i, j):
                tags[k] = tag
        else:
            tags[i] = "flat"
        i = j
    for bar, tag in zip(bars, tags):
        bar["tag"] = tag
    return bars


def _hold_vol_cycle_colors(rows: list[dict]) -> list[str]:
    """只有红/绿。条件命中当日就切换；没触发的日子延续前一根颜色。"""
    tagged = _annotate_vol_cycle(rows)
    held: str | None = None
    out: list[str] = []
    for row in tagged:
        cur = str(row.get("vol_cycle") or "flat")
        if cur in ("expand", "shrink"):
            held = cur
        out.append(held or "shrink")
    if out and held is None:
        return ["shrink"] * len(out)
    first = next((x for x in out if x in ("expand", "shrink")), "shrink")
    return [x if x in ("expand", "shrink") else first for x in out]


def _apply_held_cycle_tags(
    bars: list[dict],
    src_rows: list[dict],
    full_rows: list[dict],
    *,
    expand_label: str = "量能-增量周期",
    shrink_label: str = "量能-缩量周期",
) -> list[dict]:
    """按持有周期给柱上色：增量红、缩量绿，无灰。比较序列就是传入的 full_rows。"""
    held = _hold_vol_cycle_colors(full_rows)
    by_date = {
        str(r.get("date") or "")[:10]: col
        for r, col in zip(full_rows, held)
        if r.get("date")
    }
    for bar, src in zip(bars, src_rows):
        key = str(src.get("date") or "")[:10]
        col = by_date.get(key) or "shrink"
        bar["tag"] = "up" if col == "expand" else "down"
        bar["cycle_label"] = expand_label if col == "expand" else shrink_label
    return bars


def _vol_cycle_tag_html(
    bars: list[dict],
    *,
    expand_label: str = "量能-增量周期",
    shrink_label: str = "量能-缩量周期",
    wrap: bool = True,
) -> str:
    """图下标签：末日持有色 →「量能-增量周期 / 量能-缩量周期」（近30日成交金额用）。"""
    if not bars:
        return ""
    if bars[-1].get("tag") == "up":
        pill = f'<span class="pill ok">{expand_label}</span>'
    else:
        pill = f'<span class="pill bad">{shrink_label}</span>'
    if not wrap:
        return pill
    return f'<div class="chart-tags vol20-tags">{pill}</div>'


# 图表/模块结论条语气（展示色）：ok=好(红) / bad=不好(绿) / warn=谨慎(橙)
_SUM_TONE_BY_TEXT: dict[str, str] = {
    "增量周期：市场量能稳定 / 量能放大。": "ok",
    "缩量周期：卖出持仓。——资金撤退，别大亏。": "bad",
    # 短期指数趋势 · 四档（2026-10-30）
    "指数趋势正常": "ok",
    "指数趋势正常（待次日确认）": "warn",
    "指数异常-部分下跌通道": "bad",
    "指数风险-全下跌通道": "bad",
    "追高活跃：积极做多。——多锁仓。": "ok",
    "追高不活跃：冲高容易回落。——主动卖出。": "bad",
    # 昨追/强趋承接结论文案已随页面图删除（2026-10-11 / 2026-10-29），勿加回着色表
    "做多周期：主观看多，趋势直接拿。——市场好，做空会找不到上车点。": "ok",
    "做空周期：主观看空，等待，极限低吸。——市场差，做多买进去就跌穿。": "bad",
}

MACRO_BIAS_LONG_TEXT = (
    "做多周期：主观看多，趋势直接拿。——市场好，做空会找不到上车点。"
)
MACRO_BIAS_SHORT_TEXT = (
    "做空周期：主观看空，等待，极限低吸。——市场差，做多买进去就跌穿。"
)


def _macro_bias_regime(series: list[dict]) -> str | None:
    """宏观·多空策略周期状态：仅在连续 2 日达标时切换。

    - 连续 2 日（含当日）叠加分 ≥ +2 → 「long」（做多）
    - 连续 2 日（含当日）叠加分 ≤ −2 → 「short」（做空）
    - 其余日维持前一日周期；序列内从未切换过 → None
    """
    regime: str | None = None  # "long" | "short"
    scores: list[int] = []
    for row in series:
        if not isinstance(row, dict):
            continue
        try:
            scores.append(int(row.get("sum") or 0))
        except (TypeError, ValueError):
            continue
    for i in range(1, len(scores)):
        a, b = scores[i - 1], scores[i]
        if a >= 2 and b >= 2:
            regime = "long"
        elif a <= -2 and b <= -2:
            regime = "short"
    return regime


def _macro_bias_cycle_text(series: list[dict]) -> str:
    """宏观·多空策略周期结论条文案（与标签同口径）。"""
    regime = _macro_bias_regime(series)
    if regime == "long":
        return MACRO_BIAS_LONG_TEXT
    if regime == "short":
        return MACRO_BIAS_SHORT_TEXT
    return ""


def _macro_bias_cycle_tags_html(series: list[dict]) -> str:
    """宏观图下周期标签：长期指数趋势-做多/做空周期；未进入任一周期则不写。"""
    regime = _macro_bias_regime(series)
    if regime == "long":
        return (
            '<div class="chart-tags vol20-tags">'
            '<span class="pill ok macro-long">长期指数趋势-做多周期</span>'
            "</div>"
        )
    if regime == "short":
        return (
            '<div class="chart-tags vol20-tags">'
            '<span class="pill bad macro-short">长期指数趋势-做空周期</span>'
            "</div>"
        )
    return ""


def _module_sum_html(text: str, tone: str | None = None) -> str:
    """模块条：`.vol-mkt-sum`；结论条 tone=ok 红 / bad 绿 / warn 橙；提示条 tip=蓝。"""
    text = (text or "").strip()
    if not text:
        return ""
    t = (tone or _SUM_TONE_BY_TEXT.get(text) or "").strip().lower()
    if t not in ("ok", "bad", "warn", "tip"):
        t = "warn"
    return (
        f'<div class="vol-mkt-sum-wrap">'
        f'<div class="vol-mkt-sum {t}">{text}</div>'
        f"</div>"
    )


def _vol_cycle_summary_html(vol30: list[dict]) -> str:
    """模块1 · 近30日成交金额结论条：只看近30日量能周期，两句固定文案（紧挨该图，非模块末）。"""
    if not vol30:
        return ""
    if vol30[-1].get("tag") == "up":
        text = "增量周期：市场量能稳定 / 量能放大。"
    else:
        text = "缩量周期：卖出持仓。——资金撤退，别大亏。"
    return _module_sum_html(text)


def build_vol_bars_from_amounts(
    rows: list[dict],
    *,
    prior_amount: float | None = None,
    color_mode: str = "vs_prev",
) -> list[dict]:
    """由成交额序列（亿元）生成柱图数据；口径同 build_vol20_bars。

    rows: [{date: YYYY-MM-DD|datetime, amount_yi: float}, ...] 升序。
    color_mode: ``vs_prev`` 较前日红/绿；``streak`` 连续涨红、连续跌绿、单次变灰。
    """
    if not rows:
        return []
    vols = [float(r.get("amount_yi") or 0) for r in rows]
    vmax = max(vols) if vols else 0.0
    vmin = min(vols) if vols else 0.0
    y_min = vmin * 0.85
    span = vmax - y_min
    n_bars = len(rows)
    tick_idxs = {0, n_bars - 1} if n_bars else set()
    if n_bars >= 8:
        tick_idxs.add(n_bars // 3)
        tick_idxs.add((2 * n_bars) // 3)
    if n_bars >= 60:
        tick_idxs.add(n_bars // 2)

    prev_vol: float | None = prior_amount if prior_amount and prior_amount > 0 else None
    bars: list[dict] = []
    for i, row in enumerate(rows):
        vol = float(row.get("amount_yi") or 0)
        raw_d = row.get("date")
        if hasattr(raw_d, "to_pydatetime"):
            dt = raw_d.to_pydatetime()
        elif isinstance(raw_d, datetime):
            dt = raw_d
        elif isinstance(raw_d, date) and not isinstance(raw_d, datetime):
            dt = datetime(raw_d.year, raw_d.month, raw_d.day)
        else:
            dt = datetime.strptime(str(raw_d)[:10], "%Y-%m-%d")
        if prev_vol is None or prev_vol <= 0:
            tag = "flat"
        elif vol > prev_vol:
            tag = "up"
        elif vol < prev_vol:
            tag = "down"
        else:
            tag = "flat"
        if span > 0:
            pct = (vol - y_min) / span * 100.0
        else:
            pct = 50.0
        bars.append({
            "date": fmt_md(dt),
            "weekday": WEEKDAY[dt.weekday()],
            "vol": vol,
            "vol_wy": vol / 10000.0,
            "label": f"{vol / 10000.0:.2f}",
            "height_pct": round(max(pct, 2.0 if vol > 0 else 0.0), 1),
            "tag": tag,
            "is_latest": i == n_bars - 1,
            "show_tick": i in tick_idxs,
        })
        prev_vol = vol
    if color_mode == "streak":
        return _retag_bars_by_streak(
            bars,
            prior_vol=prior_amount if prior_amount and prior_amount > 0 else None,
        )
    return bars


def _held_count_tag(rows: list[dict], idx: int) -> str | None:
    """rows[idx] 的持有色：较前一日增加红、减少绿；相同则沿用更早一日，直到出现增减。"""
    for j in range(idx, 0, -1):
        curr = int(rows[j].get("count") or 0)
        prev = int(rows[j - 1].get("count") or 0)
        if curr > prev:
            return "up"
        if curr < prev:
            return "down"
    return None


def build_count_bars(
    rows: list[dict],
    *,
    prior_count: int | None = None,
    prior_tag: str | None = None,
) -> list[dict]:
    """由家数序列生成柱图数据；纵轴口径同成交额柱（min×0.85～max）。

    柱色：较前一日增加红、减少绿；家数相同则沿用前一日颜色，不用灰。
    rows: [{date: YYYY-MM-DD, count: int}, ...] 升序。
    """
    if not rows:
        return []
    vals = [int(r.get("count") or 0) for r in rows]
    vmax = max(vals) if vals else 0
    vmin = min(vals) if vals else 0
    y_min = vmin * 0.85
    span = vmax - y_min
    n_bars = len(rows)
    tick_idxs = {0, n_bars - 1} if n_bars else set()
    if n_bars >= 8:
        tick_idxs.add(n_bars // 3)
        tick_idxs.add((2 * n_bars) // 3)
    if n_bars >= 60:
        tick_idxs.add(n_bars // 2)

    prev: float | None = float(prior_count) if prior_count is not None else None
    held = prior_tag if prior_tag in ("up", "down") else None
    bars: list[dict] = []
    for i, row in enumerate(rows):
        n = int(row.get("count") or 0)
        raw_d = row.get("date")
        if hasattr(raw_d, "to_pydatetime"):
            dt = raw_d.to_pydatetime()
        elif isinstance(raw_d, datetime):
            dt = raw_d
        elif isinstance(raw_d, date) and not isinstance(raw_d, datetime):
            dt = datetime(raw_d.year, raw_d.month, raw_d.day)
        else:
            dt = datetime.strptime(str(raw_d)[:10], "%Y-%m-%d")
        if prev is None:
            tag = held
        elif n > prev:
            tag = "up"
        elif n < prev:
            tag = "down"
        else:
            tag = held
        if tag in ("up", "down"):
            held = tag
        if span > 0:
            pct = (n - y_min) / span * 100.0
        else:
            pct = 50.0
        bars.append({
            "date": fmt_md(dt),
            "weekday": WEEKDAY[dt.weekday()],
            "vol": float(n),
            "label": str(n),
            "height_pct": round(max(pct, 2.0 if n > 0 else 0.0), 1),
            "tag": tag,
            "is_latest": i == n_bars - 1,
            "show_tick": i in tick_idxs,
        })
        prev = float(n)
    first = next((b["tag"] for b in bars if b.get("tag") in ("up", "down")), "up")
    for b in bars:
        if b.get("tag") not in ("up", "down"):
            b["tag"] = first
    return bars


def _render_vol_bars_block(
    bars: list[dict],
    *,
    title: str,
    dense: bool = False,
    after_html: str = "",
    unit: str = "万亿",
    show_latest: bool = False,
    colored: bool | None = None,
) -> str:
    """成交金额 / 家数柱图 HTML 块；dense=True 用于长周期趋势（柱更细）。

    默认 dense 不着色、meta 只写日期区间；colored=True 时仍套 tag 红绿。
    show_latest=True 时附加「今日 N 单位」（如近120日百日新高）。
    """
    if not bars:
        return ""
    use_tags = (not dense) if colored is None else colored
    def _bar_style(b: dict) -> str:
        bits = [f"height:{b['height_pct']}%"]
        if use_tags:
            tag = b.get("tag")
            if tag == "up":
                bits.append("background:#E53935")
            elif tag == "down":
                bits.append("background:#34C759")
            elif tag == "flat":
                bits.append("background:#8e8e93")
        return ";".join(bits)
    cols = "".join(
        f'''<div class="vol20-col{" latest" if b["is_latest"] else ""}" title="{b["date"]} 周{b["weekday"]} · {b["label"]}{unit}{(" · " + b["cycle_label"]) if b.get("cycle_label") else ""}">
      <div class="vol20-val">{b["label"]}</div>
      <div class="vol20-bar-track">
        <div class="vol20-bar{" " + b["tag"] if use_tags and b.get("tag") else ""}" style="{_bar_style(b)}"></div>
      </div>
    </div>'''
        for b in bars
    )
    ticks = "".join(
        f'<div class="vol20-tick{" show" if b.get("show_tick") else ""}{" latest" if b["is_latest"] else ""}">'
        f'{"<span>" + b["date"] + "</span>" if b.get("show_tick") else ""}</div>'
        for b in bars
    )
    d0, d1 = bars[0]["date"], bars[-1]["date"]
    if dense and not show_latest:
        meta = f"{d0}–{d1}"
    else:
        # 「今日」数值与末日柱色同步：放量红 / 缩量绿（flat 不着色）
        last = bars[-1]
        today_lab = f"{last['label']} {unit}"
        tag = last.get("tag") if use_tags else None
        if tag == "up":
            today_html = f'<span class="meta-today up">{today_lab}</span>'
        elif tag == "down":
            today_html = f'<span class="meta-today down">{today_lab}</span>'
        else:
            today_html = today_lab
        meta = f"{d0}–{d1} · 今日 {today_html}"
    wrap_cls = "vol20-wrap vol120" if dense else "vol20-wrap"
    return f'''<div class="{wrap_cls}">
    <div class="vol20-head">
      <span class="vol20-title">{title}</span>
      <span class="vol20-meta">{meta}</span>
    </div>
    <div class="vol20-chart">
      <div class="vol20-bars">{cols}</div>
      <div class="vol20-axis">{ticks}</div>
    </div>
    {after_html}
  </div>'''


def _vol_mean_lookback(
    rows: list[dict],
    *,
    n: int = 200,
) -> tuple[float | None, int]:
    """近 n 日成交额均值（亿元）；序列不足 n 日则按已有日数。返回 (均值, 实际日数)。"""
    if not rows:
        return None, 0
    use = rows[-n:] if len(rows) >= n else rows
    vals = [float(r.get("amount_yi") or 0) for r in use if r.get("amount_yi") is not None]
    if not vals:
        return None, 0
    return sum(vals) / len(vals), len(vals)


def _vol_increment(prev_amt: float, cur_amt: float) -> float | None:
    """增量变化 = (当日成交额 − 前一日成交额) / 前一日成交额。"""
    if prev_amt is None or cur_amt is None or prev_amt <= 0:
        return None
    return float(cur_amt) / float(prev_amt) - 1.0


def _vol_risk_value(amts: list[float], i: int) -> float | None:
    """大盘数据「风险值」= 变量1 × 变量2 × 变量3 × 1000。

    2日均值 = (当日 + 前一日) / 2。
    变量1 = (当日 − 前一日的2日均值) / 当日
    变量2 = (当日 − 再前一日的2日均值) / 当日
    变量3 = (前一日 − 再前一日的2日均值) / 前一日
    """
    if i < 3 or amts[i] <= 0 or amts[i - 1] <= 0:
        return None
    mean_yday = (amts[i - 2] + amts[i - 1]) / 2.0
    mean_before = (amts[i - 3] + amts[i - 2]) / 2.0
    v1 = (amts[i] - mean_yday) / amts[i]
    v2 = (amts[i] - mean_before) / amts[i]
    v3 = (amts[i - 1] - mean_before) / amts[i - 1]
    return v1 * v2 * v3 * 1000.0


def _vol_pct_text(chg: float) -> str:
    """涨跌幅展示到 1 位小数，整数去掉小数。"""
    text = f"{abs(chg) * 100:.1f}"
    if text.endswith(".0"):
        text = text[:-2]
    return text


def _vol30_struct_tags(rows: list[dict]) -> list[dict]:
    """近30日成交金额图下结构标签。周期标签之外，命中才展示，顺序固定。

    1. 连续X日放量 / 连续X日缩量（X≥2，含当日）
    2. 今日放量+X% / 今日缩量-X%（较前一交易日，绝对值超过 10%）
    3. 突破前三日新高（当日成交额 > 前3日最高）
    4. 近期大幅缩量（风险值 < -1；2026-11-28 定稿：若当日已突破前三日新高
       → 无论风险值多负都不出；未突破前三日时，小幅放量仍可出）
    """
    amts = [float(r.get("amount_yi") or 0) for r in rows]
    i = len(amts) - 1
    if i < 1:
        return []
    tags: list[dict] = []
    inc = _vol_increment(amts[i - 1], amts[i])
    if inc is not None and inc != 0:
        sign = 1 if inc > 0 else -1
        streak = 0
        j = i
        while j >= 1:
            step = _vol_increment(amts[j - 1], amts[j])
            if step is None or step == 0:
                break
            step_sign = 1 if step > 0 else -1
            if step_sign != sign:
                break
            streak += 1
            j -= 1
        if streak >= 2:
            if sign > 0:
                tags.append({"text": f"连续{streak}日放量", "cls": "ok"})
            else:
                tags.append({"text": f"连续{streak}日缩量", "cls": "bad"})
    if inc is not None and abs(inc) > 0.10:
        pct = _vol_pct_text(inc)
        if inc > 0:
            tags.append({"text": f"今日放量+{pct}%", "cls": "ok"})
        else:
            tags.append({"text": f"今日缩量-{pct}%", "cls": "bad"})
    break_3d_high = i >= 3 and amts[i] > 0 and amts[i] > max(amts[i - 3 : i])
    if break_3d_high:
        tags.append({"text": "突破前三日新高", "cls": "ok"})
    risk = _vol_risk_value(amts, i)
    # 2026-11-28 定稿：突破前三日新高 → 豁免「近期大幅缩量」（无论风险值多负）
    if (
        risk is not None
        and risk < VOL_RISK_SHRINK
        and not break_3d_high
    ):
        tags.append({"text": "近期大幅缩量", "cls": "bad"})
    return tags


def _prev_shrink_cycle_low(
    amts: list[float],
    held: list[str | None],
    i: int,
) -> float | None:
    """上一个已结束缩量周期的最低量能。

    缩量周期 = 持有色连续为缩量的一段。昨日若仍在某段里，那段是当前周期，
    不算「上一个」。没有已结束的缩量周期则返回 None。
    """
    if i <= 0:
        return None
    runs: list[tuple[int, int]] = []
    k = 0
    while k < i and k < len(held):
        if held[k] != "shrink":
            k += 1
            continue
        start = k
        while k < i and k < len(held) and held[k] == "shrink":
            k += 1
        runs.append((start, k - 1))
    if not runs:
        return None
    if runs[-1][1] == i - 1:
        runs = runs[:-1]
    if not runs:
        return None
    start, end = runs[-1]
    vals = [amts[j] for j in range(start, end + 1) if amts[j] > 0]
    if not vals:
        return None
    return min(vals)


def _is_stage_new_low(amts: list[float], held: list[str | None], i: int) -> bool:
    """阶段新低 = 小于上一个缩量周期的最低点。只标记当天。"""
    if i <= 0 or amts[i] <= 0:
        return False
    low = _prev_shrink_cycle_low(amts, held, i)
    if low is None:
        return False
    return amts[i] < low


def _annotate_vol_cycle(rows: list[dict]) -> list[dict]:
    """给序列打量能周期。量能可以是单日成交额，也可以是5日均值。

    缩量（满足任一，只改当天，不回改前柱）：
    - 连续2天大幅缩量：风险值 < -1
    - 连续3天缩量：增量变化连续 3 日 < 0（从第 3 天起）
    - 阶段新低：小于上一个已结束缩量周期的最低点
    增量：连续2日增量变化 > 0 时只标第二天，或当日量能 > 前3日最高。
    同时命中时增量优先。未触发为中性（延续前色）。
    """
    amts = [float(r.get("amount_yi") or 0) for r in rows]
    incs: list[float | None] = [None]
    for i in range(1, len(amts)):
        incs.append(_vol_increment(amts[i - 1], amts[i]))
    cycles = ["flat"] * len(rows)
    risks: list[float | None] = [None] * len(rows)
    held: str | None = None
    held_hist: list[str | None] = []
    stage_low = [False] * len(rows)
    for i in range(len(rows)):
        shrink = False
        expand = False
        inc = incs[i]
        prev_inc = incs[i - 1] if i >= 1 else None
        risk = _vol_risk_value(amts, i)
        risks[i] = risk
        two_up = (
            inc is not None
            and prev_inc is not None
            and inc > 0
            and prev_inc > 0
        )
        if risk is not None and risk < VOL_RISK_SHRINK:
            shrink = True
        if two_up:
            expand = True
        if i >= 3 and all(
            incs[i - k] is not None and incs[i - k] < 0 for k in range(3)
        ):
            shrink = True
        if i >= 3 and amts[i] > max(amts[i - 3 : i]):
            expand = True
        is_low = (not expand) and _is_stage_new_low(amts, held_hist, i)
        stage_low[i] = is_low
        if is_low:
            shrink = True
        if expand:
            cycles[i] = "expand"
            held = "expand"
        elif shrink:
            cycles[i] = "shrink"
            held = "shrink"
        held_hist.append(held)
    out: list[dict] = []
    for row, inc, risk, cycle, low in zip(rows, incs, risks, cycles, stage_low):
        stamped = dict(row)
        stamped["vol_inc"] = inc
        stamped["vol_risk"] = risk
        stamped["vol_cycle"] = cycle
        stamped["vol_stage_low"] = low
        out.append(stamped)
    return out


def _render_vol120_mean_zero_chart(
    rows: list[dict],
    *,
    mean_200d: float,
    mean_n: int = 200,
    title: str = "量能120日趋势",
    after_html: str = "",
) -> str:
    """量能120日趋势：零轴=近200日成交额均值（不足则按已有）；均值上红 / 均值下绿。

    纵轴按窗口内 |偏离| 最大值定尺；meta 只写日期区间。
    """
    if not rows:
        return ""
    vals = [float(r.get("amount_yi") or 0) for r in rows]
    base = float(mean_200d)
    scale = max(abs(v - base) for v in vals) if vals else 0.0
    if scale < 1e-9:
        scale = 1.0
    scale *= 1.08

    n_bars = len(rows)
    tick_idxs = {0, n_bars - 1} if n_bars else set()
    if n_bars >= 8:
        tick_idxs.add(n_bars // 3)
        tick_idxs.add((2 * n_bars) // 3)
    if n_bars >= 60:
        tick_idxs.add(n_bars // 2)

    mean_wy = base / 10000.0
    if mean_n >= 200:
        axis_tip = f"近200日均值 {mean_wy:.2f}万亿"
    else:
        axis_tip = f"近{mean_n}日均值 {mean_wy:.2f}万亿"
    axis_title = f' title="{axis_tip}"'

    cols: list[str] = []
    ticks: list[str] = []
    for i, row in enumerate(rows):
        raw_d = row.get("date")
        if hasattr(raw_d, "to_pydatetime"):
            dt = raw_d.to_pydatetime()
        elif isinstance(raw_d, datetime):
            dt = raw_d
        elif isinstance(raw_d, date) and not isinstance(raw_d, datetime):
            dt = datetime(raw_d.year, raw_d.month, raw_d.day)
        else:
            dt = datetime.strptime(str(raw_d)[:10], "%Y-%m-%d")
        lab = fmt_md(dt)
        wd = WEEKDAY[dt.weekday()]
        vol = float(row.get("amount_yi") or 0)
        vol_wy = vol / 10000.0
        is_latest = i == n_bars - 1
        delta = vol - base
        h = min(50.0, abs(delta) / scale * 50.0)
        side = "pos" if delta >= 0 else "neg"
        cycle = str(row.get("vol_cycle") or "flat")
        if cycle not in ("expand", "shrink", "flat"):
            cycle = "flat"
        bar = f'<div class="vol120z-bar {side} {cycle}" style="height:{h:.1f}%"></div>'
        risk = row.get("vol_risk")
        risk_s = f" · 风险值{float(risk):+.2f}" if isinstance(risk, (int, float)) else ""
        cycle_s = {"expand": "放量周期", "shrink": "缩量周期", "flat": "中性"}.get(cycle, "")
        tip = f"{lab} 周{wd} · {vol_wy:.2f}万亿{risk_s} · {cycle_s} · {axis_tip}"
        cols.append(
            f'''<div class="vol120z-col{" latest" if is_latest else ""}" title="{tip}">
      <div class="vol120z-track"><div class="vol120z-zero"{axis_title}></div>{bar}</div>
    </div>'''
        )
        ticks.append(
            f'<div class="vol20-tick{" show" if i in tick_idxs else ""}{" latest" if is_latest else ""}">'
            f'{"<span>" + lab + "</span>" if i in tick_idxs else ""}</div>'
        )

    def _md(r: dict) -> str:
        raw = r.get("date")
        if hasattr(raw, "to_pydatetime"):
            raw = raw.to_pydatetime()
        if isinstance(raw, datetime):
            return fmt_md(raw)
        if isinstance(raw, date):
            return fmt_md(datetime(raw.year, raw.month, raw.day))
        return fmt_md(datetime.strptime(str(raw)[:10], "%Y-%m-%d"))

    meta = f"{_md(rows[0])}–{_md(rows[-1])}"
    return f'''<div class="vol20-wrap vol120 mean-zero">
    <div class="vol20-head">
      <span class="vol20-title">{title}</span>
      <span class="vol20-meta">{meta}</span>
    </div>
    <div class="vol20-chart">
      <div class="vol120z-bars">{"".join(cols)}</div>
      <div class="vol20-axis">{"".join(ticks)}</div>
    </div>
    {after_html}
  </div>'''


def _meta_today_vs_mean_span(
    today: float | None,
    mean: float | None,
    today_text: str,
    *,
    round_digits: int | None = None,
) -> str:
    """meta「今日 …」相对横轴均值着色：大于红、小于绿、等于不变色。"""
    cls = ""
    if today is not None and mean is not None:
        t = round(today, round_digits) if round_digits is not None else today
        m = round(mean, round_digits) if round_digits is not None else mean
        if t > m:
            cls = ' class="meta-today up"'
        elif t < m:
            cls = ' class="meta-today down"'
    return f"<span{cls}>{today_text}</span>"


def _render_new_high_mean_zero_chart(
    series: list[dict],
    *,
    baseline: float | None,
    title: str = "百日新高",
) -> str:
    """百日新高：柱高=当日家数；页面横轴近120交易日；零轴=近200日均值（上红下绿）。

    meta：「横轴 M 家 · 今日 N 家」（今日相对横轴均值上红下绿）。纵轴按 |偏离| 约 90 分位定尺。
    """
    vals = [float(x["value"]) for x in series if x.get("value") is not None]
    if not vals:
        return ""

    base = float(baseline) if baseline is not None else 0.0
    if baseline is not None:
        abs_deltas = [abs(v - base) for v in vals]
        scale = _chase_robust_scale(abs_deltas, pct=0.90)
    else:
        scale = _chase_robust_scale(vals, pct=0.90)
        base = 0.0
    if scale < 1e-9:
        scale = 1.0
    scale *= 1.08

    n_bars = len(series)
    tick_idxs = {0, n_bars - 1}
    if n_bars >= 8:
        tick_idxs.add(n_bars // 3)
        tick_idxs.add((2 * n_bars) // 3)
    if n_bars >= 60:
        tick_idxs.add(n_bars // 2)

    axis_title = (
        f' title="近200日均值 {base:.1f}家"'
        if baseline is not None
        else ""
    )

    cols: list[str] = []
    ticks: list[str] = []
    for i, row in enumerate(series):
        raw = row.get("value")
        ds = str(row.get("date") or "")
        try:
            dt = datetime.strptime(ds[:10], "%Y-%m-%d")
            lab = fmt_md(dt)
            wd = WEEKDAY[dt.weekday()]
        except ValueError:
            lab = ds[5:].replace("-", "/") if len(ds) >= 10 else ds
            wd = ""
        is_latest = i == n_bars - 1
        if raw is None:
            cols.append(
                f'''<div class="vol120z-col{" latest" if is_latest else ""}" title="{lab} 无样本">
      <div class="vol120z-track"><div class="vol120z-zero"{axis_title}></div></div>
    </div>'''
            )
        else:
            v = float(raw)
            if baseline is not None:
                delta = v - base
                h = min(50.0, abs(delta) / scale * 50.0)
                side = "pos" if delta >= 0 else "neg"
            else:
                h = min(100.0, v / scale * 100.0)
                side = "pos"
            tip_mean = f" · 均值{base:.1f}家" if baseline is not None else ""
            tip_clip = ""
            if baseline is not None and abs(v - base) > scale:
                tip_clip = " · 柱高已封顶"
            cols.append(
                f'''<div class="vol120z-col{" latest" if is_latest else ""}" title="{lab} 周{wd} · {int(round(v))}家{tip_mean}{tip_clip}">
      <div class="vol120z-track"><div class="vol120z-zero"{axis_title}></div><div class="vol120z-bar {side}" style="height:{h:.1f}%"></div></div>
    </div>'''
            )
        ticks.append(
            f'<div class="vol20-tick{" show" if i in tick_idxs else ""}{" latest" if is_latest else ""}">'
            f'{"<span>" + lab + "</span>" if i in tick_idxs else ""}</div>'
        )

    last = next((x for x in reversed(series) if x.get("value") is not None), None)
    today_n = int(round(float(last["value"]))) if last is not None else None
    today_txt = f"今日 {today_n if today_n is not None else '—'} 家"
    if baseline is not None:
        mean_n = int(round(base))
        today_span = _meta_today_vs_mean_span(
            float(today_n) if today_n is not None else None,
            float(mean_n),
            today_txt,
            round_digits=0,
        )
        meta = f"横轴 {mean_n} 家 · {today_span}"
    else:
        meta = today_txt

    return f'''<div class="vol20-wrap vol120 mean-zero">
    <div class="vol20-head">
      <span class="vol20-title">{title}</span>
      <span class="vol20-meta">{meta}</span>
    </div>
    <div class="vol20-chart">
      <div class="vol120z-bars">{"".join(cols)}</div>
      <div class="vol20-axis">{"".join(ticks)}</div>
    </div>
  </div>'''


def _render_pct_mean_zero_chart(
    series: list[dict],
    *,
    baseline: float | None,
    title: str,
    value_key: str = "value",
) -> str:
    """百分比序列均值零轴柱图（上红下绿）；纵轴按 |偏离| 约 90 分位定尺。

    meta：「横轴 M% · 今日 N%」。
    """
    vals = [
        float(x[value_key])
        for x in series
        if x.get(value_key) is not None
    ]
    if not vals:
        return ""

    base = float(baseline) if baseline is not None else 0.0
    if baseline is not None:
        abs_deltas = [abs(v - base) for v in vals]
        scale = _chase_robust_scale(abs_deltas, pct=0.90)
    else:
        scale = _chase_robust_scale(vals, pct=0.90)
        base = 0.0
    if scale < 1e-9:
        scale = 1.0
    scale *= 1.08

    n_bars = len(series)
    tick_idxs = {0, n_bars - 1}
    if n_bars >= 8:
        tick_idxs.add(n_bars // 3)
        tick_idxs.add((2 * n_bars) // 3)

    axis_title = (
        f' title="近200日均值 {base:.1f}%"'
        if baseline is not None
        else ""
    )

    cols: list[str] = []
    ticks: list[str] = []
    for i, row in enumerate(series):
        raw = row.get(value_key)
        ds = str(row.get("date") or "")
        try:
            dt = datetime.strptime(ds[:10], "%Y-%m-%d")
            lab = fmt_md(dt)
            wd = WEEKDAY[dt.weekday()]
        except ValueError:
            lab = ds[5:].replace("-", "/") if len(ds) >= 10 else ds
            wd = ""
        is_latest = i == n_bars - 1
        n_pool = row.get("n_pool")
        pool_tip = f" · 池{int(n_pool)}只" if n_pool is not None else ""
        if raw is None:
            cols.append(
                f'''<div class="vol120z-col{" latest" if is_latest else ""}" title="{lab} 无样本">
      <div class="vol120z-track"><div class="vol120z-zero"{axis_title}></div></div>
    </div>'''
            )
        else:
            v = float(raw)
            if baseline is not None:
                delta = v - base
                h = min(50.0, abs(delta) / scale * 50.0)
                side = "pos" if delta >= 0 else "neg"
            else:
                h = min(100.0, v / scale * 100.0)
                side = "pos"
            tip_mean = f" · 均值{base:.1f}%" if baseline is not None else ""
            tip_clip = ""
            if baseline is not None and abs(v - base) > scale:
                tip_clip = " · 柱高已封顶"
            cols.append(
                f'''<div class="vol120z-col{" latest" if is_latest else ""}" title="{lab} 周{wd} · {v:.1f}%{pool_tip}{tip_mean}{tip_clip}">
      <div class="vol120z-track"><div class="vol120z-zero"{axis_title}></div><div class="vol120z-bar {side}" style="height:{h:.1f}%"></div></div>
    </div>'''
            )
        ticks.append(
            f'<div class="vol20-tick{" show" if i in tick_idxs else ""}{" latest" if is_latest else ""}">'
            f'{"<span>" + lab + "</span>" if i in tick_idxs else ""}</div>'
        )

    last = next(
        (x for x in reversed(series) if x.get(value_key) is not None), None
    )
    today_v = float(last[value_key]) if last is not None else None
    today_txt = (
        f"今日 {today_v:.1f}%" if today_v is not None else "今日 —"
    )
    if baseline is not None:
        today_span = _meta_today_vs_mean_span(
            today_v, float(base), today_txt, round_digits=1
        )
        meta = f"横轴 {base:.1f}% · {today_span}"
    else:
        meta = today_txt

    return f'''<div class="vol20-wrap vol120 mean-zero">
    <div class="vol20-head">
      <span class="vol20-title">{title}</span>
      <span class="vol20-meta">{meta}</span>
    </div>
    <div class="vol20-chart">
      <div class="vol120z-bars">{"".join(cols)}</div>
      <div class="vol20-axis">{"".join(ticks)}</div>
    </div>
  </div>'''


def analyze_3d(df: pd.DataFrame, row: pd.Series) -> list[tuple[str, str]]:
    """近3日方向标签，仅用于环境结论（不展示在八维卡片）。"""
    prev = df.iloc[-2] if len(df) >= 2 else row
    recent5 = df.tail(5)
    prior5 = df.iloc[-10:-5] if len(df) >= 10 else df.iloc[:-5]
    md, md_p = row["主赚差"], prev["主赚差"]

    if md < md_p - 0.05:
        s1 = "bad"
    elif md > md_p + 0.05:
        s1 = "ok" if md > 0 else "warn"
    else:
        s1 = "warn" if md < 0 else "ok"

    xg5 = recent5["新高"].mean() if len(recent5) else 0
    xg5p = prior5["新高"].mean() if len(prior5) else xg5
    if xg5 < xg5p * 0.7:
        s2 = "warn"
    elif xg5 > xg5p * 1.2:
        s2 = "ok"
    else:
        s2 = "warn"

    vm = volume_metrics(row, df)
    if vm["regime"] == "bad":
        s3 = "bad"
    elif vm["regime"] == "good":
        s3 = "ok"
    else:
        s3 = "warn"

    return [("主板昨追赚钱效应", s1), ("新高指标", s2), ("大盘量能", s3)]


def merge_env_scores(dim: dict) -> list[tuple]:
    """八维环境卡片，固定顺序。"""
    vm = dim["vm"]
    main_close = dim["main_close"]
    chuang_close = dim["chuang_close"]
    return [
        ("大盘量能", dim["vol_score"], vm["tag"], dim["vol_note"]),
        ("新高指标", dim["depth"], dim["depth_tag"], dim["depth_note"]),
        ("主板活跃度", dim["main_act"], score_badge(dim["main_act"])[1], dim["main_act_note"]),
        ("创业板活跃度", dim["chuang_act"], score_badge(dim["chuang_act"])[1], dim["chuang_act_note"]),
        ("主板昨追赚钱效应", dim["main_money"], score_badge(dim["main_money"])[1], dim["main_money_note"]),
        ("创板昨追赚钱效应", dim["chuang_money"], score_badge(dim["chuang_money"])[1], dim["chuang_money_note"]),
        ("主板今追赚钱效应", main_close["score"], main_close["tag"], main_close["note"]),
        ("创板今追赚钱效应", chuang_close["score"], chuang_close["tag"], chuang_close["note"]),
    ]


def env_synthesis(dim: dict, dims_3d: list) -> str:
    """环境一句话结论（基于八维，无综合分）。"""
    bad_n = sum(1 for d in dims_3d if d[1] == "bad")
    mm, depth = dim["main_money"], dim["depth"]
    if mm < 40 or bad_n >= 2:
        return "环境偏弱，宜防守精选"
    if mm <= 43:
        return "昨追赚钱效应弱，宜观望、不追"
    if depth < 35:
        return "新高指标不足，宜防守"
    if all(d[1] == "ok" for d in dims_3d):
        return "趋势环境尚可，两种模式均可参与"
    return "结构分化，轻仓精选"


# 盘后公告精选：A业绩 B主线强化/证伪 C异动 D政策节点
CURATE_CAPS_OK = {"A": 5, "B": 4, "C": 3, "D": 2}
CURATE_CAPS_WEAK = {"A": 3, "B": 2, "C": 3, "D": 2}
CURATE_CAT_LABEL = {"A": "业绩", "B": "主线", "C": "异动", "D": "节点"}
TIER_RANK = {"龙头": 3, "中军": 2, "边缘": 1}
IMPACT_RANK = {"high": 3, "medium": 2, "low": 1}


def env_is_weak(main_money: int, synth: str, dims_3d: list) -> bool:
    bad_n = sum(1 for d in dims_3d if d[1] == "bad")
    return main_money < 40 or bad_n >= 2 or "偏弱" in synth or "防守" in synth


# 盘面点评/旧闻余波，非上市公司盘后正式披露
_COMMENTARY_MARKERS = (
    "主题余温", "进展关注", "大幅回调", "概念走弱",
    "资金从", "需区分", "概念炒作", "当日PCB", "当日机器人",
)


def _is_formal_disclosure(item: dict) -> bool:
    if item.get("commentary") or item.get("market_note"):
        return False
    blob = f"{item.get('title', '')}{item.get('content', '')}"
    return not any(m in blob for m in _COMMENTARY_MARKERS)


def _is_clarification_announce(blob: str) -> bool:
    """是否澄清/证伪类披露（不等于自动绿边）。"""
    return any(
        k in blob
        for k in (
            "澄清", "不属实", "不实", "证伪", "撇清", "传闻",
            "尚无", "无产品供货", "没有供货", "无相关",
        )
    )


def _clarification_denies_negative(blob: str) -> bool:
    """澄清对象偏负面：辟谣丑闻/冲突/处罚等 → 利好或中性。"""
    return any(
        k in blob
        for k in (
            "冲突", "下跪", "涉事", "涉案", "丑闻", "造谣", "恶意捏造",
            "侵害名誉", "报案", "留置", "调查", "处罚", "违规", "违纪",
            "停职", "失联", "被抓", "行贿", "受贿", "走私", "欺诈",
            "不实言论", "不实信息", "网络传闻", "网络不实",
        )
    )


def _clarification_denies_bullish(blob: str) -> bool:
    """澄清对象偏利好叙事：否认供货/合作/中标/主题关联等 → 利空。"""
    return any(
        k in blob
        for k in (
            "无产品供货", "没有供货", "尚无供货", "未供货",
            "无合作", "尚无合作", "未签署", "未签订", "不存在合作",
            "无订单", "尚无订单", "未中标", "未接到",
            "业务占比", "收入占比", "不足1", "影响较小",
            "无直接关系", "无业务往来", "未参与", "未生产",
            "与上述", "与该", "无关", "不属实",
        )
    ) and any(
        k in blob
        for k in (
            "供货", "合作", "订单", "中标", "合同", "协议",
            "产品", "客户", "业务", "项目", "产线", "量产",
            "华为", "苹果", "特斯拉", "宁德", "固态", "芯片",
        )
    )


def _announce_edge_tag(item: dict) -> str:
    """公告边框：ok 红=利好，warn 橙=中性，bad 绿=利空。

    澄清类须辩证：不好的事澄清了 → ok/warn；炒作利好被澄清无关 → bad。
    政策不按澄清句改写。
    """
    written = str(item.get("tag") or "warn")
    if written not in ("ok", "warn", "bad"):
        written = "warn"
    if item.get("type") == "政策":
        return written
    blob = f"{item.get('title', '')}{item.get('content', '')}"
    if not _is_clarification_announce(blob):
        return written
    # 辟谣负面传闻：优先利好；若写了 warn 也保留 warn，勿压成 bad
    if _clarification_denies_negative(blob):
        if written == "ok":
            return "ok"
        if written == "warn":
            return "warn"
        return "ok"
    # 否认供货/合作等利好叙事：强制利空绿边
    if _clarification_denies_bullish(blob):
        return "bad"
    # 其余澄清默认中性（勿再一律绿边）
    if written == "bad":
        return "warn"
    return written


def infer_announce_category(item: dict) -> str:
    if item.get("category") in CURATE_CAPS_OK:
        return item["category"]
    blob = f"{item.get('title', '')}{item.get('content', '')}"
    if item.get("type") == "预告" or any(k in blob for k in ("预增", "扭亏", "首亏", "下修", "业绩快报")):
        return "A"
    if any(k in blob for k in ("异动", "波动", "风险提示")) and "澄清" not in blob:
        return "C"
    if any(k in blob for k in ("澄清", "传闻", "撇清", "证伪", "无相关", "不足1")):
        return "B"
    if any(k in blob for k in ("收购", "订单", "涨价", "量产", "合作", "注册生效", "IPO")):
        return "B"
    if item.get("type") in ("政策", "事件") or any(
        k in blob for k in ("国务院", "商务部", "发改委", "工信部", "药监局", "央行", "出口管制", "国标")
    ):
        return "D"
    return "B"


def _sector_match(item: dict, sector_names: list[str]) -> bool:
    for sec in item.get("sectors") or []:
        for tn in sector_names:
            if sec in tn or tn in sec:
                return True
    return False


def _curate_sort_key(item: dict, sector_names: list[str], env_weak: bool) -> tuple:
    match = int(_sector_match(item, sector_names))
    tier = TIER_RANK.get(item.get("tier"), 1)
    impact = IMPACT_RANK.get(item.get("impact"), 2)
    tag = item.get("tag", "warn")
    if env_weak:
        tag_boost = {"bad": 2, "warn": 1, "ok": 0}.get(tag, 0)
    else:
        tag_boost = {"ok": 2, "warn": 1, "bad": 0}.get(tag, 0)
    return (match, impact + tag_boost, tier)


def _timing_matches_report_day(timing: str, as_of: datetime) -> bool:
    m, d = as_of.month, as_of.day
    same_day_refs = (
        f"{m}/{d}",
        f"{m:02d}/{d:02d}",
        as_of.strftime("%Y-%m-%d"),
        f"{m}月{d}日",
        f"{m}月{d}日晚间",
        f"{m}月{d}日晚上",
    )
    if any(ref in timing for ref in same_day_refs):
        return True
    for om, od in re.findall(r"(\d{1,2})/(\d{1,2})", timing):
        if int(om) == m and int(od) == d:
            return True
    return False


def _is_same_day_post_close(item: dict, as_of: datetime) -> bool:
    """保留报表当日上市公司盘后披露，或当日公开发布的重要国家政策。"""
    if item.get("pre_close") is True:
        return False
    timing = str(item.get("timing") or "").strip()
    if not timing:
        return False

    # 国家政策：当日发布即可（含盘中/盘后/印发/批复等），不要求 15:00 后
    if item.get("type") == "政策":
        if not _timing_matches_report_day(timing, as_of):
            return False
        policy_markers = ("发布", "印发", "实施", "批复", "出台", "公告", "施行", "盘后", "晚间", "收盘后")
        if timing in ("盘后", "收盘后"):
            return True
        return any(k in timing for k in policy_markers)

    # 上市公司公告：须当日收盘后披露
    if any(k in timing for k in ("盘前", "盘中", "午间", "早盘", "开盘")):
        return False
    if not any(k in timing for k in ("盘后", "晚间", "收盘后")):
        return False
    if not _timing_matches_report_day(timing, as_of):
        return False
    if timing in ("盘后", "收盘后"):
        return True
    return True


def curate_post_close(
    pool: list,
    top_sectors: list,
    env_weak: bool,
    as_of: datetime,
) -> tuple[list, dict]:
    """从候选池精选盘后披露（仅当日收盘后）。返回 (精选列表, 统计)。"""
    sector_names = [s.get("name", "") for s in top_sectors]
    caps = CURATE_CAPS_WEAK if env_weak else CURATE_CAPS_OK

    candidates = []
    for item in pool:
        if item.get("skip") or item.get("routine"):
            continue
        if not _is_same_day_post_close(item, as_of):
            continue
        if not (item.get("title") or item.get("content")):
            continue
        if not _is_formal_disclosure(item):
            continue
        item = {**item, "tag": _announce_edge_tag(item)}
        cat = infer_announce_category(item)
        enriched = {**item, "category": cat}
        enriched["_sort"] = _curate_sort_key(enriched, sector_names, env_weak)
        candidates.append(enriched)

    by_cat: dict[str, list] = {k: [] for k in caps}
    for item in candidates:
        by_cat[item["category"]].append(item)
    for cat in by_cat:
        by_cat[cat].sort(key=lambda x: x["_sort"], reverse=True)

    selected: list = []
    stats = {"pool": len(pool), "eligible": len(candidates), "by_cat": {}}
    for cat, limit in caps.items():
        picked = by_cat[cat][:limit]
        stats["by_cat"][cat] = len(picked)
        for it in picked:
            selected.append({k: v for k, v in it.items() if k != "_sort"})

    # pin=True：晚间补库等强制入选（不突破类别上限太多，按标题去重）
    selected_titles = {str(x.get("title") or "") for x in selected}
    for item in candidates:
        if not item.get("pin"):
            continue
        title = str(item.get("title") or "")
        if title in selected_titles:
            continue
        selected.append({k: v for k, v in item.items() if k != "_sort"})
        selected_titles.add(title)

    # 总排序：政策在前、上市公司披露（公告/预告）在后；组内再按板块匹配 > 类别 A,B,C,D
    cat_order = {"A": 4, "B": 3, "C": 2, "D": 1}

    def _type_bucket(x: dict) -> int:
        t = str(x.get("type") or "")
        if t == "政策":
            return 0
        if t in ("公告", "预告"):
            return 1
        return 2

    selected.sort(
        key=lambda x: (
            -_type_bucket(x),  # 与 reverse=True 配合：政策(0) 最大
            int(_sector_match(x, sector_names)),
            cat_order.get(x.get("category"), 0),
            _curate_sort_key(x, sector_names, env_weak),
        ),
        reverse=True,
    )
    stats["selected"] = len(selected)
    return selected, stats



def normalize_stock_code(code) -> str:
    s = re.sub(r"\D", "", str(code or ""))
    return s[-6:].zfill(6) if s else ""


def stock_board(code: str) -> str:
    c = normalize_stock_code(code)
    if c.startswith(("688", "689")):
        return "科创板"
    if c.startswith(("300", "301")):
        return "创业板"
    if c.startswith(("83", "87", "43", "92")):
        return "北交所"
    return "主板"


def is_st_stock(item: dict) -> bool:
    if item.get("st") is True:
        return True
    name = str(item.get("name") or "")
    return bool(re.search(r"\*?ST", name, re.I))


def parse_stock_item(raw) -> dict | None:
    if isinstance(raw, str):
        code = normalize_stock_code(raw)
        return {"code": code, "name": "", "days": 1} if code else None
    if isinstance(raw, dict):
        code = normalize_stock_code(raw.get("code"))
        if not code:
            return None
        return {
            "code": code,
            "name": str(raw.get("name") or "").strip(),
            "days": max(1, int(raw.get("days") or raw.get("lb") or 1)),
        }
    return None


def collect_sector_stocks(sector: dict) -> list[dict]:
    """汇总板块涨停股：含主板/创业板/科创板，剔除 ST。"""
    items: list[dict] = []
    if sector.get("ladder"):
        for tier in sector["ladder"]:
            days = max(1, int(tier.get("days") or tier.get("lb") or 1))
            for raw in tier.get("stocks") or tier.get("codes") or []:
                it = parse_stock_item(raw)
                if it:
                    it["days"] = days
                    items.append(it)
    for raw in sector.get("stocks") or []:
        it = parse_stock_item(raw)
        if it:
            items.append(it)
    for raw in sector.get("codes") or []:
        it = parse_stock_item(raw)
        if it:
            items.append(it)

    by_code: dict[str, dict] = {}
    for it in items:
        if is_st_stock(it):
            continue
        code = it["code"]
        if code not in by_code or it["days"] > by_code[code]["days"]:
            by_code[code] = it

    out = []
    for it in by_code.values():
        it["board"] = stock_board(it["code"])
        out.append(it)
    out.sort(key=lambda x: (-x["days"], x["board"], x["code"]))
    return out


def sync_sector_count(sector: dict) -> dict:
    """按全市场涨停（含创/科，剔除ST）重算板块涨停家数。"""
    stocks = collect_sector_stocks(sector)
    if stocks:
        sector["count"] = len(stocks)
    return sector


def filter_display_sectors(sectors: list) -> list:
    """兼容旧调用：仅按家数做轻量同步。正式展示改走 build_core_display_sectors（核心题材并集）。"""
    synced = [sync_sector_count(dict(s)) for s in (sectors or [])]
    return [s for s in synced if str(s.get("name") or "").strip()]


def build_display_sectors(
    as_of: datetime | date,
    json_sectors: list | None,
    *,
    fund_block: dict | None = None,
) -> list:
    """涨停板块展示（2026-11-06）：资金展示卡 ∪ 近5日有效上榜≥2 ∪ 当日≥5；P1→P3 后按当日家数。

    并集内每张卡必须有非空 reason；缺文案直接中断，禁止空白板块出站。
    """
    from core_sectors import assert_display_sectors_have_reason, build_core_display_sectors

    try:
        return build_core_display_sectors(as_of, json_sectors, fund_block=fund_block)
    except RuntimeError:
        # reason 缺失等业务硬错误：不得回退成空白卡
        raise
    except Exception as exc:  # noqa: BLE001
        # 并集失败时回退 JSON 原文（仍同步 count），回退后同样校验 reason
        print(f"[sectors] core union failed, fallback JSON: {exc}", flush=True)
        as_of_s = (
            as_of.date().isoformat()
            if isinstance(as_of, datetime)
            else as_of.isoformat()
            if hasattr(as_of, "isoformat")
            else str(as_of)[:10]
        )
        out = filter_display_sectors(json_sectors or [])
        assert_display_sectors_have_reason(out, as_of=as_of_s)
        return out


def _news_days_chronological(raw: dict) -> list[tuple[datetime, dict]]:
    days: list[tuple[datetime, dict]] = []
    for key, val in raw.items():
        d = parse_date(key)
        if pd.isna(d):
            continue
        if hasattr(d, "to_pydatetime"):
            d = d.to_pydatetime()
        days.append((d, val))
    days.sort(key=lambda x: x[0])
    return days


def _sector_count_on_day(sector_name: str, day_key: str, day_payload: dict | None, kpl_counts: dict[str, int] | None) -> int:
    """优先开盘啦历史涨停原因家数；无则回退 market_news.json 同名板块。"""
    if kpl_counts and sector_name in kpl_counts:
        return int(kpl_counts.get(sector_name) or 0)
    if not day_payload:
        return 0
    for sec in day_payload.get("top_sectors") or []:
        if sec.get("name") != sector_name:
            continue
        synced = sync_sector_count(dict(sec))
        return int(synced.get("count") or 0)
    return 0


def sector_hot_streak(
    sector_name: str,
    as_of: datetime,
    raw: dict,
    *,
    df: pd.DataFrame | None = None,
) -> int:
    """已持续天数（开盘啦涨停原因家数，交易日回溯）：

    - 报表当日（首日相对本轮）：有上榜即可计入（允许 count<5）
    - 再往前每一天：须 count≥5 才继续；若某日 0<count<5，该日算本轮起点（首日）后停止
    - 某日 count=0 / 无该板块：停止
    """
    if not sector_name:
        return 0
    end = as_of.to_pydatetime() if hasattr(as_of, "to_pydatetime") else as_of
    if not isinstance(end, datetime):
        end = datetime.combine(end, datetime.min.time())

    trade_days: list[datetime] = []
    # 优先独立交易日日历（不依赖大盘表）
    try:
        from trading_calendar import trading_days_ending

        for d in reversed(trading_days_ending(end.date(), 40, refresh=False)):
            trade_days.append(datetime(d.year, d.month, d.day))
    except Exception:
        trade_days = []
    if not trade_days and df is not None and len(df) > 0 and "date" in df.columns:
        for ts in df["date"]:
            d = parse_date(ts)
            if pd.isna(d):
                continue
            if hasattr(d, "to_pydatetime"):
                d = d.to_pydatetime()
            if not isinstance(d, datetime):
                continue
            if d.date() <= end.date():
                trade_days.append(d)
        trade_days.sort(reverse=True)
    elif not trade_days:
        trade_days = [d for d, _ in _news_days_chronological(raw or {}) if d.date() <= end.date()]
        trade_days.sort(reverse=True)

    if not trade_days:
        return 0

    # 开盘啦历史缓存（按交易日补齐）
    kpl_hist: dict = {}
    try:
        from fetch_kpl_sectors import ensure_history_day, load_history

        kpl_hist = load_history()
        for d in trade_days[:12]:
            key = d.strftime("%Y-%m-%d")
            try:
                ensure_history_day(key, kpl_hist, force=False)
            except Exception:
                break
        kpl_hist = load_history()
    except Exception:
        kpl_hist = {}

    streak = 0
    for i, d in enumerate(trade_days):
        key = d.strftime("%Y-%m-%d")
        day_payload = (raw or {}).get(key) if raw else None
        kpl_counts = kpl_hist.get(key) if isinstance(kpl_hist.get(key), dict) else None
        count = _sector_count_on_day(sector_name, key, day_payload, kpl_counts)
        if count <= 0:
            break
        if i == 0:
            streak = 1
            continue
        if count >= 5:
            streak += 1
            continue
        # 往前的首日：允许 <5，计入后结束
        streak += 1
        break
    return streak


def enrich_sector_streaks(
    sectors: list,
    as_of: datetime,
    raw: dict,
    *,
    df: pd.DataFrame | None = None,
) -> list:
    for s in sectors:
        s["streak_days"] = sector_hot_streak(s.get("name", ""), as_of, raw, df=df)
    return sectors


def load_market_news(
    as_of: datetime,
    *,
    env_weak: bool = False,
    fund_block: dict | None = None,
) -> dict:
    """读取消息面并精选盘后公告。涨停板块按核心题材并集展示。"""
    key = as_of.strftime("%Y-%m-%d")
    empty = {
        "top_sectors": [],
        "post_close": [],
        "curate_stats": {},
        "has_data": False,
        "hint": f"请在 market_news.json 中补充 {key}（top_sectors + post_close_pool；codes/stocks 含创业板/科创板，剔除ST）",
    }
    if not NEWS_FILE.exists():
        empty["hint"] = "尚未创建 market_news.json，可在项目目录新建并填写当日消息"
        return empty
    try:
        raw = json.loads(NEWS_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        empty["hint"] = "market_news.json 格式有误，请检查 JSON 语法"
        return empty
    day = raw.get(key)
    if not day:
        return empty
    sectors = build_display_sectors(
        as_of, day.get("top_sectors") or [], fund_block=fund_block
    )
    pool = day.get("post_close_pool") or day.get("post_close") or []
    curated, stats = curate_post_close(pool, sectors, env_weak, as_of)
    return {
        "top_sectors": sectors,
        "post_close": curated,
        "curate_stats": stats,
        "direction_analysis": day.get("direction_analysis"),
        "has_data": True,
        "hint": "",
    }


# 种子事件库（含人工撰写的 brief；抓取结果会与之合并）
# 只保留仍可能落入「报表日+未来2周」的 seed；已结束节点靠日期过滤剔除，不必长期堆在 seed 里。
SEED_EVENT_CATALOG: list[dict] = [
    # 过期节点勿再写入；强主题窗口与需提前展示的产业链级 IPO 在此维护
    # venue=地点（页面单独一行「于…举行」）；brief=概述（不含地址）
    {
        "month": 11,
        "day": 10,
        "dot": "半",
        "label": "11/10–12",
        "title": "中国（上海）半导体产业与应用博览会（IC EXPO）",
        "short": "上海IC EXPO",
        "venue": "上海新国际博览中心",
        "brief": (
            "对接半导体产业与终端应用，"
            "议题覆盖设计、制造、材料设备及下游应用合作。"
        ),
        "hot": False,  # 例行峰会/展会：蓝点；有硬催化再改 True
        "importance": 3,  # <4 以免自动红；硬节点再升到 4
        "source": "seed",
        "span_end": (11, 12),
    },
    {
        "month": 11,
        "day": 11,
        "dot": "机",
        "label": "11/11",
        "title": "2026扬州具身智能产业发展大会",
        "short": "扬州具身智能大会",
        "venue": "江苏扬州",
        "brief": (
            "大会围绕具身智能产业发展与场景落地展开交流，"
            "对接本体、零部件与行业应用合作议题。"
        ),
        "hot": False,
        "importance": 3,
        "source": "seed",
    },
    {
        "month": 11,
        "day": 12,
        "dot": "半",
        "label": "11/12–14",
        "title": "第二十三届中国国际半导体博览会（IC China）",
        "short": "IC China",
        "venue": "北京国家会议中心一期",
        "brief": (
            "以全景链条展示、终端应用赋能与龙头带动为主线；"
            "覆盖材料、设备、设计、制造、封测，以及人工智能、汽车、机器人等应用场景。"
        ),
        "hot": False,  # 例行峰会/展会：蓝点；有硬催化再改 True
        "importance": 3,  # <4 以免自动红；硬节点再升到 4
        "source": "seed",
        "span_end": (11, 14),
    },
    {
        "month": 11,
        "day": 12,
        "dot": "机",
        "label": "11/12–13",
        "title": "亚洲人形机器人创新周（Humanoid Asia 2026）",
        "short": "亚洲人形机器人周",
        "venue": "上海",
        "brief": (
            "设置人形机器人芯片与通信、材料等平行会议，"
            "议题覆盖量产拐点、多协议通信瓶颈、轻量化材料与安全合规。"
        ),
        "hot": False,
        "importance": 3,
        "source": "seed",
        "span_end": (11, 13),
    },
    {
        "month": 11,
        "day": 12,
        "dot": "算",
        "label": "11/12",
        "title": "超聚变创业板首次公开发行上会审议",
        "short": "超聚变IPO上会",
        "venue": "",
        "brief": (
            "深交所上市审委会审议超聚变创业板首发；"
            "公司主业为服务器与算力基础设施，属算力供给关键节点。"
        ),
        "hot": True,  # 产业链级 IPO：红点
        "importance": 4,
        "source": "seed",
    },
    {
        "month": 11,
        "day": 12,
        "dot": "百",
        "label": "11/12",
        "title": "百度世界2026",
        "short": "百度世界",
        "venue": "北京国家会议中心二期",
        "brief": (
            "主题为「下一幕，智能组织」，发布全栈人工智能新品，"
            "并围绕智能体、具身智能与人工智能赋能科学等开设分论坛与公开课。"
        ),
        "hot": False,  # 例行峰会/展会：蓝点；有硬催化再改 True
        "importance": 3,  # <4 以免自动红；硬节点再升到 4
        "source": "seed",
    },
    {
        "month": 11,
        "day": 13,
        "dot": "系",
        "label": "11/13–14",
        "title": "Agentic Infra操作系统大会暨openEuler Summit 2026",
        "short": "欧拉操作系统峰会",
        "venue": "北京中关村国际创新中心",
        "brief": (
            "发布欧拉超节点操作系统相关成果，"
            "讨论智能体基础设施、异构算力与人工智能操作系统协同生态。"
        ),
        "hot": False,
        "importance": 3,
        "source": "seed",
        "span_end": (11, 14),
    },
    {
        "month": 11,
        "day": 15,
        "dot": "光",
        "label": "11/15",
        "title": "工信部光伏制造行业规范条件（2026年本）征求意见截止",
        "short": "光伏规范征求意见截止",
        "venue": "",
        "brief": (
            "工信部就《光伏制造行业规范条件（2026年本）》及公告管理办法征求意见，11月15日截止；"
            "草案抬高n型电池与组件效率、能耗等门槛，引导产能出清。"
        ),
        "hot": True,  # 政策落地窗口：红点
        "importance": 4,
        "source": "seed",
    },
    {
        "month": 11,
        "day": 16,
        "dot": "机",
        "label": "11/16",
        "title": "华为云CloudRobo具身世界模型线上发布会",
        "short": "华为云CloudRobo发布会",
        "venue": "线上",
        "brief": (
            "华为云发布昇腾原生具身世界模型CloudRobo WM1.2，"
            "议题覆盖具身智能从实验室走向规模化落地及生态伙伴对接。"
        ),
        "hot": False,
        "importance": 3,
        "source": "seed",
    },
    {
        "month": 11,
        "day": 17,
        "dot": "光",
        "label": "11/17–20",
        "title": "第九届中国国际光伏与储能产业大会",        "short": "光储大会",
        "venue": "四川成都",
        "brief": (
            "大会侧重光伏与储能融合、产业链协同；"
            "近期硅料排产收缩、逆变器提价与规范条件征求意见窗口并行。"
        ),
        "hot": False,  # 例行峰会/展会：蓝点；有硬催化再改 True
        "importance": 3,  # <4 以免自动红；硬节点再升到 4
        "source": "seed",
        "span_end": (11, 20),
    },
    {
        "month": 11,
        "day": 17,
        "dot": "峰",
        "label": "11/17–18",
        "title": "亚太经合组织工商领导人峰会",
        "short": "APEC工商峰会",
        "venue": "广东深圳",
        "brief": (
            "由中国国际贸易促进委员会主办，汇聚亚太工商界代表，"
            "议题涉及贸易投资、供应链与科技创新等。"
        ),
        "hot": False,  # 例行峰会：蓝点
        "importance": 3,
        "source": "seed",
        "span_end": (11, 18),
    },
    {
        "month": 11,
        "day": 18,
        "dot": "峰",
        "label": "11/18–19",
        "title": "亚太经合组织第三十三次领导人非正式会议",
        "short": "APEC领导人会议",
        "venue": "广东深圳",
        "brief": (
            "会议主题为「建设亚太共同体，促进共同繁荣」，"
            "将发布领导人声明并形成经贸合作成果。"
        ),
        "hot": False,  # 例行峰会：蓝点；有硬产业映射再改 True
        "importance": 3,
        "source": "seed",
        "span_end": (11, 19),
    },
    {
        "month": 11,
        "day": 18,
        "dot": "网",
        "label": "11/18–20",
        "title": "2026中国5G+工业互联网大会",
        "short": "5G+工业互联网大会",
        "venue": "湖北武汉",
        "brief": (
            "围绕5G与工业互联网融合应用展开交流，"
            "议题覆盖标识解析、工业算力与行业数字化改造案例。"
        ),
        "hot": False,
        "importance": 3,
        "source": "seed",
        "span_end": (11, 20),
    },
    {
        "month": 11,
        "day": 19,
        "dot": "智",
        "label": "11/19–21",
        "title": "2026世界智能制造大会",
        "short": "世界智能制造大会",
        "venue": "南京国际博览会议中心",
        "brief": (
            "设置主题大会与多场专题、产业生态活动，"
            "配套展览汇聚智能制造装备、工业软件与系统集成等方向。"
        ),
        "hot": False,
        "importance": 3,
        "source": "seed",
        "span_end": (11, 21),
    },
    {
        "month": 11,
        "day": 19,
        "dot": "算",
        "label": "11/19–21",
        "title": "2026世界计算大会",
        "short": "世界计算大会",
        "venue": "湖南长沙国际会议中心",
        "brief": (
            "主题为「计算万物 湘约未来——打造智能经济新形态」，"
            "设置主题活动与算力、智能经济等分论坛。"
        ),
        "hot": False,
        "importance": 3,
        "source": "seed",
        "span_end": (11, 21),
    },
    {
        "month": 11,
        "day": 19,
        "dot": "脑",
        "label": "11/19–22",
        "title": "2026脑机接口大会",
        "short": "脑机接口大会",
        "venue": "北京",
        "brief": (
            "主题为「脑智芯联 机遇昌平」，"
            "讨论脑机接口标准、核心器件与临床及场景应用进展。"
        ),
        "hot": False,
        "importance": 3,
        "source": "seed",
        "span_end": (11, 22),
    },
    {
        "month": 11,
        "day": 23,
        "dot": "机",
        "label": "11/23–24",
        "title": "香港国际具身智能领袖峰会",
        "short": "香港具身智能峰会",
        "venue": "香港会议展览中心",
        "brief": (
            "汇聚具身智能头部企业与场景方，"
            "议题覆盖出海合规、渠道建设与场景试点对接。"
        ),
        "hot": False,
        "importance": 3,
        "source": "seed",
        "span_end": (11, 24),
    },
    {
        "month": 11,
        "day": 20,
        "dot": "智",
        "label": "11/20–22",
        "title": "虹桥国际科技周",
        "short": "虹桥科技周",
        "venue": "国家会展中心（上海）",
        "brief": (
            "以「全球科技愿景，落地中国势能」为主题，"
            "设置人工智能、智能基础设施、具身智能与创业生态等舞台，"
            "对接技术展示、会议交流与商贸配对。"
        ),
        "hot": False,
        "importance": 3,
        "source": "seed",
        "span_end": (11, 22),
    },
    {
        "month": 11,
        "day": 24,
        "dot": "通",
        "label": "11/24–25",
        "title": "2026年6G发展大会",
        "short": "6G发展大会",
        "venue": "上海市松江区",
        "brief": (
            "主题为「智启星程，携手全球协同创新」，"
            "聚焦6G全球统一标准制定与产业生态建设，"
            "将发布6G发展理念倡议并分享第二阶段技术试验阶段性成果。"
        ),
        "hot": False,
        "importance": 3,
        "source": "seed",
        "span_end": (11, 25),
    },
    {
        "month": 11,
        "day": 26,
        "dot": "机",
        "label": "11/26–28",
        "title": "高交会亚洲机器人产业链展",
        "short": "高交会机器人展",
        "venue": "深圳国际会展中心（宝安）",
        "brief": (
            "聚焦人形机器人、核心零部件国产化与产业对接，"
            "同期配套人工智能与具身智能相关论坛。"
        ),
        "hot": False,
        "importance": 3,
        "source": "seed",
        "span_end": (11, 28),
    },
    {
        "month": 12,
        "day": 1,
        "dot": "智",
        "label": "12/1–3",
        "title": "2026（第二届）“人工智能+”产业生态大会",
        "short": "人工智能+产业生态大会",
        "venue": "北京中关村展示中心会议中心",
        "brief": (
            "以「务实推动智能经济发展」为主题，"
            "设置开幕大会与算力协同、行业应用、生态治理等专题论坛，"
            "并发布「人工智能+」应用案例征集相关成果。"
        ),
        "hot": False,
        "importance": 3,
        "source": "seed",
        "span_end": (12, 3),
    },
]

# 事件库：板块级炒作节点（会议/政策/财报/产业链级IPO）；普通单股解禁/无链条 IPO 排除
EVENT_STRONG_THEME_KW = (
    "WAIC", "世界人工智能", "人工智能大会",
    "具身", "人形机器人", "机器人+", "智能机器人", "机器人产业",
    "世界机器人大会", "机器人大会", "宇树",
    "CPIC", "创新药", "细胞与基因", "CGT", "医药创新",
    "中报", "业绩预告", "预告截止", "业绩快报", "财报",
    "政治局", "国务院常务", "证监会", "工信部", "药监局", "发改委",
    "低空经济", "半导体", "自主可控", "国产替代", "制裁", "突发",
    "长鑫", "闪存", "DRAM", "NAND", "DeepSeek",
)
EVENT_POLICY_KW = (
    "政策", "意见", "方案", "规划", "试点", "通知", "征求", "条例", "办法",
)
# 区域车展、厂商峰会、通用装备展等——历年难独立带起 A 股板块炒作
EVENT_WEAK_EXPO_KW = (
    "国际汽车博览会", "汽车博览会", "国际车展",
    "光合组织", "Salesforce",
    "智能计算应用大会", "智能装备博览会", "APIE", "亚太国际智能装备",
    "中国互联网大会",
)
EVENT_SUPPLY_KW = (
    "限售股解禁", "基石限售", "首批IPO", "IPO基石", "港股上市", "港股IPO",
    "预计7月", "预计8月", "基石投资者", "限售股", "上市仪式",
)
EVENT_EXCLUDE_KW = (
    "M0货币", "M1货币", "M2货币", "M2", "新增人民币贷款", "新增信贷", "社融",
    "贸易帐", "进口同比", "出口同比", "外汇储备", "顺差", "逆差",
    "逆回购", "买断式", "央行将开展", "央行开展", "央行公布",
    "1至6月", "1至5月", "1-6月", "1-5月",
    "数字经济论坛", "货币论坛", "固定收益", "将出席",
    "CPI", "PPI", "GDP", "PMI", "LPR",
)


def _event_has_strong_theme(title: str) -> bool:
    return any(k in title for k in EVENT_STRONG_THEME_KW)


def _event_is_waic_prep_noise(title: str) -> bool:
    """WAIC 会前吹风/筹备/亮相预告/闭幕日，不单列，说明并入 WAIC seed。"""
    if not any(k in title for k in ("世界人工智能", "WAIC", "人工智能大会")):
        return False
    if any(k in title for k in ("筹备", "预热", "吹风", "闭幕", "亮相", "即将")):
        return True
    return "发布会" in title and "介绍" in title


def _event_is_weak_expo(title: str) -> bool:
    """区域车展、厂商峰会、通用展会等弱催化。"""
    if any(k in title for k in EVENT_WEAK_EXPO_KW):
        return True
    if ("博览会" in title or "展会" in title) and not _event_has_strong_theme(title):
        return True
    if "年度峰会" in title and not _event_has_strong_theme(title):
        return True
    if ("大会" in title or "论坛" in title) and not _event_has_strong_theme(title):
        if not any(k in title for k in EVENT_POLICY_KW):
            return True
    return False


def _event_is_supply_only(title: str) -> bool:
    """单股供给冲击（解禁/普通IPO），难形成板块规模炒作。"""
    return any(k in title for k in EVENT_SUPPLY_KW)


def _event_is_chain_ipo(title: str) -> bool:
    """影响整条产业链的强主题 IPO/申购（如长鑫、宇树），须提前纳入时间轴。"""
    # 年会/峰会等「上市公司参会」不是 IPO 节点
    if any(k in title for k in ("年会", "大会", "峰会", "论坛", "展会", "博览会", "参会")):
        return False
    if "上市公司" in title and not any(k in title for k in ("IPO", "申购", "发行")):
        return False
    if not any(k in title for k in ("IPO", "申购", "上市", "发行")):
        return False
    return _event_has_strong_theme(title)


def _event_is_catalyst(title: str, ev: dict | None = None) -> bool:
    """是否属于可炒作节点（强主题会议/政策/财报窗口/产业链级IPO），排除 routine 宏观、普通单股解禁、弱展会。"""
    if ev and ev.get("source") == "seed":
        return True
    if not title:
        return False
    if _event_is_chain_ipo(title):
        return True
    if _event_is_supply_only(title):
        return False
    if any(k in title for k in EVENT_EXCLUDE_KW):
        return False
    if _event_is_weak_expo(title):
        return False
    if _event_is_waic_prep_noise(title):
        return False
    if _event_has_strong_theme(title):
        return True
    if any(k in title for k in EVENT_POLICY_KW):
        return True
    return False


def _http_json(url: str, params: dict | None = None, timeout: int = 15) -> dict:
    """GET JSON；默认不走系统代理（避免 Cursor/IDE 注入的本地代理对 HTTPS CONNECT 返回 403）。"""
    qs = urllib.parse.urlencode(params or {})
    full = f"{url}?{qs}" if qs else url
    req = urllib.request.Request(
        full,
        headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
            "Accept": "application/json",
        },
    )
    ctx = ssl.create_default_context()
    use_proxy = os.environ.get("REPORT_HTTP_USE_PROXY", "").lower() in ("1", "true", "yes")
    if use_proxy:
        opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
    else:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            urllib.request.HTTPSHandler(context=ctx),
        )
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _as_cn_dt(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=TZ_CN)
    return value.astimezone(TZ_CN)


def _event_end_dt(ev: dict, year: int) -> datetime:
    span = ev.get("span_end")
    if span:
        return datetime(year, int(span[0]), int(span[1]), tzinfo=TZ_CN)
    return datetime(year, ev["month"], ev["day"], tzinfo=TZ_CN)


def _parse_span_from_title(title: str, month: int, day: int) -> tuple[int, int] | None:
    m = re.search(
        rf"{month}月{day}日(?:至|到|-)(\d{{1,2}})月(\d{{1,2}})日",
        title,
    )
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.search(rf"{month}月{day}日(?:至|到|-)(\d{{1,2}})日", title)
    if m:
        return month, int(m.group(1))
    m = re.search(r"(\d{1,2})月(\d{1,2})日(?:至|到|-)(\d{1,2})月(\d{1,2})日", title)
    if m:
        return int(m.group(3)), int(m.group(4))
    return None


# 红点「重要」：日历 importance 达到该档（华尔街见闻 1–4；不绑具体会议名）
EVENT_HOT_MIN_IMPORTANCE = 4


def _event_is_hot(title: str, ev: dict | None = None) -> bool:
    """重要（红点）vs 一般（蓝点）。

    红点=更可能带来板块交易的强节点；蓝点=普通窗口提醒。
    命中任一即为红：
    1. seed / 上游显式 `hot=True`（人工：政策落地、业绩验证高峰、已确认硬催化映射的会议等）
    2. 日历 `importance >= EVENT_HOT_MIN_IMPORTANCE`（见闻评级，保留自动红）
    3. 产业链级 IPO/申购（`_event_is_chain_ipo`）

    例行峰会/展会/年会默认蓝：seed 写 `hot=False` 且 `importance<4`。
    不做：用 WAIC/吹风会/中报 等具体会议名硬编码标红。
    """
    if ev is not None and ev.get("hot") is True:
        return True
    if ev is not None:
        try:
            if int(ev.get("importance") or 0) >= EVENT_HOT_MIN_IMPORTANCE:
                return True
        except (TypeError, ValueError):
            pass
    if _event_is_chain_ipo(title or ""):
        return True
    return False


def _event_dot(title: str, day: int) -> str:
    if "WAIC" in title or "人工智能" in title:
        return "AI"
    if any(k in title for k in ("医药", "CPIC", "创新药")):
        return "药"
    if "机器人" in title or "具身" in title:
        return "机"
    if "LPR" in title:
        return "LPR"
    if "GDP" in title or "CPI" in title or "PPI" in title:
        return "数"
    if "预告" in title or "中报" in title:
        return str(day)
    return str(day)


def _strip_embedded_dates(text: str) -> str:
    """去掉标题/描述里已由日期列表达的日期串，避免重复。"""
    t = (text or "").strip()
    if not t:
        return t
    t = re.sub(r"\d{1,2}\s*月\s*\d{1,2}\s*日\s*[至到]\s*\d{1,2}\s*月\s*\d{1,2}\s*日", "", t)
    t = re.sub(r"\d{1,2}\s*月\s*\d{1,2}\s*日\s*[至到]\s*\d{1,2}\s*日", "", t)
    t = re.sub(r"\d{1,2}\s*月\s*\d{1,2}\s*日", "", t)
    t = re.sub(r"\d{1,2}/\d{1,2}(?:\s*[–\-]\s*\d{1,2}(?:/\d{1,2})?)?", "", t)
    t = re.sub(r"(?:将于|定于|于)\s*(?=公布|发布|举行|举办|实施|施行|截止)", "", t)
    t = re.sub(r"[，,]\s*[，,]+", "，", t)
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip("，, ：:。 \t")


def _event_short(title: str) -> str:
    """时间轴短文案：去日期、优先固定简称，避免与详情标题整段重复。"""
    t = _strip_embedded_dates(title or "")
    if "五年规划" in t and "香港" in (title or ""):
        return "港五年规划"
    for kw, short in (
        ("WAIC", "WAIC"),
        ("世界人工智能大会", "WAIC"),
        ("国务院政策例行吹风会", "吹风会"),
        ("医学人工智能大会", "医学AI大会"),
        ("MAIC", "医学AI大会"),
        ("恒生科技", "恒生科技"),
        ("住房公积金", "公积金条例"),
        ("中报", "预告"),
        ("业绩预告", "预告"),
        ("LPR", "LPR"),
        ("GDP", "GDP"),
        ("CPI", "CPI"),
        ("具身智能", "具身"),
        ("机器人", "机器人"),
        ("医药", "医药"),
    ):
        if kw in t:
            return short
    if len(t) <= 8:
        return t
    return t[:8] + "…"


def _brief_echoes_title(brief: str, title: str) -> bool:
    """描述是否只是标题复读（含仅差句号/日期）。"""
    b = _strip_embedded_dates((brief or "").strip().rstrip("。"))
    t = _strip_embedded_dates((title or "").strip().rstrip("。"))
    if not b or not t:
        return False
    if b == t or b in t:
        return True
    # 仅多了句末标点等极少量字符，仍算复读
    if t in b and len(b) <= len(t) + 2:
        return True
    return False


def _normalize_event_title(title: str) -> str:
    """标题只保留事件名：去日期、勿塞出席单位/主题长句。"""
    t = _strip_embedded_dates((title or "").strip().rstrip("。"))
    if not t:
        return (title or "").strip().rstrip("。")
    if "国务院政策例行吹风会" in t:
        return "国务院政策例行吹风会"
    if "医学人工智能大会" in t or "MAIC" in t.upper():
        return (
            "第二届医学人工智能大会（MAIC2nd 2026）"
            if "第二届" in t or "2nd" in t.lower() or "MAIC2nd" in t.replace(" ", "")
            else t.split("，")[0].strip()
        )
    if "五年规划" in t and "香港" in t:
        return "香港第一个五年规划公布"
    if "世界人工智能大会" in t or "WAIC" in t:
        return "世界人工智能大会（WAIC）"
    if "，" in t:
        head, _tail = t.split("，", 1)
        if any(k in head for k in ("大会", "展会", "博览会", "吹风会", "发布会", "峰会", "论坛")):
            return head.strip()
    # 「xxx将在上海举办」类尾巴去掉
    t = re.sub(r"将在.+?(举办|举行)$", "", t).strip("，, ")
    return t


def _is_meeting_event(title: str) -> bool:
    """大会/吹风会/论坛等会议类节点。"""
    return any(
        k in (title or "")
        for k in ("大会", "吹风会", "论坛", "峰会", "发布会", "座谈会", "工作会议", "常务会议", "例行新闻发布会")
    )


def _event_brief(title: str, raw_title: str | None = None) -> str:
    """事件描述：写主题/内容/出席方等事实；禁止复读标题或再写一遍日期。
    会议类必须写清本场具体议题（讲什么）。"""
    raw = (raw_title or title or "").strip().rstrip("。")
    name = _normalize_event_title(raw)

    if name == "国务院政策例行吹风会" or "国务院政策例行吹风会" in raw:
        attend = (
            "工业和信息化部会同中国人民银行、国务院国资委、市场监管总局、中国证监会有关负责人出席并答问。"
        )
        theme = "介绍加强中小企业回款难问题治理有关工作情况"
        if any(k in raw for k in ("回款", "账款", "中小企业")):
            theme = "介绍加强中小企业回款难问题治理有关工作情况"
        return f"{attend}{theme}。"

    if "医学人工智能大会" in raw or "MAIC" in raw.upper():
        return (
            "《中国卫生信息管理杂志》社主办，于重庆举行。"
            "围绕卫生健康领域人工智能应用落地、规范治理与产业协同，"
            "设置主论坛及临床诊疗、医院管理、伦理治理等平行专题，"
            "并开展国家级医学人工智能优秀案例展示。"
        )

    if "五年规划" in raw and "香港" in raw:
        return (
            "行政长官李家超于立法会公布《香港特别行政区经济和社会发展第一个五年规划（2026—2030）》，"
            "并随之发表《行政长官2026年施政报告》，"
            "勾勒未来五年经济、产业与民生发展蓝图，对接国家「十五五」规划。"
        )

    if "WAIC" in raw or "世界人工智能大会" in raw:
        return "上海世界人工智能大会窗口，产业新品、大模型应用与治理相关议程集中发布。"
    if "预告" in raw or "中报" in raw:
        return "财报或业绩预告验证节点，预增披露与截止日前后波动通常放大。"
    if _event_is_chain_ipo(raw) or "宇树" in raw or "长鑫" in raw:
        return "产业链级定价、申购或上市节点，上市前常分流场内流动性。"
    if "恒生科技" in raw:
        return "恒生科技指数扩容与指数编制规则征求意见结束，后续将公布正式方案与成分股调整。"
    if "住房公积金" in raw:
        return "《住房公积金管理条例》修订决定施行，涉及缴存、提取与使用等规则调整。"

    # 标题逗号后常为议题/说明；若只是日期或复读标题则不用
    if "，" in raw:
        tail = _strip_embedded_dates(raw.split("，", 1)[1].strip())
        if tail and not _brief_echoes_title(tail, name):
            return tail if tail.endswith("。") else f"{tail}。"
    if name and name != _strip_embedded_dates(raw):
        extra = _strip_embedded_dates(raw)
        # raw 去日期后若仍长于 name，取差额作说明
        if extra.startswith(name):
            extra = extra[len(name):].lstrip("，, ：:")
        elif name in extra:
            extra = extra.replace(name, "", 1).strip("，, ：:")
        if extra and not _brief_echoes_title(extra, name):
            return extra if extra.endswith("。") else f"{extra}。"

    if _is_meeting_event(raw) or _is_meeting_event(name):
        if "机器人" in raw or "具身" in raw:
            return "聚焦人形机器人与具身智能产业进展、应用落地及产业链协同相关议题。"
        if "人工智能" in raw or "大模型" in raw:
            return "聚焦人工智能产业应用、技术进展与治理规范等议题。"
        if "创新药" in raw or "医药" in raw or "细胞" in raw or "基因" in raw:
            return "聚焦创新药研发、临床进展与产业政策等议题。"
        if name:
            return f"围绕{name}相关议题展开交流，具体议程以主办方公布为准。"
        return "会议相关议题以主办方公布为准。"

    # 政策/节点类：补充动作含义，禁止「标题。」复读
    if "咨询截止" in name or "征求意见" in name or "截止" in name:
        return "意见征集结束，后续以正式规则或调整方案发布为准。"
    if "正式实施" in name or "施行" in name or "实施" in name:
        return "相关规定自该日起施行，执行细则与适用范围以正式文本为准。"
    if "公布" in name or "发布" in name:
        return "正式对外发布相关规划或文件，明确要点与产业安排。"
    return "暂无补充说明。"


def _wscn_relevant(item: dict) -> bool:
    title = item.get("title") or ""
    country = item.get("country") or ""
    if country not in ("中国", "中国香港"):
        return False
    imp = int(item.get("importance") or 0)
    return _event_is_catalyst(title, {"importance": imp, "source": "wscn"})


def _wscn_to_catalog(item: dict) -> dict | None:
    ts = item.get("public_date")
    if not ts:
        return None
    dt = datetime.fromtimestamp(int(ts), TZ_CN)
    raw_title = (item.get("title") or "").strip().rstrip("。")
    if not raw_title:
        return None
    title = _normalize_event_title(raw_title)
    month, day = dt.month, dt.day
    span = _parse_span_from_title(raw_title, month, day)
    imp = int(item.get("importance") or 0)
    hot = _event_is_hot(title, {"importance": imp})
    label = f"{month}/{day}"
    if span:
        label = f"{month}/{day}–{span[1]}" if span[0] == month else f"{span[0]}/{span[1]}"
    ev = {
        "month": month,
        "day": day,
        "dot": _event_dot(title, day),
        "label": label,
        "title": title,
        "short": _event_short(title),
        "brief": _event_brief(title, raw_title=raw_title),
        "hot": hot,
        "importance": imp,
        "source": "wscn",
        "fetched_at": datetime.now(TZ_CN).strftime("%Y-%m-%d"),
    }
    if span:
        ev["span_end"] = span
    return ev


def _events_match(a: dict, b: dict) -> bool:
    if a["month"] != b["month"] or a["day"] != b["day"]:
        return False
    ta, tb = a.get("title", ""), b.get("title", "")
    if ta in tb or tb in ta:
        return True
    keys = (
        "WAIC", "人工智能大会", "中报", "预告", "LPR", "GDP", "CPI",
        "具身", "机器人", "互联网大会", "宇树", "世界机器人大会", "吹风会",
    )
    for kw in keys:
        if kw in ta and kw in tb:
            return True
    return False


def _merge_event(base: dict, incoming: dict) -> dict:
    merged = dict(incoming)
    if base.get("source") == "seed" and base.get("brief"):
        merged["brief"] = base["brief"]
        if base.get("venue"):
            merged["venue"] = base["venue"]
        merged["title"] = base.get("title", merged["title"])
        merged["short"] = base.get("short", merged.get("short"))
        merged["dot"] = base.get("dot", merged.get("dot"))
        merged["label"] = base.get("label", merged.get("label"))
        merged["hot"] = base.get("hot", merged.get("hot"))
        if base.get("span_end"):
            merged["span_end"] = base["span_end"]
        merged["source"] = "seed"
    elif incoming.get("source") == "wscn" and base.get("brief") and len(base["brief"]) > len(incoming.get("brief", "")):
        merged["brief"] = base["brief"]
        if base.get("venue") and not merged.get("venue"):
            merged["venue"] = base["venue"]
    merged["importance"] = max(int(base.get("importance") or 0), int(incoming.get("importance") or 0))
    merged["hot"] = bool(base.get("hot") or incoming.get("hot"))
    return merged


def _split_event_venue_brief(n: dict) -> tuple[str, str]:
    """地点与概述拆开：优先 venue 字段；旧 brief「于…举行，…」可解析。"""
    venue = str(n.get("venue") or "").strip()
    brief = str(n.get("brief") or "").strip()
    if venue:
        return venue, brief
    m = re.match(r"^于(.+?)举行[，,；;。]\s*(.*)$", brief, flags=re.S)
    if m:
        return m.group(1).strip(), (m.group(2) or "").strip()
    m = re.match(r"^于(.+?)举行$", brief)
    if m:
        return m.group(1).strip(), ""
    return "", brief


def fetch_wscn_events(as_of: datetime, days: int = 14, retries: int = 3) -> list[dict]:
    """联网抓取未来日历。失败自动重试；全部失败则抛错——禁止静默沿用本地事件库。"""
    start = _as_cn_dt(as_of).replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=days, hours=23, minutes=59, seconds=59)
    params = {"start": int(start.timestamp()), "end": int(end.timestamp())}
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            data = _http_json(WSCN_CAL_URL, params)
            items = (data.get("data") or {}).get("items") or []
            out: list[dict] = []
            seen: set[str] = set()
            for item in items:
                if not _wscn_relevant(item):
                    continue
                ev = _wscn_to_catalog(item)
                if not ev:
                    continue
                key = f"{ev['month']:02d}-{ev['day']:02d}-{ev['title'][:16]}"
                if key in seen:
                    continue
                seen.add(key)
                out.append(ev)
            return out
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, OSError) as exc:
            last_exc = exc
            print(f"事件抓取失败({attempt}/{retries}): {exc}", file=sys.stderr)
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(
        f"事件日历抓取失败（已重试 {retries} 次），禁止沿用本地事件库，请检查网络后重新生成: {last_exc}"
    )


def save_event_catalog(catalog: list[dict]) -> None:
    """仅写出本次同步结果，不作下次输入源。"""
    payload = []
    for ev in catalog:
        payload.append({k: v for k, v in ev.items() if not str(k).startswith("_")})
    EVENT_CATALOG_FILE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _seed_covers_event(seed: dict, ev: dict) -> bool:
    """同日或落在 seed 跨度内的同主题事件，并入 seed，不单列。"""
    if seed.get("source") != "seed":
        return False
    sm, sd = seed["month"], seed["day"]
    em, ed = ev["month"], ev["day"]
    span = seed.get("span_end")
    if span:
        start = (sm, sd)
        end = (int(span[0]), int(span[1]))
        point = (em, ed)
        if not (start <= point <= end):
            return False
    elif sm != em or sd != ed:
        return False
    st, et = seed.get("title", ""), ev.get("title", "")
    keys = (
        "WAIC", "人工智能大会", "中报", "预告", "CPIC", "医药创新",
        "低空", "政治局", "具身", "机器人", "宇树", "世界机器人大会",
        "医学人工智能", "MAIC", "吹风会", "五年规划",
        "乌镇", "进博会", "百度世界", "光伏与储能",
    )
    if any(k in st and k in et for k in keys) or st in et or et in st:
        return True
    # 封测年会：标题用词可能是「封测」或「封装测试」
    if "半导体" in st and "半导体" in et and (
        ("封测" in st or "封装" in st) and ("封测" in et or "封装" in et)
    ):
        return True
    return False


def sync_event_catalog(as_of: datetime) -> tuple[list[dict], str]:
    """每次必须联网抓取：seed + 当日抓取；禁止读取/回退 event_catalog.json。"""
    as_of = _as_cn_dt(as_of).replace(tzinfo=None)
    year = as_of.year
    fetched = fetch_wscn_events(as_of)  # 失败会抛错并中断报表生成
    catalog: list[dict] = [dict(ev) for ev in SEED_EVENT_CATALOG]

    def _merge_into(catalog_list: list[dict], inc: dict) -> None:
        for i, cur in enumerate(catalog_list):
            if _events_match(cur, inc) or _seed_covers_event(cur, inc):
                catalog_list[i] = _merge_event(cur, inc)
                return
        catalog_list.append(inc)

    for inc in fetched:
        if _event_is_waic_prep_noise(inc.get("title", "")):
            for i, cur in enumerate(catalog):
                if _seed_covers_event(cur, inc) or (
                    cur.get("source") == "seed" and "WAIC" in cur.get("title", "")
                ):
                    catalog[i]["hot"] = bool(catalog[i].get("hot") or inc.get("hot"))
                    break
            continue
        _merge_into(catalog, inc)

    # 目录只保留「报表日及以后」仍有效的节点；已结束事件一律剔除
    cutoff = as_of.replace(hour=0, minute=0, second=0, microsecond=0)
    pruned: list[dict] = []
    for ev in catalog:
        if _event_end_dt(ev, year).replace(tzinfo=None) >= cutoff:
            pruned.append(ev)
    pruned.sort(key=lambda e: (e["month"], e["day"], e.get("title", "")))
    pruned = [ev for ev in pruned if _event_is_catalyst(ev.get("title", ""), ev)]
    save_event_catalog(pruned)
    # 副标改在 build_events_window 按「页面展示条数」写出；此处仅回传抓取结果供调试
    note = f"已联网 · 抓取过筛{len(fetched)}条"
    return pruned, note


def _pick_event_nodes(nodes: list[dict], as_of: datetime, limit: int = 10) -> list[dict]:
    """日期正序；优先保留 seed/hot，再按时间补齐至 limit。"""
    by_date = sorted(nodes, key=lambda ev: (ev["month"], ev["day"]))
    if len(by_date) <= limit:
        return by_date
    must = [n for n in by_date if n.get("hot") or n.get("source") == "seed"]
    must_ids = {id(n) for n in must}
    selected = list(must)
    for n in by_date:
        if len(selected) >= limit:
            break
        if id(n) not in must_ids:
            selected.append(n)
    return sorted(selected, key=lambda ev: (ev["month"], ev["day"]))


STANCE_SORT = {"优先": 0, "重点": 0, "可做": 1, "观察": 2, "回避": 3}


def _stance_tag(stance: str) -> str:
    if stance in ("优先", "重点", "可做"):
        return "ok"
    if stance == "观察":
        return "warn"
    return "bad"


def load_direction_analysis(block: dict | None) -> tuple[list[dict], str, str, str]:
    """读取 market_news.json 中的主观题材研判（非算法打分）。"""
    block = block or {}
    themes_out: list[dict] = []
    for t in block.get("themes") or []:
        stance = t.get("stance", "观察")
        themes_out.append({
            "name": t.get("name", ""),
            "stance": stance,
            "tag": t.get("tag") or _stance_tag(stance),
            "logic": t.get("logic", ""),
            "drivers": t.get("drivers") or [],
        })
    themes_out.sort(key=lambda t: STANCE_SORT.get(t["stance"], 9))
    return (
        themes_out,
        block.get("summary", ""),
        block.get("rhythm", ""),
        block.get("peak", ""),
    )


def build_events_window(as_of: datetime) -> tuple:
    if hasattr(as_of, "to_pydatetime"):
        as_of = as_of.to_pydatetime()
    if getattr(as_of, "tzinfo", None) is not None:
        as_of = as_of.replace(tzinfo=None)
    catalog, _fetch_note = sync_event_catalog(as_of)
    as_of_d = as_of.date() if hasattr(as_of, "date") else as_of
    end = as_of + timedelta(days=14)
    end_d = end.date() if hasattr(end, "date") else end
    label = f"{as_of.month}/{as_of.day}–{end.month}/{end.day}"
    nodes: list[dict] = []
    for ev in catalog:
        em, ed = int(ev["month"]), int(ev["day"])
        try:
            start = datetime(as_of.year, em, ed)
        except ValueError:
            continue
        span = ev.get("span_end")
        if span:
            try:
                ev_end = datetime(as_of.year, int(span[0]), int(span[1]))
            except ValueError:
                ev_end = start
        else:
            ev_end = start
        # 未来2周：事件区间须与 [报表日, +14天] 有交集；已结束的过去事件一律不进
        if ev_end.date() < as_of_d or start.date() > end_d:
            continue
        if not _event_is_catalyst(ev.get("title", ""), ev):
            continue
        nodes.append({
            "month": em,
            "day": ed,
            "dot": ev["dot"],
            "label": ev["label"],
            "title": ev["title"],
            "short": ev.get("short") or _event_short(ev.get("title", "")),
            "sub": ev.get("short", ev["title"]),
            "venue": ev.get("venue") or "",
            "brief": ev["brief"],
            "hot": ev.get("hot", False),
            "importance": ev.get("importance", 0),
            "source": ev.get("source", ""),
        })
    nodes = _pick_event_nodes(nodes, as_of)
    if not nodes:
        nodes = [{
            "dot": "—",
            "label": "暂无大节点",
            "title": "关注业绩披露",
            "sub": "关注业绩披露",
            "brief": "未来两周暂无预设大事件。",
            "hot": False,
        }]
    # 副标按页面实际展示条数（seed+抓取合并后），勿写抓取过筛条数以免误导
    sync_note = f"已联网 · 展示{len(nodes)}条"
    return label, nodes, sync_note


# 板块 → 2周方向表关键词（用于事件/评级匹配）
SECTOR_DIR_KEYS: dict[str, list[str]] = {
    "机器人": ["机器人", "WAIC", "具身", "宇树"],
    "通用设备": ["机器人", "WAIC", "机床"],
    "化学制品": ["化工", "预增", "出海"],
    "汽车零部件": ["汽车", "智能驾驶", "零部件"],
    "黄金": ["黄金", "避险"],
    "存储": ["存储", "AI硬件", "长鑫"],
    "通信": ["通信", "光通信", "PCB", "光模块", "CPO", "6G"],
    "医药": ["医药", "创新药", "CRO", "CDMO", "CXO", "CPIC"],
    "创新药": ["创新药", "CXO", "CPIC", "医药", "CRO"],
    "芯片": ["芯片", "半导体", "存储", "电子特气", "长鑫"],
    "算力": ["算力", "液冷", "AI", "服务器"],
    "并购重组": ["并购", "重组"],
    "券商": ["券商", "金融"],
}


def _find_sector_direction(sector_name: str, directions: list) -> tuple[str, str]:
    """返回 (dir_tag, dir_hint)。匹配题材研判中的主题。"""
    keys = SECTOR_DIR_KEYS.get(sector_name, [sector_name])
    for d in directions:
        if isinstance(d, dict):
            dname, tag, hint = d.get("name", ""), d.get("tag", "warn"), d.get("logic", "")
        else:
            dname, _rating, hint, tag = d[0], d[1], d[2], d[3]
        if sector_name in dname.split("/")[0] or dname.startswith(sector_name):
            return tag, hint[:48] if hint else ""
    for d in directions:
        if isinstance(d, dict):
            dname, tag, hint = d.get("name", ""), d.get("tag", "warn"), d.get("logic", "")
        else:
            dname, _rating, hint, tag = d[0], d[1], d[2], d[3]
        if any(k in dname for k in keys):
            return tag, hint[:48] if hint else ""
    return "warn", ""


def _sector_near_events(sector_name: str, as_of: datetime) -> list[str]:
    """未来 2 周内与板块相关的事件节点（优先读 event_catalog.json）。"""
    events: list[str] = []
    horizon = as_of + timedelta(days=14)
    keys = SECTOR_DIR_KEYS.get(sector_name, [sector_name])
    keys = list(dict.fromkeys([sector_name, *keys]))

    catalog_rows: list[dict] = []
    if EVENT_CATALOG_FILE.exists():
        try:
            catalog_rows = json.loads(EVENT_CATALOG_FILE.read_text(encoding="utf-8")) or []
        except json.JSONDecodeError:
            catalog_rows = []

    for row in catalog_rows:
        try:
            ev = datetime(as_of.year, int(row["month"]), int(row["day"]))
        except Exception:
            continue
        if not (as_of.date() < ev.date() <= horizon.date()):
            # 允许跨年简单兜底
            try:
                ev = datetime(as_of.year + 1, int(row["month"]), int(row["day"]))
            except Exception:
                continue
            if not (as_of.date() < ev.date() <= horizon.date()):
                continue
        blob = f"{row.get('title', '')}{row.get('short', '')}{row.get('brief', '')}"
        if not any(k and k in blob for k in keys):
            # 板块名本身命中 title/short
            if sector_name not in blob and not any(k in sector_name and k in blob for k in keys):
                continue
        label = row.get("short") or row.get("title") or ""
        label = str(label).strip()
        if not label:
            continue
        days = (ev.date() - as_of.date()).days
        events.append(f"{ev.month}/{ev.day} {label}（+{days}天）")
        if len(events) >= 2:
            break

    if sector_name == "黄金" and not events:
        events.append("无固定节点·看金价/避险")
    if sector_name in ("并购重组",) and not events:
        events.append("无统一产业节点·看个股公告")
    return events[:2]


# 事件优先级（涨停板块 pill）：只看事件性质 + 短期后续预期，不看盘面消化/涨停家数打分
# tag 仅作 class；色：P1红 / P2橙 / P3灰（见 .sector-priority-pill）
EVENT_PRIORITY_META = {
    "P1": (
        "ok",
        "事件优先级 P1",
        "行业供需已变，或国家级战略落地确定；后续仍有跟进预期。",
    ),
    "P2": (
        "warn",
        "事件优先级 P2",
        "单发事件；短期仍有落地、消息、会议或涨价空间等跟进预期。",
    ),
    "P3": (
        "weak",
        "事件优先级 P3",
        "单发事件；后续无更大预期。",
    ),
}


def _normalize_event_priority(raw) -> str:
    """把 JSON 字段规范为 P1/P2/P3；无法识别时返回空串。"""
    if raw is None:
        return ""
    s = str(raw).strip().upper().replace(" ", "")
    if s in EVENT_PRIORITY_META:
        return s
    # 兼容误写
    if s in ("1", "一级", "高"):
        return "P1"
    if s in ("2", "二级", "中"):
        return "P2"
    if s in ("3", "三级", "低"):
        return "P3"
    return ""


def _parse_sector_list_items(value) -> list[str]:
    """板块逻辑 / 后续事件：优先 list[str]；旧版整段字符串仍兼容。"""
    items: list[str] = []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    if isinstance(value, str) and value.strip():
        raw = value.strip()
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        numbered = []
        for ln in lines:
            m = re.match(r"^(\d+)[\.、\)]\s*(.+)$", ln)
            if m:
                numbered.append(m.group(2).strip())
            else:
                numbered = []
                break
        return numbered if numbered else [raw]
    return items


def _format_sector_list_html(value) -> str:
    """涨停板块「板块逻辑 / 后续事件」：1/2/3 分条展示。"""
    items = _parse_sector_list_items(value)
    if not items:
        return ""
    if len(items) == 1 and not isinstance(value, list):
        return items[0]
    parts = []
    for i, text in enumerate(items, 1):
        parts.append(
            f'<div class="sector-logic-item">'
            f'<div class="sector-logic-n" aria-hidden="true">{i}</div>'
            f'<div class="sector-logic-t">{text}</div>'
            f"</div>"
        )
    return f'<div class="sector-logic-list">{"".join(parts)}</div>'


def _format_sector_reason_html(reason) -> str:
    """兼容旧调用名 → 1/2/3 分条。"""
    return _format_sector_list_html(reason)


def enrich_sector_event_priority(
    sectors: list,
    *,
    as_of: datetime,
    directions: list,
) -> list[dict]:
    """为涨停板块补齐「后续事件」展示，并挂上事件优先级 P1/P2/P3。

    优先级须在 market_news.json 的 top_sectors[].event_priority 人工填写（按逻辑+后续事件判断）。
    缺省时回退 P3，避免旧持续性打分回潮。
    """
    if not sectors:
        return []

    enriched = []
    for s in sectors:
        name = s.get("name", "")
        manual = s.get("events")
        if isinstance(manual, list) and manual:
            events = [str(x).strip() for x in manual if str(x).strip()]
        elif isinstance(manual, str) and manual.strip():
            events = _parse_sector_list_items(manual)
        else:
            events = _sector_near_events(name, as_of)
        _dir_tag, dir_hint = _find_sector_direction(name, directions)
        events_near = events if events else ["暂无直接催化"]
        # 方向提示并入后续事件分条，避免模板里拼「｜」破坏 1/2/3 排版
        if dir_hint and dir_hint not in "；".join(events_near):
            events_near = list(events_near) + [dir_hint]

        priority = _normalize_event_priority(
            s.get("event_priority") or s.get("priority") or s.get("persist")
        )
        if priority not in EVENT_PRIORITY_META:
            priority = "P3"
        tag, label, default_note = EVENT_PRIORITY_META[priority]
        note = (s.get("priority_note") or s.get("persist_note") or "").strip() or default_note

        enriched.append({
            **s,
            "events_near": events_near,
            "dir_hint": "",
            "event_priority": priority,
            "event_priority_label": label,
            "persist": label,  # 兼容旧模板字段名
            "persist_tag": tag,
            "persist_note": note,
        })
    return enriched


def analyze_trading_modes(row: pd.Series, df: pd.DataFrame, emo: int, dim: dict = None) -> dict:
    """判断 5/10日线试单 & 新高加仓；模式得分/承接得分均为 0–100。"""
    md = row.get("主赚差", 0) or 0
    cd = row.get("创赚差", 0) or 0
    zj = int(row.get("主追高数") or 0)
    xg = row.get("新高", 0) or 0
    vm = volume_metrics(row, df)
    hist = hist_tail(df)
    zj_med = float(hist["主追高数"].median()) if len(hist) else zj
    main_close = (dim or {}).get("main_close") or chase_close_quality(row, df, "main")
    chuang_close = (dim or {}).get("chuang_close") or chase_close_quality(row, df, "chuang")

    recent5 = df.tail(5)
    prior5 = df.iloc[-10:-5] if len(df) >= 10 else recent5
    xg5 = recent5["新高"].mean() if len(recent5) else xg
    xg5p = prior5["新高"].mean() if len(prior5) else xg5
    xg_expanding = xg5 > xg5p * 1.1 and xg >= 60

    carry_reasons, trend_reasons = [], []

    # ── 承接得分：昨追赚钱效应 + 活跃度背离 + 今追冲高未回落 ──
    carry_100 = 0
    if md > 0.03:
        carry_100 += 32
        carry_reasons.append(f"主板昨追赚钱效应{fmt_pct(md)}，效应强")
    elif md > -0.05:
        carry_100 += 18
        carry_reasons.append(f"主板昨追赚钱效应{fmt_pct(md)}，效应一般")
    elif md > -0.08:
        carry_100 += 8
        carry_reasons.append(f"主板昨追赚钱效应{fmt_pct(md)}，效应偏弱")
    else:
        carry_reasons.append(f"主板昨追赚钱效应{fmt_pct(md)}，效应枯竭")

    carry_100 += max(0, min(12, int(12 + cd * 45)))
    if cd < -0.12:
        carry_reasons.append(f"创板昨追赚钱效应{fmt_pct(cd)}，20cm效应更差")

    if md < -0.05 and zj > zj_med:
        pen = min(14, int(6 + (zj / max(zj_med, 1) - 1) * 12))
        carry_100 -= pen
        carry_reasons.append(f"主追{zj}家仍高，背离赚钱效应")

    close_blend = main_close["score"] * 0.6 + chuang_close["score"] * 0.4
    carry_100 += int((close_blend - 50) / 50 * 12)
    mr, cr = main_close.get("ratio"), chuang_close.get("ratio")
    if mr is not None and mr <= 0.35:
        carry_100 -= 6
        carry_reasons.append(f"主板今追效应偏弱，冲高未回落{fmt_ratio(mr)}")
    elif mr is not None and mr >= 0.55:
        carry_reasons.append(f"主板今追效应尚可，冲高未回落{fmt_ratio(mr)}")
    if cr is not None and cr <= 0.35:
        carry_100 -= 4
        carry_reasons.append(f"创板今追效应偏弱，冲高未回落{fmt_ratio(cr)}")

    carry_100 += int(min(vm["ratio5"] / 1.05, 1) * 18)
    if vm["ratio5"] < 0.93:
        carry_reasons.append(f"成交额较前2日均缩量{(1 - vm['ratio5']):.0%}")
    if vm["shrink_streak"] >= 3:
        carry_reasons.append(f"连续{vm['shrink_streak']}日缩量，承接环境差")
    carry_100 += int(min(xg / 120, 1) * 15)
    if xg < 40:
        carry_reasons.append(f"新高{int(xg)}家，深度不足")
    carry_100 = clamp100(carry_100)

    # ── 模式得分 0–100：5/10日线+新高加仓结构是否成立 ──
    trend_100 = 0
    if xg_expanding:
        trend_100 += 30
        trend_reasons.append(f"新高扩张（5日均{int(xg5)}）")
    else:
        trend_100 += int(min(xg / 120, 1) * 12)
        if xg < 40:
            trend_reasons.append(f"新高仅{int(xg)}家")
    if md > 0.03:
        trend_100 += 25
        trend_reasons.append(f"主板昨追赚钱效应{fmt_pct(md)}，试单胜率高")
    elif md > -0.05:
        trend_100 += 15
    elif md > -0.08:
        trend_100 += 5
    if vm["ratio5"] >= 0.98:
        trend_100 += 12
    elif vm["ratio5"] >= 0.93:
        trend_100 += 6
    elif vm["ratio5"] < 0.93:
        trend_reasons.append("市场缩量，趋势难续航")
    if vm["shrink_streak"] >= 3:
        trend_100 -= 12
        trend_reasons.append(f"连续{vm['shrink_streak']}日缩量，危险信号")
    if emo >= 50:
        trend_100 += 15
    elif emo >= 35:
        trend_100 += 8
    if emo < 35 or md < -0.08:
        trend_100 -= 25
        trend_reasons.append("情绪弱或昨追赚钱效应偏弱")
    if xg < 40:
        trend_100 -= 20
    trend_100 = clamp100(trend_100)

    carry_ok = carry_100 >= 55
    TREND_TRY, TREND_FULL = 40, 60

    if trend_100 >= TREND_FULL and carry_ok:
        status, pill = "主用", "ok"
        pos = "试单1成，新高确认后加至2–3成"
        entry = "趋势确立后，回踩5日/10日线缩量试单"
        add = "个股/板块放量创新高且主板昨追赚钱效应≥0时加仓"
        stop = "破10日线或趋势结构坏则减/清"
        primary_label = "5/10日线试单 & 新高加仓"
        summary = "承接达标，可按策略试单并新高加仓。"
    elif trend_100 >= TREND_TRY:
        status, pill = "仅试单", "warn"
        pos = "≤1成试单，不加仓"
        entry = "仅最强主线龙头，回踩5日线小仓试"
        add = "新高暂不加仓，等新高家数回升"
        stop = "破5日线走"
        primary_label = "5/10日线试单（极小仓）"
        if carry_ok:
            summary = "可极小仓试单，暂不加仓。"
        else:
            summary = "承接一般，极小仓试单，不加仓。"
    else:
        status, pill = "空仓", "bad"
        pos = entry = add = stop = "不做"
        primary_label = "空仓观望"
        if not carry_ok:
            summary = "承接不足，空仓等待昨追赚钱效应修复、新高回升。"
        else:
            summary = "昨追效应与新高未达标，空仓等待修复后再试单。"
        trend_reasons = (trend_reasons + carry_reasons)[:4]

    return {
        "summary": summary,
        "primary_label": primary_label,
        "active": trend_100 >= TREND_TRY,
        "status": status,
        "pill": pill,
        "pos": pos,
        "entry": entry,
        "add": add,
        "stop": stop,
        "reasons": (trend_reasons + carry_reasons if status == "空仓" else trend_reasons)[:4] or ["暂无明确信号"],
        "carry_score": carry_100,
        "trend_score": trend_100,
        "carry_ok": carry_ok,
        "threshold_try": TREND_TRY,
        "threshold_full": TREND_FULL,
    }


def opening_advice(row: pd.Series, emo: int, df: pd.DataFrame, nxt: datetime, modes: dict) -> dict:
    vm = volume_metrics(row, df)
    vol_chg = vm["inc"] if pd.notna(vm["inc"]) else 0.0
    if vol_chg == 0 and len(df) >= 2 and pd.notna(row.get("成交额")) and pd.notna(df.iloc[-2].get("成交额")):
        vol_chg = row["成交额"] / df.iloc[-2]["成交额"] - 1
    emo3 = emo - emotion_index(df.iloc[-4]) if len(df) >= 4 else 0
    xg = row.get("新高", 0) or 0

    alerts = []
    if emo < 35:
        alerts.append(f"情绪{emo}分（弱）")
    if emo3 <= -20:
        alerts.append(f"3日急降{abs(emo3)}分")
    if xg < 40:
        alerts.append(f"新高{int(xg)}家（新高指标不足）")
    if vm["shrink_streak"] >= 3:
        alerts.append(f"连续{vm['shrink_streak']}日缩量（危险）")
    elif vol_chg < -0.05:
        alerts.append(f"成交额缩量{abs(vol_chg):.1%}")

    return {
        "modes": modes,
        "alerts": "｜".join(alerts) if alerts else "暂无极端信号",
        "nxt_label": f"{fmt_md(nxt)} 周{WEEKDAY[nxt.weekday()]}",
    }


def compute_six_dim(row: pd.Series, df: pd.DataFrame) -> dict:
    """计算环境分数：活跃度、昨追赚钱效应、今追冲高未回落等。"""
    hist = hist_tail(df)
    ha = hybrid_hist_score(hist["主追高数"], row.get("主追高数", 0))
    hca = hybrid_hist_score(hist["创活跃"], row.get("创活跃", 0))
    hm = hybrid_hist_score(hist["主赚差"], row.get("主赚差", 0))
    hcm = hybrid_hist_score(hist["创赚差"], row.get("创赚差", 0))
    main_act, chuang_act = ha["score"], hca["score"]
    main_money, chuang_money = hm["score"], hcm["score"]
    main_close = chase_close_quality(row, df, "main")
    chuang_close = chase_close_quality(row, df, "chuang")
    xg = safe_int(row.get("新高"))
    vm = volume_metrics(row, df)
    hd = hybrid_hist_score(hist["新高"], row.get("新高", 0))
    depth = hd["score"]
    depth_tag = score_badge(depth)[1]
    depth_note = hybrid_note(
        hd, f"当日新高{xg}家", f"均值{int(round(hd['mean']))}家"
    )
    recent5_xg = df.tail(5)["新高"].mean()
    prior5_xg = df.iloc[-10:-5]["新高"].mean() if len(df) >= 10 else recent5_xg
    if recent5_xg < prior5_xg * 0.7:
        depth_note += "；近5日新高收缩"
    elif recent5_xg > prior5_xg * 1.15:
        depth_note += "；近5日新高扩张"
    vol_score = vm["score"]
    vol_note = vm["note"]
    vol_tags = list(vm.get("tags") or [])
    # 「资金在场偏弱」只出现一次：有结构标签时写进说明；无标签时作为唯一标签
    if vol_score < 40:
        if vol_tags:
            if "资金在场偏弱" not in vol_note:
                vol_note += "，资金在场偏弱"
        else:
            vol_tags.append("资金在场偏弱")
    return {
        "vol_score": vol_score,
        "depth": depth,
        "main_act": main_act,
        "chuang_act": chuang_act,
        "main_money": main_money,
        "chuang_money": chuang_money,
        "main_act_note": hybrid_note(
            ha, f"当日主追{int(row.get('主追高数') or 0)}家", f"均值{int(round(ha['mean']))}家"
        ),
        "chuang_act_note": hybrid_note(
            hca, f"当日创活跃{int(row.get('创活跃') or 0)}", f"均值{int(round(hca['mean']))}"
        ),
        "main_money_note": hybrid_note(
            hm, f"赚差{fmt_pct(row.get('主赚差'))}", f"均值{fmt_pct(hm['mean'])}"
        ),
        "chuang_money_note": hybrid_note(
            hcm, f"赚差{fmt_pct(row.get('创赚差'))}", f"均值{fmt_pct(hcm['mean'])}"
        ),
        "main_close": main_close,
        "chuang_close": chuang_close,
        "vm": vm,
        "depth_tag": depth_tag,
        "depth_note": depth_note,
        "vol_note": vol_note,
        "vol_tags": vol_tags,
    }


def _parse_cal_sort_key(label: str) -> tuple[int, int]:
    m = re.search(r"(\d{1,2})[/月](\d{1,2})", label or "")
    if m:
        return int(m.group(1)), int(m.group(2))
    return 99, 99


def _parse_cal_end_key(label: str) -> tuple[int, int]:
    """取标签区间末日（如 7/22–24 → 7/24）；无区间则同起始日。用于「已过期」判断。"""
    s = (label or "").replace("–", "-").replace("—", "-").replace("至", "-")
    m = re.search(
        r"(\d{1,2})[/月](\d{1,2})\s*-\s*(?:(\d{1,2})[/月])?(\d{1,2})",
        s,
    )
    if m:
        sm, sd = int(m.group(1)), int(m.group(2))
        em = int(m.group(3)) if m.group(3) else sm
        ed = int(m.group(4))
        return em, ed
    return _parse_cal_sort_key(label)


def _resolve_event_date(month: int, day: int, as_of_d: date, year: int) -> date | None:
    """把月/日落到报表年（跨年则 +1）。"""
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    try:
        ev = date(year, month, day)
    except ValueError:
        return None
    if ev < as_of_d - timedelta(days=30):
        try:
            ev = date(year + 1, month, day)
        except ValueError:
            return None
    return ev


def _week_prefix_and_wd(ev: date, as_of_d: date) -> tuple[str, str]:
    """相对报表日：('本周','一') / ('下周','三') / ('下下周','五')。"""
    as_of_monday = as_of_d - timedelta(days=as_of_d.weekday())
    ev_monday = ev - timedelta(days=ev.weekday())
    week_delta = (ev_monday - as_of_monday).days // 7
    wd = WEEKDAY[ev.weekday()]
    if week_delta <= 0:
        prefix = "本周"
    elif week_delta == 1:
        prefix = "下周"
    else:
        prefix = "下下周"
    return prefix, wd


def _rel_week_label(label: str, as_of: datetime | None) -> str:
    """相对报表日周几。单日「本周二」；区间「本周一 至 周三」（跨周则「本周五 至 下周一」）。"""
    if as_of is None:
        return ""
    sm, sd = _parse_cal_sort_key(label)
    em, ed = _parse_cal_end_key(label)
    as_of_d = as_of.date() if hasattr(as_of, "date") else as_of
    year = as_of.year if hasattr(as_of, "year") else as_of_d.year
    start = _resolve_event_date(sm, sd, as_of_d, year)
    if start is None:
        return ""
    sp, sw = _week_prefix_and_wd(start, as_of_d)
    if (em, ed) == (sm, sd):
        return f"{sp}{sw}"
    end = _resolve_event_date(em, ed, as_of_d, year)
    if end is None or end < start:
        return f"{sp}{sw}"
    ep, ew = _week_prefix_and_wd(end, as_of_d)
    if sp == ep:
        return f"{sp}{sw} 至 周{ew}"
    return f"{sp}{sw} 至 {ep}{ew}"


def _peak_tags_for_label(label: str, peak: str) -> list[str]:
    """从 peak 文案为日历节点匹配标注（催化峰值 / 情绪高点）。"""
    if not peak or not label:
        return []
    tags: list[str] = []
    lbl = label.replace("–", "-").replace("—", "-")
    title_blob = lbl
    if ("催化" in peak or "轮动" in peak) and re.search(r"7[-/]1[4-8]", lbl):
        tags.append("催化峰值")
    if ("WAIC" in peak or "情绪高点" in peak) and (
        "17" in lbl or "18" in lbl or "19" in lbl or "20" in lbl
    ):
        tags.append("情绪高点")
    return tags


def _extra_milestones_from_rhythm(rhythm: str, as_of: datetime | None = None) -> list[dict]:
    """节奏补点已停用：不再因关键词硬编码历史节点（如长鑫7/27上市）回流到未来2周日历。"""
    return []



def _filter_summary_points(summary: str, rhythm: str) -> list[str]:
    """去掉与日历重复的 summary 要点。"""
    points = [s.strip() for s in re.split(r"[。！？]", summary or "") if s.strip()]
    out: list[str] = []
    for p in points:
        if p.count("→") >= 2:
            continue
        if "→" in p and rhythm:
            arrow_parts = [part.strip() for part in p.split("→")]
            if all(part in rhythm for part in arrow_parts if part):
                continue
        if p.startswith("未来2周日历") or p.startswith("未来两周日历"):
            continue
        out.append(p)
    return out


def _parse_summary_sections(summary: str, rhythm: str) -> tuple[str, str]:
    """拆成 (2周主线, 当日背景)。"""
    s = (summary or "").strip()
    for sep in ("当日背景：", "今日背景：", "当日背景:", "今日背景:"):
        if sep in s:
            left, right = s.split(sep, 1)
            outlook = left.strip().rstrip("。；;")
            today = right.strip().rstrip("。；;")
            for prefix in ("2周主线：", "未来2周主线：", "未来2周：", "未来两周："):
                if outlook.startswith(prefix):
                    outlook = outlook[len(prefix) :].strip()
            return outlook, today
    points = _filter_summary_points(s, rhythm)
    if len(points) >= 2 and any(
        k in points[-1] for k in ("普跌", "大涨", "当日", "今日", "不改变上述")
    ):
        return "。".join(points[:-1]), points[-1]
    if points:
        return "。".join(points), ""
    return s, ""


def _render_fwd_lead_html(peak: str, summary: str, rhythm: str) -> str:
    """研判摘要已删除，不再渲染（保留函数供旧调用兼容）。"""
    return ""


def _timeline_nodes_from_cal(cal_items: list[dict], peak: str) -> list[dict]:
    """按起始日合并节点；文案只用短名且去日期（日期只在 tlabel）。"""
    by_start: dict[tuple[int, int], list[dict]] = {}
    for n in cal_items:
        key = _parse_cal_sort_key(n.get("label", ""))
        by_start.setdefault(key, []).append(n)
    nodes: list[dict] = []
    for key in sorted(by_start.keys()):
        items = by_start[key]
        primary = sorted(
            items,
            key=lambda x: (
                not x.get("hot"),
                len(x.get("short") or x.get("sub") or x.get("title") or ""),
            ),
        )[0]
        shorts: list[str] = []
        for it in items:
            s = (
                it.get("short")
                or _event_short(it.get("title") or it.get("sub") or "")
            )
            s = _strip_embedded_dates(s)
            if s and s not in shorts:
                shorts.append(s)
        if not shorts:
            sub = ""
        elif len(shorts) == 1:
            sub = shorts[0]
        elif len(shorts) == 2:
            sub = f"{shorts[0]}·{shorts[1]}"
        else:
            sub = f"{shorts[0]}+{len(shorts) - 1}"
        # 时间轴日期只标起始日；跨度留给事件详情
        label = f"{key[0]}/{key[1]}"
        dots = [it.get("dot") for it in items if it.get("dot")]
        dot = primary.get("dot") or (dots[0] if dots else str(key[1]))
        hot = any(it.get("hot") for it in items) or bool(_peak_tags_for_label(label, peak))
        nodes.append({
            "label": label,
            "sub": sub,
            "dot": dot,
            "hot": hot,
        })
    return nodes


def _render_fwd_timeline_html(nodes: list[dict]) -> str:
    if not nodes:
        return ""
    cells = []
    for n in nodes:
        hot = " hot" if n.get("hot") else ""
        cells.append(
            f'<div class="fwd-tnode{hot}">'
            f'<div class="fwd-tdot{hot}">{n.get("dot", "·")}</div>'
            f'<div class="fwd-tlabel">{n.get("label", "")}</div>'
            f'<div class="fwd-tsub">{n.get("sub", "")}</div>'
            f"</div>"
        )
    return (
        '<div class="fwd-track-wrap">'
        '<div class="fwd-block-label">时间轴</div>'
        '<div class="fwd-track-scroll"><div class="fwd-track">'
        + "".join(cells)
        + "</div></div></div>"
    )


def _parse_sector_event_dates(
    text: str, as_of: datetime | None
) -> tuple[str, str, str] | None:
    """从板块后续事件文案解析日期标签。返回 (label, title, brief) 或 None（无明确日期则不进日历）。"""
    t = (text or "").strip()
    if not t:
        return None
    year = (as_of.year if as_of else datetime.now().year)
    # 11月17日至20日 / 11月15日
    m = re.search(
        r"(?P<m1>\d{1,2})月(?P<d1>\d{1,2})日"
        r"(?:至(?:(?P<m2>\d{1,2})月)?(?P<d2>\d{1,2})日)?",
        t,
    )
    if not m:
        return None
    m1, d1 = int(m.group("m1")), int(m.group("d1"))
    d2 = m.group("d2")
    m2 = m.group("m2")
    try:
        start = datetime(year, m1, d1)
    except ValueError:
        return None
    if d2:
        try:
            end = datetime(year, int(m2) if m2 else m1, int(d2))
        except ValueError:
            end = start
        # 同月写成 11/5–10，与 seed 标签对齐，便于归并去重
        if end.month == m1:
            label = f"{m1}/{d1}–{end.day}"
        else:
            label = f"{m1}/{d1}–{end.month}/{end.day}"
    else:
        label = f"{m1}/{d1}"
    # 去掉开头日期；剥掉「在…举行」地点套话；标题=事件名，brief=方向概述（禁止省略截断）
    rest = re.sub(
        r"^\d{1,2}月\d{1,2}日(?:至(?:\d{1,2}月)?\d{1,2}日)?[，,、：:]?",
        "",
        t,
    ).strip() or t
    rest = re.sub(
        r"在[\u4e00-\u9fffA-Za-z0-9·\s]{1,20}举行",
        "",
        rest,
    ).strip(" ，,：:；;")
    parts = re.split(r"[，,：:；;]", rest, maxsplit=1)
    title = (parts[0] or rest).strip()
    title = re.sub(r"举行$", "", title).strip() or title
    # 方向句：冒号/逗号后半段；无则用整句（已去地点）
    if len(parts) > 1 and parts[1].strip():
        brief = parts[1].strip()
        if not brief.endswith(("。", "！", "？")):
            brief += "。"
    else:
        brief = rest if rest.endswith(("。", "！", "？")) else (rest + "。" if rest else "")
    return label, title, brief


def _merge_sector_events_into_cal(
    cal_items: list[dict],
    sectors: list | None,
    as_of: datetime | None,
) -> list[dict]:
    """把涨停板块「后续事件」归并进未来2周日历，并打板块名标签。
    seed 已覆盖同一会议时只打标签，禁止再开一条截断标题行。
    """
    if not sectors:
        return cal_items
    items = [dict(x) for x in cal_items]
    sector_names = [str(s.get("name") or "").strip() for s in sectors if s.get("name")]

    def _attach(item: dict, name: str) -> None:
        cur = list(item.get("sectors") or [])
        if name and name not in cur:
            cur.append(name)
        item["sectors"] = cur[:2]  # 最多 2 个

    # 板块名 → 日历文案别名（标题未必写开盘啦全称）
    _ALIASES: dict[str, tuple[str, ...]] = {
        "机器人概念": ("机器人", "人形机器人", "具身智能", "进博会"),
        "AI应用": ("智能体", "短剧", "漫剧", "百度世界", "AI应用", "文心"),
        "芯片": ("芯片", "半导体", "集成电路", "晶圆", "IC China", "IC EXPO", "广州电子"),
        "光伏": ("光伏", "硅料", "储能产业大会", "规范条件"),
    }

    def _title_core(t: str) -> str:
        """去掉届次/年份等共性前缀，避免「第九届中国国际…」误并不同大会。"""
        s = (t or "").strip()
        s = re.sub(r"^第[一二三四五六七八九十百千\d]+届", "", s)
        s = re.sub(r"^20\d{2}", "", s)
        s = re.sub(r"^中国（[^）]+）", "", s)
        s = re.sub(r"^中国国际", "", s)
        return s.strip(" ·—-")

    def _titles_related(a: str, b: str) -> bool:
        a, b = (a or "").strip(), (b or "").strip()
        if not a or not b:
            return False
        if a == b:
            return True
        # 完整互含，且较短一方足够长（防「中国」「大会」误伤）
        short, long = (a, b) if len(a) <= len(b) else (b, a)
        if len(short) >= 8 and short in long:
            return True
        ca, cb = _title_core(a), _title_core(b)
        if ca and cb and ca == cb:
            return True
        if ca and cb:
            cs, cl = (ca, cb) if len(ca) <= len(cb) else (cb, ca)
            if len(cs) >= 6 and cs in cl:
                return True
        # 英文缩写节点（IC EXPO / IC China）
        for token in ("IC EXPO", "IC China", "WAIC"):
            if token in a and token in b:
                return True
        return False

    def _label_start_end(lab: str) -> tuple[tuple[int, int], tuple[int, int]] | None:
        sm, sd = _parse_cal_sort_key(lab)
        em, ed = _parse_cal_end_key(lab)
        if not (1 <= sm <= 12 and 1 <= sd <= 31 and 1 <= em <= 12 and 1 <= ed <= 31):
            return None
        return (sm, sd), (em, ed)

    def _dates_close(lab_a: str, lab_b: str, year: int) -> bool:
        """同起止，或区间重叠，或起日相差 ≤2 天（防 11/12 vs 11/13 百度世界这类）。"""
        ra, rb = _label_start_end(lab_a), _label_start_end(lab_b)
        if not ra or not rb:
            return lab_a == lab_b
        (as_, ae), (bs, be) = ra, rb
        try:
            a0 = datetime(year, as_[0], as_[1]).date()
            a1 = datetime(year, ae[0], ae[1]).date()
            b0 = datetime(year, bs[0], bs[1]).date()
            b1 = datetime(year, be[0], be[1]).date()
        except ValueError:
            return lab_a == lab_b
        if a0 == b0 and a1 == b1:
            return True
        if a0 <= b1 and b0 <= a1:
            return True
        return abs((a0 - b0).days) <= 2

    # 已有日历项：标题/概述命中板块名或别名 → 打标签
    for it in items:
        blob = f"{it.get('title') or ''} {it.get('brief') or ''} {it.get('note') or ''}"
        for name in sector_names:
            keys = _ALIASES.get(name, (name,))
            if name and any(k and k in blob for k in keys):
                _attach(it, name)

    # 板块 events 里带明确日期的 → 优先并入已有 seed，否则才新建
    seen = {f"{x.get('label', '')}|{x.get('title', '')}" for x in items}
    cutoff = as_of.date() if as_of is not None and hasattr(as_of, "date") else None
    end = (as_of + timedelta(days=14)).date() if as_of is not None else None
    year = as_of.year if as_of is not None else datetime.now().year
    for s in sectors:
        name = str(s.get("name") or "").strip()
        raw_ev = s.get("events") or s.get("events_near") or []
        if isinstance(raw_ev, str):
            raw_ev = _parse_sector_list_items(raw_ev)
        for line in raw_ev:
            line = str(line).strip()
            if not line or line == "暂无直接催化":
                continue
            parsed = _parse_sector_event_dates(line, as_of)
            if not parsed:
                continue
            label, title, brief = parsed
            # 窗口外跳过
            if cutoff and end:
                em, ed = _parse_cal_end_key(label)
                sm, sd = _parse_cal_sort_key(label)
                try:
                    ev_end = datetime(as_of.year, em, ed).date()
                    ev_start = datetime(as_of.year, sm, sd).date()
                except ValueError:
                    continue
                if ev_end < cutoff or ev_start > end:
                    continue
            key = f"{label}|{title}"
            merged = False
            alias_keys = _ALIASES.get(name, (name,))
            for it in items:
                it_title = it.get("title") or ""
                it_short = str(it.get("short") or "")
                it_blob = f"{it_title} {it_short} {it.get('brief') or ''} {it.get('note') or ''}"
                related = (
                    _titles_related(title, it_title)
                    or _titles_related(title, it_short)
                    or any(k and k in title and k in it_blob for k in alias_keys if len(k) >= 2)
                )
                if related and _dates_close(label, it.get("label") or "", year):
                    _attach(it, name)
                    # seed 已有概述则保留；仅空时用板块句
                    if brief and not (it.get("brief") or it.get("note")):
                        it["brief"] = brief
                    merged = True
                    break
            if merged:
                continue
            # 同名会议、日期接近失败时：仅当标题严格相关才并入（不再用短前缀误并）
            for it in items:
                if _titles_related(title, it.get("title") or "") or _titles_related(
                    title, str(it.get("short") or "")
                ):
                    _attach(it, name)
                    if brief and not (it.get("brief") or it.get("note")):
                        it["brief"] = brief
                    merged = True
                    break
            if merged:
                continue
            if key in seen:
                continue
            # 禁止把整段跟踪话术当标题
            if len(title) > 40 or "跟踪" in title or "观察" in title:
                title = re.split(r"[：:，,]", title, maxsplit=1)[0].strip()[:40]
            seen.add(key)
            items.append(
                {
                    "label": label,
                    "title": title,
                    "brief": brief,
                    "hot": False,
                    "source": "sector",
                    "sectors": [name] if name else [],
                }
            )
    # 末轮去重：严格同名会议只留一条（优先 seed）
    kept: list[dict] = []
    for it in items:
        dup = None
        for k in kept:
            if _titles_related(it.get("title") or "", k.get("title") or "") or (
                it.get("short")
                and _titles_related(str(it.get("short")), k.get("title") or "")
            ) or (
                k.get("short")
                and _titles_related(it.get("title") or "", str(k.get("short")))
            ):
                dup = k
                break
        if dup is None:
            kept.append(it)
            continue
        for sn in it.get("sectors") or []:
            _attach(dup, sn)
        if (it.get("brief") or it.get("note")) and not (
            dup.get("brief") or dup.get("note")
        ):
            dup["brief"] = it.get("brief") or it.get("note")
        if it.get("source") == "seed" and dup.get("source") != "seed":
            for fld in ("label", "title", "short", "venue", "brief", "note", "hot"):
                if it.get(fld) not in (None, ""):
                    dup[fld] = it.get(fld)
            dup["source"] = "seed"
    kept.sort(key=lambda x: _parse_cal_sort_key(x.get("label", "")))
    return kept


def render_fwd_section_html(
    event_nodes: list,
    peak: str,
    summary: str,
    rhythm: str,
    directions: list,
    as_of: datetime | None = None,
    sectors: list | None = None,
) -> tuple[str, str]:
    """未来2周模块：仅事件列表（已删除研判摘要、时间轴、题材方向卡片）。
    涨停板块后续事件归并至此，并展示板块名标签。
    """
    _ = summary  # 兼容旧入参；页面不再展示研判摘要

    # ── 融合日历（事件库 + 节奏补点；跳过已过期节点）──
    cal_items: list[dict] = []
    seen: set[str] = set()
    cutoff = None
    if as_of is not None:
        cutoff = as_of.date() if hasattr(as_of, "date") else as_of
    for n in event_nodes or []:
        if cutoff:
            # 跨日节点按区间末日判断过期，避免 CPIC/低空展等进行中会议被误删
            em, ed = _parse_cal_end_key(n.get("label", ""))
            if 1 <= em <= 12 and 1 <= ed <= 31:
                if datetime(as_of.year if as_of else 2026, em, ed).date() < cutoff:
                    continue
        key = f"{n.get('label', '')}|{n.get('title', '')}"
        if key in seen:
            continue
        seen.add(key)
        cal_items.append(n)
    for ex in _extra_milestones_from_rhythm(rhythm, as_of=as_of):
        if cutoff:
            em, ed = _parse_cal_end_key(ex.get("label", ""))
            if 1 <= em <= 12 and 1 <= ed <= 31:
                if datetime(as_of.year if as_of else 2026, em, ed).date() < cutoff:
                    continue
        key = f"{ex.get('label', '')}|{ex.get('title', '')}"
        if key in seen:
            continue
        seen.add(key)
        cal_items.append(ex)
    # directions 参数保留兼容（旧 JSON themes）；页面不再渲染题材方向卡片
    _ = directions
    cal_items = _merge_sector_events_into_cal(cal_items, sectors, as_of)
    cal_items.sort(key=lambda x: _parse_cal_sort_key(x.get("label", "")))

    cal_rows: list[str] = []
    for n in cal_items:
        label = n.get("label", "")
        title = n.get("title", n.get("short", ""))
        venue, note = _split_event_venue_brief(n)
        if not note and not venue:
            note = "暂无补充说明。"
        venue_html = (
            f'<p class="fwd-cal-venue">'
            f'<span class="fwd-cal-venue-ico" aria-hidden="true">'
            f'<svg viewBox="0 0 24 24" width="12" height="12" focusable="false">'
            f'<path fill="currentColor" d="M12 2C8.13 2 5 5.13 5 9c0 5.25 7 13 7 13s7-7.75 7-13c0-3.87-3.13-7-7-7zm0 9.5'
            f'A2.5 2.5 0 1 1 12 6a2.5 2.5 0 0 1 0 5.5z"/></svg></span>'
            f'{venue}</p>'
            if venue else ""
        )
        note_html = f'<p class="fwd-cal-note">{note}</p>' if note else ""
        tags = _peak_tags_for_label(label, peak)
        tag_html = "".join(f'<span class="fwd-cal-badge">{t}</span>' for t in tags)
        def _sector_tag_label(raw: str) -> str:
            """开盘啦名若以「概念」结尾，事件标签去掉「概念」（机器人概念→机器人）。"""
            s = str(raw or "").strip()
            if s.endswith("概念") and len(s) > 2:
                return s[:-2]
            return s

        sec_tags = [
            _sector_tag_label(x)
            for x in (n.get("sectors") or [])
            if str(x).strip()
        ][:2]
        # 去重（别名打标后可能撞）
        seen_tags: list[str] = []
        for x in sec_tags:
            if x and x not in seen_tags:
                seen_tags.append(x)
        sec_tags = seen_tags
        sec_html = (
            f'<div class="fwd-cal-sectors">'
            + "".join(f'<span class="fwd-cal-sector">{x}</span>' for x in sec_tags)
            + "</div>"
            if sec_tags
            else ""
        )
        hot = bool(
            n.get("hot")
            or _event_is_hot(title, n)
            or tags
        )
        wd = _rel_week_label(label, as_of)
        wd_html = f'<span class="fwd-cal-wd">{wd}</span>' if wd else ""
        mark_cls = " hot" if hot else ""
        # 板块标签放 brief（.fwd-cal-note）下方独立一行；日期行只留日期/周几
        cal_rows.append(
            f'<div class="fwd-cal-item{" hot" if hot else ""}">'
            f'<div class="fwd-cal-head">'
            f'<div class="fwd-cal-head-left">'
            f'<span class="fwd-cal-mark{mark_cls}" aria-hidden="true"></span>'
            f'<span class="fwd-cal-md">{label}</span>{wd_html}</div></div>'
            f'<div class="fwd-cal-body">'
            f'<div class="fwd-cal-top">'
            f'<span class="fwd-cal-title">{title}</span>'
            f'{tag_html}</div>'
            f'{venue_html}{note_html}{sec_html}'
            f"</div></div>"
        )
    cal_html = (
        f'<div class="fwd-cal-wrap">'
        f'<div class="fwd-cal">{"".join(cal_rows)}</div></div>'
        if cal_rows else ""
    )

    return cal_html, ""


def render_direction_overview_html(peak: str, summary: str, rhythm: str) -> str:
    """已并入 render_fwd_section_html，保留兼容。"""
    return ""


def render_html(ctx: dict) -> str:
    vol20 = ctx.get("vol20_bars") or []
    vol_tags = [t for t in (ctx.get("vol_tags") or []) if isinstance(t, dict) and str(t.get("text") or "").strip()]
    # 近30日：周期标签在最前，其后按固定顺序挂结构标签，同一行
    cycle_pill = _vol_cycle_tag_html(vol20, wrap=False)
    struct_pills = "".join(
        f'<span class="pill {t.get("cls") or "warn"}">{t["text"]}</span>' for t in vol_tags
    )
    vol30_pills = cycle_pill + struct_pills
    vol_tags_html = (
        f'<div class="chart-tags vol20-tags vol30-tags">{vol30_pills}</div>'
        if vol30_pills else ""
    )
    # 周期结论条属近30日成交金额（标签下）
    vol30_after = f"{vol_tags_html}{_vol_cycle_summary_html(vol20)}"
    vol30_html = _render_vol_bars_block(
        vol20,
        title="近30日成交金额",
        colored=True,
        after_html=vol30_after,
    )
    if not vol30_html and vol30_after:
        vol30_html = vol30_after
    # 表头：宏观·多空策略（图+周期结论条；2026-11-03 晚间曾拆独立模块，已放回表头）
    # 1 大盘·风险指针：指数趋势 → 近30日成交金额（标签+周期结论）
    # 2026-11-03 晚间：已删整模块「趋势强度」（含强趋势占比/结构占比/百日新高/脚注）
    # 2026-11-03：已删「10cm缩圈」；板块-资金认可度已删「题材缩圈」
    # 2026-10-29：已删「资金追高情绪」模块、追高活跃度图/标签/结论/表头 pill
    macro_bias_html = render_macro_bias_html(ctx.get("macro_bias") or {})
    index_outlook_html = render_index_outlook_html(ctx.get("index_downtrend") or {})
    vol20_html = f"{index_outlook_html}{vol30_html}"

    def post_close_html(items: list) -> str:
        if not items:
            return '<div class="news-empty">暂无盘后披露</div>'
        return (
            '<div class="post-list">'
            + "".join(
                f'''<div class="post-row {_announce_edge_tag(it)}">
      <div class="post-title">[{it.get("type", "公告")}] {it.get("title", "")}</div>
      <p class="post-summary">{it.get("content") or it.get("text") or it.get("summary") or ""}</p>
    </div>'''
                for it in items
            )
            + "</div>"
        )

    news = ctx["market_news"]
    sectors = news["top_sectors"] if SHOW_SECTOR_AND_FUND_MODULES else []
    if SHOW_SECTOR_AND_FUND_MODULES and sectors:
        def _sector_card_html(i: int, s: dict) -> str:
            cnt = int(s.get("count") or 0)
            # 当日涨停 <5：不写涨停数量、已持续天数标签
            if cnt >= 5:
                streak = int(s.get("streak_days") or 0)
                stats = (
                    f'<span class="sector-stat hot">{cnt} 涨停</span>'
                    f'<span class="sector-stat{" hot" if streak >= 3 else ""}">'
                    f"已持续 {streak} 天</span>"
                )
            else:
                stats = ""
            # 模块标题已是「涨停板块逻辑」，卡内不再重复「板块逻辑」小标题
            body = (
                f'<div class="sector-text">{_format_sector_reason_html(s.get("reason"))}</div>'
                if s.get("reason")
                else '<div class="sector-text sector-muted">—</div>'
            )
            return f'''<div class="sector-row">
      <div class="sector-head">
        <div class="sector-head-left">
          <span class="sector-rank">{i}</span>
          <span class="sector-name">{s.get("name", "")}</span>
          {stats}
        </div>
        <div class="sector-forecast-corner">
          <span class="pill {s.get("persist_tag", "warn")} sector-priority-pill">{s.get("event_priority_label") or s.get("persist") or "—"}</span>
        </div>
      </div>
      <div class="sector-body">{body}</div>
    </div>'''

        sector_block = (
            f'<div class="sector-list">'
            f'{"".join(_sector_card_html(i, s) for i, s in enumerate(sectors, 1))}'
            f"</div>"
        )
    elif SHOW_SECTOR_AND_FUND_MODULES:
        sector_block = '<div class="news-empty">暂无板块数据，请在 market_news.json 填写 top_sectors</div>'
    else:
        sector_block = ""
    post_summary = news.get("post_summary", "") if SHOW_EVENT_AND_POST_MODULES else ""
    post_block = (
        post_close_html(news["post_close"]) if SHOW_EVENT_AND_POST_MODULES else ""
    )

    if SHOW_EVENT_AND_POST_MODULES:
        fwd_section_html, _ = render_fwd_section_html(
            ctx.get("event_nodes") or [],
            ctx.get("event_peak") or "",
            ctx.get("dir_summary") or "",
            ctx.get("rhythm") or "",
            ctx.get("directions") or [],
            ctx.get("as_of"),
            sectors=sectors,
        )
    else:
        fwd_section_html = ""

    fund_recognition_html = (
        render_fund_recognition_html(ctx.get("fund_recognition") or {})
        if SHOW_SECTOR_AND_FUND_MODULES
        else ""
    )

    if SHOW_SECTOR_AND_FUND_MODULES:
        _sector_hint = (
            f'<div class="news-empty" style="margin-top:10px">{news["hint"]}</div>'
            if not news["has_data"]
            else ""
        )
        _fund_sec = ""
        if fund_recognition_html:
            _fund_sec = f'''<div class="section" id="sec-fund">
    <div class="section-head">
      <div class="section-num">3</div>
      <div class="section-title">资金深度介入 · 板块跟踪</div>
      <div class="section-sub">{ctx.get('fund_range') or ctx['data_date']}</div>
    </div>
    {_module_sum_html("强势票占比高，也可能突然一下崩。——看核心票。", tone="tip")}
    {fund_recognition_html}
  </div>'''
        sectors_and_fund_html = f'''<!-- 2 涨停板块逻辑（2026-11-26 与资金模块互换：紧接大盘） -->
  <div class="section" id="sec-sectors">
    <div class="section-head">
      <div class="section-num">2</div>
      <div class="section-title">涨停板块逻辑</div>
    </div>
    {sector_block}
    {_sector_hint}
    <div class="module-summary">P1：供需已变且后续仍可能有利好跟进，或超大国家级战略落地型；P2：单发事件，单发，短期仍可能有落地/涨价/新闻会议跟进；P3：单发事件，后续没有更大预期。</div>
  </div>

  <!-- 3 资金深度介入 · 板块跟踪（2026-11-19 标题改定；2026-11-26 与涨停互换为第3段；无符合条件柱图时整模块不显示） -->
  {_fund_sec}'''
    else:
        sectors_and_fund_html = (
            "<!-- 模块2/3 暂关（SHOW_SECTOR_AND_FUND_MODULES=False） -->"
        )

    if SHOW_EVENT_AND_POST_MODULES:
        _post_sum = (
            f'<div class="module-summary">{post_summary}</div>' if post_summary else ""
        )
        event_and_post_html = f'''<!-- 4 未来2周 · 事件与方向 -->
  <div class="section" id="sec-event">
    <div class="section-head">
      <div class="section-num">4</div>
      <div class="section-title">未来2周 · 事件与方向</div>
      <div class="section-sub event-meta">
        <span class="event-window">{ctx['event_window']}</span>
        <span class="event-sync-note">{ctx['event_sync']}</span>
      </div>
    </div>
    {fwd_section_html}
  </div>

  <!-- 5 政策与公告（置末；政策在前、公告/预告在后） -->
  <div class="section" id="sec-post">
    <div class="section-head">
      <div class="section-num">5</div>
      <div class="section-title">政策与公告</div>
    </div>
    {post_block}
    {_post_sum}
  </div>'''
    else:
        event_and_post_html = (
            "<!-- 模块4/5 暂关（SHOW_EVENT_AND_POST_MODULES=False） -->"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
<meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate">
<meta http-equiv="Pragma" content="no-cache">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="default">
<meta name="apple-mobile-web-app-title" content="复">
<meta name="theme-color" content="#f5f5f7">
<title>复盘报告 · {ctx['title_date']}</title>
<style>
  :root {{
    --bg: #f5f5f7;
    --surface: #ffffff;
    --text: #1c1c1e;
    --sub: #636366;
    /* 模块正文（逻辑/事件概述/公告摘要）：深于 --sub，浅于标题 --text */
    --body: #4a4a4f;
    --muted: #8e8e93;
    --ok: #30d158;
    --ok-bg: #30d15812;
    --warn: #ff9f0a;
    --warn-bg: #ff9f0a12;
    --bad: #ff453a;
    --bad-bg: #ff453a12;
    --accent: #0a84ff;
    --accent-bg: #0a84ff0d;
    --bar-ok: #E53935;
    --bar-warn: #ff9f0a;
    --bar-bad: #34C759;
    --border: rgba(0,0,0,.06);
    --shadow: 0 1px 2px rgba(0,0,0,.03), 0 4px 16px rgba(0,0,0,.04);
    --radius: 14px;
    --radius-sm: 10px;
    --logic-gap: 8px; /* 涨停板块段内/分段 · 公告摘要换行同尺；手机 10px */
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Helvetica Neue", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
    padding: 12px 12px 40px;
    -webkit-font-smoothing: antialiased;
  }}
  .page {{ max-width: 1120px; margin: 0 auto; }}

  /* ── 页头 Hero ── */
  .hero {{
    background: var(--surface);
    border-radius: var(--radius);
    padding: 14px 16px;
    margin-bottom: 10px;
    border: 1px solid var(--border);
    box-shadow: var(--shadow);
  }}
  .hero-title-row {{
    display: flex; align-items: center; justify-content: space-between;
    gap: 12px; width: 100%;
  }}
  .hero h1 {{
    font-size: 22px; font-weight: 800; letter-spacing: -0.4px;
    min-width: 0; flex: 1 1 auto;
  }}
  .hero-home {{
    flex: 0 0 auto;
    margin-left: auto;
    display: inline-flex; align-items: center; justify-content: center;
    width: 34px; height: 34px;
    border-radius: 10px;
    color: var(--accent);
    background: var(--accent-bg);
    text-decoration: none;
    transition: background .15s, color .15s;
  }}
  .hero-home:hover {{ background: #0a84ff18; color: #0070e0; }}
  .hero-home svg {{ width: 18px; height: 18px; display: block; }}
  .hero-meta {{ font-size: 12px; color: var(--sub); margin-top: 4px; }}
  /* 表头 · 宏观·多空策略：与正文图表同系（顶部分隔线，无内层卡片外框）
     顺序：图名 → 柱图 → 周期标签（图下）→ 结论条 */
  .macro-bias-wrap {{
    margin-top: 16px; padding-top: 0; padding-bottom: 0;
    border-top: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 10px;
  }}
  /* 宏观图名：上下到分隔线均为 12px */
  .macro-bias-wrap > .vol20-head {{
    align-items: center;
    margin-bottom: 0;
    padding-top: 12px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border);
  }}
  .macro-bias-wrap > .vol20-head .vol20-title {{
    font-size: 15px; font-weight: 700; color: var(--text);
  }}
  .macro-bias-wrap > .vol-mkt-sum-wrap {{
    margin-top: 4px;
  }}
  .macro-bias-wrap > .vol-mkt-sum-wrap .vol-mkt-sum {{
    font-weight: 600;
  }}
  /* 大盘环境顶 · 指数/量能 pill（2026-10-29 由表头短期迁入；好红/中橙/不好绿）
     字体样式与宏观图下标签 / 近30日成交金额图下标签统一 */
  .mkt-env-pills {{
    display: flex; flex-wrap: wrap; gap: 6px;
    margin: 0 0 14px;
  }}
  .mkt-env-pills .pill,
  .macro-bias-wrap .chart-tags .pill,
  .vol30-tags .pill {{
    font-size: 11px; font-weight: 600; padding: 4px 10px;
  }}
  .mkt-env-pills .pill.ok {{
    background: #ffebee; color: #c62828;
  }}
  .mkt-env-pills .pill.warn {{
    background: var(--warn-bg); color: #b25000;
  }}
  .mkt-env-pills .pill.bad {{
    background: #e8f5e9; color: #2e7d32;
  }}
  /* 系统杠杆风险 / 难做-等机会：紫强调（非红非绿） */
  .mkt-env-pills .pill.sys,
  .mkt-env-pills .pill.cue-hard {{
    background: #7c3aed; color: #fff;
    font-weight: 700; letter-spacing: 0.02em;
    box-shadow: 0 0 0 1px rgba(124, 58, 237, 0.35);
  }}
  /* 趋势提示：双红「锁仓」/ 做多·正常·缩量「隔日」同用钴蓝；缩圈抱团：其余一红一绿 → 石板灰蓝 */
  .mkt-env-pills .pill.cue-trend {{
    background: #1d4ed8; color: #fff;
    font-weight: 700; letter-spacing: 0.02em;
    box-shadow: 0 0 0 1px rgba(29, 78, 216, 0.35);
  }}
  .mkt-env-pills .pill.cue-crowd {{
    background: #334155; color: #fff;
    font-weight: 700; letter-spacing: 0.02em;
    box-shadow: 0 0 0 1px rgba(51, 65, 85, 0.4);
  }}
  /* 宏观·做多/做空周期标签：描边外框，刻意突出（对齐系统杠杆外框手法） */
  .macro-bias-wrap .chart-tags .pill.macro-long {{
    font-weight: 700; letter-spacing: 0.02em;
    box-shadow: 0 0 0 1px rgba(198, 40, 40, 0.35);
  }}
  .macro-bias-wrap .chart-tags .pill.macro-short {{
    font-weight: 700; letter-spacing: 0.02em;
    box-shadow: 0 0 0 1px rgba(46, 125, 50, 0.35);
  }}

  /* ── 区块 ── */
  .section {{
    background: var(--surface);
    border-radius: var(--radius);
    padding: 14px 16px;
    margin-bottom: 10px;
    box-shadow: var(--shadow);
    border: 1px solid var(--border);
  }}
  .section-head {{
    display: flex; align-items: center; gap: 8px;
    margin-bottom: 10px; padding-bottom: 8px; border-bottom: 1px solid var(--border);
  }}
  .section-num {{
    width: 22px; height: 22px; border-radius: 6px; background: var(--accent); color: #fff;
    display: flex; align-items: center; justify-content: center;
    font-size: 12px; font-weight: 700; flex-shrink: 0;
  }}
  .section-title {{ font-size: 15px; font-weight: 700; }}
  .section-sub {{ font-size: 12px; color: var(--muted); margin-left: auto; white-space: nowrap; }}
  .section-sub.event-meta {{
    display: flex; flex-direction: row; flex-wrap: wrap; align-items: baseline;
    justify-content: flex-end; gap: 6px 8px;
    white-space: normal; text-align: right; line-height: 1.4; max-width: 58%;
  }}
  .section-sub.event-meta .event-window {{
    font-size: 12px; font-weight: 600; color: var(--muted);
  }}
  .section-sub.event-meta .event-sync-note {{
    font-size: 11px; font-weight: 500; color: var(--muted); opacity: .85;
  }}
  .section-sub.event-meta .event-sync-note::before {{
    content: "·"; margin-right: 8px; opacity: .55;
  }}

  .sub-block {{ margin-top: 4px; }}
  .sub-block + .sub-block {{ margin-top: 20px; padding-top: 18px; border-top: 1px dashed var(--border); }}
  .sub-block-head {{
    font-size: 12px; font-weight: 700; color: var(--sub); letter-spacing: .2px;
    margin-bottom: 12px; display: flex; align-items: center; gap: 8px;
  }}
  .sub-block-head::before {{
    content: ''; width: 3px; height: 14px; background: var(--accent); border-radius: 2px;
  }}
  .sub-note {{ font-size: 11px; font-weight: 500; color: var(--muted); }}

  .callout {{
    background: var(--accent-bg); border-left: 3px solid var(--accent);
    padding: 8px 12px; border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    font-size: 12px; line-height: 1.55; margin-top: 10px;
  }}
  .callout.warn {{ background: var(--warn-bg); border-color: var(--warn); }}
  .callout.bad {{ background: var(--bad-bg); border-color: var(--bad); }}
  .callout-row {{ display: flex; flex-direction: column; gap: 8px; margin-top: 14px; }}

  /* ── 八维 ── */
  .score-groups {{ display: flex; flex-direction: column; gap: 16px; }}
  .score-grid-8 {{ grid-template-columns: repeat(4, 1fr); }}
  @media (max-width: 900px) {{ .score-grid-8 {{ grid-template-columns: repeat(2, 1fr); }} }}
  @media (max-width: 520px) {{ .score-grid-8 {{ grid-template-columns: 1fr; }} }}
  .score-group-label {{
    font-size: 11px; font-weight: 700; color: var(--muted); text-transform: uppercase;
    letter-spacing: .5px; margin-bottom: 4px;
  }}
  .score-group-hint {{
    font-size: 11px; color: var(--muted); line-height: 1.45; margin-bottom: 8px;
  }}
  .score-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }}
  @media (max-width: 520px) {{ .score-grid {{ grid-template-columns: 1fr; }} }}
  .score-card {{
    background: #fff; border-radius: var(--radius-sm); padding: 10px 11px;
    border: 1px solid var(--border);
  }}
  .score-card-top {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px; }}
  .score-name {{ font-size: 11px; font-weight: 600; color: var(--sub); }}
  .score-val {{ font-size: 20px; font-weight: 800; letter-spacing: -0.5px; }}
  .bar-track {{ height: 4px; background: #e5e5ea; border-radius: 99px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 99px; }}
  .score-foot {{
    display: flex; align-items: center; gap: 5px; margin-top: 6px;
    font-size: 10px; color: var(--muted); flex-wrap: wrap; line-height: 1.45;
  }}
  /* §2 环境评分：A股红强绿弱（好=红、不好=绿）；勿改回西式绿好红坏 */
  #sec-env .pill.ok {{ background: #ffebee; color: #c62828; }}
  #sec-env .pill.warn {{ background: var(--warn-bg); color: #b25000; }}
  #sec-env .pill.bad {{ background: #e8f5e9; color: #2e7d32; }}
  #sec-env .callout.ok {{ background: #ffebee; border-color: #E53935; }}
  #sec-env .callout.warn {{ background: var(--warn-bg); border-color: var(--warn); }}
  #sec-env .callout.bad {{ background: #e8f5e9; border-color: #34C759; }}

  /* ── 趋势强度（个股五条件占比）── */
  /* 强趋势占比（近120日）：与近30日成交金额同系（顶部分隔线，无边框底色） */
  .ts-cnt-wrap {{
    margin-top: 14px; padding-top: 14px; padding-bottom: 0; margin-bottom: 0;
    border-top: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 10px;
  }}
  .ts-cnt-wrap .ts-chart-head {{ margin-bottom: 0; }}
  .ts-cnt-chart {{
    width: 100%; overflow: visible;
  }}
  .ts-cnt-bars {{
    display: flex; align-items: stretch; gap: 1px; height: 132px; width: 100%;
  }}
  .ts-cnt-col {{
    flex: 1 1 0; min-width: 0; max-width: none;
    display: flex; flex-direction: column; align-items: center; height: 100%;
  }}
  /* 近120柱过密：柱顶数字一律隐藏，最新值只看标题 meta */
  .ts-cnt-val {{
    display: none !important;
  }}
  .ts-cnt-track {{
    flex: 1; width: 100%; min-height: 0; position: relative;
  }}
  .ts-cnt-zero {{
    position: absolute; left: 0; right: 0; top: 50%; height: 1px;
    background: rgba(60,60,67,.22); z-index: 1; pointer-events: none;
  }}
  .ts-cnt-bar {{
    position: absolute; left: 50%; transform: translateX(-50%);
    width: 90%; max-width: 6px; min-height: 1px; z-index: 2;
  }}
  .ts-cnt-bar.pos {{
    bottom: 50%; border-radius: 2px 2px 0 0;
    background: var(--bar-ok, #E53935);
  }}
  .ts-cnt-bar.neg {{
    top: 50%; border-radius: 0 0 2px 2px;
    background: var(--bar-bad, #34C759);
  }}
  .ts-chart-meta .meta-today.up {{ color: #E53935; }}
  .ts-chart-meta .meta-today.down {{ color: #34C759; }}
  .ts-cnt-axis {{
    display: flex; gap: 2px; margin-top: 6px; min-height: 18px; position: relative;
  }}
  .ts-cnt-tick {{
    flex: 1 1 0; min-width: 0; height: 18px; position: relative;
  }}
  .ts-cnt-tick span {{
    display: none; position: absolute; left: 50%; transform: translateX(-50%);
    font-size: 10px; color: var(--muted); white-space: nowrap;
  }}
  .ts-cnt-tick.show span {{ display: block; }}
  .ts-cnt-tick.show:first-child span {{
    left: 0; transform: none;
  }}
  .ts-cnt-tick.latest span {{
    display: block; left: auto; right: 0; transform: none;
    color: var(--accent); font-weight: 700;
  }}
  /* 强趋势-次日承接：柱为相对近200日均值的零轴红绿柱；近120日 */
  .ts-cnt-wrap .chart-tags {{
    margin-top: 0;
  }}
  .ts-hold-bars {{
    display: flex; align-items: stretch; gap: 1px; height: 132px; width: 100%;
  }}
  .ts-hold-col {{
    flex: 1 1 0; min-width: 0; max-width: none;
    display: flex; flex-direction: column; align-items: center; height: 100%;
  }}
  /* 近120柱过密：柱顶数字一律隐藏，最新值只看标题 meta */
  .ts-hold-val {{
    display: none !important;
  }}
  .ts-hold-track {{
    flex: 1; width: 100%; min-height: 0; position: relative;
  }}
  .ts-hold-zero {{
    position: absolute; left: 0; right: 0; top: 50%; height: 1px;
    background: rgba(60,60,67,.22); z-index: 1; pointer-events: none;
  }}
  .ts-hold-bar {{
    position: absolute; left: 50%; transform: translateX(-50%);
    width: 90%; max-width: 6px; min-height: 2px; z-index: 2;
  }}
  .ts-hold-bar.pos {{
    bottom: 50%; border-radius: 2px 2px 0 0;
    background: var(--bar-ok, #E53935);
  }}
  .ts-hold-bar.neg {{
    top: 50%; border-radius: 0 0 2px 2px;
    background: var(--bar-bad, #34C759);
  }}
  .ts-hold-axis {{
    display: flex; gap: 1px; margin-top: 6px; min-height: 18px; position: relative;
  }}
  .ts-hold-tick {{
    flex: 1 1 0; min-width: 0; height: 18px; position: relative;
  }}
  .ts-hold-tick span {{
    display: none; position: absolute; left: 50%; transform: translateX(-50%);
    font-size: 10px; color: var(--muted); white-space: nowrap;
  }}
  .ts-hold-tick.show span {{ display: block; }}
  .ts-hold-tick.show:first-child span {{ left: 0; transform: none; }}
  .ts-hold-tick.latest span {{
    display: block; left: auto; right: 0; transform: none;
    color: var(--accent); font-weight: 700;
  }}

  .ts-chart {{
    margin-top: 14px; padding-top: 14px; padding-bottom: 0; margin-bottom: 0;
    border-top: 1px solid var(--border);
  }}
  .ts-chart-head {{
    display: flex; align-items: baseline; justify-content: space-between;
    gap: 8px; margin-bottom: 12px; flex-wrap: wrap;
  }}
  .ts-chart-title {{ font-size: 13px; font-weight: 700; color: var(--text); }}
  .ts-chart-meta {{ font-size: 11px; color: var(--muted); }}
  .ts-hbar {{
    display: grid; grid-template-columns: 72px 1fr 52px 78px;
    align-items: center; gap: 10px; margin-bottom: 12px;
  }}
  .ts-hbar:last-child {{ margin-bottom: 0; }}
  .ts-hbar-name {{
    font-size: 12px; font-weight: 700; color: var(--sub);
    white-space: nowrap; text-align: right;
  }}
  .ts-hbar-all .ts-hbar-name {{ color: var(--accent); }}
  .ts-hbar-lead .ts-hbar-name {{ color: #c62828; }}
  .ts-hbar-track {{
    height: 22px; background: #e8e8ed; border-radius: 4px; overflow: hidden;
    position: relative;
  }}
  .ts-hbar-fill {{
    height: 100%; border-radius: 4px; min-width: 2px;
  }}
  .ts-hbar-all .ts-hbar-fill {{
    background: repeating-linear-gradient(
      -45deg, #0a84ff, #0a84ff 4px, #4da3ff 4px, #4da3ff 8px
    );
  }}
  .ts-hbar-mean {{
    position: absolute; top: 0; bottom: 0; width: 1px;
    background: #1c1c1e; opacity: 0.28; z-index: 2; pointer-events: none;
    transform: translateX(-50%);
  }}
  .ts-hbar-pct {{
    font-size: 14px; font-weight: 800; font-variant-numeric: tabular-nums;
    letter-spacing: -0.3px; text-align: right;
  }}
  .ts-hbar-cnt {{
    font-size: 11px; font-weight: 600; color: var(--muted);
    font-variant-numeric: tabular-nums; text-align: right;
    white-space: nowrap;
  }}
  .ts-hbar-cnt b {{
    color: var(--text); font-weight: 700;
  }}
  .ts-lead-badge {{
    display: inline-block; margin-left: 4px; padding: 1px 5px;
    border-radius: 999px; font-size: 10px; font-weight: 700;
    color: #c62828; background: #ffebee; vertical-align: middle;
  }}

  /* 符合条件个股 · 成交额分档（100% 堆叠） */
  /* ── 板块-资金认可度 ── */
  /* 提示条上下分隔线间距均为 14px（上=标题底线→条，下=条→首卡顶线） */
  #sec-fund > .section-head {{
    margin-bottom: 14px;
  }}
  #sec-fund > .vol-mkt-sum-wrap {{
    margin: 0;
    padding-top: 0;
    padding-bottom: 0; /* 勿与下方 tip margin 叠成 28px */
    border-top: none;
  }}
  #sec-fund > .vol-mkt-sum-wrap .vol-mkt-sum,
  #sec-fund > .vol-mkt-sum {{
    margin: 0 0 14px;
  }}
  .fund-list {{
    display: grid;
    grid-template-columns: 1fr;
    gap: 0; /* 卡间距交给 .fund-card 上下 padding + 加粗卡间线 */
  }}
  @media (min-width: 960px) {{
    .fund-list {{ grid-template-columns: repeat(2, minmax(0, 1fr)); column-gap: 28px; }}
  }}
  .fund-card {{
    margin-top: 0;
    /* 卡间线加粗加深，与图内刻度/模块细线分层；上下留白把核心个股留在本卡 */
    padding: 18px 0 22px; border: none; border-radius: 0;
    border-top: 1px solid rgba(60, 60, 67, 0.18);
    background: transparent;
    min-width: 0;
    display: flex; flex-direction: column; gap: 12px;
  }}
  .fund-card-head {{
    display: flex; align-items: baseline; justify-content: space-between;
    gap: 8px 12px; margin-bottom: 0; flex-wrap: wrap;
  }}
  .fund-card-title {{ font-size: 14px; font-weight: 700; color: var(--text); }}
  .fund-card-meta {{ font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; }}
  /* 核心个股：本卡页脚；与柱图只用留白衔接，不再加横线（避免和卡间线同级） */
  .fund-core {{
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    grid-template-rows: auto auto;
    column-gap: 12px;
    row-gap: 12px; /* 标题/占比行 ↔ chip：桌面拉开；手机另加大 */
    align-items: start; /* 顶对齐 */
    margin: 0;
    padding: 2px 0 0;
    border-top: none;
  }}
  .fund-core-k {{
    grid-column: 1; grid-row: 1;
    /* 小标题：比 muted 脚注更清楚，对齐板块小标题量级 */
    font-size: 12px; font-weight: 700; color: var(--sub);
    letter-spacing: 0.02em;
    line-height: 1.2;
    /* 与占比 pill 顶缘齐：pill padding-top 4px */
    padding-top: 4px;
  }}
  .fund-core-pct {{
    grid-column: 2; grid-row: 1; /* 与「核心个股」严格同一行 */
    justify-self: end;
    align-self: start;
    margin: 0;
    flex-shrink: 0;
    white-space: nowrap;
    /* 与量能/环境标签同档，勿缩成更小 pill */
    font-size: 11px; font-weight: 600; padding: 4px 10px;
    line-height: 1.2;
  }}
  .fund-core-list {{
    grid-column: 1 / -1; grid-row: 2; /* chip 通栏在下一行 */
    display: flex; flex-wrap: wrap; gap: 6px 8px;
    align-items: center;
    min-width: 0;
  }}
  .fund-core-chip {{
    display: inline-block;
    font-size: 12px; font-weight: 500; color: var(--text);
    line-height: 1.3;
    padding: 4px 9px;
    background: #f2f2f7; border-radius: 6px;
  }}
  .fund-core-chip.empty,
  .fund-core-v.empty {{
    color: var(--muted); font-weight: 400; background: transparent; padding: 0;
  }}
  .fund-chart {{ width: 100%; display: flex; flex-direction: column; gap: 2px; }}
  .fund-bars {{
    position: relative; display: flex; align-items: flex-end; gap: 2px; height: 88px;
    width: 100%;
  }}
  .fund-mark {{
    position: absolute; left: 0; right: 0; height: 0;
    /* 刻度线极淡，勿与卡间分隔同级 */
    border-top: 1px solid rgba(60, 60, 67, 0.10);
    pointer-events: none; z-index: 1;
  }}
  .fund-mark-0 {{ bottom: 0; }}
  .fund-mark-50 {{ bottom: 50%; }}
  .fund-mark-100 {{ bottom: 100%; }}
  .fund-col {{
    flex: 1; min-width: 0; height: 100%; position: relative; z-index: 2;
    display: flex; flex-direction: column; align-items: center; justify-content: flex-end;
  }}
  .fund-bar-track {{
    width: 100%; height: 100%; display: flex; align-items: flex-end; justify-content: center;
  }}
  .fund-bar {{
    width: 72%; max-width: 18px; min-height: 0; border-radius: 2px 2px 1px 1px;
    background: var(--accent);
  }}
  .fund-bar.strong {{ background: #E53935; }}
  .fund-bar.weak {{ background: #34C759; }}
  .fund-bar.empty {{ background: transparent; min-height: 0; box-shadow: none; }}
  .fund-axis {{
    display: flex; margin-top: 2px; min-height: 16px; position: relative;
  }}
  .fund-tick {{
    flex: 1; min-width: 0; position: relative; font-size: 10px; color: var(--muted);
  }}
  .fund-tick span {{
    position: absolute; left: 50%; transform: translateX(-50%);
    white-space: nowrap;
  }}
  .fund-tick.latest span {{ left: auto; right: 0; transform: none; }}
  /* 横轴下方：每日 3 亿以上家数 */
  .fund-amt-row {{
    display: flex; gap: 2px; margin-top: 1px; min-height: 14px;
    width: 100%;
  }}
  .fund-amt-n {{
    flex: 1; min-width: 0; text-align: center;
    font-size: 9px; line-height: 1.2; color: var(--muted);
    font-variant-numeric: tabular-nums;
    overflow: hidden;
  }}
  .fund-amt-n.latest {{ color: var(--text); font-weight: 600; }}
  .fund-amt-n.zero {{ opacity: 0.4; }}
  .fund-amt-n.before {{ opacity: 0; }}


  /* ── 近30日成交金额柱状图 ── */
  .vol20-wrap {{
    margin-top: 14px; padding-top: 14px; padding-bottom: 0;
    border-top: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 10px;
  }}
  .vol20-wrap.vol120 .vol20-val {{ display: none !important; }}
  .vol20-wrap.vol120 .vol20-bars {{ height: 132px; gap: 1px; }}
  .vol20-wrap.vol120 .vol20-bar {{
    width: 90%; max-width: 6px; border-radius: 1px 1px 0 0;
    background: #8e8e93;
  }}
  /* 120日密柱默认灰；若带 up/down 类则覆盖（近30日等） */
  .vol20-wrap.vol120 .vol20-bar.up {{ background: #E53935; }}
  .vol20-wrap.vol120 .vol20-bar.down {{ background: #34C759; }}
  .vol20-wrap.vol120 .vol20-bar.flat {{ background: #8e8e93; }}
  .vol20-wrap.vol120 .vol20-col.latest .vol20-bar {{ box-shadow: none; }}
  .vol20-wrap.vol120 .vol20-axis {{ gap: 1px; }}
  /* 量能120日密柱：默认灰；带 up/down 的量能周期图覆盖为红/绿 */
  .vol20-wrap.vol120.mean-zero .vol120z-bars {{
    display: flex; align-items: stretch; gap: 1px; height: 132px; width: 100%;
  }}
  .vol20-wrap.vol120.mean-zero .vol120z-col {{
    flex: 1 1 0; min-width: 0;
    display: flex; flex-direction: column; align-items: center; height: 100%;
  }}
  .vol20-wrap.vol120.mean-zero .vol120z-track {{
    flex: 1; width: 100%; min-height: 0; position: relative;
  }}
  .vol20-wrap.vol120.mean-zero .vol120z-zero {{
    position: absolute; left: 0; right: 0; top: 50%; height: 1px;
    background: rgba(60,60,67,.22); z-index: 1; pointer-events: none;
  }}
  .vol20-wrap.vol120.mean-zero .vol120z-bar {{
    position: absolute; left: 50%; transform: translateX(-50%);
    width: 90%; max-width: 6px; min-height: 1px; z-index: 2;
  }}
  .vol20-wrap.vol120.mean-zero .vol120z-bar.pos {{
    bottom: 50%; border-radius: 1px 1px 0 0;
    background: var(--bar-ok, #E53935);
  }}
  .vol20-wrap.vol120.mean-zero .vol120z-bar.neg {{
    top: 50%; border-radius: 0 0 1px 1px;
    background: var(--bar-bad, #34C759);
  }}
  /* 周期色压过零轴默认红绿：放量红 / 缩量绿 / 其余灰 */
  .vol20-wrap.vol120.mean-zero .vol120z-bar.expand {{ background: var(--bar-ok, #E53935); }}
  .vol20-wrap.vol120.mean-zero .vol120z-bar.shrink {{ background: var(--bar-bad, #34C759); }}
  .vol20-wrap.vol120.mean-zero .vol120z-bar.flat {{ background: #8e8e93; }}
  .vol20-wrap.vol120.mean-zero .vol120z-col.latest .vol120z-bar {{ box-shadow: none; }}

  /* ── 资金追高情绪 ── */
  .chase-group {{
    margin-bottom: 0;
  }}
  .chase-group-title {{
    font-size: 14px; font-weight: 700; color: var(--text);
    margin: 4px 0 10px; padding-left: 2px;
  }}
  .chase-grid {{
    display: grid;
    grid-template-columns: 1fr;
    gap: 14px;
  }}
  .chase-grid.single {{
    grid-template-columns: 1fr;
  }}
  @media (min-width: 960px) {{
    .chase-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .chase-grid.single {{ grid-template-columns: 1fr; }}
  }}
  .chase-chart {{
    min-width: 0;
    overflow: hidden;
    margin-top: 14px; padding-top: 14px; padding-bottom: 0;
    border: none; border-radius: 0;
    border-top: 1px solid var(--border);
    background: transparent;
    display: flex; flex-direction: column; gap: 10px;
  }}
  /* 同一 grid 内首张图不再叠 margin（由 grid gap / 上一条分隔线承担） */
  .chase-grid > .chase-chart:first-child {{
    margin-top: 0;
  }}
  .chase-group:first-child .chase-chart {{
    margin-top: 14px;
  }}  .chase-chart-head {{
    display: flex; align-items: baseline; justify-content: space-between;
    gap: 8px; margin-bottom: 0; flex-wrap: wrap;
  }}
  .chase-chart-title {{ font-size: 13px; font-weight: 700; color: var(--text); }}
  .chase-chart-meta {{ font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; }}
  .chase-chart-meta .meta-today.up,
  .vol20-meta .meta-today.up {{ color: #E53935; }}
  .chase-chart-meta .meta-today.down,
  .vol20-meta .meta-today.down {{ color: #34C759; }}
  .chase-plot {{ width: 100%; overflow: hidden; }}
  .chase-bars {{
    display: flex; align-items: stretch; gap: 1px; height: 132px; width: 100%;
  }}
  .chase-col {{
    flex: 1 1 0; min-width: 0;
    display: flex; flex-direction: column; align-items: center; height: 100%;
  }}
  /* 近120柱过密：柱顶数字一律隐藏，最新值只看标题 meta */
  .chase-val {{
    display: none !important;
  }}
  .chase-track {{
    flex: 1; width: 100%; min-height: 0; position: relative;
  }}
  .chase-zero {{
    position: absolute; left: 0; right: 0; top: 50%; height: 1px;
    background: rgba(60,60,67,.22); z-index: 1; pointer-events: none;
  }}
  .chase-bar {{
    position: absolute; left: 50%; transform: translateX(-50%);
    width: 90%; max-width: 6px; min-height: 1px;
    border-radius: 1px 1px 0 0; z-index: 2;
  }}
  .chase-bar.pos {{
    bottom: 50%; border-radius: 2px 2px 0 0;
    background: var(--bar-ok, #E53935);
  }}
  .chase-bar.neg {{
    top: 50%; border-radius: 0 0 2px 2px;
    background: var(--bar-bad, #34C759);
  }}
  /* 追高数量：自底部起柱，统一中性灰（只看趋势） */
  .chase-chart.is-count .chase-zero {{ display: none; }}
  .chase-chart.is-count .chase-bar {{
    bottom: 0; top: auto; transform: translateX(-50%);
    border-radius: 1px 1px 0 0;
    background: #8e8e93;
  }}
  .chase-axis {{
    display: flex; gap: 1px; margin-top: 6px; min-height: 16px; width: 100%;
  }}
  .chase-tick {{
    flex: 1 1 0; min-width: 0; height: 16px; position: relative;
  }}
  .chase-tick span {{
    display: none; position: absolute; left: 50%; transform: translateX(-50%);
    font-size: 9px; color: var(--muted); white-space: nowrap;
  }}
  .chase-tick.show span {{ display: block; }}
  .chase-tick.show:first-child span {{ left: 0; transform: none; }}
  .chase-tick.latest span {{
    display: block; left: auto; right: 0; transform: none;
    color: var(--accent); font-weight: 700;
  }}

  .vol20-head {{
    display: flex; align-items: baseline; justify-content: space-between;
    gap: 8px; margin-bottom: 0; flex-wrap: wrap;
  }}
  .vol20-title {{
    font-size: 13px; font-weight: 700; color: var(--text);
  }}
  .vol20-meta {{
    font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums;
  }}
  .vol20-chart {{
    display: flex; flex-direction: column; width: 100%;
    overflow: visible;
  }}
  .vol20-bars {{
    display: flex; align-items: stretch; gap: 3px;
    height: 132px; width: 100%;
  }}
  .vol20-col {{
    flex: 1 1 0; min-width: 0;
    display: flex; flex-direction: column; align-items: center;
    height: 100%;
  }}
  .vol20-val {{
    font-size: 9px; font-weight: 600; color: var(--sub);
    font-variant-numeric: tabular-nums; line-height: 1.2;
    margin-bottom: 3px; white-space: nowrap;
  }}
  .vol20-col.latest .vol20-val {{ color: var(--accent); font-weight: 700; }}
  .vol20-bar-track {{
    flex: 1; width: 100%; min-height: 0;
    display: flex; align-items: flex-end; justify-content: center;
  }}
  .vol20-bar {{
    width: 72%; max-width: 28px; min-height: 2px;
    border-radius: 3px 3px 1px 1px;
    background: #8e8e93;
  }}
  .vol20-bar.up {{ background: var(--bar-ok); }}
  .vol20-bar.down {{ background: var(--bar-bad); }}
  .vol20-bar.flat {{ background: #8e8e93; }}
  .vol20-axis {{
    display: flex; align-items: flex-start; gap: 3px;
    position: relative;
    width: 100%; margin-top: 6px; min-height: 18px;
    overflow: visible;
  }}
  .vol20-tick {{
    flex: 1 1 0; min-width: 0;
    position: relative;
    height: 18px;
  }}
  .vol20-tick span {{
    position: absolute; top: 0; left: 50%;
    transform: translateX(-50%);
    font-size: 9px; color: var(--muted);
    font-variant-numeric: tabular-nums; line-height: 1.2;
    white-space: nowrap;
  }}
  .vol20-tick.show:first-child span {{
    left: 0; transform: none;
  }}
  .vol20-tick.latest span {{
    left: auto; right: 0; transform: none;
    color: var(--accent); font-weight: 700;
  }}
  .chart-tags,
  .vol20-tags {{
    display: flex; flex-wrap: wrap; gap: 8px;
    margin-top: 0;
  }}
  .vol30-tags {{
    flex-wrap: nowrap;
  }}
  /* 图表标签 .pill：A 股红强绿弱（近30日成交金额 / 追高活跃度 / 板块-资金认可度 统一） */
  .chart-tags .pill.ok,
  .vol20-tags .pill.ok {{ background: #ffebee; color: #c62828; }}
  .chart-tags .pill.warn,
  .vol20-tags .pill.warn {{ background: var(--warn-bg); color: #b25000; }}
  .chart-tags .pill.bad,
  .vol20-tags .pill.bad {{ background: #e8f5e9; color: #2e7d32; }}
  .vol20-note {{
    margin-top: 12px; padding: 8px 10px;
    background: var(--accent-bg); border-left: 3px solid var(--accent);
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    font-size: 12px; line-height: 1.55; color: var(--text);
  }}
  /* 图表结论条：上分隔线→条、条→下分隔线、条→模块底 均为 14px */
  .vol-mkt-sum-wrap {{
    margin-top: 14px;
    padding-top: 14px;
    padding-bottom: 14px;
    border-top: 1px solid var(--border);
  }}
  /* 父级 flex/grid 的 gap 会叠在 margin 上，补齐到合计 14px（上文→上分隔线） */
  .vol20-wrap > .vol-mkt-sum-wrap,
  .macro-bias-wrap > .vol-mkt-sum-wrap,
  .ts-cnt-wrap > .vol-mkt-sum-wrap,
  .chase-chart > .vol-mkt-sum-wrap {{
    margin-top: 4px; /* + gap 10 → 14 */
  }}
  .idx-outlook-wrap > .vol-mkt-sum-wrap {{
    margin-top: 2px; /* + gap 12 → 14 */
  }}
  /* 前置预警 tip + 结论条连续：抵消父级 gap，使上条 padding-bottom 14 直达下条 border（上下分隔线间距一致） */
  .vol-mkt-sum-wrap + .vol-mkt-sum-wrap {{
    margin-top: 0;
  }}
  .idx-outlook-wrap > .vol-mkt-sum-wrap + .vol-mkt-sum-wrap {{
    margin-top: -12px; /* 抵消 idx-outlook-wrap gap:12 */
  }}
  .chase-grid > .vol-mkt-sum-wrap {{
    margin-top: 0; /* + gap 14 → 14 */
  }}
  .chase-chart:has(.vol-mkt-sum-wrap) {{
    padding-bottom: 0;
  }}
  .chase-group:has(.vol-mkt-sum-wrap) {{
    margin-bottom: 0;
  }}
  /* 下一方图自带 margin-top 会叠出双倍，改为由本条 padding-bottom 独占 14px */
  .vol-mkt-sum-wrap + .vol20-wrap,
  .vol-mkt-sum-wrap + .ts-cnt-wrap,
  .vol-mkt-sum-wrap + .ts-chart,
  .ts-cnt-wrap:has(> .vol-mkt-sum-wrap) + .ts-cnt-wrap,
  .ts-cnt-wrap:has(> .vol-mkt-sum-wrap) + .ts-chart,
  .chase-group:has(.vol-mkt-sum-wrap) + .chase-group .chase-chart,
  .chase-group:has(.vol-mkt-sum-wrap) + .vol20-wrap,
  .idx-outlook-wrap:has(> .vol-mkt-sum-wrap) + .vol20-wrap {{
    margin-top: 0;
  }}
  /* 模块末条：吃掉 section 底 padding，避免 14+14；本条 padding-bottom 即底距 */
  .section > .vol-mkt-sum-wrap:last-child {{
    margin-bottom: -14px;
  }}
  .vol-mkt-sum {{
    margin: 0;
    padding: 14px 16px;
    background: var(--accent-bg);
    border-left: 3px solid var(--accent);
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    font-size: 14px; line-height: 1.6; font-weight: 500; color: var(--text);
  }}
  /* 结论条好/不好/谨慎：A股惯例 好=红、不好=绿、谨慎=橙；提示条 tip=蓝（默认 accent） */
  .vol-mkt-sum.ok {{
    background: #fff1f0;
    border-left-color: #E53935;
  }}
  .vol-mkt-sum.bad {{
    background: #f0faf3;
    border-left-color: #34C759;
  }}
  .vol-mkt-sum.warn {{
    background: #fff8eb;
    border-left-color: #FF9500;
  }}
  .vol-mkt-sum.tip {{
    background: var(--accent-bg);
    border-left-color: var(--accent);
  }}

  /* ── 涨停板块逻辑（卡内不再重复「板块逻辑」小标题） ── */
  .sector-list {{ display: flex; flex-direction: column; gap: 12px; }}
  .sector-row {{
    position: relative;
    border: 1px solid var(--border); border-radius: var(--radius-sm);
    padding: 14px 16px; background: #fff;
  }}
  .sector-head {{
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
    padding-bottom: 10px; margin-bottom: 10px;
    border-bottom: 1px solid rgba(60, 60, 67, 0.12);
  }}
  .sector-head-left {{
    display: flex; align-items: center; flex-wrap: wrap; gap: 8px;
    flex: 1; min-width: 0; padding-right: 4px;
  }}
  .sector-forecast-corner {{
    flex-shrink: 0; text-align: right; align-self: center;
  }}
  .sector-priority-pill {{ font-size: 10px; font-weight: 600; padding: 3px 9px; white-space: nowrap; }}
  /* 板块序：浅蓝实心圆（与模块 section-num 圆角方区分；文案分条已是 1. 无圆底） */
  .sector-rank {{
    width: 22px; height: 22px; border-radius: 50%;
    background: #64B5F6; color: #fff; border: none;
    font-size: 11px; font-weight: 700; font-variant-numeric: tabular-nums;
    display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
  }}
  .sector-name {{ font-size: 15px; font-weight: 800; letter-spacing: -0.2px; }}
  .sector-stat {{
    font-size: 11px; font-weight: 700; color: var(--sub);
    background: #f2f2f7; padding: 3px 9px; border-radius: 999px; white-space: nowrap;
  }}
  .sector-stat.hot {{ color: var(--bad); background: var(--bad-bg); }}
  .sector-body {{ min-width: 0; }}
  .sector-muted {{ color: var(--muted); font-size: 12px; }}
  /* 旧小标题/双栏 class 保留兼容，页面不再渲染 */
  .sector-cols {{ display: none; }}
  .sector-label {{ display: none; }}
  .sector-text {{
    font-size: 12px; color: var(--body);
    line-height: calc(1em + var(--logic-gap));
  }}
  /* 文案分条：1. 2.；色浅于正文；与首行正文基线/底部对齐 */
  .sector-logic-list {{
    display: flex; flex-direction: column; gap: var(--logic-gap);
    margin: 0; padding: 0;
  }}
  .sector-logic-item {{
    display: grid;
    grid-template-columns: 1.35em minmax(0, 1fr);
    column-gap: 0.55em;
    align-items: baseline; /* 序号与首行汉字底部（基线）对齐 */
  }}
  .sector-logic-n {{
    box-sizing: border-box;
    width: auto; min-width: 1.35em;
    height: auto;
    margin-top: 0;
    display: block;
    border-radius: 0;
    background: transparent;
    color: #7a7a80; /* 浅于正文 --body，深于 --muted */
    font-size: 12px; font-weight: 600; font-variant-numeric: tabular-nums;
    line-height: calc(1em + var(--logic-gap));
    letter-spacing: 0;
    text-align: right;
  }}
  .sector-logic-n::after {{ content: "."; }}
  .sector-logic-t {{
    min-width: 0;
    color: var(--body);
    line-height: calc(1em + var(--logic-gap));
  }}

  /* ── 盘后公告 ── */
  .post-list {{
    display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px;
  }}
  @media (max-width: 720px) {{ .post-list {{ grid-template-columns: 1fr; }} }}
  .post-row {{
    display: flex; flex-direction: column; gap: 6px; height: 100%;
    border: 1px solid var(--border); border-radius: var(--radius-sm);
    padding: 11px 13px; background: #fff;
    border-left: 2px solid var(--border);
  }}
  .post-row.ok {{ border-left-color: var(--bar-ok); }}
  .post-row.warn {{ border-left-color: var(--bar-warn); }}
  .post-row.bad {{ border-left-color: var(--bar-bad); }}
  /* 标题整段一体：`[政策] …` / `[公告] …`，颜色字重不分段 */
  .post-title {{
    font-size: 13px; font-weight: 700; color: var(--text);
    line-height: calc(1em + var(--logic-gap));
    white-space: normal; overflow-wrap: anywhere; word-break: break-word;
  }}
  .post-summary {{
    font-size: 12px; color: var(--body); margin: 0;
    /* 与涨停板块段内换行同尺 */
    line-height: calc(1em + var(--logic-gap));
  }}
  .news-empty {{ font-size: 12px; color: var(--muted); padding: 4px 0; }}
  /* 模块底部说明：顶部分隔线 + 灰色脚注（无外框） */
  .module-summary,
  .chase-note,
  .ts-note,
  .fund-note,
  .idx-note {{
    margin-top: 14px;
    padding-top: 14px;
    border-top: 1px solid var(--border);
    font-size: 11px;
    color: var(--muted);
    line-height: 1.55;
    background: none;
    border-radius: 0;
  }}

  /* ── 宏观·多空策略（表头 · 连4日 MA60 叠加） ── */
  .macro-bias-chart {{
    position: relative;
    height: 132px; /* 与近30日成交金额等同高 */
    display: flex;
    align-items: stretch;
    gap: 1px;
    margin-top: 0;
  }}
  /* 轴挂在柱图块内，与 .vol20-chart 内轴同尺；外层 gap 管标签间距 */
  .macro-bias-plot .vol20-axis {{ gap: 1px; margin-top: 6px; }}
  .macro-bias-zero {{
    position: absolute; left: 0; right: 0; top: 50%;
    height: 1px; background: rgba(0,0,0,.10); pointer-events: none; z-index: 1;
  }}
  .macro-bias-col {{
    flex: 1 1 0; min-width: 0; position: relative;
  }}
  .macro-bias-bar {{
    position: absolute; min-height: 1px; z-index: 2;
  }}
  .macro-bias-bar.pos {{
    bottom: 50%; border-radius: 2px 2px 0 0; background: #E53935;
  }}
  .macro-bias-bar.neg {{
    top: 50%; border-radius: 0 0 2px 2px; background: #34C759;
  }}
  /* 近200日：固定整像素柱宽，日间缝 ≤ 柱粗 */
  .macro-bias-chart.is-200 .macro-bias-bar {{
    left: 0; right: 0; margin: 0 auto; width: 3px;
  }}
  .macro-bias-chart.is-200 {{ gap: 0; }}
  .macro-bias-wrap:has(.is-200) .vol20-axis {{ gap: 0; }}

  /* ── 指数趋势（大盘环境 · 近10日对比表；原名指数大局观） ── */
  .idx-outlook-wrap {{
    margin-top: 14px; padding-top: 14px; padding-bottom: 0;
    border-top: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 12px;
  }}
  .idx-outlook-scroll {{
    width: 100%; overflow-x: visible;
  }}
  .idx-outlook-table {{
    width: 100%;
    max-width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    table-layout: fixed;
    font-variant-numeric: tabular-nums;
  }}
  .idx-outlook-table th,
  .idx-outlook-table td {{
    padding: 8px 8px; text-align: center; vertical-align: middle;
    border-bottom: 1px solid rgba(0,0,0,.06);
    font-size: 12px; line-height: 1.3;
  }}
  .idx-outlook-table thead th {{
    font-size: 12px; font-weight: 700; color: var(--text);
    background: #fafafa; border-bottom: 1px solid rgba(0,0,0,.08);
    white-space: nowrap;
  }}
  .idx-outlook-table thead th.idx-corner {{
    text-align: left; padding-left: 10px; padding-right: 6px;
    width: 12%; color: var(--sub); font-weight: 700;
  }}
  .idx-outlook-table thead th:not(.idx-corner) {{
    width: 22%;
  }}
  .idx-outlook-table tbody th {{
    text-align: left; padding-left: 10px; padding-right: 6px;
    width: 12%; font-weight: 650; color: var(--muted);
    white-space: nowrap; background: #fff;
  }}
  .idx-outlook-table tbody td {{
    width: 22%;
  }}
  .idx-outlook-table tbody tr.latest th {{
    color: var(--text); font-weight: 800;
  }}
  /* 末日行保留底部分隔线，与上行间距对称（勿去掉 border-bottom，否则上近下远） */
  .idx-outlook-table td.down {{
    background: #e8f5e9; color: #2e7d32; font-weight: 700;
    border-radius: 6px;
  }}
  .idx-outlook-table td.pending {{
    background: #e8f5e9; color: #2e7d32; font-weight: 700;
    border-radius: 6px;
  }}
  .idx-outlook-table td.flat {{
    color: var(--muted); font-weight: 500;
  }}
  /* 60 分钟转弱：替代「-」的展示态（非下跌 / 非=）；绿字白底 */
  .idx-outlook-table td.a-weak {{
    background: #fff; color: #2e7d32; font-weight: 700;
  }}
  /* 当日「-」与当日日期同色同粗（日期 tr.latest th = 800） */
  .idx-outlook-table tr.latest td.flat {{
    color: var(--text); font-weight: 800;
  }}
  .idx-outlook-table tr.latest td.a-weak {{
    background: #fff; color: #2e7d32; font-weight: 800;
  }}

  /* ── 未来2周 · 事件与方向 ── */
  .fwd-block-label {{
    font-size: 11px; font-weight: 700; color: var(--muted);
    letter-spacing: .3px; margin-bottom: 10px;
  }}
  .fwd-block-hint {{
    font-size: 10px; font-weight: 500; color: var(--muted); margin-left: 6px;
  }}
  .fwd-cal-wrap {{ margin-top: 0; }}
  /* 扁平列表：不用白底描边卡片壳 */
  .fwd-cal {{
    border: none; border-radius: 0;
    background: transparent; overflow: visible;
  }}
  /* 上下排布：日期行 + 全文通栏 */
  .fwd-cal-item {{
    display: flex; flex-direction: column; gap: 6px;
    padding: 12px 0;
    border-bottom: 1px solid rgba(60, 60, 67, 0.12);
  }}
  .fwd-cal-item:last-child {{ border-bottom: none; }}
  .fwd-cal-head {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px;
  }}
  .fwd-cal-head-left {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px;
    min-width: 0;
  }}
  .fwd-cal-mark {{
    width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0;
    background: var(--accent);
    box-shadow: 0 0 0 2px rgba(10, 132, 255, .16);
  }}
  .fwd-cal-mark.hot {{
    background: #ff6b63;
    box-shadow: 0 0 0 2px rgba(255, 107, 99, .2);
  }}
  .fwd-cal-md {{
    font-size: 14px; font-weight: 800; color: var(--accent); line-height: 1.3;
  }}
  .fwd-cal-item.hot .fwd-cal-md {{ color: #e53935; }}
  .fwd-cal-wd {{
    font-size: 12px; font-weight: 600; color: var(--muted); line-height: 1.3;
  }}
  /* 板块标签：brief 下方独立一行，加粗蓝底 */
  .fwd-cal-sectors {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: flex-start;
    gap: 6px; margin: 8px 0 0;
  }}
  .fwd-cal-note + .fwd-cal-sectors {{ margin-top: 8px; }}
  .fwd-cal-venue + .fwd-cal-sectors {{ margin-top: 8px; }}
  .fwd-cal-body {{ min-width: 0; width: 100%; }}
  .fwd-cal-top {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px;
  }}
  /* 与公告/板块正文对齐：标题 13/1.5；完整换行，不做省略 */
  .fwd-cal-title {{
    font-size: 13px; font-weight: 700; color: var(--text); line-height: 1.5;
    white-space: normal; overflow: visible; text-overflow: clip;
    overflow-wrap: anywhere; word-break: break-word;
  }}
  .fwd-cal-badge {{
    font-size: 10px; font-weight: 700; padding: 2px 8px; border-radius: 999px;
    background: #fff3e0; color: #b25000; border: 1px solid #ffe0b2;
  }}
  .fwd-cal-sector {{
    /* 介于旧 10px pill 与过大 12px 之间：桌面 11 / 手机 12 */
    font-size: 11px; font-weight: 800; padding: 3px 9px; border-radius: 6px;
    background: #e3f0ff; color: #1565c0; border: 1px solid #90caf9;
    letter-spacing: 0.02em; white-space: nowrap;
  }}
  .fwd-cal-venue {{
    display: flex; align-items: center; gap: 5px;
    font-size: 12px; color: var(--muted); margin: 4px 0 0;
    line-height: calc(1em + var(--logic-gap));
  }}
  .fwd-cal-venue-ico {{
    flex: 0 0 auto;
    display: inline-flex; align-items: center; justify-content: center;
    color: var(--muted); opacity: .9;
  }}
  .fwd-cal-venue-ico svg {{ display: block; }}
  .fwd-cal-note {{
    font-size: 12px; color: var(--body); margin: 4px 0 0;
    line-height: calc(1em + var(--logic-gap));
  }}
  .fwd-cal-venue + .fwd-cal-note {{ margin-top: 2px; }}
  /* 地址行保持 muted，勿跟正文 --body */

  .pill {{
    display: inline-block; font-size: 11px; padding: 3px 9px; border-radius: 999px;
    font-weight: 600; white-space: nowrap;
  }}
  .pill.ok {{ background: var(--ok-bg); color: #1a7a34; }}
  .pill.warn {{ background: var(--warn-bg); color: #b25000; }}
  .pill.bad {{ background: var(--bad-bg); color: #c41e16; }}
  .pill.weak {{ background: #eef2f6; color: #5a6472; }}
  /* 涨停板块事件优先级：须压过通用 .pill.ok 绿 */
  .pill.sector-priority-pill.ok {{ background: #ffebee; color: #c62828; }}   /* P1 红 */
  .pill.sector-priority-pill.warn {{ background: #fff3e0; color: #ef6c00; }} /* P2 橙 */
  .pill.sector-priority-pill.weak {{ background: #eef2f6; color: #5a6472; }} /* P3 灰 */
  /* 资金认可度占比：须压过通用 .pill.ok 绿 / .pill.bad 红；A 股 >50% 红、<50% 绿 */
  .pill.fund-core-pct.ok {{ background: #ffebee; color: #c62828; }}
  .pill.fund-core-pct.bad {{ background: #e8f5e9; color: #2e7d32; }}

  .footer {{
    text-align: center; color: var(--muted); font-size: 11px;
    margin-top: 16px; padding-top: 14px;
  }}

  /* ── 手机端字号（固定标准，勿随意改动；用户确认 2026-07-07）── */
  @media (max-width: 640px) {{
    body {{
      font-size: 15px;
      line-height: 1.55;
      padding: 8px 8px calc(72px + env(safe-area-inset-bottom, 0px));
      padding-top: max(8px, env(safe-area-inset-top, 0px));
    }}
    .hero {{
      position: static !important;
      top: auto !important;
      z-index: auto !important;
      margin-bottom: 8px; padding: 12px;
      box-shadow: none;
    }}
    .hero-home {{ width: 38px; height: 38px; border-radius: 11px; }}
    .hero-home svg {{ width: 20px; height: 20px; }}
    .hero h1 {{ font-size: 24px; }}
    .hero-meta {{ font-size: 14px; }}
    .macro-bias-wrap > .vol20-head .vol20-title {{ font-size: 18px; }}
    .macro-bias-wrap > .vol-mkt-sum-wrap .vol-mkt-sum {{
      padding: 12px 12px; font-size: 15px;
    }}
    .mkt-env-pills {{ margin-bottom: 12px; gap: 6px; }}
    .mkt-env-pills .pill,
    .macro-bias-wrap .chart-tags .pill,
    .vol30-tags .pill {{ font-size: 13px; padding: 5px 11px; }}
    /* 2026-11-28 定稿：近30日量能标签手机单行横滑；桌面不变；禁止回潮竖排/挤破 */
    .vol20-tags.vol30-tags {{
      flex-wrap: nowrap;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      max-width: 100%;
    }}
    .vol20-tags.vol30-tags .pill {{
      flex-shrink: 0;
      white-space: nowrap;
    }}
    .section {{ padding: 12px; margin-bottom: 8px; }}
    .section-head {{ flex-wrap: wrap; gap: 6px; }}
    .section-num {{ font-size: 14px; }}
    .section-title {{ font-size: 18px; }}
    .section-sub {{ font-size: 14px; }}
    .section-sub.event-meta .event-sync-note {{ font-size: 13px; }}
    .section-sub.event-meta .event-window {{ font-size: 14px; }}
    .section-sub.event-meta {{
      justify-content: flex-start; align-items: baseline; text-align: left; max-width: 100%;
    }}
    .trend-date-wd {{ font-size: 12px; }}
    .vol20-chart {{
      width: 100%; overflow: visible;
    }}
    .vol20-bars {{
      height: 118px; gap: 1px;
    }}
    .vol20-wrap.vol120 .vol20-bars,
    .vol20-wrap.vol120.mean-zero .vol120z-bars {{
      height: 118px;
    }}
    .vol20-col {{
      flex: 1 1 0; min-width: 0; max-width: none;
    }}
    .vol20-val {{ display: none !important; }}
    .vol20-axis {{
      gap: 1px; margin-top: 8px; min-height: 20px;
      overflow: visible;
    }}
    .vol20-tick {{ height: 20px; }}
    .vol20-tick span {{ font-size: 10px; }}
    .vol20-tick.latest span {{ font-size: 10px; }}
    .vol20-title {{ font-size: 14px; }}
    .vol20-meta {{ font-size: 12px; }}
    .vol20-note {{ font-size: 14px; margin-top: 10px; }}
    .vol-mkt-sum-wrap {{ margin-top: 14px; padding-top: 14px; padding-bottom: 14px; }}
    .vol20-wrap > .vol-mkt-sum-wrap,
    .macro-bias-wrap > .vol-mkt-sum-wrap,
    .ts-cnt-wrap > .vol-mkt-sum-wrap,
    .chase-chart > .vol-mkt-sum-wrap {{ margin-top: 4px; }}
    .idx-outlook-wrap > .vol-mkt-sum-wrap {{ margin-top: 2px; }}
    .vol-mkt-sum-wrap + .vol-mkt-sum-wrap {{ margin-top: 0; }}
    .idx-outlook-wrap > .vol-mkt-sum-wrap + .vol-mkt-sum-wrap {{ margin-top: -12px; }}
    .chase-grid > .vol-mkt-sum-wrap {{ margin-top: 0; }}
    .section > .vol-mkt-sum-wrap:last-child {{ margin-bottom: -12px; }} /* 手机 section pad 12 */
    .vol-mkt-sum {{ padding: 14px 14px; font-size: 15px; }}
    .vol20-bar {{ width: 85%; max-width: none; border-radius: 2px 2px 1px 1px; }}
    .chase-bars {{ height: 118px; gap: 1px; }}
    .chase-bar {{ width: 85%; max-width: none; }}
    .chase-chart-title {{ font-size: 14px; }}
    .chase-chart-meta {{ font-size: 12px; }}
    .chase-group-title {{ font-size: 15px; }}
    .chase-note,
    .ts-note,
    .fund-note,
    .idx-note,
    .module-summary {{ font-size: 13px; }}
    .fund-card-title {{ font-size: 16px; }}
    .fund-card-meta {{ font-size: 13px; }}
    .fund-core {{ row-gap: 14px; }} /* 手机：占比 pill 底缘与 chip 顶别贴太近 */
    .fund-core-k {{ font-size: 14px; padding-top: 5px; }}
    .fund-core-pct {{ font-size: 13px; padding: 5px 11px; }}
    .fund-core-chip {{ font-size: 14px; padding: 5px 10px; }}
    .fund-card {{ padding: 18px 0 24px; }}
    .fund-list {{ column-gap: 0; }}
    .idx-outlook-table th,
    .idx-outlook-table td {{ font-size: 12px; padding: 9px 6px; }}
    .idx-outlook-table thead th {{ font-size: 12px; }}
    .idx-outlook-table tbody th {{ font-size: 13px; padding-left: 10px; }}
    .idx-outlook-table thead th.idx-corner,
    .idx-outlook-table tbody th {{ width: 14%; padding-left: 8px; }}
    .idx-outlook-table thead th:not(.idx-corner),
    .idx-outlook-table tbody td {{ width: 21.5%; }}
    .macro-bias-chart {{ height: 118px; }}
    .macro-bias-chart.is-200 {{ gap: 0; }}
    .macro-bias-chart.is-200 .macro-bias-bar {{ width: 1px; }}
    .macro-bias-wrap:has(.is-200) .vol20-axis {{ gap: 0; }}
    .ts-cnt-bars {{ height: 118px; gap: 1px; }}
    .ts-cnt-val {{ display: none !important; }}
    .ts-cnt-bar {{ width: 85%; max-width: none; }}
    .ts-cnt-axis {{ gap: 1px; margin-top: 8px; min-height: 20px; }}
    .ts-cnt-tick {{ height: 20px; }}
    .ts-cnt-tick span {{ font-size: 10px; }}
    .ts-hold-bars {{ height: 118px; gap: 1px; }}
    .ts-hold-val {{ display: none !important; }}
    .ts-hold-bar {{ width: 85%; max-width: none; }}
    .ts-hold-axis {{ gap: 1px; margin-top: 8px; min-height: 20px; }}
    .ts-hold-tick {{ height: 20px; }}
    .ts-hold-tick span {{ font-size: 10px; }}
    .sector-rank {{ font-size: 13px; }}
    .sector-name {{ font-size: 17px; }}
    .sector-stat {{ font-size: 13px; }}
    .sector-priority-pill {{ font-size: 12px; }}
    .sector-text {{ font-size: 14px; }}
    .sector-row {{ padding: 14px 14px; }}
    :root {{ --logic-gap: 10px; }}
    .sector-muted {{ font-size: 14px; }}
    .post-meta {{ font-size: 13px; }}
    .post-title {{ font-size: 15px; }}
    .post-summary {{ font-size: 14px; }}
    .news-empty {{ font-size: 14px; }}
    .event-month {{ font-size: 13px; }}
    .event-day {{ font-size: 13px; }}
    .event-label {{ font-size: 14px; }}
    .event-note {{ font-size: 13px; }}
    .event-block-title {{ font-size: 16px; }}
    .event-block-body {{ font-size: 14px; }}
    .fwd-cal-item {{ padding: 12px 0; gap: 5px; }}
    .fwd-cal-title {{
      font-size: 15px; line-height: 1.5;
      white-space: normal; overflow: visible; text-overflow: clip;
    }}
    .fwd-cal-venue {{ font-size: 14px; margin-top: 3px; }}
    .fwd-cal-note {{ font-size: 14px; margin-top: 3px; }}
    .fwd-cal-venue + .fwd-cal-note {{ margin-top: 2px; }}
    .fwd-cal-md {{ font-size: 16px; }}
    .fwd-cal-wd {{ font-size: 13px; }}
    .fwd-cal-sector {{ font-size: 12px; padding: 3px 9px; }}
    .fwd-cal-mark {{ width: 10px; height: 10px; }}
    .footer {{ font-size: 13px; }}
  }}

  @media print {{
    body {{ background: #fff; padding: 0; }}
    .hero-back {{ display: none; }}
    .hero-home {{ display: none; }}
    .section {{ box-shadow: none; break-inside: avoid; }}
  }}
</style>
</head>
<body>
<div class="page">

  <header class="hero">
    <div class="hero-title-row">
      <h1>复盘报告 · {ctx['title_date']}</h1>
      <a class="hero-home" href="https://mcxdcyy.github.io/market-report/" aria-label="返回首页" title="首页">
        <svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M3 10.5 12 3l9 7.5"/>
          <path d="M5.5 9.5V21h13V9.5"/>
          <path d="M9.5 21v-6.5h5V21"/>
        </svg>
      </a>
    </div>
    <div class="hero-meta">
      数据 {ctx['data_date']}（周{ctx['data_weekday']}）｜下一交易日 {ctx['next_date']}（周{ctx['next_weekday']}）
    </div>
    {macro_bias_html}
  </header>

  <!-- 1 大盘·风险指针（顶栏指数/量能 pill；2026-10-29 已删追高；原名大盘环境） -->
  <div class="section" id="sec-mkt">
    <div class="section-head">
      <div class="section-num">1</div>
      <div class="section-title">大盘·风险指针</div>
    </div>
    {_mkt_env_pills_html(ctx)}
    {vol20_html}
  </div>

  {sectors_and_fund_html}

  {event_and_post_html}

  <div class="footer">生成于 {ctx['generated']}</div>
</div>
</body>
</html>"""


def load_trend_means_200d() -> dict:
    """近200个交易日各维度强趋势占比均值（缓存 means_200d.json）。"""
    path = TREND_RESULT_DIR / "means_200d.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return data.get("means") or {}


def _trading_days_ending(as_of_d, n: int = 200) -> list:
    """截至 as_of 的近 n 个交易日（开盘啦量能日历，不读大盘表）。"""
    from trading_calendar import trading_days_ending

    days = trading_days_ending(as_of_d, n, refresh=False)
    if not days:
        raise RuntimeError(f"交易日日历不足：as_of={as_of_d} 需要近 {n} 日")
    return days


def load_trend_strength_block(
    as_of: datetime,
    latest_dt: datetime | None = None,
) -> dict:
    """模块「趋势强度」：全场+五维占比。优先读当日结果缓存；最新若干日可联网重算。"""
    as_of_d = as_of.date() if hasattr(as_of, "date") else as_of
    result_path = TREND_RESULT_DIR / f"{as_of_d.isoformat()}.json"
    block: dict | None = None
    if result_path.exists():
        try:
            block = json.loads(result_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            block = None
    if block is None:
        if compute_trend_strength is None:
            return {
                "as_of": as_of_d.isoformat(),
                "items": [],
                "note": "趋势强度模块未安装",
            }
        # 仅对接近最新交易日的报表自动全市场扫描（避免历史日重生成时无足够 K 线）
        allow_fetch = True
        if latest_dt is not None:
            latest_d = latest_dt.date() if hasattr(latest_dt, "date") else latest_dt
            allow_fetch = as_of_d >= latest_d - timedelta(days=3)
        if not allow_fetch:
            return {
                "as_of": as_of_d.isoformat(),
                "items": [],
                "note": "该日暂无趋势强度统计缓存",
            }
        block = compute_trend_strength(as_of_d, force=False, progress=True)

    # 近200日均值：仅在「最新交易日」报表时强制对齐 as_of 并重算；历史日只用现有缓存
    means: dict = {}
    latest_d = None
    if latest_dt is not None:
        latest_d = latest_dt.date() if hasattr(latest_dt, "date") else latest_dt
    is_latest = latest_d is None or as_of_d == latest_d
    if is_latest and ensure_means_200d is not None:
        try:
            days = _trading_days_ending(as_of_d, 200)
            means = ensure_means_200d(as_of_d, days, force=False, progress=True) or {}
        except Exception as exc:  # noqa: BLE001
            print(f"[trend-means] 更新失败，沿用缓存: {exc}")
            means = load_trend_means_200d()
    else:
        means = load_trend_means_200d()
    if means:
        block = dict(block)
        block["means_200d"] = means

    # 近120日全场强趋势占比：最新交易日刷新缓存；历史日从缓存截取至报表日
    _ensure_cnt = ensure_count_series_120d or ensure_count_series_30d
    if is_latest and _ensure_cnt is not None:
        try:
            days120 = _trading_days_ending(as_of_d, 120)
            count_series = _ensure_cnt(as_of_d, days120, force=False, progress=True) or []
            block = dict(block)
            block["count_series"] = count_series
        except Exception as exc:  # noqa: BLE001
            print(f"[trend-count] 更新失败: {exc}")
    elif not block.get("count_series"):
        cpath = TREND_RESULT_DIR / "count_series_120d.json"
        if not cpath.exists():
            cpath = TREND_RESULT_DIR / "count_series_30d.json"
        if cpath.exists():
            try:
                cdata = json.loads(cpath.read_text(encoding="utf-8"))
                daily = list(cdata.get("daily") or [])
                as_of_s = as_of_d.isoformat()
                # 缓存对齐当日，或覆盖至更晚日期时，截取 ≤ 报表日的近 120 条
                if daily and (
                    cdata.get("as_of") == as_of_s
                    or any(str(r.get("date") or "")[:10] == as_of_s for r in daily)
                ):
                    clipped = [
                        r for r in daily if str(r.get("date") or "")[:10] <= as_of_s
                    ][-120:]
                    if clipped:
                        block = dict(block)
                        block["count_series"] = clipped
            except json.JSONDecodeError:
                pass

    # 强趋势-次日承接：页面已删除（2026-10-11）；后台 hold_series 不再写入报表
    return block


def _render_ts_count_bars_html(
    series: list[dict],
    *,
    mean_200d: float | None = None,
) -> str:
    """强趋势占比柱图（近120交易日）；零轴=近200日均值（上红下绿）；纵轴按 |偏离| 约 90 分位定尺。

    meta：「横轴 M% · 今日 N%」（今日相对横轴均值上红下绿）。
    """
    if not series:
        return ""

    def _ratio(row: dict) -> float:
        if row.get("ratio") is not None:
            try:
                return float(row["ratio"])
            except (TypeError, ValueError):
                pass
        trend_n = int(row.get("trend") or 0)
        total_n = int(row.get("total") or 0)
        return (100.0 * trend_n / total_n) if total_n else 0.0

    ratios = [_ratio(d) for d in series]
    mean_f: float | None = None
    if mean_200d is not None:
        try:
            mean_f = float(mean_200d)
        except (TypeError, ValueError):
            mean_f = None

    base = float(mean_f) if mean_f is not None else 0.0
    if mean_f is not None:
        abs_deltas = [abs(r - base) for r in ratios]
        scale = _chase_robust_scale(abs_deltas, pct=0.90)
    else:
        scale = _chase_robust_scale(ratios, pct=0.90)
        base = 0.0
    if scale < 1e-9:
        scale = 1.0
    scale *= 1.08

    n_bars = len(series)
    tick_idxs = {0, n_bars - 1}
    if n_bars >= 8:
        tick_idxs.add(n_bars // 3)
        tick_idxs.add((2 * n_bars) // 3)
    if n_bars >= 60:
        tick_idxs.add(n_bars // 2)

    axis_title = (
        f' title="近200日均值 {base:.2f}%"'
        if mean_f is not None
        else ""
    )

    cols = []
    ticks = []
    for i, row in enumerate(series):
        r = ratios[i]
        n = int(row.get("trend") or 0)
        ds = str(row.get("date") or "")
        try:
            dt = datetime.strptime(ds[:10], "%Y-%m-%d")
            lab = f"{dt.month}/{dt.day}"
            wd = WEEKDAY[dt.weekday()]
        except ValueError:
            lab = ds[5:].replace("-", "/") if len(ds) >= 10 else ds
            wd = ""
        is_latest = i == n_bars - 1
        val_lab = f"{r:.1f}%"
        if mean_f is not None:
            delta = r - base
            h = min(50.0, abs(delta) / scale * 50.0)
            if delta >= 0:
                side = "pos"
            else:
                side = "neg"
            tip_mean = f" · 均值{base:.2f}%"
            tip_clip = " · 柱高已封顶" if abs(delta) > scale else ""
            bar = f'<div class="ts-cnt-bar {side}" style="height:{h:.1f}%"></div>'
        else:
            h = min(100.0, r / scale * 100.0) if scale > 0 else 0.0
            tip_mean = ""
            tip_clip = ""
            bar = (
                f'<div class="ts-cnt-bar pos" style="height:{h:.1f}%; '
                f'bottom:0; top:auto"></div>'
            )
        cols.append(
            f'''<div class="ts-cnt-col{" latest" if is_latest else ""}" title="{lab} 周{wd} · {val_lab}（{n}家）{tip_mean}{tip_clip}">
      <div class="ts-cnt-val">{val_lab}</div>
      <div class="ts-cnt-track"><div class="ts-cnt-zero"{axis_title}></div>{bar}</div>
    </div>'''
        )
        ticks.append(
            f'<div class="ts-cnt-tick{" show" if i in tick_idxs else ""}{" latest" if is_latest else ""}">'
            f'<span>{lab}</span></div>'
        )

    latest_r = ratios[-1] if ratios else 0.0
    today_txt = f"今日 {latest_r:.1f}%"
    if mean_f is not None:
        today_span = _meta_today_vs_mean_span(
            latest_r, base, today_txt, round_digits=1
        )
        meta = f"横轴 {base:.1f}% · {today_span}"
    else:
        meta = today_txt

    return f'''<div class="ts-cnt-wrap">
    <div class="ts-chart-head">
      <span class="ts-chart-title">强趋势占比</span>
      <span class="ts-chart-meta">{meta}</span>
    </div>
    <div class="ts-cnt-chart">
      <div class="ts-cnt-bars">{"".join(cols)}</div>
      <div class="ts-cnt-axis">{"".join(ticks)}</div>
    </div>
  </div>'''


def render_trend_strength_html(block: dict) -> str:
    items_all = block.get("items") or []
    if not items_all:
        note = block.get("note") or "暂无趋势强度数据"
        return f'<div class="news-empty">{note}</div>'

    # 结构占比页面只展示：全场 / 主板 / 创业板 / 科创板（已删北交所、ST）
    _TS_STRUCT_HIDE = frozenset({"bj", "st"})
    items = [it for it in items_all if (it.get("key") or "") not in _TS_STRUCT_HIDE]
    if not items:
        note = block.get("note") or "暂无趋势强度数据"
        return f'<div class="news-empty">{note}</div>'

    means_200d = block.get("means_200d") or load_trend_means_200d()
    all_mean = None
    try:
        raw_m = (means_200d.get("all") or {}).get("mean_ratio_pct")
        if raw_m is not None:
            all_mean = float(raw_m)
    except (TypeError, ValueError):
        all_mean = None
    count_chart = _render_ts_count_bars_html(
        block.get("count_series") or [], mean_200d=all_mean
    )

    def vs_mean_color(pct: float, mean: float | None) -> str:
        # 相对近200日均值：低于=绿、高于=红（A股惯例）
        if mean is None:
            return "#8e8e93"
        if pct > mean:
            return "#E53935"
        if pct < mean:
            return "#34C759"
        return "#FF9500"

    board_ratios = [
        float(it.get("ratio") or 0)
        for it in items
        if it.get("key") != "all" and int(it.get("total") or 0) > 0
    ]
    max_board_ratio = max(board_ratios) if board_ratios else None
    all_ratios = [float(it.get("ratio") or 0) for it in items if int(it.get("total") or 0) > 0]
    # 刻度默认固定 10%；若当日任一行超过 10%，则拉到当日最大值
    scale = max(10.0, max(all_ratios) if all_ratios else 10.0)

    lead_keys = {
        it.get("key")
        for it in items
        if it.get("key") != "all"
        and max_board_ratio is not None
        and int(it.get("total") or 0) > 0
        and abs(float(it.get("ratio") or 0) - max_board_ratio) < 1e-9
    }

    hbars = []
    for it in items:
        pct = float(it.get("ratio") or 0)
        key = it.get("key") or ""
        mean_info = (means_200d.get(key) or {}) if isinstance(means_200d, dict) else {}
        mean = mean_info.get("mean_ratio_pct")
        try:
            mean_f = float(mean) if mean is not None else None
        except (TypeError, ValueError):
            mean_f = None
        color = vs_mean_color(pct, mean_f)
        width = max(1.5, min(100.0, pct / scale * 100.0))
        row_cls = ["ts-hbar"]
        if key == "all":
            row_cls.append("ts-hbar-all")
            fill = None  # CSS 斜纹蓝
        elif key in lead_keys:
            row_cls.append("ts-hbar-lead")
            fill = color
        else:
            fill = color
        fill_style = f"width:{width:.1f}%;" + (f"background:{fill};" if fill else "")
        name = it.get("name", "")
        if key in lead_keys:
            name = f'{name}<span class="ts-lead-badge">最高</span>'
        trend_n = int(it.get("trend") or 0)
        total_n = int(it.get("total") or 0)
        mean_html = ""
        if mean_f is not None and mean_f > 0:
            mean_left = max(0.0, min(100.0, mean_f / scale * 100.0))
            mean_html = (
                f'<div class="ts-hbar-mean" style="left:{mean_left:.1f}%" '
                f'title="近200日均值 {mean_f:.2f}%"></div>'
            )
        hbars.append(
            f'''<div class="{" ".join(row_cls)}">
      <div class="ts-hbar-name">{name}</div>
      <div class="ts-hbar-track"><div class="ts-hbar-fill" style="{fill_style}"></div>{mean_html}</div>
      <div class="ts-hbar-pct" style="color:{color}">{pct:.1f}%</div>
      <div class="ts-hbar-cnt"><b>{trend_n}</b>/{total_n}</div>
    </div>'''
        )
    scale_note = (
        f"满格={scale:.0f}%"
        if abs(scale - round(scale)) < 1e-9
        else f"满格={scale:.1f}%"
    )
    if scale > 10.0 + 1e-9:
        scale_note += "（当日最大）"
    else:
        scale_note += "（默认）"
    chart = f'''<div class="ts-chart">
    <div class="ts-chart-head">
      <span class="ts-chart-title">强趋势-结构占比</span>
      <span class="ts-chart-meta">{scale_note}</span>
    </div>
    {"".join(hbars)}
  </div>'''

    # 页内：强趋势占比（近120日）→ 结构占比；脚注改在模块最末（百日新高之后，见模板）
    # 2026-10-29：已删「强趋势-成交额结构」
    return f"{count_chart}{chart}"


def load_macro_bias_block(
    as_of: datetime,
    latest_dt: datetime | None = None,
) -> dict:
    """表头「宏观·多空策略」：最新交易日重算；历史日读缓存。"""
    as_of_d = as_of.date() if hasattr(as_of, "date") else as_of
    latest_d = None
    if latest_dt is not None:
        latest_d = latest_dt.date() if hasattr(latest_dt, "date") else latest_dt
    if load_macro_bias is None:
        return {"as_of": as_of_d.isoformat(), "series": []}
    try:
        return load_macro_bias(
            as_of_d,
            latest=latest_d or as_of_d,
            force=False,
            progress=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[macro-bias] 加载失败: {exc}")
        return {"as_of": as_of_d.isoformat(), "series": [], "error": str(exc)}


def load_index_downtrend_block(
    as_of: datetime,
    latest_dt: datetime | None = None,
) -> dict:
    """大盘环境「指数大局观」：最新交易日重算；历史日读缓存。"""
    as_of_d = as_of.date() if hasattr(as_of, "date") else as_of
    latest_d = None
    if latest_dt is not None:
        latest_d = latest_dt.date() if hasattr(latest_dt, "date") else latest_dt
    if load_index_downtrend is None:
        return {"as_of": as_of_d.isoformat(), "indices": []}
    try:
        return load_index_downtrend(
            as_of_d,
            latest=latest_d or as_of_d,
            force=False,
            progress=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[index-down] 加载失败: {exc}")
        return {"as_of": as_of_d.isoformat(), "indices": [], "error": str(exc)}


def _index_cell_kind(cell: dict) -> str:
    """表内单元格三态（日线 B）：down / pending / flat。

    「走弱」仅为 60 分钟展示替换「-」，结论条仍按 flat。
    """
    status = str(cell.get("status") or "")
    label = str(cell.get("label") or "")
    if status == "pending" or label in ("=", "待确认"):
        return "pending"
    if label == "走弱":
        return "flat"
    if (
        status == "down"
        or label in ("下跌", "下跌通道")
        or cell.get("downtrend") is True
    ):
        return "down"
    return "flat"


def _index_day_cell_kinds(items: list, day: str) -> list[str]:
    """某日各指数单元格种类（与表内同口径）。"""
    kinds: list[str] = []
    for it in items:
        series = {
            str(s.get("date")): s
            for s in (it.get("series") or [])
            if isinstance(s, dict)
        }
        kinds.append(_index_cell_kind(series.get(day) or {}))
    return kinds


def _index_day_down_flags(items: list, day: str) -> list[bool]:
    """兼容旧调用：下跌或待确认均视为风险态。"""
    return [k in ("down", "pending") for k in _index_day_cell_kinds(items, day)]


# 大盘环境顶 pill：固定两项 · 好/中/不好都展示（与页内图表结论同源）
# 顺序：指数趋势 → 近30日成交金额
# 2026-10-29：由表头「短期」迁入大盘环境模块最上方；已删追高/昨追承接/强趋势承接 pill
# 表头只留长期宏观·多空策略


def _mkt_env_pills(ctx: dict) -> list[tuple[str, str]]:
    """返回 [(tone, label), ...]，tone ∈ ok/warn/bad/sys/cue-trend/cue-crowd/cue-hard。缺数据的项跳过。

    前置提示（与系统杠杆同系外框；2026-11-07 傍晚锁定）：
    - 两红 → 「关注趋势-锁仓」(cue-trend，钴蓝 #1d4ed8) —— 标签语义偏创趋势/20cm 弹性
    - 一红一绿（须叠加宏观做多/做空）：
        · 做多 · 正常·缩量 → 「关注趋势-隔日」(cue-trend，同锁仓钴蓝)
        · 其余一红一绿（做空·正常·缩量 / 做多或做空·部分·增量；宏观未定时亦然）
          → 「关注缩圈-抱团」(cue-crowd，石板灰蓝 #334155) —— 标签语义偏主板趋势池
    - 两绿 → 「难做-等机会」(cue-hard，紫) —— 语义=降低交易频率，非空仓死等
    - 「待次日确认」(warn) 不计入上述各档；待确认·增量不单开锁仓同级 cue
    若「指数风险-全下跌通道」且「量能-增量周期」→ 最前「系统杠杆风险」(sys，紫)；命中时不再叠 cue。
    """
    pills: list[tuple[str, str]] = []

    # 1) 指数趋势（与表下结论四档同一套文案）
    idx_sum = _index_outlook_sum_text(ctx.get("index_downtrend") or {})
    idx_tone = ""
    if idx_sum == "指数趋势正常":
        idx_tone = "ok"
        pills.append(("ok", "指数趋势正常"))
    elif idx_sum == "指数趋势正常（待次日确认）":
        idx_tone = "warn"
        pills.append(("warn", "指数趋势正常（待次日确认）"))
    elif idx_sum == "指数异常-部分下跌通道":
        idx_tone = "bad"
        pills.append(("bad", "指数异常-部分下跌通道"))
    elif idx_sum == "指数风险-全下跌通道":
        idx_tone = "bad"
        pills.append(("bad", "指数风险-全下跌通道"))

    # 2) 近30日成交金额（只看末日柱色；与图下量能标签同文案）
    vol30 = ctx.get("vol20_bars") or []
    vol_expand = bool(vol30) and vol30[-1].get("tag") == "up"
    vol_tone = ""
    if vol30:
        if vol_expand:
            vol_tone = "ok"
            pills.append(("ok", "量能-增量周期"))
        else:
            vol_tone = "bad"
            pills.append(("bad", "量能-缩量周期"))

    # 3) 前置：系统杠杆优先；否则双红 / 一红一绿（含宏观） / 两绿 cue
    if idx_sum == "指数风险-全下跌通道" and vol_expand:
        pills.insert(0, ("sys", "系统杠杆风险"))
    elif idx_tone == "ok" and vol_tone == "ok":
        pills.insert(0, ("cue-trend", "关注趋势-锁仓"))
    elif {idx_tone, vol_tone} == {"ok", "bad"}:
        # 正常·缩量 = 指数 ok + 量能缩；部分·增量 = 指数 bad + 量能增
        macro = _macro_bias_regime((ctx.get("macro_bias") or {}).get("series") or [])
        normal_shrink = idx_tone == "ok" and vol_tone == "bad"
        if macro == "long" and normal_shrink:
            pills.insert(0, ("cue-trend", "关注趋势-隔日"))
        else:
            pills.insert(0, ("cue-crowd", "关注缩圈-抱团"))
    elif idx_tone == "bad" and vol_tone == "bad":
        pills.insert(0, ("cue-hard", "难做-等机会"))

    return pills


def _mkt_env_pills_html(ctx: dict) -> str:
    """大盘环境模块标题下、图表上：指数/量能 pill（条件命中时含系统杠杆 / 趋势·缩圈·难做 cue）。"""
    pills = [
        f'<span class="pill {tone}">{label}</span>'
        for tone, label in _mkt_env_pills(ctx)
    ]
    if not pills:
        return ""
    return f'<div class="mkt-env-pills" aria-label="大盘·风险指针标签">{"".join(pills)}</div>'


def _index_outlook_sum_text(block: dict) -> str:
    """短期指数趋势表下结论条（按日线 B 当日状态四档，不用昨今切换）：

    1. 全「-」/「走弱」→ 指数趋势正常
    2. 仅有「-」/「走弱」与「=」（无下跌）→ 指数趋势正常（待次日确认）
    3. 至少一个「下跌」且非四个都是「下跌」→ 指数异常-部分下跌通道
    4. 四个都是「下跌」→ 指数风险-全下跌通道
    """
    items = block.get("indices") or []
    days = [str(d) for d in (block.get("days") or [])]
    if not items or not days:
        return ""
    kinds = _index_day_cell_kinds(items, days[-1])
    if not kinds:
        return ""
    n_down = sum(1 for k in kinds if k == "down")
    n_pending = sum(1 for k in kinds if k == "pending")
    n = len(kinds)
    if n_down == 0 and n_pending == 0:
        return "指数趋势正常"
    if n_down == 0 and n_pending > 0:
        return "指数趋势正常（待次日确认）"
    if n_down == n:
        return "指数风险-全下跌通道"
    return "指数异常-部分下跌通道"


def _render_macro_bias_one(
    series: list[dict],
    *,
    window_label: str,
    chart_mod: str,
) -> str:
    """单张宏观·多空策略柱图（近200日 · chart_mod=is-200）。

    表头扁平：标题 → 柱图 → 做多/做空周期标签 → 周期结论条（图下方；2026-10-29）。
    """
    if not series:
        return ""
    n = len(series)
    tick_idxs = {0, n - 1}
    if n > 2:
        tick_idxs.add(n // 3)
        tick_idxs.add((2 * n) // 3)
    cols: list[str] = []
    ticks: list[str] = []
    for i, row in enumerate(series):
        d = str(row.get("date") or "")
        score = int(row.get("sum") or 0)
        is_latest = i == n - 1
        h = min(50.0, abs(score) / 3.0 * 50.0)
        bar = ""
        if score > 0:
            bar = f'<div class="macro-bias-bar pos" style="height:{h:.1f}%"></div>'
        elif score < 0:
            bar = f'<div class="macro-bias-bar neg" style="height:{h:.1f}%"></div>'
        md = d[5:].replace("-", "/") if len(d) >= 10 else d
        sh = int(row.get("sh") or 0)
        sz = int(row.get("sz") or 0)
        cy = int(row.get("cy") or 0)
        tip = f"{md} · 叠加 {score:+d}（上证{sh:+d} 深成{sz:+d} 创业板{cy:+d}）"
        cols.append(
            f'<div class="macro-bias-col{" latest" if is_latest else ""}" title="{tip}">{bar}</div>'
        )
        ticks.append(
            f'<div class="vol20-tick{" show" if i in tick_idxs else ""}{" latest" if is_latest else ""}">'
            f"<span>{md if i in tick_idxs else ''}</span></div>"
        )
    last = series[-1]
    today = int(last.get("sum") or 0)
    today_cls = "meta-today up" if today > 0 else ("meta-today down" if today < 0 else "")
    today_html = (
        f'<span class="{today_cls}">{today:+d}</span>' if today_cls else f"{today:+d}"
    )
    tags_html = _macro_bias_cycle_tags_html(series)
    cycle_html = _module_sum_html(_macro_bias_cycle_text(series))
    # 顺序：图名 → 柱图 → 周期标签 → 结论条（标签在图下）
    return f'''<div class="macro-bias-wrap" aria-label="宏观·多空策略">
  <div class="vol20-head">
    <div class="vol20-title">宏观·多空策略</div>
    <div class="vol20-meta">{window_label} · 今日 {today_html}</div>
  </div>
  <div class="macro-bias-plot">
    <div class="macro-bias-chart {chart_mod}" aria-label="宏观多空策略 {window_label}">
      <div class="macro-bias-zero"></div>
      {''.join(cols)}
    </div>
    <div class="vol20-axis">{''.join(ticks)}</div>
  </div>
  {tags_html}
  {cycle_html}
</div>'''


def render_macro_bias_html(block: dict) -> str:
    """表头：近200日宏观·多空策略；周期标签与结论条均在图下；无分层外框。"""
    series = [s for s in (block.get("series") or []) if isinstance(s, dict)]
    if not series:
        return ""
    return _render_macro_bias_one(
        series[-200:] if len(series) > 200 else series,
        window_label="近200日",
        chart_mod="is-200",
    )


def render_index_outlook_html(block: dict) -> str:
    """大盘·风险指针：短期指数趋势 · 近10日对比表。

    主口径=日线 B：下跌 / =（待次日确认）/ - / 走弱；表下结论按 B 合成。
    仅当 B 全- 且 60 分钟 A 已部分/全下跌时，结论条前加前置预警 tip（两条都保留）。
    """
    items = block.get("indices") or []
    days = [str(d) for d in (block.get("days") or [])]
    if not items or not days:
        return ""

    head_cells = ['<th class="idx-corner">日期</th>']
    for it in items:
        name = it.get("name") or "—"
        head_cells.append(f"<th>{name}</th>")

    series_maps: list[dict[str, dict]] = []
    for it in items:
        series = it.get("series") or []
        series_maps.append(
            {str(s.get("date")): s for s in series if isinstance(s, dict)}
        )

    body_rows: list[str] = []
    for i, d in enumerate(days):
        md = d[5:].replace("-", "/") if len(d) >= 10 else d
        latest = i == len(days) - 1
        row_cls = ' class="latest"' if latest else ""
        tds = [f'<th scope="row"{row_cls}>{md}</th>']
        for smap in series_maps:
            cell = smap.get(d) or {}
            status = str(cell.get("status") or "")
            label = cell.get("label")
            a_weak = bool(cell.get("a_downtrend")) or str(
                cell.get("a_status") or ""
            ) == "down"
            if label is None:
                if status == "pending":
                    label = "="
                elif status == "down":
                    label = "下跌"
                elif a_weak:
                    label = "走弱"
                else:
                    label = "-"
            label = str(label)
            if status == "pending" or label in ("=", "待确认"):
                tds.append('<td class="pending">=</td>')
            elif status == "down" or label in ("下跌", "下跌通道"):
                tds.append('<td class="down">下跌</td>')
            elif label == "走弱" or (
                a_weak and label in ("-", "走弱") and status not in ("down", "pending")
            ):
                # 日线非下跌非=时，60 分钟转弱 → 展示「走弱」（替代「-」）
                tds.append('<td class="a-weak">走弱</td>')
            else:
                tds.append('<td class="flat">-</td>')
        body_rows.append(f"<tr{row_cls}>{''.join(tds)}</tr>")

    warn_html = ""
    if block.get("early_warn"):
        warn_txt = str(block.get("early_warn_text") or "").strip()
        if not warn_txt:
            weak = [
                str(it.get("name") or "")
                for it in items
                if it.get("a_downtrend")
            ]
            weak = [n for n in weak if n]
            if weak:
                warn_txt = (
                    f"前置预警：{'、'.join(weak)}60分钟已转弱，日线下跌趋势尚未确认。"
                )
        if warn_txt:
            warn_html = _module_sum_html(warn_txt, tone="tip")
    sum_html = _module_sum_html(_index_outlook_sum_text(block))
    return (
        '<div class="idx-outlook-wrap">'
        '<div class="vol20-head">'
        '<span class="vol20-title">短期指数趋势</span>'
        '<span class="vol20-meta">近10日</span>'
        "</div>"
        '<div class="idx-outlook-scroll">'
        '<table class="idx-outlook-table">'
        f'<thead><tr>{"".join(head_cells)}</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody>'
        "</table>"
        "</div>"
        f"{warn_html}"
        f"{sum_html}"
        "</div>"
    )


def load_chase_sentiment_block(
    as_of: datetime,
    latest_dt: datetime | None = None,
) -> dict:
    """模块「资金追高情绪」：优先读缓存；最新交易日可重算。"""
    as_of_d = as_of.date() if hasattr(as_of, "date") else as_of
    result_path = BASE / "chase_sentiment_results" / f"{as_of_d.isoformat()}.json"
    latest_d = None
    if latest_dt is not None:
        latest_d = latest_dt.date() if hasattr(latest_dt, "date") else latest_dt
    is_latest = latest_d is None or as_of_d == latest_d

    if result_path.exists() and not is_latest:
        try:
            return json.loads(result_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    if result_path.exists() and is_latest:
        try:
            cached = json.loads(result_path.read_text(encoding="utf-8"))
            pb = (
                (cached.get("groups") or {})
                .get("main", {})
                .get("metrics", {})
                .get("pullback", {})
            )
            money = (
                (cached.get("groups") or {})
                .get("main", {})
                .get("metrics", {})
                .get("money", {})
            )
            loss = (
                (cached.get("groups") or {})
                .get("main", {})
                .get("metrics", {})
                .get("loss", {})
            )
            count_m = (
                (cached.get("groups") or {})
                .get("main", {})
                .get("metrics", {})
                .get("count", {})
            )
            dip = cached.get("dip_buy") or {}
            lock = cached.get("dip_lock") or {}
            if (
                cached.get("as_of") == as_of_d.isoformat()
                and cached.get("groups")
                and int(cached.get("schema") or 0) >= 19
                and int(cached.get("effect_days") or 0) >= 120
                and pb.get("mean_200d") is not None
                and money.get("mean_200d") is not None
                and loss.get("mean_200d") is not None
                and count_m.get("mean_200d") is not None
                and dip.get("mean_200d") is not None
                and lock.get("mean_200d") is not None
                and isinstance(dip.get("series"), list)
                and isinstance(lock.get("series"), list)
            ):
                return cached
        except json.JSONDecodeError:
            pass

    if not is_latest:
        return {
            "as_of": as_of_d.isoformat(),
            "groups": {},
            "note": "该日暂无资金追高情绪缓存",
        }

    if compute_chase_sentiment is None:
        return {"as_of": as_of_d.isoformat(), "groups": {}, "note": "资金追高情绪模块未安装"}
    return compute_chase_sentiment(as_of_d, force=False, progress=True)


def _chase_robust_scale(abs_deltas: list[float], *, pct: float = 0.90) -> float:
    """纵轴尺度取 |偏离| 的高分位，避免少数极端日把其余柱压成一条线。"""
    xs = sorted(float(x) for x in abs_deltas if x is not None)
    if not xs:
        return 1.0
    if len(xs) == 1:
        return max(xs[0], 1e-9)
    idx = (len(xs) - 1) * pct
    lo = int(idx)
    hi = min(lo + 1, len(xs) - 1)
    frac = idx - lo
    p = xs[lo] * (1.0 - frac) + xs[hi] * frac
    # 分位过小时退回中位数，保证常见波动可见
    mid = xs[len(xs) // 2]
    return max(p, mid, 1e-9)


def _render_chase_count_chart(
    title: str,
    series: list[dict],
    *,
    baseline: float | None = None,
) -> str:
    """追高活跃度柱图：柱高为**单日**合计原始家数（试看；原近5日均值）；零轴=近200日均值。

    图下方标签与柱高同口径：当日原始家数 ≥ 近200日均值 →「活跃周期」；否则「不活跃周期」。
    纵轴按 |偏离均值| 的约 90 分位定尺，极端日柱高封顶，避免压扁其余交易日。
    """
    vals = [float(x["value"]) for x in series if x.get("value") is not None]
    if not vals:
        return f'''<div class="chase-chart">
    <div class="chase-chart-head">
      <span class="chase-chart-title">{title}</span>
      <span class="chase-chart-meta">无样本</span>
    </div>
    <div class="news-empty">该窗口暂无追高样本</div>
  </div>'''

    base = float(baseline) if baseline is not None else 0.0
    if baseline is not None:
        abs_deltas = [abs(v - base) for v in vals]
        scale = _chase_robust_scale(abs_deltas, pct=0.90)
    else:
        # 无均值时退回自底部起柱的旧尺度（不应常态触发）
        scale = _chase_robust_scale(vals, pct=0.90)
        base = 0.0
    if scale < 1e-9:
        scale = 1.0
    scale *= 1.08

    n_bars = len(series)
    tick_idxs = {0, n_bars - 1}
    if n_bars >= 8:
        tick_idxs.add(n_bars // 3)
        tick_idxs.add((2 * n_bars) // 3)
    if n_bars >= 60:
        tick_idxs.add(n_bars // 2)

    axis_title = (
        f' title="近200日均值 {base:.1f}家"'
        if baseline is not None
        else ""
    )

    cols = []
    ticks = []
    for i, row in enumerate(series):
        raw = row.get("value")
        ds = str(row.get("date") or "")
        try:
            dt = datetime.strptime(ds[:10], "%Y-%m-%d")
            lab = f"{dt.month}/{dt.day}"
            wd = WEEKDAY[dt.weekday()]
        except ValueError:
            lab = ds[5:].replace("-", "/") if len(ds) >= 10 else ds
            wd = ""
        is_latest = i == n_bars - 1
        if raw is None:
            cols.append(
                f'''<div class="chase-col{" latest" if is_latest else ""}" title="{lab} 无样本">
      <div class="chase-val">—</div>
      <div class="chase-track"><div class="chase-zero"{axis_title}></div></div>
    </div>'''
            )
        else:
            v = float(raw)
            if baseline is not None:
                delta = v - base
                h = min(50.0, abs(delta) / scale * 50.0)
                if delta >= 0:
                    bar = f'<div class="chase-bar pos" style="height:{h:.1f}%"></div>'
                    tag = "pos"
                else:
                    bar = f'<div class="chase-bar neg" style="height:{h:.1f}%"></div>'
                    tag = "neg"
            else:
                h = min(100.0, v / scale * 100.0)
                bar = f'<div class="chase-bar" style="height:{h:.1f}%; bottom:0; top:auto"></div>'
                tag = ""
            if abs(v - round(v)) < 1e-9:
                val_lab = f"{int(round(v))}"
            else:
                val_lab = f"{v:.1f}"
            tip_mean = f" · 均值{base:.1f}家" if baseline is not None else ""
            tip_clip = ""
            if baseline is not None and abs(v - base) > scale:
                tip_clip = " · 柱高已封顶"
            cols.append(
                f'''<div class="chase-col{" latest" if is_latest else ""}" title="{lab} 周{wd} · {val_lab}家{tip_mean}{tip_clip}">
      <div class="chase-val{" " + tag if tag else ""}">{val_lab}</div>
      <div class="chase-track"><div class="chase-zero"{axis_title}></div>{bar}</div>
    </div>'''
            )
        ticks.append(
            f'<div class="chase-tick{" show" if i in tick_idxs else ""}{" latest" if is_latest else ""}">'
            f'<span>{lab}</span></div>'
        )

    last = next((x for x in reversed(series) if x.get("value") is not None), None)
    today_n: float | None = None
    if last:
        lv = float(last.get("n_raw") if last.get("n_raw") is not None else last["value"])
        today_n = float(int(round(lv)))
        latest_lab = f"{int(today_n)} 家"
    else:
        latest_lab = "—"
    if baseline is not None:
        mean_n = float(int(round(base)))
        today_span = _meta_today_vs_mean_span(
            today_n, mean_n, f"今日 {latest_lab}", round_digits=0
        )
        meta_txt = f"横轴 {int(mean_n)} 家 · {today_span}"
    else:
        meta_txt = f"今日 {latest_lab}"

    # 单日原始家数 vs 近200日均值 → 活跃周期 / 不活跃周期（与柱高同口径）
    act_tags_html = ""
    if baseline is not None:
        last_n: float | None = None
        for row in reversed(series):
            raw_n = row.get("n_raw")
            if raw_n is None:
                continue
            try:
                last_n = float(raw_n)
            except (TypeError, ValueError):
                continue
            break
        if last_n is not None:
            if last_n >= float(baseline):
                pill = '<span class="pill ok">活跃周期</span>'
                sum_html = _module_sum_html(
                    "追高活跃：积极做多。——多锁仓。"
                )
            else:
                pill = '<span class="pill bad">不活跃周期</span>'
                sum_html = _module_sum_html(
                    "追高不活跃：冲高容易回落。——主动卖出。"
                )
            act_tags_html = f'<div class="chart-tags vol20-tags">{pill}</div>{sum_html}'

    return f'''<div class="chase-chart">
    <div class="chase-chart-head">
      <span class="chase-chart-title">{title}</span>
      <span class="chase-chart-meta">{meta_txt}</span>
    </div>
    <div class="chase-plot">
      <div class="chase-bars">{"".join(cols)}</div>
      <div class="chase-axis">{"".join(ticks)}</div>
    </div>
    {act_tags_html}
  </div>'''


def _merge_chase_count_series(groups: dict) -> tuple[list[dict], float | None]:
    """主板+创板追高数量按日相加 → 追高活跃度序列与近200日均值。

    柱高 value = **单日**合计原始家数（试看；原近5日均值）；
    n_raw = 当日合计原始家数。
    近200日均值仍按**当日原始家数**（与活跃周期标签口径一致）。
    """
    bar_days = 1
    main_m = ((groups.get("main") or {}).get("metrics") or {}).get("count") or {}
    cyb_m = ((groups.get("cyb") or {}).get("metrics") or {}).get("count") or {}
    main_ser = main_m.get("series") or []
    cyb_ser = cyb_m.get("series") or []
    by_cyb = {str(x.get("date") or "")[:10]: x for x in cyb_ser}

    merged: list[dict] = []
    for row in main_ser:
        ds = str(row.get("date") or "")[:10]
        other = by_cyb.get(ds) or {}
        try:
            v1 = float(row["value"]) if row.get("value") is not None else None
        except (TypeError, ValueError):
            v1 = None
        try:
            v2 = float(other["value"]) if other.get("value") is not None else None
        except (TypeError, ValueError):
            v2 = None
        # 缓存里 value 可能已是家数；优先用 n_raw 作为当日原始
        try:
            r1 = row.get("n_raw")
            n1 = int(r1) if r1 is not None else (int(v1) if v1 is not None else 0)
        except (TypeError, ValueError):
            n1 = int(v1) if v1 is not None else 0
        try:
            r2 = other.get("n_raw")
            n2 = int(r2) if r2 is not None else (int(v2) if v2 is not None else 0)
        except (TypeError, ValueError):
            n2 = int(v2) if v2 is not None else 0
        if v1 is None and v2 is None and row.get("n_raw") is None and other.get("n_raw") is None:
            n_raw = None
        else:
            n_raw = n1 + n2
        n = int(row.get("n") or 0) + int(other.get("n") or 0)
        merged.append({"date": ds, "n": n, "n_raw": n_raw})

    # 柱高：单日原始家数（bar_days=1；改回多日均时改 bar_days）
    out: list[dict] = []
    for i, row in enumerate(merged):
        window: list[float] = []
        for k in range(bar_days):
            j = i - k
            if j < 0:
                break
            raw = merged[j].get("n_raw")
            if raw is None:
                continue
            window.append(float(raw))
        if not window:
            val = None
        elif bar_days == 1:
            val = float(window[0])
        else:
            val = round(sum(window) / len(window), 1)
        out.append(
            {
                "date": row["date"],
                "value": val,
                "n": row["n"],
                "n_raw": row["n_raw"],
            }
        )

    baseline: float | None = None
    try:
        m1 = main_m.get("mean_200d")
        m2 = cyb_m.get("mean_200d")
        if m1 is not None and m2 is not None:
            baseline = float(m1) + float(m2)
        elif m1 is not None:
            baseline = float(m1)
        elif m2 is not None:
            baseline = float(m2)
    except (TypeError, ValueError):
        baseline = None
    return out, baseline


def render_chase_sentiment_html(block: dict) -> str:
    # 2026-10-29：页面已删追高活跃度（图/标签/结论/表头 pill）与昨追承接等；
    # 后台 chase_sentiment 仍可算，本函数固定不渲染。
    return ""


def load_fund_recognition_block(
    as_of: datetime,
    latest_dt: datetime | None = None,
) -> dict:
    """模块「板块-资金认可度」：优先读缓存；最新交易日可联网重算。"""
    as_of_d = as_of.date() if hasattr(as_of, "date") else as_of
    result_path = BASE / "fund_recognition_results" / f"{as_of_d.isoformat()}.json"
    latest_d = None
    if latest_dt is not None:
        latest_d = latest_dt.date() if hasattr(latest_dt, "date") else latest_dt
    is_latest = latest_d is None or as_of_d == latest_d

    if result_path.exists() and not is_latest:
        try:
            return json.loads(result_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    if not is_latest:
        return {
            "as_of": as_of_d.isoformat(),
            "items": [],
            "note": "该日暂无板块-资金认可度缓存",
        }

    if compute_fund_recognition is None:
        return {"as_of": as_of_d.isoformat(), "items": [], "note": "板块-资金认可度模块未安装"}
    # 最新交易日每次强制重算：成交额走 QQ 日 K 刷新，不沿用可能盘中/异源的旧 K 线缓存
    return compute_fund_recognition(as_of_d, force=True, progress=True)


def _fund_pool_codes(it: dict) -> list[str]:
    """与柱图同一套建池后累计 codes（含 3 亿以下）。

    近2日>3亿去重≥15 起建；建池首日含前一日涨停，更早门槛前涨停不在此列。供「核心个股」使用。
    """
    raw = it.get("codes")
    if isinstance(raw, list) and raw:
        return [str(c).zfill(6) for c in raw if c]
    return []


def render_fund_recognition_html(block: dict) -> str:
    # 永久排除（勿改）：名称含 ST；并购重组 / 实控人变更；
    # 季报 / 中报 / 半年报 / 年报类（如三季报增长、中报增长、年报增长）
    FUND_EXCLUDE_NAMES = frozenset({"并购重组", "实控人变更"})
    FUND_EXCLUDE_REPORT_KW = ("季报", "中报", "半年报", "年报")
    try:
        from em_stock_rank import (
            core_stocks_from_pool as em_core_stocks_from_pool,
            fetch_and_cache_ranks,
        )
    except ImportError:  # noqa: BLE001
        em_core_stocks_from_pool = None  # type: ignore
        fetch_and_cache_ranks = None  # type: ignore
    try:
        from ths_hot_list import (
            core_stocks_from_pool as ths_core_stocks_from_pool,
            fetch_and_cache_hour,
        )
    except ImportError:  # noqa: BLE001
        ths_core_stocks_from_pool = None  # type: ignore
        fetch_and_cache_hour = None  # type: ignore

    def _is_excluded_sector(name: str) -> bool:
        n = (name or "").strip()
        if n in FUND_EXCLUDE_NAMES:
            return True
        if any(k in n for k in FUND_EXCLUDE_REPORT_KW):
            return True
        return "ST" in n.upper()

    def _today_pct(it: dict) -> float | None:
        series = it.get("series") or []
        if not series:
            return None
        pct = (series[-1] or {}).get("pct")
        return None if pct is None else float(pct)

    def _below_50_streak_from_end(series: list) -> int:
        """自报表日起往前，连续「占比<50%」天数（无样本日视为未达50%）。

        首次上榜前、以及尚未达到「3亿以上≥10」起画门槛的日子不计入。
        """
        streak = 0
        for pt in reversed(series):
            if pt.get("before_debut") or pt.get("before_amt10"):
                break
            pct = pt.get("pct")
            if pct is not None and float(pct) >= 50.0:
                break
            streak += 1
        return streak

    # 展示过滤：池内个股数 < 10 不展示；永久排除 ST / 并购重组 / 实控人变更 /
    # 季报·中报·半年报·年报类；报表当日（序列末日）3亿以上家数严格 < 10 不展示整张板块柱图；
    # 建池起画后峰值 n_amt：当日 n_amt < 峰值×60% 不展示；
    # 自报表日起连续 10 个交易日占比均 <50% 不展示
    items = []
    for it in block.get("items") or []:
        if _is_excluded_sector(str(it.get("name") or "")):
            continue
        if int(it.get("pool_n") or 0) < 10:
            continue
        series = it.get("series") or []
        if not series:
            continue
        last = series[-1] or {}
        today_n = int(last.get("n_amt") or 0)
        if today_n < 10:
            continue
        peak_n = 0
        for pt in series:
            if pt.get("before_debut") or pt.get("before_amt10"):
                continue
            peak_n = max(peak_n, int(pt.get("n_amt") or 0))
        if peak_n > 0 and today_n < peak_n * 0.6:
            continue
        if _below_50_streak_from_end(series) >= 10:
            continue
        items.append(it)

    # 排序：先按当日 3 亿以上家数降序；家数相同再按当日占比降序
    def _today_n_amt(it: dict) -> int:
        series = it.get("series") or []
        if not series:
            return 0
        return int((series[-1] or {}).get("n_amt") or 0)

    def _sort_key(it: dict):
        tp = _today_pct(it)
        pct_key = float(tp) if tp is not None else -1.0
        return (-_today_n_amt(it), -pct_key, str(it.get("name") or ""))

    items.sort(key=_sort_key)

    if not items:
        # 无符合展示条件的柱图 → 整模块不渲染（由模板跳过 #sec-fund）
        return ""

    # 核心个股：同花顺小时榜优先（池内按榜内名次）；不足 5 再用东财全市场名次补足
    as_of_s = str(block.get("as_of") or "")[:10] or None
    pool_all: set[str] = set()
    for it in items:
        pool_all.update(_fund_pool_codes(it))

    ths_rows: list = []
    if ths_core_stocks_from_pool is not None and fetch_and_cache_hour is not None:
        try:
            ths_rows = fetch_and_cache_hour(as_of=as_of_s, progress=True)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"同花顺小时榜未就绪，板块核心个股无法生成: {exc}"
            ) from exc

    need_em_fill = False
    if ths_core_stocks_from_pool is not None and ths_rows:
        for it in items:
            hit = ths_core_stocks_from_pool(_fund_pool_codes(it), ths_rows, top_n=5)
            if len(hit) < 5:
                need_em_fill = True
                break
    else:
        need_em_fill = True

    em_ranks: dict = {}
    if need_em_fill:
        if em_core_stocks_from_pool is None or fetch_and_cache_ranks is None:
            raise RuntimeError(
                "同花顺小时榜不足 5 只，需东财名次补足，但 em_stock_rank 不可用"
            )
        try:
            em_ranks = fetch_and_cache_ranks(pool_all, as_of=as_of_s, progress=True)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"东财个股人气名次未就绪，无法补足板块核心个股: {exc}"
            ) from exc

    def _core_stocks_ths_then_em(pool_codes: list[str], *, top_n: int = 5) -> list[dict]:
        picked: list[dict] = []
        if ths_core_stocks_from_pool is not None and ths_rows:
            picked = ths_core_stocks_from_pool(pool_codes, ths_rows, top_n=top_n)
        if len(picked) >= top_n:
            return picked[:top_n]
        if em_core_stocks_from_pool is None or not em_ranks:
            return picked
        used = {str(c.get("code") or "").zfill(6) for c in picked}
        rest = [c for c in pool_codes if str(c).zfill(6) not in used]
        fill = em_core_stocks_from_pool(rest, em_ranks, top_n=top_n - len(picked))
        return picked + fill

    def _fund_bar_chart(
        series: list,
        *,
        value_key: str,
        count_key: str,
        count_label: str,
        empty_no_sample: str,
        value_title_fmt,
    ) -> tuple[str, str, str]:
        """返回 (cols_html, ticks_html, count_row_html)。"""
        n = len(series)
        tick_idx = {0, n - 1}
        if n >= 4:
            tick_idx.add(n // 3)
            tick_idx.add((2 * n) // 3)
        cols: list[str] = []
        ticks: list[str] = []
        count_nums: list[str] = []
        for i, pt in enumerate(series):
            val = pt.get(value_key)
            cnt = int(pt.get(count_key) or 0)
            is_latest = i == n - 1
            before_debut = bool(pt.get("before_debut"))
            before_amt10 = bool(pt.get("before_amt10"))
            if before_debut:
                bar = '<div class="fund-bar empty" style="height:0"></div>'
                title = f'{pt.get("date", "")} · 尚未上榜'
            elif before_amt10:
                bar = '<div class="fund-bar empty" style="height:0"></div>'
                title = (
                    f'{pt.get("date", "")} · 3亿以上未满10'
                    f'（{cnt}）· 起画前'
                )
            elif val is None:
                bar = '<div class="fund-bar empty" style="height:0"></div>'
                title = f'{pt.get("date", "")} · {empty_no_sample}'
            else:
                h = max(0.0, min(100.0, float(val)))
                level = "strong" if float(val) > 50.0 else "weak"
                bar = f'<div class="fund-bar {level}" style="height:{h:.1f}%"></div>'
                title = value_title_fmt(pt, float(val), cnt)
            cols.append(
                f'<div class="fund-col{" latest" if is_latest else ""}" title="{title}">'
                f'<div class="fund-bar-track">{bar}</div></div>'
            )
            show = i in tick_idx
            lab = ""
            if show:
                ds = str(pt.get("date") or "")
                lab = ds[5:] if len(ds) >= 10 else ds
            ticks.append(
                f'<div class="fund-tick{" show" if show else ""}{" latest" if is_latest else ""}">'
                f'{f"<span>{lab}</span>" if show else ""}</div>'
            )
            if before_debut:
                count_nums.append(
                    f'<div class="fund-amt-n before" '
                    f'title="{pt.get("date", "")} · 尚未上榜"></div>'
                )
            elif before_amt10:
                count_nums.append(
                    f'<div class="fund-amt-n before" '
                    f'title="{pt.get("date", "")} · 3亿以上未满10（{cnt}）"></div>'
                )
            else:
                zero_cls = " zero" if cnt <= 0 else ""
                latest_cls = " latest" if is_latest else ""
                count_nums.append(
                    f'<div class="fund-amt-n{latest_cls}{zero_cls}" '
                    f'title="{pt.get("date", "")} · {count_label} {cnt}">{cnt}</div>'
                )
        return "".join(cols), "".join(ticks), "".join(count_nums)

    cards = []
    for it in items:
        series = it.get("series") or []
        if not series:
            continue
        cols, ticks, amt_nums = _fund_bar_chart(
            series,
            value_key="pct",
            count_key="n_amt",
            count_label="3亿以上",
            empty_no_sample="无样本",
            value_title_fmt=lambda pt, val, cnt: (
                f'{pt.get("date", "")} · 占比{val:.1f}%'
                f'（{int(pt.get("n_ok") or 0)}/{cnt}）· 3亿以上 {cnt} 只'
            ),
        )
        last_pt = series[-1] or {}
        today = last_pt.get("pct")
        today_amt = int(last_pt.get("n_amt") or 0)
        pct_pill = ""
        if today is not None:
            today_f = float(today)
            cls = "ok" if today_f > 50.0 else "bad"
            # 占比 pill 直接挂在 .fund-core 网格右上角（勿再套 chart-tags，避免换行/下沉）
            pct_pill = f'<span class="pill fund-core-pct {cls}">占比 {today_f:.1f}%</span>'
        meta = (
            f'共 {it.get("pool_n", 0)} 只 · '
            f'3亿以上 {today_amt} 只'
        )
        # 核心个股套件：同花顺小时榜优先，不足 5 用东财全市场名次补足（含 3 亿以下）
        # 版式：柱图下方一整块；上行左「核心个股」右占比 pill（grid 强制同行），下行 chip
        chips_html = ""
        show_core = False
        if ths_core_stocks_from_pool is not None or em_core_stocks_from_pool is not None:
            show_core = True
            pool_codes = _fund_pool_codes(it)
            core = _core_stocks_ths_then_em(pool_codes, top_n=5)
            if core:
                chips = "".join(
                    f'<span class="fund-core-chip">{c.get("name") or c.get("code") or ""}</span>'
                    for c in core
                )
            else:
                chips = '<span class="fund-core-chip empty">暂无人气名次</span>'
            chips_html = f'<div class="fund-core-list">{chips}</div>'
        after_html = ""
        if show_core or pct_pill:
            k_html = '<div class="fund-core-k">核心个股</div>' if show_core else ""
            after_html = (
                f'<div class="fund-core">'
                f"{k_html}{pct_pill}"
                f"{chips_html}"
                f"</div>"
            )
        cards.append(
            f'''<div class="fund-card">
    <div class="fund-card-head">
      <span class="fund-card-title">{it.get("name", "")}</span>
      <span class="fund-card-meta">{meta}</span>
    </div>
    <div class="fund-chart">
      <div class="fund-bars"><div class="fund-mark fund-mark-100" title="100%" aria-hidden="true"></div><div class="fund-mark fund-mark-50" title="50%" aria-hidden="true"></div><div class="fund-mark fund-mark-0" title="0%" aria-hidden="true"></div>{cols}</div>
      <div class="fund-axis">{ticks}</div>
      <div class="fund-amt-row" aria-label="每日3亿以上家数">{amt_nums}</div>
    </div>
    {after_html}
  </div>'''
        )

    # 2026-10-29：已删 `.fund-note` 算法脚注（用户要求）
    return f'<div class="fund-list">{"".join(cards)}</div>'


def coalesce_row(row: pd.Series, prev: pd.Series | None) -> pd.Series:
    """历史日生成：缺失字段用前一交易日同列值补全。"""
    if prev is None:
        return row
    out = row.copy()
    for col in out.index:
        if pd.isna(out[col]) and col in prev.index and pd.notna(prev[col]):
            out[col] = prev[col]
    if pd.isna(out.get("主赚差")) and pd.notna(out.get("主爆赚率")) and pd.notna(out.get("主爆亏率")):
        out["主赚差"] = out["主爆赚率"] - out["主爆亏率"]
    if pd.isna(out.get("创赚差")) and pd.notna(out.get("创爆赚率")) and pd.notna(out.get("创爆亏率")):
        out["创赚差"] = out["创爆赚率"] - out["创爆亏率"]
    return out


def build_context(as_of: datetime | pd.Timestamp | date | None = None) -> dict:
    """组装报表上下文。不再读取大盘数据.numbers。"""
    if as_of is not None:
        if hasattr(as_of, "to_pydatetime"):
            as_of = as_of.to_pydatetime()
        report_dt = as_of
        if isinstance(report_dt, date) and not isinstance(report_dt, datetime):
            report_dt = datetime(report_dt.year, report_dt.month, report_dt.day)
    else:
        from trading_calendar import resolve_report_as_of

        rd = resolve_report_as_of(refresh=True, progress=True)
        report_dt = datetime(rd.year, rd.month, rd.day)

    report_d = report_dt.date() if hasattr(report_dt, "date") else report_dt
    dt = report_dt
    nxt = next_trading_day(dt)

    # 开盘啦量能 → 柱图 + 标签/说明
    kpl_rows: list[dict] = []
    try:
        from fetch_kpl_volume import ensure_kpl_volume_series

        kpl_rows = ensure_kpl_volume_series(report_d, n=320, force=False, progress=True)
        kpl_rows = [r for r in kpl_rows if str(r.get("date") or "") <= report_d.isoformat()]
    except Exception as exc:  # noqa: BLE001
        print(f"[kpl-vol] 开盘啦实际量能拉取失败: {exc}")

    vol_df = kpl_to_volume_df(kpl_rows)
    if vol_df.empty:
        vm = {
            "score": 50,
            "regime": "neutral",
            "tags": [],
            "note": "",
            "shrink_streak": 0,
            "ratio5": 1.0,
            "inc": None,
        }
        vol_note, vol_tags = "", []
        vol_regime = "neutral"
        vol_row = pd.Series({"成交额": 0, "涨停": 0, "主赚差": 0})
    else:
        vol_row = vol_df.iloc[-1].copy()
        vol_row["涨停"] = 0
        vol_row["主赚差"] = 0
        vm = volume_metrics(vol_row, vol_df)
        vol_note = vm.get("note") or ""
        vol_tags = _vol30_struct_tags(kpl_rows)
        if int(vm.get("score") or 50) < 40 and "资金在场偏弱" not in vol_note:
            vol_note += "，资金在场偏弱"
        vol_regime = vm.get("regime") or "neutral"

    env_weak = vol_regime == "bad"

    def _slice_vol_bars(rows: list[dict], n: int) -> list[dict]:
        if not rows:
            return []
        if len(rows) > n:
            prior = float(rows[-(n + 1)].get("amount_yi") or 0) or None
            use = rows[-n:]
        else:
            prior = None
            use = rows
        return build_vol_bars_from_amounts(use, prior_amount=prior)

    vol20_src = kpl_rows[-30:] if len(kpl_rows) > 30 else list(kpl_rows)
    vol20_bars = _apply_held_cycle_tags(
        _slice_vol_bars(kpl_rows, 30),
        vol20_src,
        kpl_rows,
    )

    modes = empty_trading_modes()
    # 真·最新交易日：历史日重生成时不得把 as_of 当成 latest，以免覆盖 means_200d / 追高等缓存
    try:
        from trading_calendar import resolve_report_as_of

        _latest = resolve_report_as_of(refresh=False, progress=False)
        latest_dt = datetime(_latest.year, _latest.month, _latest.day)
    except Exception:  # noqa: BLE001
        latest_dt = dt
    # 2026-11-03：已删「趋势强度」整模块，日常生成不再算 trend_strength
    chase_sentiment = load_chase_sentiment_block(dt, latest_dt=latest_dt)
    index_downtrend = load_index_downtrend_block(dt, latest_dt=latest_dt)
    macro_bias = load_macro_bias_block(dt, latest_dt=latest_dt)

    if SHOW_SECTOR_AND_FUND_MODULES:
        fund_recognition = load_fund_recognition_block(dt, latest_dt=latest_dt)
        # 涨停板块核心并集依赖资金展示卡 → 先算 fund 再拼板块
        market_news = load_market_news(dt, env_weak=env_weak, fund_block=fund_recognition)
        news_raw = {}
        if NEWS_FILE.exists():
            try:
                news_raw = json.loads(NEWS_FILE.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                news_raw = {}
        if market_news["has_data"]:
            n_post = len(market_news["post_close"])
            st = market_news.get("curate_stats") or {}
            pool_n = st.get("pool", n_post)
            market_news["sector_summary"] = ""
            market_news["post_summary"] = (
                f"候选池 {pool_n} 条 → 精选 {n_post} 条" if pool_n or n_post else ""
            )
        else:
            market_news["sector_summary"] = ""
            market_news["post_summary"] = ""
    else:
        # 模块2/3暂关：跳过资金认可度重算、涨停并集/reason 硬校验
        fund_recognition = {
            "as_of": dt.strftime("%Y-%m-%d"),
            "items": [],
            "note": "模块暂关",
        }
        market_news = {
            "top_sectors": [],
            "post_close": [],
            "curate_stats": {},
            "has_data": False,
            "hint": "",
            "sector_summary": "",
            "post_summary": "",
        }
        news_raw = {}

    if SHOW_EVENT_AND_POST_MODULES:
        event_window, event_nodes, event_sync = build_events_window(dt)
        directions, dir_summary, rhythm, event_peak = load_direction_analysis(
            market_news.get("direction_analysis"),
        )
    else:
        # 模块4/5暂关：跳过事件库联网与研判摘要，避免无用请求拖垮生成
        event_window, event_nodes, event_sync = "", [], "模块暂关"
        directions, dir_summary, rhythm, event_peak = [], "", "", ""
    if (
        SHOW_SECTOR_AND_FUND_MODULES
        and market_news["has_data"]
        and market_news["top_sectors"]
    ):
        market_news["top_sectors"] = enrich_sector_streaks(
            market_news["top_sectors"], dt, news_raw, df=None
        )
        market_news["top_sectors"] = enrich_sector_event_priority(
            market_news["top_sectors"],
            as_of=dt,
            directions=directions,
        )
    fund_range = ""
    if fund_recognition.get("series_start") and fund_recognition.get("series_end"):
        fund_range = (
            f"{fund_recognition['series_start'][5:].replace('-', '/')}–"
            f"{fund_recognition['series_end'][5:].replace('-', '/')}"
        )

    return {
        "title_date": fmt_md(dt),
        "data_date": dt.strftime("%Y-%m-%d"),
        "data_weekday": WEEKDAY[dt.weekday()],
        "next_date": nxt.strftime("%Y-%m-%d"),
        "next_weekday": WEEKDAY[nxt.weekday()],
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "scores": {},
        "env_callout": {},
        "trend_days": [],
        "trend_range": "",
        "trend_headline": "",
        "vol20_bars": vol20_bars,
        "vol_note": vol_note,
        "vol_tags": vol_tags,
        "vol_regime": vol_regime,
        "synth": "",
        "market_news": market_news,
        "event_window": event_window,
        "event_nodes": event_nodes,
        "directions": directions,
        "dir_summary": dir_summary,
        "rhythm": rhythm,
        "event_peak": event_peak,
        "event_sync": event_sync,
        "as_of": dt,
        "modes": modes,
        "advice": {"modes": [], "alerts": "", "nxt_label": ""},
        "emo": 0,
        "chase_sentiment": chase_sentiment,
        "index_downtrend": index_downtrend,
        "macro_bias": macro_bias,
        "fund_recognition": fund_recognition,
        "fund_range": fund_range,
    }


_INDEX_PILL_RE = re.compile(r'<span class="pill[^"]*">([^<]+)</span>')


def _index_short_from_html(text: str) -> str:
    """短期指数三档：正常 / 部分下跌 / 全下跌。待次日确认归入正常。"""
    pills = [t.strip() for t in _INDEX_PILL_RE.findall(text)]
    for t in pills:
        if t in ("指数趋势正常", "指数趋势正常（待次日确认）", "指数正常"):
            return "正常"
        if t == "指数异常-部分下跌通道":
            return "部分下跌"
        if t in ("指数风险-全下跌通道", "指数全下跌", "指数下跌通道"):
            return "全下跌"
    if re.search(r'class="vol-mkt-sum[^"]*"[^>]*>指数趋势正常', text) or re.search(
        r'class="vol-mkt-sum[^"]*"[^>]*>指数正常', text
    ):
        return "正常"
    if re.search(r'class="vol-mkt-sum[^"]*"[^>]*>指数异常-部分下跌通道', text):
        return "部分下跌"
    if re.search(r'class="vol-mkt-sum[^"]*"[^>]*>指数风险-全下跌通道', text) or re.search(
        r'class="vol-mkt-sum[^"]*"[^>]*>指数风险：全场极弱', text
    ):
        return "全下跌"
    return ""


def _index_cycles_from_html(text: str) -> tuple[str, str, str]:
    """从当日已生成报表读取三组标签（不另造指标）。

    宏观：表头「长期指数趋势-做多/做空周期」（旧页兼容「做多/做空周期」pill 或结论条）。
    短期指数：正常 / 部分下跌 / 全下跌（待次日确认归正常）。
    量能：模块1「量能-增量/缩量周期」（旧页兼容「增量/缩量周期」pill）。
    返回短文案 ('做多'|'做空'|'', '正常'|'部分下跌'|'全下跌'|'', '增量'|'缩量'|'')。
    """
    macro = ""
    vol = ""
    for raw in _INDEX_PILL_RE.findall(text):
        t = raw.strip()
        if t in ("长期指数趋势-做多周期", "做多周期"):
            macro = "做多"
        elif t in ("长期指数趋势-做空周期", "做空周期"):
            macro = "做空"
        elif t in ("量能-增量周期", "增量周期") or t.startswith("增量周期-"):
            vol = "增量"
        elif t in ("量能-缩量周期", "缩量周期") or t.startswith("缩量周期-"):
            vol = "缩量"
    if not macro:
        if re.search(r'class="vol-mkt-sum[^"]*"[^>]*>做多周期：', text):
            macro = "做多"
        elif re.search(r'class="vol-mkt-sum[^"]*"[^>]*>做空周期：', text):
            macro = "做空"
    short = _index_short_from_html(text)
    return macro, short, vol


def write_index_html() -> Path:
    """生成手机入口页 index.html，列出全部复盘报告。

    当月（以最新报表所属月为准）日期平铺；非当月按月份折叠。
    名单以 docs/ 为准（含历史日）；根目录仅当月，不足则与 docs 去重合并。
    每张日期卡右侧展示该日已有三组：宏观做多/做空、短期指数正常/部分下跌/全下跌、量能增量/缩量。
    """
    reports: list[tuple[str, str, str, str, str, str, str]] = []  # mm, dd, fname, mode, macro, short, vol
    seen: set[str] = set()
    # docs/ 为 Pages 真源（含往月）；根目录补当日尚未 sync 的页
    candidates: list[Path] = []
    if DOCS_DIR.is_dir():
        candidates.extend(DOCS_DIR.glob("复盘概览-*.html"))
    candidates.extend(BASE.glob("复盘概览-*.html"))
    for p in sorted(candidates, key=lambda x: x.name, reverse=True):
        if p.name in seen:
            continue
        m = re.match(r"复盘概览-(\d{2})-(\d{2})\.html", p.name)
        if not m:
            continue
        seen.add(p.name)
        mode = ""
        macro = ""
        short = ""
        vol = ""
        try:
            text = p.read_text(encoding="utf-8")
            mm = re.search(r'<div class="hero-mode">([^<]+)</div>', text)
            if mm:
                mode = mm.group(1).strip()
                if mode in ("待定", "—", "-"):
                    mode = ""
            macro, short, vol = _index_cycles_from_html(text)
        except OSError:
            pass
        reports.append((m.group(1), m.group(2), p.name, mode, macro, short, vol))

    latest = reports[0] if reports else None
    bust = datetime.now().strftime("%Y%m%d%H%M")

    def _cycle_html(macro: str, short: str, vol: str) -> str:
        bits: list[str] = []
        if macro == "做多":
            bits.append('<span class="idx-cyc ok">做多</span>')
        elif macro == "做空":
            bits.append('<span class="idx-cyc bad">做空</span>')
        if short == "正常":
            bits.append('<span class="idx-cyc ok">正常</span>')
        elif short == "部分下跌":
            bits.append('<span class="idx-cyc bad">部分下跌</span>')
        elif short == "全下跌":
            bits.append('<span class="idx-cyc bad">全下跌</span>')
        if vol == "增量":
            bits.append('<span class="idx-cyc ok">增量</span>')
        elif vol == "缩量":
            bits.append('<span class="idx-cyc bad">缩量</span>')
        if not bits:
            return ""
        inner = '<span class="idx-cyc-dot">·</span>'.join(bits)
        label = " · ".join(x for x in (macro, short, vol) if x)
        return f'<div class="idx-cycles" aria-label="{label}">{inner}</div>'

    def _card_html(
        mm: str,
        dd: str,
        fname: str,
        mode: str,
        macro: str,
        short: str,
        vol: str,
        *,
        featured: bool = False,
    ) -> str:
        label = f"{mm}/{dd}"
        badge = '<span class="idx-badge latest">最新</span>' if featured else ""
        mode_html = f'<div class="idx-mode">{mode}</div>' if mode else ""
        href = f"{fname}?v={bust}"
        feat = " featured" if featured else ""
        cycles = _cycle_html(macro, short, vol)
        return (
            f'<a class="idx-card{feat}" href="{href}">'
            f'<div class="idx-card-row">'
            f'<div class="idx-card-main">'
            f'<div class="idx-card-top"><span class="idx-date">{label}</span>{badge}</div>'
            f"{mode_html}"
            f'<div class="idx-arrow">查看 ›</div>'
            f"</div>"
            f"{cycles}"
            f"</div>"
            f"</a>"
        )

    # 按 (年, 月) 分组；文件名仅有 MM-DD，逆序时月份回跳（如 01→12）则年份 -1
    year = datetime.now().year
    prev_mm: int | None = None
    groups: list[tuple[tuple[int, int], list[tuple[str, str, str, str, str, str, str]]]] = []
    bucket: dict[tuple[int, int], list[tuple[str, str, str, str, str, str, str]]] = {}
    order: list[tuple[int, int]] = []
    for mm, dd, fname, mode, macro, short, vol in reports:
        mm_i = int(mm)
        if prev_mm is not None and mm_i > prev_mm:
            year -= 1
        prev_mm = mm_i
        key = (year, mm_i)
        if key not in bucket:
            bucket[key] = []
            order.append(key)
        bucket[key].append((mm, dd, fname, mode, macro, short, vol))
    groups = [(k, bucket[k]) for k in order]

    sections: list[str] = []
    if not groups:
        sections.append('<p class="idx-empty">暂无报告，请先运行 generate_report.py</p>')
    else:
        current_key = groups[0][0]
        for i, (key, items) in enumerate(groups):
            y, mo = key
            is_current = key == current_key
            cards = []
            for j, (mm, dd, fname, mode, macro, short, vol) in enumerate(items):
                cards.append(
                    _card_html(
                        mm, dd, fname, mode, macro, short, vol, featured=(i == 0 and j == 0)
                    )
                )
            cards_inner = "".join(cards)
            if is_current:
                sections.append(
                    f'<div class="idx-month-block current">'
                    f'<div class="idx-month-label">{y}年{mo}月</div>'
                    f'<div class="idx-month-cards">{cards_inner}</div></div>'
                )
            else:
                n = len(items)
                sections.append(
                    f'<details class="idx-month-block">'
                    f'<summary class="idx-month-summary">'
                    f'<span class="idx-month-label">{y}年{mo}月</span>'
                    f'<span class="idx-month-count">{n}篇</span>'
                    f'<span class="idx-month-chevron">›</span>'
                    f"</summary>"
                    f'<div class="idx-month-cards">{cards_inner}</div>'
                    f"</details>"
                )

    cards_html = "".join(sections)
    latest_btn = (
        f'<a class="idx-hero-btn" href="{latest[2]}?v={bust}">打开最新复盘 · {latest[0]}/{latest[1]}</a>'
        if latest else ""
    )
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="复">
<meta name="theme-color" content="#0a84ff">
<title>复盘报告</title>
<style>
  :root {{
    --bg: #f5f5f7; --surface: #fff; --text: #1c1c1e; --sub: #636366;
    --muted: #8e8e93; --accent: #0a84ff; --border: rgba(0,0,0,.06);
    --radius: 14px;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
    padding: max(12px, env(safe-area-inset-top)) 12px calc(24px + env(safe-area-inset-bottom));
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{ max-width: 480px; margin: 0 auto; }}
  .head {{
    background: linear-gradient(135deg, #0a84ff, #0066cc);
    color: #fff; border-radius: var(--radius); padding: 20px 18px; margin-bottom: 14px;
  }}
  .head h1 {{ font-size: 22px; font-weight: 800; letter-spacing: -0.3px; }}
  .head p {{ font-size: 13px; opacity: .9; margin-top: 6px; }}
  .idx-hero-btn {{
    display: block; margin-top: 14px; background: #fff; color: var(--accent);
    text-align: center; text-decoration: none; font-weight: 700; font-size: 15px;
    padding: 12px; border-radius: 10px;
  }}
  .idx-list {{ display: flex; flex-direction: column; gap: 10px; }}
  .idx-month-block {{ display: flex; flex-direction: column; gap: 8px; }}
  .idx-month-block.current > .idx-month-label {{
    font-size: 12px; font-weight: 700; color: var(--muted);
    letter-spacing: .3px; padding: 0 2px 2px;
  }}
  details.idx-month-block {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); overflow: hidden;
  }}
  .idx-month-summary {{
    list-style: none; cursor: pointer; user-select: none;
    display: flex; align-items: center; gap: 8px;
    padding: 13px 16px; font-size: 15px;
  }}
  .idx-month-summary::-webkit-details-marker {{ display: none; }}
  .idx-month-summary .idx-month-label {{ font-weight: 700; color: var(--text); }}
  .idx-month-count {{
    font-size: 12px; font-weight: 600; color: var(--muted);
    background: #f2f2f7; padding: 2px 8px; border-radius: 999px;
  }}
  .idx-month-chevron {{
    margin-left: auto; color: var(--muted); font-weight: 700;
    transition: transform .15s ease;
  }}
  details.idx-month-block[open] > .idx-month-summary .idx-month-chevron {{
    transform: rotate(90deg);
  }}
  details.idx-month-block .idx-month-cards {{
    display: flex; flex-direction: column; gap: 8px;
    padding: 0 10px 10px;
  }}
  .idx-month-block.current .idx-month-cards {{
    display: flex; flex-direction: column; gap: 8px;
  }}
  .idx-card {{
    display: block; background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 14px 16px; text-decoration: none; color: inherit;
  }}
  details.idx-month-block .idx-card {{
    border-radius: 10px;
  }}
  .idx-card.featured {{ border-color: #0a84ff40; background: var(--surface); }}
  .idx-card-row {{
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
  }}
  .idx-card-main {{ min-width: 0; flex: 1 1 auto; }}
  .idx-card-top {{ display: flex; align-items: center; gap: 8px; }}
  .idx-date {{ font-size: 18px; font-weight: 800; }}
  .idx-badge {{
    font-size: 13px; font-weight: 700; padding: 5px 10px; border-radius: 999px;
    white-space: nowrap; line-height: 1.3;
    background: #eef2f6; color: var(--sub);
  }}
  .idx-badge.latest {{ background: #fff4e5; color: #b26a00; }}
  .idx-mode {{ font-size: 13px; color: var(--sub); margin-top: 4px; }}
  .idx-arrow {{ font-size: 12px; color: var(--accent); margin-top: 8px; font-weight: 600; }}
  .idx-cycles {{
    display: flex; align-items: center; justify-content: flex-end; flex-wrap: wrap;
    gap: 4px 3px; flex: 0 1 auto; max-width: 68%; min-width: 0;
  }}
  .idx-cyc {{
    font-size: 13px; font-weight: 700; padding: 5px 10px; border-radius: 999px;
    white-space: nowrap; line-height: 1.3;
  }}
  .idx-cyc.ok {{ background: #ffebee; color: #c62828; }}
  .idx-cyc.bad {{ background: #e8f5e9; color: #2e7d32; }}
  .idx-cyc-dot {{ color: var(--muted); font-weight: 700; font-size: 13px; }}
  @media (max-width: 360px) {{
    .idx-cycles {{ max-width: 64%; }}
    .idx-cyc {{ font-size: 12px; padding: 4px 8px; }}
    .idx-badge {{ font-size: 12px; padding: 4px 8px; }}
  }}
  .idx-empty {{ color: var(--muted); font-size: 14px; padding: 20px; text-align: center; }}
  .tip {{
    margin-top: 16px; padding: 12px 14px; background: var(--surface);
    border-radius: var(--radius); border: 1px solid var(--border);
    font-size: 12px; color: var(--sub); line-height: 1.6;
  }}
  .tip code {{
    background: #f2f2f7; padding: 2px 6px; border-radius: 4px; font-size: 11px;
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="head">
    <h1>复盘报告</h1>
    <p>手机端浏览 · 同一 WiFi 下可局域网访问</p>
    {latest_btn}
  </div>
  <div class="idx-list">{cards_html}</div>
  <div class="tip">
    <strong>外网：</strong><a href="https://mcxdcyy.github.io/market-report/">mcxdcyy.github.io/market-report</a>
    <br><strong>更新：</strong><code>python3 generate_report.py</code> → <code>git add docs && git push</code>
  </div>
</div>
</body>
</html>"""
    out = BASE / "index.html"
    out.write_text(html, encoding="utf-8")
    return out


def sync_pages_site(*extra: Path | str) -> Path:
    """同步静态页到 docs/：只覆盖传入文件 + index，不删其它历史日 HTML。"""
    DOCS_DIR.mkdir(exist_ok=True)
    (DOCS_DIR / ".nojekyll").touch()
    n = 0
    seen: set[str] = set()
    for item in extra:
        p = Path(item)
        if not p.is_absolute():
            p = BASE / p
        if not p.exists() or not p.is_file():
            continue
        if p.name in seen:
            continue
        seen.add(p.name)
        shutil.copy2(p, DOCS_DIR / p.name)
        n += 1
    idx = BASE / "index.html"
    if idx.exists() and "index.html" not in seen:
        shutil.copy2(idx, DOCS_DIR / "index.html")
        n += 1
    print(f"已同步 GitHub Pages: {DOCS_DIR}（本次 {n} 个文件，未删除历史页）")
    return DOCS_DIR


def write_report(as_of: datetime | pd.Timestamp | date | None = None) -> Path:
    ctx = build_context(as_of)
    out = BASE / f"复盘概览-{ctx['title_date'].replace('/', '-')}.html"
    out.write_text(render_html(ctx), encoding="utf-8")
    print(f"已生成: {out}")
    print(f"主模式: {ctx['modes']['primary_label']}")
    return out


def main() -> None:
    from trading_calendar import resolve_report_as_of

    as_of_d = resolve_report_as_of(refresh=True, progress=True)
    as_of = datetime(as_of_d.year, as_of_d.month, as_of_d.day)
    # 每日只写当日报表；禁止顺带重写历史日 HTML（含 07-03）
    out = write_report(as_of)
    idx = write_index_html()
    print(f"已生成入口: {idx}")
    sync_pages_site(out, idx)


if __name__ == "__main__":
    main()
