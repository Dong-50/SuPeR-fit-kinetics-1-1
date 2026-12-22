"""Bilingual copy for one-click fit reports and search summaries."""

import re


POLICIES = {
    "zh": {
        "default": ("默认初值", "使用默认初值，同时拟合 ka 和 kd"),
        "free": ("多初值", "尝试不同初值，同时拟合 ka 和 kd"),
        "fixed": ("允许固定速率", "可固定 ka 或 kd，也可同时拟合两者"),
    },
    "en": {
        "default": ("Default starts", "Fit both ka and kd from the default starting values."),
        "free": ("Multiple starts", "Fit both ka and kd from different starting values."),
        "fixed": ("Allow fixed rate", "Fit both rates or hold either ka or kd fixed."),
    },
}

_LABELS = {
    "LANG": ("zh-CN", "en"),
    "LIGHT_MODE": ("浅色主题", "Light theme"),
    "USE_LIGHT": ("切换至浅色主题", "Switch to light theme"),
    "USE_DARK": ("切换至深色主题", "Switch to dark theme"),
    "STRATEGY": ("当前通道的拟合策略", "Fit strategy for this channel"),
    "CHANNELS": ("选择通道", "Choose a channel"),
    "CHANNEL": ("通道", "Channels"),
    "PREV": ("上一个通道", "Previous channel"),
    "NEXT": ("下一个通道", "Next channel"),
    "RANK": ("排名", "Rank"),
    "QC": ("质控", "QC"),
    "REVIEW": ("拟合简评", "Fit review"),
    "START": ("初值", "Start"),
    "VALUES": ("拟合初值或固定值", "Starting or fixed value"),
    "EMPTY": ("没有符合条件的结果", "No matching results"),
    "EXTRA_HEADING": ("榜外补选 · 推荐", "Recommended fit outside the ranking"),
    "NOSCRIPT": ("请在浏览器中启用 JavaScript 来查看此离线报告。", "Enable JavaScript to view this offline report."),
    "TRIAL": ("试算 #", "Trial #"),
    "GREEN": ("绿色", "Green"),
    "ORANGE": ("橙色", "Orange"),
    "FIXED": ("固定值已调整，模板值为 ", "Fixed value changed from "),
    "RECOMMENDED": ("推荐", "Recommended"),
    "IDS": ("原始曲线序号 ", "Original curve IDs "),
    "SEP": ("、", ", "),
    "ON": ("开", "On"),
    "OFF": ("关", "Off"),
    "LOWEST": ("三绿最低 KD (M)", "Lowest KD passing QC (M)"),
    "MISSING": ("此策略未找到三绿", "No fit passed all three QC checks"),
    "LIMIT": ("未找到三绿不代表不存在。", " Other starts may still pass all three checks."),
    "SEARCH": ("KD 定向寻优", "KD-guided search"),
    "BASELINE": ("基线寻优", "Baseline search"),
    "WINNER": (
        "本次已试候选中三项全绿的最低 KD，拟合简评另列。",
        "Lowest KD among tested fits passing all three QC checks. Fit reviews are separate. ",
    ),
    "INITIAL": ("初值", "Starts"),
    "SIMPLE": ("易录入备选", "Simpler starting values"),
    "COUNT_START": ("共 ", ""),
    "COUNT_ONE": (" 条", " fit"),
    "COUNT_MANY": (" 条", " fits"),
    "COMMA": ("，", ", "),
    "ALTERED": ("固定值有变化", "Fixed values differ"),
    "UNROUNDED": ("未舍入 KD", "Unrounded KD"),
    "CHANGED": ("相对榜首调整的固定值为 ", "Changes to fixed values from the top fit · "),
    "ALT": ("备选", "Alt."),
    "EXTRA": ("补选", "Extra"),
    "KD_HINT": (
        "KD 由拟合终值 kd/ka 计算，参数列显示初值或固定值。先绿后橙，同色按未舍入 KD 升序排列",
        "KD uses the final kd/ka ratio. Parameter columns show starting or fixed values. "
        "Green fits precede orange fits, sorted by unrounded KD within each color.",
    ),
}


def labels(lang):
    if lang not in POLICIES:
        raise ValueError("Expected 'zh' or 'en' for report language")
    return {key: pair[lang == "en"] for key, pair in _LABELS.items()}


def absence_text(note, policy, counts, lang):
    """The bound concerns the next random draw, not the existence of a fit."""
    if lang == "zh" or not re.search(r"[\u4e00-\u9fff]", note):
        return note
    if policy == "default":
        headline = "No fit passed all three QC checks."
        if missing := re.search(r"(\d+) 种组合没能判定", note):
            headline += f" Inconclusive combinations: {missing[1]}."
        elif tried := re.search(r"(\d+) 种默认组合", note):
            headline = f"None of the {tried[1]} default combinations tested passed all three QC checks."
        return headline + "\nApplies only to the selected curves and default starting values."
    audit = (counts.get("audit") or {}).get(policy)
    headline = "No fit passed all three QC checks. Probability unavailable."
    if not audit:
        return headline + "\nOther starts may still pass all three checks."
    pct = audit["lower_pct"]
    if pct:
        headline = f"At least a {pct}% chance the next random trial will not pass all three QC checks."
    return (
        f"{headline}\n{audit['unresolved']} of {audit['draws']} random trials were inconclusive. "
        "The one-sided 95% lower confidence bound applies to one more draw from the same "
        "starting distribution with initial drift set to zero. Other starts may still pass QC."
    )


def search_summary(counts, export, lang):
    en = lang == "en"
    default = counts.get("A_tried", 0)
    extra = counts.get("B_extra", 0)
    skipped = counts.get("skipped_slow", 0)
    failed = counts.get("failed", 0)
    if en:
        runs = f"{default} default trials, "
        if export != "default":
            runs += f"{extra} additional trials, "
        runs += (f"{skipped} over the time limit, {failed} failed. "
                 "Ranked by QC and KD. The top fit may not be the most accurate.")
    else:
        runs = f"本通道尝试默认初值 {default} 次，"
        if export != "default":
            runs += f"追加 {extra} 次，"
        runs += f"超限 {skipped} 次，失败 {failed} 次。按质控及 KD 排序，榜首不代表最准确。"
    if "coverage" in counts:
        c = counts["coverage"]
        if export == "free":
            runs += (" Counts include hidden trials with one rate fixed." if en
                     else " 统计含未展示的单速率固定组合。")
        if c.get("incomplete_layouts"):
            n = len(c["incomplete_layouts"])
            runs += f" QC incomplete for {n} combinations." if en else f" 有 {n} 种组合未完成质控。"
        if export != "default" and "B_covered" in c:
            runs += (
                f" Alternative starts covered {c['B_covered']}/{c['legal']} combinations. "
                f"{c['B_successful']} yielded a fit, or {c['successful_layouts']} including defaults."
                if en else
                f" 非默认初值覆盖 {c['B_covered']}/{c['legal']} 种约束组合，"
                f"{c['B_successful']} 种有解。含默认初值共 {c['successful_layouts']} 种有解。"
            )
        if "green_layouts" in c:
            runs += (f" {c['green_layouts']} combinations passed all three QC checks." if en
                     else f" 共 {c['green_layouts']} 种约束组合找到三绿。")
    if "refinement" in counts:
        r = counts["refinement"]
        runs += (f" {r['attempted']} refinement trials added {r['green']} passes." if en
                 else f" 其中细搜 {r['attempted']} 次，新增三绿 {r['green']} 次。")
    summary = {}
    if "rescue" in counts:
        r = counts["rescue"]
        summary["rescue"] = (
            f"{r['attempted']} retries found {r['gained']} more combinations passing all checks. "
            f"{r['remaining']} still had no passing fit at that stage."
            if en else
            f"增强补搜 {r['attempted']} 次，新增 {r['gained']} 种三绿组合，"
            f"该阶段结束时仍有 {r['remaining']} 种约束组合未找到三绿。"
        )
        runs += " " + summary["rescue"] + _LABELS["LIMIT"][en]
    if "drift" in counts:
        r = counts["drift"]
        runs += (f" {r['attempted']} capacity and drift trials added {r['green']} passes." if en
                 else f" 容量与漂移补试 {r['attempted']} 次，新增三绿 {r['green']} 次。")
    return dict(runs=runs, **summary)
