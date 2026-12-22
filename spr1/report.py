"""Offline report of the requested rankings per channel."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

from decimal import Context, Decimal, ROUND_HALF_UP
from statistics import median
import re
import numpy as np
from . import Clock, PARAMETERS, __version__
from .report_i18n import POLICIES, absence_text, labels, search_summary

_TITLE = f"SuPeR fit kinetics 1:1 V{__version__}"
_MODE = {"G": "global", "L": "local", "C": "constant"}
_CHANNEL = re.compile(
    r"(?<![A-Za-z0-9])(?:ch(?:annel)?|通道|r\d+c)[\s:=_#-]*0*([1-9]\d{0,8})(?!\d)", re.I
)


def _channels(groups):
    """Reserve numbers assigned before filtering, then infer from series names."""
    taken = set()
    for g in groups:
        n = g.get("channel_number")
        if n is not None:
            if type(n) is not int or n < 1 or n in taken:
                raise ValueError("通道编号应为不重复的正整数")
            taken.add(n)
    assigned = []
    for g in groups:
        if g.get("channel_number") is not None:
            assigned.append(g["channel_number"])
            continue
        name = str(g["series"]).strip()
        m = _CHANNEL.search(name) or re.fullmatch(r"0*([1-9]\d{0,8})", name)
        number = int(m[1]) if m else None
        if number in taken:
            number = None
        if number:
            taken.add(number)
        assigned.append(number)
    result = []
    i = 1
    for n, g in zip(assigned, groups, strict=True):
        if not n:
            while i in taken:
                i += 1
            n = i
            taken.add(n)
        result.append((n, g))
    return sorted(result, key=lambda item: item[0])


def channel_numbers(tables):
    """Number every series before dropping any unselected channels."""
    groups = [{"series": name} for name in tables]
    return {g["series"]: n for n, g in _channels(groups)}


def _initial(value):
    """Use the shorter exact spelling of a numeric start."""
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return value
    if value is None or not math.isfinite(value):
        raise ValueError("拟合初值无效")
    if value == 0:
        return "-0" if math.copysign(1, value) < 0 else "0"
    number = Decimal(str(value)).normalize(Context(prec=17))
    coefficient, exponent = format(number, "E").split("E")
    return min(format(number, "f"), f"{coefficient}e{int(exponent)}", key=len)


def _ranges(values):
    """Keep gaps and recorded order when compressing consecutive IDs."""
    pieces = []
    a = b = values[0]
    for x in list(values[1:]) + [None]:
        if x != b + 1:
            pieces.append(str(a) if a == b else f"{a}-{b}")
            a = x
        b = x
    return pieces


def _cycles(values, en):
    if not values:
        return "Cycles unavailable" if en else "cycle 未提供"
    if any(type(x) is not int or x < 1 for x in values):
        raise ValueError("Cycle 应为正整数")
    prefix = ("Cycle " if len(values) == 1 else "Cycles ") if en else "cycle"
    return prefix + ", ".join(_ranges(values))


def _selection(values, en):
    if (
        not isinstance(values, (list, tuple))
        or not values
        or any(type(x) is not int or x < 1 for x in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("原始曲线序号应为不重复的正整数")
    parts = _ranges(values) if len(values) > 8 else map(str, values)
    if en:
        return ("Curve " if len(values) == 1 else "Curves ") + ", ".join(parts)
    return "曲线 " + "、".join(parts)


def searchable(mode):
    """A KD ranking requires at least one fitted kinetic rate."""
    return isinstance(mode, str) and len(mode) == 6 and mode[:2] in ("GG", "GC", "CG")


def exclude_reason(row):
    """Check numerical integrity only. Local warnings never remove a result."""
    if not searchable(row.get("modes")):
        return "invalid_mode"
    if row.get("state") != "numeric":
        return "incomplete"
    try:
        if not (0 < row["KD"] < math.inf and 0 <= row["chi"] < math.inf):
            return "invalid_result"
        if not row["terminal"] or any(len(p)!=6 or not all(math.isfinite(x) for x in p)
                                      for p in row["terminal"]):
            return "invalid_result"
    except (KeyError, TypeError, ValueError, OverflowError):
        return "invalid_result"
    return None


_WARNING_TEXT = {
    "fixed_drift": ("固定漂移已调整", "fixed drift changed"),
    "zero_capacity": ("固定容量为零", "capacity fixed at zero"),
    "degenerate": ("拟合退化", "degenerate fit"),
    "nonpositive_rate": ("速率非正", "nonpositive rate"),
    "nonpositive_Rmax": ("Rmax 非正", "nonpositive Rmax"),
    "nonpositive_tc": ("tc 非正", "nonpositive tc"),
    "unresolved_rate": ("速率精度不足", "low rate precision"),
    "flat_unavailable": ("缺少平线对照", "flat reference unavailable"),
    "no_gain_over_flat": ("未胜过平线", "no improvement over a flat line"),
}


def shape_check(cs):
    """Estimate observed curvature by the excess over a chord, relative to noise."""
    high = sorted({float(c) for _, _, c in cs}, reverse=True)[:2]
    records = []
    for t, y, c in cs:
        if c not in high:
            continue
        ticks = np.rint(t * 10)
        parts = [y[(ticks >= i - 50) & (ticks < i + 50)] for i in (100, 600, 1100)]
        if min(map(len, parts)) < 5:
            continue
        a, b, z = (float(np.median(v)) for v in parts)
        # Difference within each window and remove its local linear slope.
        diff = [np.diff(v) for v in parts]
        noise = float(
            np.median(np.abs(np.concatenate([v - np.median(v) for v in diff])))
            / 0.95387255
        )
        span = z - a
        sag = b - 0.5 * (a + z)
        visible = (
            span > max(1.0e-12, 3 * noise) and sag >= 0.05 * span and sag > 3 * noise
        )
        records.append(
            dict(
                c_M=float(c),
                span_RU=span,
                excess_RU=sag,
                noise_RU=noise,
                clear=bool(visible),
            )
        )
    # Each concentration gets one vote even with repeated observations.
    ok = any(
        median([int(r["clear"]) for r in records if r["c_M"] == c]) > 0.5
        for c in high
        if any(r["c_M"] == c for r in records)
    )
    return dict(
        status=("clear" if ok else "weak" if records else "unknown"), high=records
    )


def comment(fit, shape=None, *, lang="zh"):
    """Use only this candidate's own fit and observations. Never compare KD or other runs."""
    en = lang == "en"
    warnings = fit.get("local_warnings") or []
    if "fixed_drift" in warnings and fit.get("chi_ratio", 0) >= 2:
        if en:
            return f"Fixed drift, χ² is {fit['chi_ratio']:.3g}× the channel minimum"
        return f"漂移已固定，χ² 是本通道最低值的 {fit['chi_ratio']:.3g} 倍，慎选"
    if warnings:
        items = [_WARNING_TEXT.get(w, (w, w))[en] for w in warnings]
        return "Check " + ", ".join(items) if en else "、".join(items) + "，慎选"
    m, d = fit["modes"], fit.get("diagnostics", {})
    curves = d.get("by_curve") or []
    if not curves or any(
        not math.isfinite(c.get("relative_rmse", math.inf)) for c in curves
    ):
        return "Check fit error" if en else "拟合偏差待核对"
    # Use the median to limit low-amplitude outliers.
    typical = median(c["relative_rmse"] for c in curves)
    if typical > 0.10:
        return "Large fit error" if en else "拟合偏差大，不太推荐"
    for name, i in (("Rmax", 2), ("tc", 3)):
        if any(r[i] is not None and r[i] <= 0 for r in fit.get("terminal", ())):
            return f"Nonpositive {name}" if en else name + " 非正，慎选"
    sustained = sum(
        c["lag1"] > 0.8
        and c["block_bias_RU"] > 0.5 * c["rmse_RU"]
        and c["relative_rmse"] > 0.05
        for c in curves
    )
    if sustained * 2 >= len(curves):
        return "Persistent residual bias" if en else "残差持续偏离，慎选"
    if typical > 0.05:
        return "Elevated fit error" if en else "拟合偏差较大，慎选"
    # A maximum alone gives no affected-curve count.
    if 2 * sum(c.get("drift_span_ratio", 0.0) > 0.5 for c in curves) > len(curves):
        return "Large drift" if en else "漂移偏大，慎选"
    t = fit.get("T") or []
    for j, rate in enumerate(("ka", "kd")):
        if m[j] == "C":
            continue
        v = t[0][j] if t and len(t[0]) > j else None
        if v is None or not math.isfinite(v) or abs(v) < 10:
            return f"Low {rate} precision" if en else rate + " 精度不足，慎选"
    if sustained or max(c["relative_rmse"] for c in curves) > 0.10:
        return "Local bias" if en else "局部偏差，慎选"
    if (shape or {}).get("status") in ("weak", "unknown"):
        return "Weak curvature" if en else "弯曲不明显，慎选"
    if en:
        return "Recommended" if m[:2] == "GG" else "Good fit"
    return "推荐" if m[:2] == "GG" else "拟合良好"


def diagnostics(cs, d, removed=False):
    """Finalists only. Independent risk labels, never replace native QC."""
    m = d["modes"]
    p = np.asarray(d["terminal"])
    flags = []
    if m[:2] == "CC":
        flags.append("双速率固定，KD由输入决定")
    elif m[0] == "C":
        flags.append("固定ka")
    elif m[1] == "C":
        flags.append("固定kd")
    if np.min(p[:, 2]) <= 0:
        flags.append("非正Rmax")
    if np.min(p[:, 3]) <= 0:
        flags.append("非正tc")

    for i, k in enumerate(("ka", "kd")):
        v = d["T"][0][i]
        if m[i] == "C":
            continue
        if v is None or abs(v) < 1:
            flags.append(k + "精度不足")
        elif abs(v) < 10:
            flags.append(k + "相对SE大于10%")
    resid = []
    dr = []
    fall = []
    for c, a in zip(cs, p):
        clock = Clock(*c, removed)
        z = clock.output(a)
        r = z - clock.y
        mask = clock.t >= 0.0
        raw = clock.y[mask]
        amp = max(float(np.ptp(raw)), 1.0e-12)
        n0 = clock.a
        means = []
        weights = []
        for values in (r[n0 : clock.b], r[clock.b :]):
            for sl in np.array_split(values, min(8, len(values))):
                means.append(float(np.mean(sl)))
                weights.append(len(sl))
        rms = float(np.sqrt(np.mean(r[mask] ** 2)))
        block_rms = float(np.sqrt(np.average(np.square(means), weights=weights)))
        lag = float(np.sum(r[1:] * r[:-1]) / max(1.0e-90, np.sum(r * r)))
        resid.append(
            dict(
                rmse_RU=rms, block_bias_RU=block_rms, lag1=lag, relative_rmse=rms / amp
            )
        )
        dr.append(abs(float(a[5])) * (clock.t[-1] - clock.t[0]) / amp)
        fall.append(float(-np.expm1(-a[1] * (clock.t[-1] - 120.0))))
    # Drift warnings do not alter QC.
    for row, ratio in zip(resid, dr, strict=True):
        row["drift_span_ratio"] = float(ratio)
    if 2 * sum(r > 0.5 for r in dr) > len(dr):
        flags.append("漂移跨度偏大")
    if any(x["lag1"] > 0.8 and x["block_bias_RU"] > 0.5 * x["rmse_RU"] for x in resid):
        flags.append("残差有持续偏差")
    return dict(
        flags=flags,
        diagnostics=dict(
            by_curve=resid,
            max_drift_span_ratio=float(max(dr)),
            min_ideal_decay=min(fall),
            fitted_rate_count=m[:2].count("G"),
        ),
    )


def output_name(source):
    path = Path(source)
    return (path.name if path.is_dir() else path.stem) + ".html"


def _affinity(value):
    """Scientific notation in M, with the two rounding stages of Framework custom formats."""
    if not math.isfinite(value) or value <= 0:
        raise ValueError("KD 必须是有限正数")
    first = Context(prec=15, rounding=ROUND_HALF_UP).create_decimal_from_float(float(value))
    rounded = Context(prec=3, rounding=ROUND_HALF_UP).create_decimal(first)
    mantissa, exponent = format(rounded, ".2E").split("E")
    return f"{mantissa}e{int(exponent):+03d}"


def _line(d, shape, normal, lang):
    if d.get("state") != "numeric" or exclude_reason(d):
        raise ValueError("榜单含无效结果，请重新运行筛选")
    m = d["modes"]
    if normal and not m.startswith("GG"):
        raise ValueError("该档要求双速率均拟合")
    colors = [d.get(key) for key in ("qc1", "qc2", "qc3")]
    green = colors == ["green"] * 3
    if (
        set(colors) - {"green", "orange"}
        or green != d.get("strict_green")
        or not isinstance(d.get("U"), (int, float))
        or not math.isfinite(d["U"])
    ):
        raise ValueError("候选质控未完成")
    params = [
        [_MODE[letter], _initial(v)] for letter, v in zip(m, d["initial"], strict=True)
    ]
    return [
        green,
        _affinity(d["KD"]),
        params,
        format(d["chi"], ".4g"),
        str(d["U"]),
        comment(d, shape, lang=lang) if green else "",
    ]


def make_payload(report, *, lang="zh"):
    from .kd_starts import qualified, simple_alternative

    words = labels(lang)
    policies = POLICIES[lang]
    en = lang == "en"
    tabs = []
    for n, group in _channels(report["groups"]):
        if "normal" not in group:
            raise ValueError("旧报告只保留了部分候选，请用原文件重新运行。")
        shape = group.get("curvature")
        tab = dict(name=f"CH{n}", cycles=_cycles(group.get("cycles"), en))
        settings = group.get("settings", {})
        export = settings.get("export", "all")
        if export not in ("all", *policies):
            raise ValueError("未知的导出档位")
        tab["export"] = export
        if "removed" in settings:
            tab["removed"] = settings["removed"]
        if "default" in settings:
            tab["defaults"] = [_initial(v) for v in settings["default"]]
        if group.get("selected_ids") is not None:
            tab["selection"] = _selection(group["selected_ids"], en)
            tab["selected_ids"] = list(group["selected_ids"])
        if "qualified_KD" in group:
            tab["qualified_KD"] = {}
            tab["strategy"] = settings.get("strategy", "baseline")
        counts = group.get("counts", {})
        tab.update(search_summary(counts, export, lang))
        # Existing reports store the extended rankings at group level.
        for policy in policies if export == "all" else (export,):
            normal = policy != "fixed"
            view = group["normal"] if normal else group
            key = "A" if policy == "default" else "B"
            selected = sorted(
                view[key], key=lambda r: (not r["strict_green"], r["KD"])
            )[:30]
            rows = [_line(d, shape, normal, lang) for d in selected]
            tab[policy] = rows
            tab[policy + "M"] = [str(d["KD"]) for d in selected]
            tab[policy + "Ids"] = [d.get("id") for d in selected]
            note = (group.get("absence_notes") or {}).get(policy)
            if note and not any(row[0] for row in rows):
                if not isinstance(note, str):
                    raise ValueError("未找到三绿的说明应为文本")
                tab.setdefault("absence_notes", {})[policy] = absence_text(note, policy, counts, lang)
            if "qualified_KD" in group:
                winner = group["qualified_KD"][policy]
                eligible = next((r for r in selected if qualified(r)), None)
                if (eligible is None) != (winner is None) or (
                    winner is not None and any(
                        winner[k] != eligible[k] for k in ("id", "KD", "modes", "initial")
                    )
                ):
                    raise ValueError("三绿最低 KD 与本档实际候选不一致，请复查计算结果")
                tab["qualified_KD"][policy] = (
                    dict(id=winner["id"], M=str(winner["KD"]), text=_affinity(winner["KD"]),
                         modes=winner["modes"], initial=winner["initial"])
                    if winner else None
                )
                alt = group.get("simple_choices", {}).get(policy)
                if alt is not None:
                    if not eligible or not simple_alternative(eligible, alt):
                        raise ValueError("易录入备选与本档三绿最低 KD 不匹配")
                    changes = [
                        f"{label} {_initial(a)} → {_initial(b)}"
                        for label, mode, a, b in zip(
                            PARAMETERS, eligible["modes"], eligible["initial"], alt["initial"], strict=True
                        )
                        if mode == "C" and a != b
                    ]
                    delta = (alt["KD"] - eligible["KD"]) / eligible["KD"] * 100
                    if en:
                        difference = f"{delta:.3g}% above the top fit" if delta else "same as the top fit"
                    else:
                        difference = f"比榜首高 {delta:.3g}%" if delta else "与榜首相同"
                    tab[policy + "Simple"] = dict(
                        id=alt["id"], M=str(alt["KD"]), row=_line(alt, shape, normal, lang),
                        difference=difference,
                        fixed=changes,
                    )
            extra = view.get("supplement", {}).get(key)
            if (
                extra
                and len(rows) == 30
                and all(r[0] and r[5] != words["RECOMMENDED"] for r in rows)
                and all(
                    (d["modes"], d["initial"]) != (extra["modes"], extra["initial"])
                    for d in selected
                )
            ):
                pick = _line(extra, shape, normal, lang)
                if pick[0] and pick[5] == words["RECOMMENDED"]:
                    tab[policy + "Extra"] = pick
                    tab[policy + "ExtraM"] = str(extra["KD"])
                    tab[policy + "ExtraId"] = extra.get("id")
        tabs.append(tab)
    if not tabs:
        raise ValueError("无可展示的通道")
    return tabs


def render_page(path, report, *, lang="zh", theme="dark"):
    if theme not in ("dark", "light"):
        raise ValueError("Expected 'dark' or 'light' for report theme")
    path = Path(path)
    tabs = make_payload(report, lang=lang)
    words = labels(lang)
    words.update(THEME=theme, LIGHT_ON=str(theme == "light").lower(),
                 THEME_HINT=words["USE_DARK" if theme == "light" else "USE_LIGHT"])
    exports = {tab["export"] for tab in tabs}
    rules = {k: v for k, v in POLICIES[lang].items() if "all" in exports or k in exports}
    title = html.escape(_TITLE)
    if len(rules) == 1:
        title += " · " + rules[tabs[0]["export"]][0]
    switch = ""
    if "all" in exports:
        buttons = "".join(
            f'<button type="button" data-mode="{k}" aria-pressed="{str(i == 0).lower()}">{v[0]}</button>'
            for i, (k, v) in enumerate(rules.items())
        )
        switch = (
            f'<div class="switch" id="options" role="group" aria-label="{words["STRATEGY"]}" '
            f'aria-describedby="rule">{buttons}</div>'
        )
    source = html.escape(Path(str(report.get("input") or path.stem)).name)
    payload = json.dumps(
        tabs, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    payload = (
        payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )
    columns = (words["RANK"], words["QC"], "KD (M)", *PARAMETERS, "χ² (RU²)", "U", words["REVIEW"])
    headers = "".join(
        f'<th scope="col" title="{words["VALUES"]}">{html.escape(x)} · {words["START"]}</th>'
        if 3 <= i <= 8 else f'<th scope="col">{html.escape(x)}</th>'
        for i, x in enumerate(columns)
    )
    words.update(TITLE=title, SWITCH=switch, RULES=json.dumps(rules, ensure_ascii=False),
                 HEADERS=headers, DATA=payload, SOURCE=source)
    return re.sub(r"@@([A-Z_]+)@@", lambda match: words[match[1]], _HTML)


def write_page(path, report, *, lang="zh", theme="dark"):
    path = Path(path)
    content = render_page(path, report, lang=lang, theme=theme)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(content)
    report["html_file"] = path.name
    report["html_channels"] = {
        f"CH{n}": g["series"] for n, g in _channels(report["groups"])
    }
    return path


_HTML = r"""<!doctype html>
<html lang="@@LANG@@" data-theme="@@THEME@@">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline';script-src 'unsafe-inline';base-uri 'none';form-action 'none'">
<title>@@SOURCE@@ · @@TITLE@@</title>
<style>
:root{
 color-scheme:dark;--paper:#101216;--surface:#191C22;--ink:#F1F0EA;--muted:#B7B9BD;
 --gold:#E7CA8D;--on-gold:#211C12;--tint:#302C24;--rim:#645337;
 --line:#30343D;--soft:#22262E;--hover:#292E37;--green:#62DBAB;--amber:#FFA34D;
 --rank:54px;--qc:50px
}
:root[data-theme=light]{
 color-scheme:light;--paper:#F5F8F9;--surface:#FFFFFF;--ink:#182E39;--muted:#516674;
 --gold:#146E70;--on-gold:#FFFFFF;--tint:#E1F1F0;--rim:#9AB9BD;
 --line:#D7E3E6;--soft:#EEF4F5;--hover:#F0F8F7;--green:#10764E;--amber:#C7630C;
 --changed:#925311
}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.4 "Segoe UI","Microsoft YaHei UI","PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
button{font:inherit;cursor:pointer;color:inherit;background:none;border:0;white-space:nowrap}
button:focus-visible,summary:focus-visible,.viewport:focus-visible{outline:2px solid var(--gold);outline-offset:-2px}
main{width:min(100%,1720px);height:100vh;height:100dvh;margin:auto;display:flex;flex-direction:column;padding:0 clamp(16px,2.7vw,48px)}
header{display:grid;grid-template-columns:minmax(0,1fr) auto auto;align-items:center;gap:14px;padding:26px 0 18px}
#theme{width:42px;height:42px;display:grid;place-items:center;padding:0;align-self:start;border:1px solid var(--line);background:var(--surface);color:var(--gold);border-radius:10px}
#theme:hover{background:var(--tint);border-color:var(--rim)}
#theme[aria-checked=true] .sun,#theme[aria-checked=false] .moon{display:none}
.identity{min-width:0}
h1{margin:0;display:flex;align-items:center;gap:12px;font-size:clamp(22px,1.83vw,30px);line-height:1.3;font-weight:650;letter-spacing:-.025em}
svg{display:block;flex-shrink:0}
h1 svg{color:var(--gold)}
.source{display:flex;align-items:center;flex-wrap:wrap;gap:4px 12px;margin-top:8px;color:var(--muted);font-size:13px}
#cycle,#selection{overflow-wrap:anywhere;color:var(--ink);font-weight:600}
#selection{color:var(--gold)}
.filename{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;border-left:1px solid var(--rim);padding-left:12px}
.policies{display:flex;flex-direction:column;align-items:flex-end;flex:none;gap:6px}
.switch{display:flex;background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:3px;gap:2px}
.switch button{border-radius:7px;font-weight:600;font-size:14px;line-height:34px;padding:0 21px;color:var(--muted)}
.switch button:hover{background:var(--hover);color:var(--ink)}
.switch button[aria-pressed=true]{background:var(--gold);color:var(--on-gold)}
.switch button[aria-pressed=true]:focus-visible{outline-color:var(--on-gold)}
#rule{color:var(--muted);font-size:12px;margin-right:3px}
nav{display:flex;align-items:center;gap:18px;padding-right:14px;background:var(--surface);border:1px solid var(--line);border-radius:12px 12px 0 0;overflow:hidden}
#tabs{display:flex;align-items:stretch;flex:1;overflow-x:auto;scrollbar-width:none}
#tabs::-webkit-scrollbar{display:none}
#tabs button{position:relative;padding:12px clamp(8px,.81vw,15px) 13px;font-size:14px;font-weight:550;color:var(--muted);flex:1 0 auto;max-width:96px}
#tabs button:hover{color:var(--ink);background:var(--hover)}
#tabs button[aria-selected=true]{color:var(--gold);font-weight:700;background:var(--tint)}
#tabs button[aria-selected=true]:after{position:absolute;content:"";bottom:0;left:0;right:0;height:2px;background:var(--gold)}
#count{font-size:13px;color:var(--muted);white-space:nowrap;min-width:52px;text-align:right}
#winner{color:var(--green);font-size:13px;font-weight:650;white-space:nowrap}
nav .arrow{padding:7px 6px;color:var(--gold)}
nav .arrow:disabled{opacity:.3;cursor:default}
.viewport{min-height:0;overflow:auto;overscroll-behavior:contain;margin-bottom:18px;background:var(--surface);border:1px solid var(--line);border-top:0;border-radius:0 0 12px 12px;scrollbar-color:var(--rim) transparent;scrollbar-width:thin}
table{border-spacing:0;width:100%;white-space:nowrap;text-align:left;line-height:1.35;font-size:clamp(13px,.99vw,15px)}
th,td{padding:10px clamp(8px,.88vw,16px);border-bottom:1px solid var(--line)}
thead th{position:sticky;top:0;z-index:2;background:var(--soft);font-size:13px;font-weight:600;color:var(--muted);padding-block:12px}
tr{--bg:var(--surface)}
tbody tr:hover{--bg:var(--hover)}
td{background:var(--bg)}
th:nth-child(1),td:nth-child(1),th:nth-child(2),td:nth-child(2),th:nth-child(11),td:nth-child(11){text-align:center;padding-inline:6px}
th:first-child,td:first-child{width:var(--rank);min-width:var(--rank);max-width:var(--rank)}
th:nth-child(2),td:nth-child(2){width:var(--qc);min-width:var(--qc);max-width:var(--qc)}
td:first-child{color:var(--muted)}
th:nth-child(3),td:nth-child(3),th:nth-child(10),td:nth-child(10){text-align:right}
th:nth-child(3),td:nth-child(3){padding-right:clamp(15px,1.65vw,30px)}
th:nth-child(3),td:nth-child(3){font-weight:650;color:var(--gold)}
th:nth-child(11){min-width:42px}
td:last-child{color:var(--muted);font-size:.95em}
td.recommended{color:var(--green);font-weight:600}
.dot{display:inline-block;width:10px;height:10px;vertical-align:1px;border-radius:50%;background:var(--green)}
.dot.orange{background:var(--amber)}
td b{color:var(--muted);font-weight:500}
td .number{color:var(--ink)}
td.changed b{color:var(--changed,var(--gold));text-decoration:underline dotted;text-underline-offset:3px}
tr.boundary td{border-top:1px solid var(--rim)}
#list th:nth-child(3)::after{content:" ↑";font-size:14px;color:var(--gold);font-weight:700}
#extra{font-size:13px}
details summary{cursor:pointer;color:var(--gold);font-weight:600;padding:10px 14px}
#simple{font-size:13px;border-bottom:1px solid var(--line)}
#simple[open]{margin-bottom:12px}
#simpleInfo{margin:0 14px 8px;color:var(--muted);overflow-wrap:anywhere}
#absence{background:var(--tint);border-left:3px solid var(--gold);font-size:13px}
#absenceText{margin:0;padding:0 14px 12px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.7;color:var(--ink)}
#empty{text-align:center;color:var(--muted);padding:60px 0}
[hidden]{display:none!important}
@media(max-width:1320px){
 main{padding-inline:18px}nav{gap:8px}
 th,td{padding-inline:8px}#tabs button{padding-inline:8px;font-size:13px}
}
@media(max-width:1140px){
 :root{--rank:46px;--qc:42px}main{padding-inline:12px}
 .switch button{padding-inline:13px}
 table{min-width:1120px}
 th:nth-child(-n+3),td:nth-child(-n+3){position:sticky;z-index:1}
 th:nth-child(-n+3){z-index:3}
 th:first-child,td:first-child{left:0}
 th:nth-child(2),td:nth-child(2){left:var(--rank)}
 th:nth-child(3),td:nth-child(3){left:calc(var(--rank) + var(--qc));box-shadow:inset -1px 0 var(--line)}
}
@media(max-width:860px){
 header{grid-template-columns:minmax(0,1fr) auto;align-items:start;gap:12px;padding-block:16px 10px}
 #theme{grid-column:2;grid-row:1}
 .policies{grid-column:1/-1;align-items:stretch;gap:5px}
 #rule{text-align:center}
 .switch button{flex:1;line-height:1.25;padding:8px 5px;font-size:13px;white-space:normal}
}
@media(max-width:760px){
 h1{font-size:21px;gap:9px}h1 svg{width:31px}.source{font-size:12px;gap:4px 9px;margin-top:5px}
 #count{font-size:12px;min-width:44px}nav{gap:5px;flex-wrap:wrap}
 #winner{order:5;width:100%;padding:3px 0 7px 10px;font-size:12px;white-space:normal}
 th,td{padding-block:11px}
}
@media print{
 #theme{display:none}header{grid-template-columns:minmax(0,1fr) auto}
 :root[data-theme=light]{--paper:#fff}
 :root{color-scheme:light;--paper:#fff;--surface:#fff;--ink:#16181D;--muted:#474B52;--gold:#785014;--on-gold:#fff;--tint:#FAF5E8;--rim:#C8BAA0;--line:#D6D9DE;--soft:#F3F4F6;--hover:#fff;--green:#097749;--amber:#CA6600}
 main{height:auto;padding:0}nav .arrow,#tabs button[aria-selected=false],.switch button[aria-pressed=false]{display:none}
 .viewport{overflow:visible}table{min-width:0;font-size:8pt}th,td,thead th{position:static!important;font-size:8pt;padding:4px}
 tr{break-inside:avoid}*{print-color-adjust:exact}
}
</style>
</head>
<body>
<main>
<header>
<div class="identity">
<h1><svg width="38" height="30" viewBox="0 0 38 30" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M1 26H6Q9 6 21 3Q25 12 37 14" stroke-width="2.4"/><path d="M6 26Q10 15 21 12Q25 19 37 20" opacity=".72" stroke-width="2.2"/><path d="M6 26Q12 22 21 21Q26 25 37 26" opacity=".45" stroke-width="2.2"/></svg>@@TITLE@@</h1>
<div class="source"><span id="cycle"></span><span id="selection" hidden></span><span id="ranges" hidden title="Remove ranges at start and end of injections"></span><span class="filename" title="@@SOURCE@@">@@SOURCE@@</span></div>
</div>
<div class="policies">
@@SWITCH@@<div id="rule" aria-live="polite"></div>
</div>
<button type="button" id="theme" role="switch" aria-checked="@@LIGHT_ON@@" aria-label="@@LIGHT_MODE@@" title="@@THEME_HINT@@">
<svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
<g class="sun"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.4 1.4m11.2 11.2L19 19M5 19l1.4-1.4M17.6 6.4L19 5"/></g>
<path class="moon" d="M20.7 14.3A9 9 0 0 1 9.7 3.3a9 9 0 1 0 11 11Z"/>
</svg>
</button>
</header>
<nav aria-label="@@CHANNELS@@">
<button type="button" hidden class="arrow" id="prev" aria-label="@@PREV@@"><svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="M10 3 5 8l5 5" stroke="currentColor" fill="none" stroke-width="1.8"/></svg></button>
<div id="tabs" role="tablist" aria-label="@@CHANNEL@@"></div>
<button type="button" hidden class="arrow" id="next" aria-label="@@NEXT@@"><svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="m6 3 5 5-5 5" stroke="currentColor" fill="none" stroke-width="1.8"/></svg></button>
<span id="winner" aria-live="polite" hidden></span><span id="count" aria-live="polite"></span>
</nav>
<div class="viewport" id="panel" role="tabpanel" tabindex="0">
<details id="absence" hidden>
<summary id="missing"></summary>
<p id="absenceText"></p>
</details>
<details id="simple" hidden>
<summary id="simpleTitle"></summary>
<p id="simpleInfo"></p>
<table aria-label="@@SIMPLE@@"><thead><tr>@@HEADERS@@</tr></thead><tbody id="simpleRow"></tbody></table>
</details>
<table id="list"><thead><tr>@@HEADERS@@</tr></thead><tbody id="rows"></tbody></table>
<div id="empty" hidden>@@EMPTY@@</div>
<details id="extra" hidden><summary>@@EXTRA_HEADING@@</summary><table><thead><tr>@@HEADERS@@</tr></thead><tbody id="extraRow"></tbody></table></details>
<noscript>@@NOSCRIPT@@</noscript>
</div>
</main>
<script type="application/json" id="data">@@DATA@@</script>
<script>
"use strict";
const el=id=>document.getElementById(id), dataset=JSON.parse(el("data").textContent), tabs=el("tabs");
const theme=el("theme");
theme.onclick=()=>{
 const root=document.documentElement, light=root.dataset.theme!=="light";
 root.dataset.theme=light?"light":"dark";
 theme.setAttribute("aria-checked",String(light));
 theme.title=light?"@@USE_DARK@@":"@@USE_LIGHT@@";
};
const policies=Array.from(document.querySelectorAll(".switch button"));
const rules=@@RULES@@;
const choices=dataset.map(page=>page.export==="all"?Object.keys(rules)[0]:page.export);
let active=0;
function cell(tr,text){
 const c=tr.insertCell(); if(text!=null)c.textContent=text;return c;
}
function line(parent,d,rank,molar,boundary=false,id=null){
 const [green,kd,pars,chi,u,note]=d;
 const tr=parent.insertRow();if(boundary)tr.className="boundary";
 const position=cell(tr,rank);
 if(id!=null)position.title="@@TRIAL@@"+id;
 const dot=document.createElement("span"),label=green?"@@GREEN@@":"@@ORANGE@@";
 dot.className=green?"dot":"dot orange";dot.setAttribute("role","img");dot.setAttribute("aria-label",label);dot.title=label;
 cell(tr).append(dot);const affinity=cell(tr,kd);if(molar)affinity.title=molar+" M";
 const defaults=dataset[active].defaults;
 for(const [j,[mode,number]] of pars.entries()){
  const c=cell(tr),tag=document.createElement("b"),v=document.createElement("span");
  tag.textContent=mode;v.textContent=number;v.className="number";c.append(tag," ",v);
  if(mode==="constant" && defaults && number!==defaults[j]){
   c.className="changed";c.title="@@FIXED@@"+defaults[j];
  }
 }
 cell(tr,chi);cell(tr,u);
 const review=cell(tr,note);if(note==="@@RECOMMENDED@@")review.className="recommended";
}
const buttons=dataset.map((page,i)=>{
 const b=document.createElement("button");b.type="button";b.textContent=page.name;b.id="page-"+i;
 b.setAttribute("role","tab");b.setAttribute("aria-controls","panel");b.onclick=()=>show(i);
 b.onkeydown=ev=>{
   const k=ev.key, dest=k==="ArrowRight"?(i+1)%dataset.length:k==="ArrowLeft"?(i+dataset.length-1)%dataset.length:k==="Home"?0:k==="End"?dataset.length-1:null;
   if(dest===null)return;ev.preventDefault();show(dest);buttons[dest].focus({preventScroll:true});
 };
 tabs.append(b);return b;
});
function centerActive(){
 const b=buttons[active],offset=b.getBoundingClientRect().left-tabs.getBoundingClientRect().left;
 if(offset<0 || offset+b.offsetWidth>tabs.clientWidth)tabs.scrollLeft+=offset+(b.offsetWidth-tabs.clientWidth)/2;
}
function fitNav(){
 el("prev").hidden=el("next").hidden=true;
 const fits=tabs.scrollWidth<=tabs.clientWidth+1;
 el("prev").hidden=el("next").hidden=fits;centerActive();
}
function show(i){
 active=i;
 const policy=choices[i], page=dataset[i], values=page[policy], pick=page[policy+"Extra"];
 buttons.forEach((b,j)=>{b.setAttribute("aria-selected",String(i===j));b.tabIndex=i===j?0:-1;});
 policies.forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.mode===policy)));
 el("prev").disabled=i===0;el("next").disabled=i===dataset.length-1;
 el("cycle").textContent=page.cycles;
 const selection=el("selection");
 selection.hidden=!page.selection;
 selection.textContent=page.selection||"";
 selection.title=page.selected_ids?"@@IDS@@"+page.selected_ids.join("@@SEP@@"):"";
 el("ranges").hidden=page.removed==null;
 el("ranges").textContent="Remove ranges · "+(page.removed?"@@ON@@":"@@OFF@@");
 const [name,rule]=rules[policy];
 if(el("options"))el("options").hidden=page.export!=="all";
 el("rule").textContent=page.export!=="all" && Object.keys(rules).length>1?name+" · "+rule:rule;
 const best=page.qualified_KD?.[policy], badge=el("winner");
 badge.hidden=!best;
 badge.textContent=best?"@@LOWEST@@  "+best.text+" · @@TRIAL@@"+best.id:"";
 const note=page.absence_notes?.[policy], absence=el("absence");
 const [headline,...detail]=(note||"").split(/\r\n?|\n/);
 absence.hidden=!!best || (!note && !page.qualified_KD);
 absence.open=false;
 el("missing").textContent=absence.hidden?"":headline||"@@MISSING@@";
 el("absenceText").textContent=absence.hidden?"":note?detail.join("\n"):(page.rescue||"")+"@@LIMIT@@";
 const strategy=page.strategy==="kd"?"@@SEARCH@@":"@@BASELINE@@";
 badge.title=strategy+" · @@WINNER@@"+
  (best?"@@TRIAL@@"+best.id+" · "+best.M+" M · "+best.modes+" · @@INITIAL@@ "+best.initial.join(", "):"");
 el("count").textContent="@@COUNT_START@@"+values.length+(values.length===1?"@@COUNT_ONE@@":"@@COUNT_MANY@@");el("count").title=page.runs;
 el("panel").setAttribute("aria-labelledby",buttons[i].id);
 el("list").setAttribute("aria-label",page.name+" "+name);
 el("list").hidden=!values.length;
 el("empty").hidden=!!values.length || !absence.hidden;el("rows").replaceChildren();
 values.forEach((d,j)=>line(el("rows"),d,j+1,page[policy+"M"][j],j>0 && values[j-1][0] && !d[0],page[policy+"Ids"][j]));
 const alt=page[policy+"Simple"], simple=el("simple");
 simple.hidden=!alt;simple.open=false;el("simpleRow").replaceChildren();
 el("simpleTitle").textContent="";el("simpleInfo").textContent="";
 if(alt){
  el("simpleTitle").textContent="@@SIMPLE@@ · @@TRIAL@@"+alt.id+" · KD "+alt.row[1]+" M@@COMMA@@"+alt.difference+
   (alt.fixed.length?" · @@ALTERED@@":"");
  el("simpleInfo").textContent="@@UNROUNDED@@ "+alt.M+" M"+
   (alt.fixed.length?" · @@CHANGED@@"+alt.fixed.join("@@SEP@@"):"");
  line(el("simpleRow"),alt.row,"@@ALT@@",alt.M,false,alt.id);
 }
 el("extra").hidden=!pick;el("extra").open=false;el("extraRow").replaceChildren();
 if(pick)line(el("extraRow"),pick,"@@EXTRA@@",page[policy+"ExtraM"],false,page[policy+"ExtraId"]);
 el("panel").scrollTop=0;el("panel").scrollLeft=0;centerActive();
}
policies.forEach(b=>b.onclick=()=>{if(choices[active]!==b.dataset.mode){choices[active]=b.dataset.mode;show(active);}});
el("prev").onclick=()=>{if(active>0)show(active-1);};
el("next").onclick=()=>{if(active+1<dataset.length)show(active+1);};
 document.querySelector("#list th:nth-child(3)").title="@@KD_HINT@@";
window.addEventListener("resize",fitNav);show(0);fitNav();
</script>
</body></html>
"""
