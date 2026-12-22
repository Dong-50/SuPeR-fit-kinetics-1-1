"""Read numeric time, response and concentration columns from Excel."""

from __future__ import annotations

from decimal import Decimal
from itertools import islice
import math
from pathlib import Path
import re
import unicodedata

import numpy as np


class NoPointData(ValueError):
    """No supported observation table. A companion PPTX may contain the points."""


def _text(x):
    return "" if x is None else unicodedata.normalize("NFKC", str(x)).strip()


def _key(x):
    return re.sub(r"[\s_\[\]()（）]", "", _text(x)).casefold().replace("μ", "u")


def _get(row, j):
    return row[j] if j is not None and j < len(row) else None


def _label(x):
    if isinstance(x, float) and x.is_integer():
        x = int(x)
    s = _text(x)
    if not s or s.startswith("=") or isinstance(x, bool):
        raise ValueError("缺少通道或周期标识，不能按空格或行号推断")
    return s


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("实测数值为空或格式无效")
    try:
        n = float(value)
    except ValueError:
        raise ValueError("需要纯数值，不能把公式、错误或文字当作测量值") from None
    if not math.isfinite(n):
        raise ValueError("实测数值必须有限")
    return n


def _molar(value, exponent):
    return float(Decimal(str(_number(value))).scaleb(exponent))


_TIME = {
    "times",
    "timesec",
    "timeseconds",
    "时间s",
    "时间秒",
    "实测时间s",
    "measuredtimes",
}
_RESP = {
    "responseru",
    "relativeresponseru",
    "measuredresponseru",
    "observedru",
    "实测响应ru",
    "响应ru",
    "相对响应ru",
    "实测ru",
}
_ID = {
    "curve",
    "curveid",
    "cycle",
    "cycleid",
    "cyclenumber",
    "周期",
    "周期号",
    "曲线",
    "曲线编号",
}
_SERIES = {"series", "channel", "通道", "通道号", "组", "组别"}
_UNITS = {"m": 0, "mm": -3, "um": -6, "nm": -9, "pm": -12}
_CONC = {
    prefix + unit: power
    for prefix in (
        "concentration",
        "conc",
        "analyte1concentration",
        "浓度",
        "分析物浓度",
    )
    for u, power in _UNITS.items()
    for unit in (u, u + "ol/l")
}
_WIDE = re.compile(
    r"(?:(?:response|响应|relativeresponse|实测响应)(?:ru)?)?(?:c=)?"
    r"([+]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)([munp]?m)(?:ol/l)?(?:ru)?"
)
_META = {
    k: (expected, description)
    for keys, expected, description in [
        (
            (
                "contacts",
                "contacttimes",
                "associations",
                "associationtimes",
                "analyte1contacttimes",
                "结合时长s",
                "接触时间s",
            ),
            120,
            "结合时间 120 s",
        ),
        (
            (
                "ratehz",
                "samplingratehz",
                "samplefrequencyhz",
                "samplingfrequencyhz",
                "采样频率hz",
            ),
            10,
            "采样频率 10 Hz",
        ),
        (
            (
                "flowulmin",
                "flowul/min",
                "flowrateul/min",
                "analyte1flowrateul/min",
                "流速ul/min",
            ),
            30,
            "流速 30 µL/min",
        ),
    ]
    for k in keys
}


def _meta(key, value):
    if key in _META and _number(value) != _META[key][0]:
        raise ValueError("当前版本只支持" + _META[key][1])


def _single(h, names, label, required=True):
    inds = [j for j, key in enumerate(h) if key in names]
    if len(inds) > 1 or (not inds and required):
        raise ValueError(f"{label}缺失或不唯一")
    return inds[0] if inds else None


def _header(sheet):
    """Read up to 40 preamble rows. Exclude sparse report-point tables."""
    rows = sheet.iter_rows(values_only=True)
    for row in islice(rows, 40):
        h = list(map(_key, row))
        if "windows" in h and ("sensorgramtype" in h or "absoluteresponseru" in h):
            return None
        if _TIME.intersection(h):
            return h, rows
        if (
            h
            and h[0] in _META
            and re.fullmatch(r"[+-]?\d+(?:\.\d+)?", _text(_get(row, 1)))
        ):
            _meta(h[0], row[1])
    return None


def _trial_map(summary):
    """A trial workbook carries concentration and observation count by cycle."""
    rows = summary.iter_rows(values_only=True)
    channel = None
    for row in islice(rows, 40):
        title = re.search(r"\bCH\s*(\d+)\b", _text(_get(row, 0)), re.I)
        if title:
            channel = "Ch " + title[1]
        h = list(map(_key, row))
        if "cycle" in h and "实测点数" in h:
            break
    else:
        raise ValueError("独立试算缺少周期及实测点数表")
    ix = h.index("cycle")
    ic = _single(h, _CONC, "带单位的浓度")
    size = h.index("实测点数")
    table = {}
    for row in rows:
        if not any(v is not None for v in row):
            continue
        cycle = _label(row[ix])
        if cycle in table:
            raise ValueError("试算汇总表周期重复")
        table[cycle] = (_molar(_get(row, ic), _CONC[h[ic]]), _number(_get(row, size)))
    return channel or summary.title, table


def _group(s, kind):
    value = _label(s)
    if kind in {"channel", "通道", "通道号"} and value.isdecimal():
        return "Ch " + value
    return value


def _append(traces, group, cycle, t, y, c):
    if c <= 0:
        raise ValueError("拟合需要正浓度，请先处理空白")
    curves = traces.setdefault(group, {})
    x, obs, concentration = curves.setdefault(cycle, ([], [], c))
    if c != concentration:
        raise ValueError(f"同一通道的周期 {cycle} 对应多个浓度")
    x.append(_number(t))
    obs.append(_number(y))


def _long(rows, h, name, trial, studio):
    x = _single(h, _TIME, "时间列")
    y = _single(h, {"双扣ru"} if studio else _RESP, "实测响应 RU")
    cid = _single(h, _ID, "周期或曲线标识")
    series = _single(h, _SERIES, "通道", False)
    conc = None if trial else _single(h, _CONC, "带单位的浓度")
    metadata = [(j, k) for j, k in enumerate(h) if k in _META]
    phase = _single(h, {"阶段"}, "阶段") if studio else None
    traces = {}
    for row in rows:
        if all(v is None for v in row):
            continue
        for j, k in metadata:
            _meta(k, _get(row, j))
        group = name if series is None else _group(_get(row, series), h[series])
        cycle = _label(_get(row, cid))
        t, ru = _get(row, x), _get(row, y)
        if trial:
            if cycle not in trial:
                raise ValueError("实测周期未在试算表中声明")
            c = trial[cycle][0]
            # The parallel prediction clock may extend beyond the measured one.
            if t is None and ru is None:
                continue
        else:
            c = _molar(_get(row, conc), _CONC[h[conc]])
        if studio:
            step = _text(_get(row, phase))
            if step == "再生" or c == 0:
                continue
            sec = _number(t)
            if step != ("基线" if sec < 0 else "结合" if sec < 120 else "解离"):
                raise ValueError("生成器的阶段与 120 s 结合时长不符")
        _append(traces, group, cycle, t, ru, c)
    if trial:
        actual = {k: len(v[0]) for k, v in traces.get(name, {}).items()}
        if actual != {k: n for k, (_, n) in trial.items()}:
            raise ValueError("曲线坐标与试算表周期或实测点数不一致")
    if not traces:
        raise ValueError("逐点表为空或仅有空白周期")
    return traces


def _wide(rows, h, name):
    x = _single(h, _TIME, "时间列")
    cols = {}
    metadata = []
    for j, k in enumerate(h):
        if j == x or not k:
            continue
        if k in _META:
            metadata.append((j, k))
            continue
        m = _WIDE.fullmatch(k)
        if not m:
            raise ValueError("宽表的每个响应列都要注明浓度和单位，例如 25 nM (RU)")
        cols[j] = _molar(m[1], _UNITS[m[2]])
    if not cols:
        raise ValueError("缺少带浓度的响应列")
    traces = {}
    for row in rows:
        if all(v is None for v in row):
            continue
        if any(v is not None and not _get(h, j) for j, v in enumerate(row)):
            raise ValueError("宽表有未注明浓度和单位的数据列")
        for j, k in metadata:
            _meta(k, _get(row, j))
        for j, c in cols.items():
            _append(traces, name, "col" + str(j), _get(row, x), _get(row, j), c)
    if not traces:
        raise ValueError("宽表没有逐点响应")
    return traces


def _validate(name, group):
    if not 2 <= len(group) <= 64 or len({c for _, _, c in group.values()}) < 2:
        raise ValueError(f"{name} 需要 2 至 64 条逐点曲线且至少两个不同浓度")
    out = []
    for ident, (x, y, c) in group.items():
        t = np.asarray(x, float)
        tick = np.rint(t * 10)
        if (
            t[0] > -0.15
            or t[-1] < 120.25
            or np.max(abs(t * 10 - tick)) > 0.001
            or not np.all(np.diff(tick) == 1)
        ):
            raise ValueError(
                f"{name} {ident} 要求完整、顺序的 10 Hz 时轴及基线、120 s 结合和解离段"
            )
        out.append((t, np.asarray(y, float), c))
    return out


def _read(book):
    groups, cycles = {}, {}
    trial_sheets = {"独立试算", "曲线坐标"}.issubset(book.sheetnames)
    if "设置与真值" in book.sheetnames and "循环曲线" in book.sheetnames:
        for row in islice(book["设置与真值"].iter_rows(values_only=True), 80):
            _meta(_key(_get(row, 0)) + _key(_get(row, 2)), _get(row, 1))
    for sheet in book.worksheets:
        if _key(sheet.title) in {
            "reportpointtable",
            "报告点表",
            "拟合残差",
            "偶联曲线",
        }:
            continue
        info = _header(sheet)
        if info is None:
            continue
        h, rows = info
        studio = sheet.title == "循环曲线" and "双扣ru" in h
        trial = sheet.title == "曲线坐标" and trial_sheets
        try:
            if trial:
                name, table = _trial_map(book["独立试算"])
                traces = _long(rows, h, name, table, False)
            elif studio or _RESP.intersection(h) or _CONC.keys() & set(h):
                traces = _long(rows, h, sheet.title, None, studio)
            elif any(_WIDE.fullmatch(v) for v in h):
                traces = _wide(rows, h, sheet.title)
            else:
                continue
            for group, curves in traces.items():
                if group in groups:
                    raise ValueError(f"{group} 在多个工作表中重复，无法确定合并规则")
                groups[group] = _validate(group, curves)
                if all(re.fullmatch(r"[1-9][0-9]*", cid) for cid in curves):
                    cycles[group] = list(map(int, curves))
        except ValueError as exc:
            raise ValueError(f"工作表 {sheet.title}，{exc}") from exc
    if not groups:
        raise NoPointData(
            "报告点和图片无法用于逐点拟合。请用 Home → Presentation 导出的 PPTX。"
        )
    return groups, cycles


def load_excel(
    path, cycle_map=None
) -> dict[str, list[tuple[np.ndarray, np.ndarray, float]]]:
    """Return observed traces by channel, with optional cycle labels."""
    from openpyxl import load_workbook

    path = Path(path)
    if path.suffix.lower() not in (".xlsx", ".xlsm"):
        raise ValueError("请另存为 .xlsx 或 .xlsm 后输入")
    with path.open("rb") as stream:
        book = load_workbook(stream, read_only=True, data_only=False, keep_links=False)
        try:
            groups, cycles = _read(book)
        finally:
            book.close()
    if cycle_map is not None:
        cycle_map.update(cycles)
    return groups
