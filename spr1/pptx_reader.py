"""Read measured traces from editable OOXML charts."""
from __future__ import annotations

import csv
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
import posixpath
import re
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

import numpy as np


_C = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"
_RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
_CHART_PATH = re.compile(r"ppt/(?:slides/)?charts/chart[1-9]\d*\.xml")
_MAX_MEMBER = 64 * 1024**2
_PROFILE = {"contact_s": 120, "flow_ul_min": 30, "rate_hz": 10}
_FIT = re.compile(r"(?<![a-z])(?:fit(?:ted|ting)?|predicted|calculated|residuals?|model)(?![a-z])|拟合|残差|预测", re.I)


def _need(condition, message):
    if not condition:
        raise ValueError(f"PPTX 读取失败，{message}")


def _xml(archive, name):
    entry = archive.getinfo(name)
    _need(entry.file_size <= _MAX_MEMBER, f"{name} 超过单个部件大小上限")
    raw = archive.read(entry)
    _need(b"\0" not in raw and not re.search(br"<!DOCTYPE|<!ENTITY", raw, re.I),
          "仅支持不含实体声明的 UTF-8 XML")
    return ET.fromstring(raw)


def _text(element):
    return "".join(node.text or "" for node in element.findall(".//{*}t")).strip()


def _line_color(element):
    color = element.find("{*}spPr/{*}ln/{*}solidFill/{*}srgbClr")
    if color is None:
        return None
    value = color.get("val", "").upper()
    _need(re.fullmatch(r"[0-9A-F]{6}", value), "颜色编码无效")
    return value


def _axis(series, axis):
    parent = series.find(_C + axis)
    _need(parent is not None, "散点图缺少时间或响应轴")
    caches = parent.findall(f"{_C}numRef/{_C}numCache") + parent.findall(_C + "numLit")
    _need(len(caches) == 1, "需保留散点图完整数值缓存，图片和外链数据不能用于拟合")
    cache = caches[0]
    data = cache.findall(_C + "pt")
    _need(len(data) > 0 and len(data) == int(cache.find(_C + "ptCount").attrib["val"]),
          "曲线数值缓存有缺失")
    arr = np.empty(len(data), dtype=float)
    for i, point in enumerate(data):
        _need(int(point.attrib["idx"]) == i, "曲线缓存缺点、重复或乱序")
        arr[i] = float(point.findtext(_C + "v"))
    _need(np.isfinite(arr).all(), "曲线数据含缺失或非有限值")
    return arr


def _read_chart(archive, name, *, detail=False, select=None):
    """Return measured series by c:idx, never by their drawing order."""
    _need(_CHART_PATH.fullmatch(name), "图表路径需要指向 PPTX 内的 ppt/charts/chartN.xml")
    graph = _xml(archive, name)
    if detail:
        titles = _text(graph)
        _need("Time (s)" in titles and "Relative response (RU)" in titles, "无法确认曲线单位 s 和 RU")
    found, seen = {}, set()
    for series in graph.findall(f".//{_C}scatterChart/{_C}ser"):
        idx = int(series.find(_C + "idx").attrib["val"])
        _need(idx >= 0 and idx not in seen, "散点图序列编号无效或重复")
        seen.add(idx)
        if select is not None and idx not in select:
            continue
        color = _line_color(series)
        title = series.find(_C + "tx")
        label = "" if title is None else " ".join(v.text or "" for v in title.iter(_C + "v"))
        if color == "000000" or _FIT.search(label):
            _need(select is None, f"{name} 的序列 {idx} 是拟合线、残差或黑色保留线")
            continue
        _need(select is not None or color, "无法核实实测线颜色，请使用 .curves.csv 显式映射")
        t, y = _axis(series, "xVal"), _axis(series, "yVal")
        _need(len(t) == len(y), "时间与响应点数不相等")
        tick = np.rint(t * 10)
        _need(np.max(abs(t * 10 - tick)) <= .001 and np.all(np.diff(tick) == 1),
              "需要完整 10 Hz 时间轴，不能缺点或乱序")
        _need(t[0] <= -.15 and t[-1] >= 120.25, "曲线缺少基线、120 s 结合段或解离段")
        found[idx] = color, t, y
    _need(found and (select is None or select == set(found)), f"{name} 缺少指定的实测散点曲线")
    return found


def _sidecar(archive, path):
    _need(path.resolve().parent == path.parent.resolve() and path.is_file()
          and path.stat().st_size <= _MAX_MEMBER, "映射文件须在 PPTX 同一目录内且不超过 64 MiB")
    expected = {"series", "chart", "series_index", "concentration_M", *_PROFILE}
    refs, requests = {}, {}
    with path.open("r", encoding="utf-8-sig", newline="") as src:
        rows = csv.DictReader(src, strict=True)
        cols = rows.fieldnames or []
        _need(expected.issubset(cols) and len(set(cols)) == len(cols),
              "映射表列名缺失或重复，要求 " + ", ".join(sorted(expected)))
        for row in rows:
            _need(None not in row and None not in row.values(), "映射表列数错误")
            _need(all(float(row[k]) == v for k, v in _PROFILE.items()),
                  "映射表仅支持 120 s、30 µL/min、10 Hz")
            group, name = row["series"].strip(), row["chart"].strip()
            idx, c = int(row["series_index"]), float(row["concentration_M"])
            _need(group and np.isfinite(c) and c > 0., "映射表需要组名和正浓度 M")
            wanted = requests.setdefault(name, set())
            _need(idx not in wanted, "映射表重复使用同一图表序列")
            wanted.add(idx)
            cycle = row.get("cycle", row.get("Cycle", "")).strip()
            refs.setdefault(group, []).append((name, idx, c, int(cycle) if cycle else None))
    _need(refs, "映射表没有实测曲线")
    cache = {name: _read_chart(archive, name, select=wanted) for name, wanted in requests.items()}
    result, cycles = {}, {}
    for key, entries in refs.items():
        result[key] = [(*cache[name][idx][1:], c) for name, idx, c, _ in entries]
        labels = [entry[-1] for entry in entries]
        if all(i is not None and i > 0 for i in labels) and len(set(labels)) == len(labels):
            cycles[key] = labels
    return result, cycles


def _box(obj):
    tr = obj.find(".//{*}xfrm")
    a, b = tr.find("{*}off"), tr.find("{*}ext")
    return tuple(int(item.attrib[key]) for item, key in ((a, "x"), (a, "y"), (b, "cx"), (b, "cy")))


def _legend(page):
    labels = {}
    for shape in page.findall(".//{*}sp"):
        match = re.fullmatch(r"((?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\s*nM", _text(shape))
        if match:
            labels[shape] = Decimal(match[1])
    colors = {}
    for line in page.findall(".//{*}cxnSp"):
        x, y, w, h = _box(line)
        rgb = _line_color(line)
        matches = []
        for shape in labels:
            a, b, _, height = _box(shape)
            if x + w == a and b <= y <= b + height:
                matches.append(shape)
        _need(h == 0 and len(matches) == 1, "浓度标签与图例线无法唯一配对")
        _need(rgb and rgb != "000000" and rgb not in colors, "图例颜色重复或与拟合线冲突")
        colors[rgb] = labels.pop(matches[0])
    _need(colors and not labels and len(set(colors.values())) == len(colors), "浓度图例缺失或重复")
    return colors


def _samples(page, groups):
    table = [[_text(cell) for cell in row.findall("{*}tc")] for row in page.findall(".//{*}tr")]
    required = {"Cycle", "Channel", "Sensorgram type", "Analysis step purpose", "Injection type",
                "Concentration (nM)", "Excluded", "Blank cycles", "Curve markers"}
    _need(len(table) > 1 and required.issubset(table[0]) and len(set(table[0])) == len(table[0]),
          "样品表缺少必要列或样品行")
    for values in table[1:]:
        row = dict(zip(table[0], values, strict=True))
        _need(row["Sensorgram type"] == "Reference subtracted"
              and row["Analysis step purpose"] == "Analysis" and row["Injection type"] == "Analyte"
              and not row["Excluded"] and not row["Curve markers"],
              "只接受扣参比、无排除标记和删点标记的样品分析曲线")
        n = int(row["Channel"])
        cycle, nm = int(row["Cycle"]), Decimal(row["Concentration (nM)"])
        blank = row["Blank cycles"]
        _need(1 <= n <= 8 and cycle > 0 and nm.is_finite() and nm > 0, "通道、循环或浓度无效")
        _need(0 < float(nm * Decimal("1e-9")) < np.inf, "浓度超出可表示范围")
        _need(re.fullmatch(r"(?:\[\d+\])+", blank), "空白循环格式不符")
        channel = groups.setdefault(n, {})
        _need(cycle not in channel, "同一通道有重复样品循环")
        channel[cycle] = nm, tuple(map(int, re.findall(r"\d+", blank)))


def _profile(runs, methods):
    _need(len(runs) == len(methods) == 1 and runs[0][0] == methods[0][0],
          "需有单次运行和同一方法摘要。图片或结果表不足以复算；可用同名 .curves.csv 指定实测序列")
    run, method = runs[0][1], methods[0][1]
    _need("INSTRUMENT TYPE/ID:|Biacore 8K+/" in run and "|DATA COLLECTION RATE:|10 Hz|" in run,
          "自动识别仅支持 8K+ 的 10 Hz 动力学导出")
    analysis = re.findall(r"\|(\d+) Analysis(?=\|)", method)
    info = re.findall(r"\|(\d+) Analysis\|Analyte 1\|[^|]*?Contact time 120 s, "
                      r"Diss time (\d+) s, Flow rate 30 [µμ][lL]/min,", method)
    _need(len(analysis) == len(info) == 1 and int(info[0][1]) > 0,
          "请核实单一 Analysis 步骤、结合 120 s、解离时长和流速 30 µL/min")
    return int(analysis[0])


def _charts(archive, page, part, thumb, detail, overview):
    rels = _xml(archive, "ppt/slides/_rels/" + posixpath.basename(part) + ".rels")
    targets = {}
    for rel in rels:
        if rel.get("Type", "").endswith("/chart") and rel.get("TargetMode", "Internal") == "Internal":
            rid = rel.attrib["Id"]
            _need(rid not in targets, "图表链接重复")
            targets[rid] = rel.attrib["Target"]
    labels = [(_box(shape), int(match[1])) for shape in page.findall(".//{*}sp")
              if (match := re.fullmatch(r"Ch (\d+), Fc 2-1", _text(shape)))]
    charts = page.findall(".//{*}graphicFrame")
    _need(charts and len(charts) == (len(labels) if overview else 1), "缩略图或单图数量不匹配")
    for frame in charts:
        target = targets[frame.find(".//{*}chart").attrib[_RID]]
        path = target[1:] if target.startswith("/") else posixpath.normpath(posixpath.join("ppt/slides", target))
        series = _read_chart(archive, path, detail=not overview)
        measured, digests = {}, {}
        for color, t, y in series.values():
            _need(color not in measured, "测量序列颜色重复")
            measured[color] = t, y
            digest = sha256(t.tobytes())
            digest.update(y.tobytes())
            digests[color] = digest.digest()
        _need(len(set(digests.values())) == len(digests), "实测曲线重复，无法唯一匹配")
        signature = tuple(sorted(digests.items()))
        if overview:
            x, y, w, h = _box(frame)
            matches = [ch for (a, b, _, _), ch in labels if x <= a < x+w and y+h <= b < y+2*h]
            _need(len(matches) == 1 and signature not in thumb, "缩略图通道无法唯一对应")
            thumb[signature] = matches[0]
        else:
            colors = _legend(page)
            _need(signature not in detail and measured.keys() == colors.keys(), "图例与实测线不符或单图重复")
            detail[signature] = {nm: measured[color] for color, nm in colors.items()}


def _native(archive):
    runs, methods, samples, thumbs, details = [], [], {}, {}, {}
    for part in archive.namelist():
        if not re.fullmatch(r"ppt/slides/slide\d+\.xml", part):
            continue
        page = _xml(archive, part)
        fields = [_text(shape) for shape in page.findall(".//{*}sp")]
        if not fields:
            continue
        title = fields[0]
        match = re.fullmatch(r"(RUN \d+)( - METHOD SUMMARY)?", title)
        if match:
            tokens = (node.text.strip() for node in page.findall(".//{*}t") if node.text)
            (methods if match[2] else runs).append((match[1], "|" + "|".join(tokens) + "|"))
        if "Evaluation - Kinetics" not in fields:
            continue
        if title == "SAMPLE TABLE":
            _samples(page, samples)
        elif title == "THUMBNAILS" or "Color by: Analyte 1 Concentration" in fields:
            _charts(archive, page, part, thumbs, details, title == "THUMBNAILS")
    count = _profile(runs, methods)
    _need(samples and thumbs.keys() == details.keys() and len(thumbs) == len(samples)
          and set(thumbs.values()) == set(samples), "样品表、缩略图和单图的通道或实测序列不匹配")
    result, cycles = {}, {}
    for key, ch in sorted(thumbs.items(), key=lambda item: item[1]):
        group = f"Ch {ch}"
        curves, rows = details[key], samples[ch]
        blank_sets = {blank for nm, blank in rows.values()}
        _need(len(blank_sets) == 1 and len(rows) == len(curves) and set(curves) == {r[0] for r in rows.values()},
              "浓度或空白循环不符")
        blanks = next(iter(blank_sets))
        _need(min(blanks) > 0 and len(set(blanks)) == len(blanks)
              and not set(blanks).intersection(rows) and len(blanks) + len(rows) == count,
              "空白和样品循环与分析次数不符")
        cycles[group] = sorted(rows)
        result[group] = [(*curves[rows[i][0]], float(rows[i][0].scaleb(-9))) for i in cycles[group]]
    return result, cycles


def load_pptx(path, *, cycle_map=None) -> dict[str, list[tuple[np.ndarray, np.ndarray, float]]]:
    """Return 10 Hz traces by channel for a 120 s injection at 30 µL/min."""
    path = Path(path)
    _need(path.suffix.lower() == ".pptx", "请先将旧格式演示文稿另存为 .pptx")
    _need(cycle_map is None or (isinstance(cycle_map, dict) and not cycle_map), "cycle_map 需要一个空字典")
    side = path.with_suffix(".curves.csv")
    try:
        with ZipFile(path) as archive:
            names = archive.namelist()
            _need(len(names) == len(set(names)), "压缩文件存在同名成员")
            result, labels = _sidecar(archive, side) if side.exists() else _native(archive)
    except (BadZipFile, KeyError, IndexError, AttributeError, TypeError, ET.ParseError,
            csv.Error, InvalidOperation, OverflowError, UnicodeError, RuntimeError) as exc:
        raise ValueError(f"PPTX 结构、曲线缓存或映射文件不可用。{exc}") from exc
    if cycle_map is not None:
        cycle_map.update(labels)
    return result
