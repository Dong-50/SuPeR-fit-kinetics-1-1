"""Channel-local curve numbers and full-resolution input validation."""

from hashlib import sha256
import json
from math import isfinite
from struct import pack

import numpy as np


def _token(tables, cycles, numbers):
    digest = sha256(b"spr1-curves-v1")
    for name, rows in tables.items():
        labels = cycles.get(name)
        if labels is not None and len(labels) != len(rows):
            raise ValueError("曲线和循环编号数量不一致。")
        meta = [name, numbers[name], len(rows), labels]
        data = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode("utf-8")
        digest.update(pack("<Q", len(data)))
        digest.update(data)
        for t, y, c in rows:
            digest.update(pack("<QQd", len(t), len(y), c))
            for values in (t, y):
                digest.update(np.ascontiguousarray(values, dtype="<f8"))
    return digest.hexdigest()


def _preview(t, y):
    # Keep both endpoints and each interior bin's extremes in time order.
    if len(t) <= 240:
        indices = range(len(t))
    else:
        indices = [0]
        edges = np.linspace(1, len(t) - 1, 120, dtype=int)
        for a, b in zip(edges, edges[1:]):
            part = y[a:b]
            indices.extend(sorted({a + np.argmin(part), a + np.argmax(part)}))
        indices.append(len(t) - 1)
    return [[float(t[i]), float(y[i])] for i in indices]


def inspect_curves(tables, cycles, numbers):
    token = _token(tables, cycles, numbers)
    channels = []
    for name, rows in tables.items():
        labels = cycles.get(name)
        curves = [
            dict(
                id=i + 1,
                cycle=labels[i] if labels is not None else None,
                concentration=float(c),
                points=len(t),
                xy=_preview(t, y),
            )
            for i, (t, y, c) in enumerate(rows)
        ]
        channels.append(dict(name=name, number=numbers[name], curves=curves))
    return dict(token=token, channels=channels)


def read_selection(stream):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("选择信息含重复字段。")
        return obj

    try:
        request = json.loads(stream.readline(), object_pairs_hook=unique)
    except (ValueError, RecursionError) as exc:
        raise ValueError("无法读取选择信息，请重新选择曲线。") from exc
    if not isinstance(request, dict) or set(request) != {"token", "selected"}:
        raise ValueError("选择信息格式错误，请重新选择曲线。")
    return request


def select_curves(tables, cycles, numbers, request):
    if request["token"] != _token(tables, cycles, numbers):
        raise ValueError("曲线或通道信息已更改，请重新预览后选择。")
    selections = request["selected"]
    if not isinstance(selections, list) or len(selections) != len(tables):
        raise ValueError("选择列表必须与预览中的通道一一对应。")
    chosen, labels, ids = {}, {}, {}
    for (name, rows), picks in zip(tables.items(), selections, strict=True):
        if not isinstance(picks, list) or any(
            type(i) is not int or not 1 <= i <= len(rows) for i in picks
        ):
            raise ValueError("曲线序号必须是预览范围内的正整数。")
        if not picks:
            continue
        if len(set(picks)) != len(picks):
            raise ValueError("同一通道不能重复选择同一条曲线。")
        ids[name] = sorted(picks)
        chosen[name] = [rows[i - 1] for i in ids[name]]
        conc = {float(c) for _, _, c in chosen[name]}
        if len(conc) < 2 or not all(isfinite(c) and c > 0 for c in conc):
            raise ValueError(f"通道 {numbers[name]} 需要至少两个不同的正浓度。")
        if name in cycles:
            labels[name] = [cycles[name][i - 1] for i in ids[name]]
    if not chosen:
        raise ValueError("请至少选择一个通道。")
    return chosen, labels, ids
