"""Single-channel fit for the interactive parameter editor."""

import json
import re

import numpy as np

from . import PARAMETERS, Clock, automatic, fit
from .quality import prepare_qc
from .selection import _preview, select_curves

_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?")


def _initial(curves, inputs, modes, removed, en):
    if not isinstance(inputs, list) or len(inputs) != 6:
        raise ValueError("Enter six initial values." if en else "请填写六个参数初值。")
    matrix = automatic(curves, removed=removed, ri_auto=True)
    for i, (name, raw, mode) in enumerate(zip(PARAMETERS, inputs, modes)):
        parts = [v.strip() for v in str(raw).replace("，", ",").split(",")]
        if mode == "G" and len(parts) != 1:
            raise ValueError(f"{name} needs a single shared start." if en else f"{name} 全局拟合只需一个初值。")
        if len(parts) not in (1, len(curves)):
            raise ValueError(f"Enter one {name} value or one per selected curve." if en else f"{name} 请输入一个值，或按已选曲线逐条输入。")
        if len(parts) == 1:
            parts *= len(curves)
        for j, text in enumerate(parts):
            if (i == 2 and text.lower() == "ymax") or (i == 4 and text.lower() == "ymax/5"):
                continue
            if not _NUMBER.fullmatch(text) or not np.isfinite(value := float(text)):
                raise ValueError(f"Invalid {name} value." if en else f"{name} 初值无效。")
            if i in (0, 1, 3) and value < 0:
                raise ValueError(f"{name} cannot be negative." if en else f"{name} 不能为负数。")
            matrix[j, i] = value
    return matrix


def _rates(ka, kd):
    if ka == kd == "green":
        return "Kinetic constants are within instrument specifications."
    if ka == kd:
        subject = "Kinetic constants ka and kd are"
    elif "green" in (ka, kd):
        subject = "Kinetic constant " + ("ka" if kd == "green" else "kd") + " is"
    else:
        first, second = ("ka", "kd") if ka == "red" else ("kd", "ka")
        subject = f"Kinetic constant {first} is outside and kinetic constant {second} is"
    detail = "approaching" if "orange" in (ka, kd) else "outside"
    return f"{subject} {detail} the limits that can be measured by the instrument."


def _messages(result):
    uniqueness = {
        "green": "Kinetic constants appear to be uniquely determined.",
        "orange": "Kinetic constants were difficult to determine.",
        "red": "Kinetic constants cannot be uniquely determined.",
    }
    bulk = {
        "green": "No significant bulk contributions (RI) found.",
        "orange": "High bulk contributions (RI) found.",
        "grey": "Bulk contributions (RI) were not evaluated. The RI parameter is set to constant.",
    }
    return [
        _rates(result["ka_qc"], result["kd_qc"]),
        uniqueness.get(result["qc2"], "Failed to calculate U-value."),
        bulk.get(result["qc3"], "No quality control is available."),
    ]


def read_request(stream, en, *, session=False):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError
        return obj

    try:
        request = json.loads(stream.readline(), object_pairs_hook=unique)
        keys = {"token", "selected", "modes", "initial"}
        if session:
            keys.add("removed")
            if not isinstance(request, dict) or type(request.get("removed")) is not bool:
                raise ValueError
        if isinstance(request, dict) and set(request) == keys:
            return request
    except (ValueError, RecursionError):
        pass
    raise ValueError("Check the manual fit request." if en else "请检查手动拟合设置。")


def manual_fit(tables, cycles, numbers, request, *, removed=False, lang="zh"):
    en = lang == "en"
    chosen, _, ids = select_curves(tables, cycles, numbers, request)
    if len(chosen) != 1:
        raise ValueError("Select exactly one channel." if en else "手动拟合每次请选择一个通道。")
    name, curves = next(iter(chosen.items()))
    modes = request["modes"]
    if not isinstance(modes, str) or not re.fullmatch("[GLCglc]{6}", modes):
        raise ValueError("Select G, L or C for each parameter." if en else "每个参数请选择 G、L 或 C。")
    modes = modes.upper()
    if modes == "CCCCCC":
        raise ValueError("Free at least one parameter to fit." if en else "拟合时至少需要一个非固定参数。")
    start = _initial(curves, request["initial"], modes, removed, en)
    qc = prepare_qc(curves, removed=removed)
    result = fit(curves, start, modes, removed=removed, compute_u=True, prepared_qc=qc)
    if result["state"] == "local_limit":
        raise ValueError("Fit limit reached. Adjust the starts or constraints." if en else "拟合达到计算上限，请调整初值或约束。")
    if result["state"] != "numeric":
        raise ValueError("Fit failed. Adjust the starts or constraints." if en else "拟合失败，请调整初值或约束。")
    traces = []
    for index, row in enumerate(result["terminal"]):
        clock = qc.fit_grid.clocks[index] if qc else Clock(*curves[index], removed)
        traces.append(_preview(clock.t, clock.output(row)))
    return dict(
        ok=True, modes=modes, ids=ids[name], initial=start.tolist(),
        terminal=result["terminal"].tolist(), KD_by_curve=result["KD_by_curve"],
        KD=result.get("KD"), chi=float(result["chi"]), U=result.get("U"),
        iterations=int(result["iterations"]), qc1=result["qc1"], qc2=result["qc2"],
        qc3=result["qc3"], messages=_messages(result), fit_xy=traces,
    )
