"""Local workflow. No connection to any installed instrument software."""

from __future__ import annotations
from argparse import ArgumentParser, SUPPRESS
from base64 import b64encode
from zipfile import BadZipFile
from xml.etree.ElementTree import ParseError
from pathlib import Path
import json
import os
import sys

from . import layout
from .report import _TITLE, _affinity, channel_numbers, diagnostics, render_page, shape_check, write_page
from .report_i18n import POLICIES, absence_text
from .search import search
from .selection import inspect_curves, read_selection, select_curves


def read(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"文件不存在，{path}")
    ext = path.suffix.lower()
    cycles = {}
    if ext in (".xlsx", ".xlsm"):
        from .excel_reader import load_excel

        groups = load_excel(path, cycle_map=cycles)
    elif ext == ".pptx":
        from .pptx_reader import load_pptx

        groups = load_pptx(path, cycle_map=cycles)
    else:
        raise ValueError(
            "请选择含可编辑传感图和样品表的 .pptx 评估报告。"
        )
    if not groups:
        raise ValueError("文件中缺少可用的逐点时间、实测响应和浓度。")
    return groups, cycles


def _view(row, curves, removed):
    d = row.copy()
    table = [[None] * 6 for _ in curves]
    ids = layout(row["modes"], len(curves))[1]
    for (i, j), value in zip(ids, row.get("T_signed") or []):
        for idx in range(len(curves)) if j is None else (j,):
            table[idx][i] = value
    d["T"] = table
    if d["strict_green"]:
        try:
            d.update(diagnostics(curves, d, removed))
        except (ArithmeticError, TypeError, ValueError, TimeoutError, RuntimeError) as exc:
            d.update(diagnostics={}, flags=["残差复查未完成"], review_error=type(exc).__name__)
    return d


def analyse(name, curves, cycles, **options):
    if options.get("workers") is None:
        points = sum(len(t) for t, _, _ in curves)
        options["workers"] = min(os.cpu_count() or 1, 12, max(1, 524288 // max(1, points)))
    result = search(curves, **options)
    info = {
        k: result[k]
        for k in ["settings", "counts", "elapsed_s", "A_s", "B_extra_s", "points", "qualified_KD"]
    }
    group = dict(
        series=name, cycles=cycles, curvature=shape_check(curves), normal={}, **info
    )
    cached = {}
    for key in ["normal", "extreme"]:
        view = group["normal"] if key == "normal" else group
        for letter in "AB":
            view[letter] = []
            for row in result[key][letter]:
                if row["id"] not in cached:
                    cached[row["id"]] = _view(
                        row, curves, result["settings"]["removed"]
                    )
                view[letter].append(cached[row["id"]])
    group["absence_notes"] = result.get("absence_notes", {})
    group["simple_choices"] = {}
    for name, number in result.get("simple_choices", {}).items():
        if number not in cached:
            cached[number] = _view(result["trials"][number - 1], curves, options.get("removed", False))
        group["simple_choices"][name] = cached[number]
    return group, result


def run(source, *, save_json=False, verbose=True, selection=None, progress=False, pipe_page=False, lang="zh", theme="dark", **options):
    """One source file -> a sibling, self-contained page. Never overwrite a file."""
    en = lang == "en"
    source = Path(source).expanduser().absolute()
    tables, cycles = read(source)
    if selection is not None or progress:
        numbers = channel_numbers(tables)
    if selection is not None:
        tables, cycles, selected = select_curves(tables, cycles, numbers, selection)
    result = {"input": source.name, "groups": []}
    raw = {}
    names = list(tables)
    for index, name in enumerate(names, 1):
        curves = tables.pop(name)
        if progress:
            prefix = f"@progress {index} {len(names)} {numbers[name]}"
            options["progress"] = lambda done, total, tag=prefix: print(tag, done, total, flush=True)
        if verbose:
            print(f"{name}  |  {len(curves)} " + ("curves, fitting" if en else "条曲线，开始计算"), flush=True)
        group, record = analyse(name, curves, cycles.get(name), **options)
        if selection is not None:
            group.update(channel_number=numbers[name], selected_ids=selected[name])
            record.update(channel_number=numbers[name], selected_ids=selected[name])
        result["groups"].append(group)
        if save_json:
            raw[name] = record
        if verbose:
            counts = record["counts"]
            print(
                f"{record['elapsed_s']:.2f} s, {counts['A_tried']} defaults, {counts['B_extra']} additional, "
                f"{counts['skipped_slow']} over limit, {counts['failed']} failed" if en else
                f"用时 {record['elapsed_s']:.2f} s，默认初值 {counts['A_tried']} 次，追加 {counts['B_extra']} 次，超限 {counts['skipped_slow']} 次，失败 {counts['failed']} 次",
                flush=True,
            )
            for key, (label, _) in POLICIES[lang].items():
                if key not in record["qualified_KD"]:
                    continue
                pick = record["qualified_KD"][key]
                if pick:
                    value = _affinity(pick["KD"])
                    text = (f"Lowest KD passing QC (M) {value}, trial #{pick['id']}" if en else
                            f"三绿最低 KD (M) {value}，试算 #{pick['id']}")
                else:
                    text = absence_text(record["absence_notes"][key], key, counts, lang).splitlines()[0]
                print(f"  {label}  {text}", flush=True)
        del curves, record
    if progress:
        print("@writing", flush=True)
    if pipe_page:
        page = render_page(source, result, lang=lang, theme=theme)
        return "@page " + b64encode(page.encode("utf-8")).decode("ascii")
    data = (
        json.dumps(
            {"file": source.name, "cycles": cycles, "channels": raw},
            ensure_ascii=False,
            allow_nan=False,
            indent=1,
        )
        if save_json
        else None
    )
    for i in range(1, 10001):
        name = source.stem if i == 1 else f"{source.stem} ({i})"
        path = source.with_name(name + ".html")
        side = path.with_suffix(".json")
        if save_json and side.exists():
            continue
        try:
            write_page(path, result, lang=lang, theme=theme)
        except FileExistsError:
            continue
        if save_json:
            with side.open("x", encoding="utf-8") as f:
                f.write(data + "\n")
        return path
    raise FileExistsError("同名报告过多，请先指定新的输入文件名。")


def _response(payload, prefix=""):
    line = prefix + json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if hasattr(sys.stdout, "buffer"):
        sys.stdout.buffer.write(line.encode("utf-8") + b"\n")
        sys.stdout.buffer.flush()
    else:
        print(line)


def _error(exc, en):
    message = str(exc)
    if isinstance(exc, (BadZipFile, ParseError)):
        return ("Check that the file is intact and unencrypted." if en else "请核对文件是否完整、未加密。")
    if not en:
        return message
    if isinstance(exc, FileNotFoundError) or message.startswith("文件不存在"):
        return "File not found. Check the path."
    if isinstance(exc, PermissionError):
        return "Access denied. Check file and folder permissions."
    if isinstance(exc, ArithmeticError):
        return "Numerical error. Check the parameters and selected curves."
    if message.isascii():
        return message
    for terms, hint in (
        (("选择信息", "选择列表", "重新预览", "曲线序号", "重复选择"), "Reload the file and select the curves again."),
        (("不同的正浓度", "至少选择一个通道"), "Select a channel and at least two distinct positive concentrations."),
        (("映射表", "映射文件"), "Check the PPTX and its curve mapping file."),
        (("方法摘要", "逐点", "可编辑传感图"), "Export an editable PPTX with run and method summaries, sample table and sensorgrams."),
        (("PPTX 结构",), "The PPTX is invalid or unreadable. Check that it is intact and unencrypted."),
        (("10 Hz", "结合段", "流速"), "The acquisition settings or time grid do not match the supported fit profile."),
        (("颜色", "图例", "缩略图", "浓度", "样品", "循环"), "Check sample cycles, channel thumbnails and concentration legends."),
        (("PPTX",), "Check the editable sensorgrams, sample table and numeric chart data in the PPTX."),
        (("同名报告",), "Too many reports have the same name. Rename the source file."),
    ):
        if any(term in message for term in terms):
            return hint
    return "Check the file format and the selected curves."


def _manual_session(path, lang):
    from hashlib import file_digest
    from io import BytesIO
    from .manual import manual_fit, read_request

    def fingerprint(p):
        with p.open("rb") as stream:
            return file_digest(stream, "sha256").digest()

    side = path.with_suffix(".curves.csv")
    cached = None
    for line in sys.stdin.buffer:
        try:
            request = read_request(BytesIO(line), lang == "en", session=True)
            state = fingerprint(path), fingerprint(side) if side.is_file() else None
            if state != cached:
                tables, cycles = read(path)
                numbers = channel_numbers(tables)
                cached = state
            answer = manual_fit(tables, cycles, numbers, request,
                                removed=request["removed"], lang=lang)
            _response(answer, "@manual ")
        except (BadZipFile, ParseError, ValueError, OSError, ArithmeticError, RuntimeError) as exc:
            _response(dict(ok=False, error=_error(exc, lang == "en")), "@manual ")


def main(argv=None):
    locale = ArgumentParser(add_help=False)
    locale.add_argument("--lang", choices=("zh", "en"), default="zh", help="简体中文 / English")
    en = locale.parse_known_args(argv)[0].lang == "en"
    def tr(zh, english):
        return english if en else zh

    parser = ArgumentParser(prog="super-fit", parents=[locale], description=_TITLE + " · " + tr(
        "选择含可编辑曲线和样品表的 PPTX，一键拟合并在同目录保存报告",
        "Fit a PPTX with editable sensorgrams and a sample table. Save the report beside the file."))
    parser.add_argument("source", nargs="?", help=tr("本地 .pptx 路径", "Local .pptx file"))
    parser.add_argument(
        "--quick", action="store_true", help=tr("试算前 12 种默认初值约束，默认追加 12 次", "Try 12 default combinations and 12 additional starts")
    )
    parser.add_argument("--strategy", choices=("kd", "baseline"), default="kd",
                        help=tr("kd 定向寻找三绿低 KD（默认），baseline 复跑旧方案", "KD-guided search (default) or baseline search"))
    parser.add_argument("--budget", type=int, help=tr("定向追加上限，默认 32 次，全面寻优默认 64 次并另补缺失组合", "Additional trial budget (32 or 64 with full search)"))
    parser.add_argument("--workers", type=int, help=tr("默认按处理器数和通道点数分配线程，最多 12 个", "Worker count (automatic, up to 12 by default)"))
    parser.add_argument("--remove", action="store_true", help="Remove ranges at start and end of injections")
    parser.add_argument("--json", action="store_true", help=tr("另外保存全精度计算记录", "Also save full-precision results"))
    parser.add_argument("--cover", action="store_true", help=tr("补齐非默认初值，按三绿结果继续细搜", "Full search with alternative starts and refinement"))
    parser.add_argument("--refine", type=int, help=tr("全面寻优的细搜上限，默认 48，深度 320，0 关闭", "Refinement budget (48 by default, 320 for deep search, 0 to skip)"))
    parser.add_argument("--export", choices=("all", "default", "free", "fixed"), default="all",
                        help=tr("全部策略、默认初值、多初值或允许固定速率", "All strategies, default starts, multiple starts or allow fixed rate"))
    parser.add_argument("--theme", choices=("dark", "light"), default="dark", help=tr("报告主题", "Report theme"))
    parser.add_argument("--pipe-page", action="store_true", help=SUPPRESS)
    parser.add_argument("--progress", action="store_true", help=tr("按通道输出试算进度", "Print progress by channel"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect-curves", action="store_true", help=tr("仅输出曲线预览 JSON", "Print the JSON preview only"))
    mode.add_argument("--select-stdin", action="store_true", help=tr("从标准输入读取一行曲线选择 JSON", "Read a curve selection from stdin as JSON"))
    mode.add_argument("--manual-stdin", action="store_true", help=tr("从标准输入读取手动拟合设置 JSON", "Read manual fit settings from stdin as JSON"))
    mode.add_argument("--manual-session", action="store_true", help=SUPPRESS)
    args = parser.parse_args(argv)
    if args.refine is not None and (not args.cover or not 0 <= args.refine <= 320):
        parser.error(tr("--refine 需与 --cover 同用，范围 0–320。", "--refine requires --cover and a value from 0 to 320."))
    if args.cover and args.quick:
        parser.error(tr("全面寻优不能与快速试算同时启用。", "Cannot combine --cover and --quick."))
    if args.pipe_page and (not args.progress or args.json or not args.select_stdin):
        parser.error(tr("网页管道需要选择信息和进度，不能同时输出 JSON。", "Use --pipe-page with --select-stdin and --progress, without --json."))
    if (args.inspect_curves or args.select_stdin or args.manual_session or args.progress) and not args.source:
        parser.error(tr("请指定要预览或拟合的源文件。", "Specify a source file."))
    try:
        path = args.source
        if args.manual_session:
            _manual_session(Path(path).expanduser().absolute(), args.lang)
            return 0
        if args.manual_stdin:
            from .manual import manual_fit, read_request

            if not path:
                raise ValueError(tr("请选择文件。", "Choose a file."))
            request = read_request(getattr(sys.stdin, "buffer", sys.stdin), en)
            tables, cycles = read(Path(path).expanduser().absolute())
            answer = manual_fit(tables, cycles, channel_numbers(tables), request, removed=args.remove, lang=args.lang)
            _response(answer, "@manual ")
            return 0
        if args.inspect_curves:
            tables, cycles = read(Path(path).expanduser().absolute())
            info = inspect_curves(tables, cycles, channel_numbers(tables))
            _response(info)
            return 0
        selection = None
        if args.select_stdin:
            selection = read_selection(getattr(sys.stdin, "buffer", sys.stdin))
        if not args.progress:
            print(_TITLE)
        if path is None:
            path = (
                input(tr("粘贴一份含可编辑曲线和样品表的 PPTX 路径，按回车一键拟合并在同目录保存报告\n", "Enter the path to an editable Insight PPTX and press Enter to fit.\n"))
                .strip()
                .strip('"')
                .strip("'")
            )
        count = args.budget if args.budget is not None else (12 if args.quick else 64 if args.cover else 32)
        if not args.progress:
            print(tr("KD 定向寻优", "KD-guided search") if args.strategy == "kd" else tr("基线寻优", "Baseline search"))
            print(tr("全部策略", "All strategies") if args.export == "all" else POLICIES[args.lang][args.export][0])
        print(
            run(
                path,
                full=not args.quick,
                budget=count,
                workers=args.workers,
                removed=args.remove,
                save_json=args.json,
                strategy=args.strategy,
                selection=selection,
                progress=args.progress,
                pipe_page=args.pipe_page,
                cover=args.cover,
                refine_budget=args.refine,
                export=args.export,
                lang=args.lang,
                theme=args.theme,
                verbose=not args.progress,
            )
        )
        return 0
    except (BadZipFile, ParseError, ValueError, OSError, ArithmeticError, ImportError, RuntimeError) as exc:
        message = _error(exc, en)
        if args.manual_stdin:
            _response(dict(ok=False, error=message), "@manual ")
            return 0
        prefix = "" if args.inspect_curves else tr("未生成网页。", "No report generated. ")
        print(prefix + message, file=sys.stderr)
        return 1
