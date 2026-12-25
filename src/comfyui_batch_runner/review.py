"""Offline HTML comparison and reports derived from manual review decisions."""

import base64
import hashlib
import json
import re
from collections import Counter
from html import escape
from itertools import chain
from pathlib import Path
from urllib.parse import unquote

from .png_meta import display_png, inspect_png_bytes
from .storage import ISSUE_TAGS, REVIEW_STATUSES, item_outputs
from .workflow import grid_axes, json_text

REVIEW_LABELS = {"keep": "保留", "reject": "淘汰", "pending": "待定"}
LOCAL_PATH = re.compile(r"""(?<![\w./\\-])(?:file:(?=/)|[a-z]:[\\/]+|\\+|/(?!/)|(?<!:)//)(?=[^\s"'<>])""",
                        re.IGNORECASE | re.ASCII)


def _label(group):
    return " · ".join(f"{name} = {json_text(value)}" for name, value in group.items()) or "全部参数"


def _groups(items):
    groups = {}
    for item in items:
        key = json_text(item["parameter_group"])
        groups.setdefault(key, []).append(item)
    return groups.values()


def _attempt_samples(items):
    return (sample for item in items for attempt in item["item_attempts"] for sample in attempt["vram_samples"])


def _path_label(path, digest=None):
    # Split both path styles because reports can contain paths from another OS.
    name = re.split(r"[\\/]+", path.rstrip("\\/"))[-1]
    name = re.split(r"""[\r\n"'<>|,，;；]""", name, maxsplit=1)[0].strip()
    name = name.replace(":", "_")[:120] or "本地文件"
    digest = digest or hashlib.sha256(path.encode("utf-8", errors="surrogatepass")).hexdigest()
    return f"{name} [{digest[:12]}]"


def public_value(value):
    """Remove local paths from report data, including free text and nested keys."""
    if isinstance(value, dict):
        return {public_value(key): public_value(child) for key, child in value.items()}
    if isinstance(value, list):
        return [public_value(child) for child in value]
    if isinstance(value, str):
        text = unquote(value) if "%" in value else value
        if match := LOCAL_PATH.search(text):
            return text[:match.start()] + _path_label(text[match.start():])
    return value


def _public_inputs(images):
    return [{**{key: value for key, value in image.items() if key != "path"},
             "source": _path_label(image["source"], image["sha256"])} for image in images]


def _check_sample_indices(samples):
    # Older samples used array positions for missing indices, with no source marker.
    for sample in samples:
        if not sample.pop("device_indices_reported", False):
            for device in sample["devices"]:
                device["index"] = None


def _vram_summary(samples):
    by_device, devices = {}, []
    count = 0
    for sample in samples:
        count += 1
        for device in sample["devices"]:
            key = (device["type"], device["index"], device["name"])
            identified = type(device["index"]) is int and isinstance(device["name"], str) and bool(device["name"])
            fields = by_device.get(key) if identified else None
            if fields is None:
                fields = {**device, "last_free_bytes": None, "min_free_bytes": None, "peak_used_bytes": None}
                del fields["free_bytes"]
                devices.append(fields)
                if identified:
                    by_device[key] = fields
            total, free = device["total_bytes"], device["free_bytes"]
            if total is not None:
                fields["total_bytes"] = total
            if free is not None:
                fields["last_free_bytes"] = free
                minimum = fields["min_free_bytes"]
                fields["min_free_bytes"] = free if minimum is None else min(minimum, free)
            if total is not None and free is not None and total >= free:
                used = total - free
                peak = fields["peak_used_bytes"]
                fields["peak_used_bytes"] = used if peak is None else max(peak, used)
    known = any(device["total_bytes"] is not None or device["last_free_bytes"] is not None for device in devices)
    return {"status": "sampled" if known else "unknown", "snapshot_count": count, "devices": devices}


def _metrics(items, boundary_samples=()):
    status = Counter(item["status"] for item in items)
    reviewed = [item for item in items if item["status"] == "succeeded"]
    decisions = Counter(item["review_status"] for item in reviewed)
    decided = decisions["keep"] + decisions["reject"]
    durations = [item["elapsed_ms"] for item in reviewed if item["elapsed_ms"] is not None]
    attempts = [attempt["elapsed_ms"] for item in items for attempt in item["item_attempts"]
                if attempt["elapsed_ms"] is not None]
    total = sum(attempts)
    tags = Counter(tag for item in reviewed for tag in item["issue_tags"])
    return {
        "total": len(items), "states": dict(status), "succeeded": status["succeeded"],
        "success_rate": status["succeeded"] / len(items) if items else None,
        "average_elapsed_ms": round(sum(durations) / len(durations), 2) if durations else None,
        "attempt_elapsed_ms": {"count": len(attempts), "min": min(attempts, default=None),
                               "average": round(total / len(attempts), 2) if attempts else None,
                               "max": max(attempts, default=None), "total": total if attempts else None},
        "vram": _vram_summary(sorted(chain(boundary_samples, _attempt_samples(items)), key=lambda sample: sample["at"])),
        "retry_count": sum(max(item["attempts"] - 1, 0) for item in items),
        "review_statuses": {key: decisions[key] for key in REVIEW_STATUSES},
        "reviewed_count": decided, "keep_rate": decisions["keep"] / decided if decided else None,
        "issue_distribution": {tag: tags[tag] for tag in ISSUE_TAGS},
    }


def _review_snapshot(store, run_id, *, load_images=False):
    run, items = store.read_batch(run_id)
    run["grid_axes"] = (json.loads(run["grid_axes"]) if run["grid_axes"] is not None
                        else grid_axes({}, [item["parameters"] for item in items]))
    run["vram_samples"] = json.loads(run["vram_samples"])
    _check_sample_indices(run["vram_samples"])
    images = {}
    for item in items:
        if item["status"] == "succeeded" or (load_images and item_outputs(item)):
            status, detail, data = store.check_artifacts(item, load=load_images)
            images.update(data)
            if item["status"] == "succeeded" and status != "succeeded":
                item.update(status=status, error_kind=status, error=detail)
        attempts = item["item_attempts"]
        item["input_images"] = _public_inputs(item["input_images"])
        for attempt in attempts:
            attempt["input_images"] = _public_inputs(attempt["input_images"])
            _check_sample_indices(attempt["vram_samples"])
        durations = [attempt["elapsed_ms"] for attempt in attempts if attempt["elapsed_ms"] is not None]
        item["cumulative_elapsed_ms"] = sum(durations) if durations else None
        item["vram"] = _vram_summary(_attempt_samples([item]))
        first_failure = next((attempt for attempt in attempts if attempt["error"]), None)
        item["first_failure"] = ({key: first_failure[key] for key in ("attempt_no", "error_kind", "error")}
                                 if first_failure else None)
    return run, items, images


def make_report(store, run_id):
    run, items, _ = _review_snapshot(store, run_id)
    return _report(run, items)


def _report(run, items):
    fields = ("item_id", "ordinal", "item_key", "prompt_id", "status", "attempts", "elapsed_ms",
              "parameters", "parameter_group", "workflow_sha256", "snapshot", "outputs",
              "output_path", "output_sha256", "metadata_status", "node_errors",
              "error_kind", "error", "review_status", "issue_tags", "review_note",
              "item_attempts", "cumulative_elapsed_ms", "first_failure", "input_images", "vram")
    return public_value({
        "run_id": run["run_id"], "created_at": run["created_at"], "workflow_sha256": run["workflow_sha256"],
        "batch_fingerprint": run["batch_fingerprint"],
        "grid_axes": run["grid_axes"], "vram_samples": run["vram_samples"],
        "overall": _metrics(items, run["vram_samples"]),
        "groups": [{"parameters": group[0]["parameter_group"], **_metrics(group)} for group in _groups(items)],
        "items": [{key: item[key] for key in fields} for item in items],
    })


def report_json(report):
    return json.dumps(report, ensure_ascii=False, indent=2) + "\n"


def _percent(fraction):
    return f"{fraction:.1%}" if fraction is not None else "—"


MARKDOWN_PUNCTUATION = str.maketrans({char: f"&#{ord(char)};" for char in "&<>\\`*{}[]()#+!|~:@"})


def _markdown(text):
    line = " ".join(str(text).splitlines()).translate(MARKDOWN_PUNCTUATION)
    return re.sub(r"(?<!\w)_|_(?!\w)", "&#95;", line)


def _attempt_summary(item):
    elapsed = item["cumulative_elapsed_ms"]
    text = f"累计耗时 {elapsed} ms" if elapsed is not None else "累计耗时未知"
    first = item["first_failure"]
    if first:
        text += f' · 首次失败（第 {first["attempt_no"]} 次） {first["error"]}'
    return text


def _duration_values(metrics):
    return " / ".join(str(metrics[key]) if metrics[key] is not None else "未知"
                      for key in ("min", "average", "max", "total"))


def _vram_label(summary):
    def mib(value):
        return f"{value / 1024 ** 2:,.1f} MiB" if value is not None else "未知"

    if not summary["devices"]:
        return "显存未知"
    return "；".join(
        f'{device["name"] or device["type"]} '
        + (f'#{device["index"]}' if device["index"] is not None else "编号未知")
        + f' · 总量 {mib(device["total_bytes"])}'
        f' · 最近可用 {mib(device["last_free_bytes"])} · 最低可用 {mib(device["min_free_bytes"])}'
        f' · 采样峰值占用 {mib(device["peak_used_bytes"])}' for device in summary["devices"]
    )


def _input_label(image):
    remote = image["remote"]
    filename = "/".join(filter(None, (remote["subfolder"], remote["name"]))) if remote else None
    return (f'{image["node_id"]}.{image["field"]} · {image["source"]} · SHA-256 {image["sha256"]} · '
            + (f'{remote["type"]}/{filename}' if filename else "远端名未知"))


def report_markdown(report):
    lines = [
        "# 人工选稿汇总", "", f'批次 {report["run_id"]}', "",
        "尝试耗时包含成功、失败和重试。留用率以已决定的成功项为分母，问题标签可多选。", "",
        f'批次显存 · {_markdown(_vram_label(report["overall"]["vram"]))}', "",
        "| 参数组 | 成功项 / 总项 | 成功率 | 尝试耗时 ms（最小 / 平均 / 最大 / 总计） | 重试次数 | 人工留用率 | 人工问题分布 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    groups = [("总体", report["overall"])] + [(_label(group["parameters"]), group) for group in report["groups"]]
    for label, group in groups:
        duration = _duration_values(group["attempt_elapsed_ms"])
        issues = "、".join(f"{tag} {count}" for tag, count in group["issue_distribution"].items() if count) or "—"
        lines.append(
            f'| {_markdown(label)} | {group["succeeded"]} / {group["total"]} | {_percent(group["success_rate"])} '
            f'| {duration} | {group["retry_count"]} | {_percent(group["keep_rate"])} | {issues} |'
        )
    lines.extend(("", "## 逐项记录", ""))
    for item in report["items"]:
        detail = " · ".join(filter(None, ("、".join(item["issue_tags"]), item["review_note"], item["error"])))
        lines.append(f'- 第 {item["ordinal"]} 项 · {item["status"]} · {REVIEW_LABELS[item["review_status"]]}'
                     + (f" · {_markdown(detail)}" if detail else ""))
        if item["parameters"]:
            lines.append(f'  - 批量参数 · {_markdown(_label(item["parameters"]))}')
        lines.append(f"  - {_markdown(_attempt_summary(item))}")
        lines.append(f'  - {_markdown(_vram_label(item["vram"]))}')
        for image in item["input_images"]:
            lines.append(f"  - 输入素材 · {_markdown(_input_label(image))}")
        for attempt in item["item_attempts"]:
            parts = [f'第 {attempt["attempt_no"]} 次 · {attempt["status"]}']
            if attempt["elapsed_ms"] is not None:
                parts.append(f'{attempt["elapsed_ms"]} ms')
            if attempt["error"]:
                parts.append(attempt["error"])
            if attempt["node_errors"]:
                parts.append(json_text(attempt["node_errors"]))
            lines.append(f'  - {_markdown(" · ".join(parts))}')
            for image in attempt["input_images"]:
                lines.append(f"    - 输入素材 · {_markdown(_input_label(image))}")
    return "\n".join(lines) + "\n"


STYLE = """
:root { color-scheme: light dark; font: 16px system-ui, sans-serif; --accent: #007268; }
body { max-width: 86rem; margin: auto; padding: 1.5rem; line-height: 1.55; }
h1 { margin: 0; font-size: clamp(1.6rem, 4vw, 2.5rem); }
h2, h3 { margin-block: .35rem; }
.muted { opacity: .78; overflow-wrap: anywhere; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 22rem), 1fr)); gap: 1rem; }
article { border: 1px solid #8887; border-radius: .6rem; padding: 1rem; min-width: 0; }
figure { margin: .75rem 0; }
img { display: block; width: 100%; height: auto; max-height: 38rem; object-fit: contain;
      border-radius: .4rem; background: #8882; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; margin: .35rem 0 .75rem; }
details { margin: .55rem 0; }
summary { cursor: pointer; }
a { color: inherit; text-underline-offset: .18em; }
form { border-top: 1px solid #8887; margin-top: 1rem; padding-top: .75rem; }
fieldset { border: 0; margin: 0; padding: 0; }
fieldset label { display: inline-block; margin: .2rem .4rem .2rem 0; }
textarea { display: block; width: 100%; box-sizing: border-box; margin: .25rem 0 .65rem; font: inherit; }
button { cursor: pointer; padding: .32rem .75rem; margin: 0 .35rem .35rem 0; font: inherit; }
button[aria-current=true] { color: white; background: var(--accent); border-color: var(--accent); }
.table-scroll { overflow-x: auto; margin-bottom: 1.5rem; }
.matrix { border-collapse: collapse; }
.matrix th, .matrix td { border: 1px solid #8887; padding: .5rem; vertical-align: top; }
.matrix td { min-width: 9rem; }
.matrix th { text-align: left; background: #8882; overflow-wrap: anywhere; }
.matrix td a { display: block; margin-bottom: .65rem; }
.matrix-thumb { max-width: 14rem; max-height: 10rem; }
"""


def _metadata(data, item):
    try:
        meta = inspect_png_bytes(data)
    except (ValueError, RecursionError) as error:
        return f"<p>PNG 元数据读取失败 · {escape(public_value(str(error)))}</p>"
    mark = {"present": "存在", "missing": "缺失", "invalid": "无效"}
    digest = meta["prompt_sha256"]
    match = "未知" if digest is None else "一致" if digest == item["workflow_sha256"] else "不同"
    summary = (f'prompt {mark[meta["prompt_status"]]} · workflow {mark[meta["workflow_status"]]}'
               f" · 提交图 SHA-256 {match}")
    lines = []
    for prompt in meta["prompts"]:
        for key, label in (("positive", "正向"), ("negative", "负向")):
            status = prompt[f"{key}_status"]
            missing = prompt[f"{key}_missing"]
            lines.append(f'{public_value(prompt["node_id"])} {label}（{status}）\n'
                         + (public_value(prompt[key]) if prompt[key] is not None else "缺失")
                         + ("\n未解析：" + "、".join(public_value(missing)) if missing else ""))
    if meta["parameters"] is not None:
        lines.append("PNG 参数摘要\n" + json.dumps(public_value(meta["parameters"]), ensure_ascii=False, indent=2))
    return f"<details><summary>{escape(summary)}</summary><pre>{escape(chr(10).join(lines))}</pre></details>"


def _image(item, output, data, data_url):
    if data_url is None:
        return f'<p>产物缺失、不可读或已被修改 · {escape(output["path"])}</p>'
    size = f'{output["width"]} × {output["height"]} · ' if "width" in output and "height" in output else ""
    content = (
        f'<figure><a href="{data_url}" download="{escape(Path(output["path"]).name)}">'
        f'<img loading="lazy" src="{data_url}" alt="第 {item["ordinal"]} 项输出"></a>'
        f'<figcaption class="muted">{size}点击下载图片</figcaption></figure>'
    )
    return content + _metadata(data, item)


def _review_form(item, token):
    labels = "".join(
        f'<label><input type="checkbox" name="issue_tags" value="{tag}"'
        + (" checked" if tag in item["issue_tags"] else "") + f"> {tag}</label>"
        for tag in ISSUE_TAGS
    )
    buttons = "".join(
        f'<button name="review_status" value="{status}"'
        + (' aria-current="true"' if status == item["review_status"] else "")
        + f">{label}</button>"
        for status, label in REVIEW_LABELS.items()
    )
    return (
        f'<form action="/review" method="post"><input type="hidden" name="token" value="{escape(token)}">'
        f'<input type="hidden" name="item_id" value="{item["item_id"]}">'
        f'<input type="hidden" name="attempt" value="{item["attempts"]}">'
        f'<fieldset><legend>人工问题标签</legend>{labels}</fieldset>'
        f'<label>备注<textarea name="review_note" maxlength="4000" rows="2">'
        f'{escape(item["review_note"])}</textarea></label>{buttons}</form>'
    )


def _matrix(axes, items, image_urls):
    row_axis, column_axis = axes
    rows, columns, cells = {}, {}, {}
    for item in items:
        params = item["parameters"]
        row, column = (json_text(params[axis]) if axis in params else None for axis in axes)
        for values, key, axis in ((rows, row, row_axis), (columns, column, column_axis)):
            value = params.get(axis)
            label = "默认" if key is None else value.removeprefix("@file:") if isinstance(value, str) else key
            values.setdefault(key, label)
        cells.setdefault((row, column), []).append(item)

    parts = ['<section id="comparison-grid"><h2>二维参数对照</h2><div class="table-scroll">',
             '<table class="matrix"><thead><tr>',
             f'<th scope="col">行 {escape(row_axis)} · 列 {escape(column_axis)}</th>']
    parts.extend(f'<th scope="col">{escape(value)}</th>' for value in columns.values())
    parts.append('</tr></thead><tbody>')
    for row, value in rows.items():
        parts.append(f'<tr><th scope="row">{escape(value)}</th>')
        for column in columns:
            parts.append("<td>")
            cell = cells.get((row, column), [])
            if not cell:
                parts.append("—")
            for item in cell:
                parts.append(f'<a href="#item-{item["item_id"]}">')
                preview = next((image_urls[output["path"]] for output in item_outputs(item)
                                if output["path"] in image_urls), None)
                if preview is not None:
                    parts.append(f'<img class="matrix-thumb" loading="lazy" src="{preview}" alt="">')
                parts.append(f'第 {item["ordinal"]} 项 · {escape(item["status"])}'
                             f' · {REVIEW_LABELS[item["review_status"]]}</a>')
            parts.append("</td>")
        parts.append("</tr>")
    return "\n".join([*parts, "</tbody></table></div></section>"])


def review_html(store, run_id, *, token=None):
    run, items, images = _review_snapshot(store, run_id, load_images=True)
    return _html(_report(run, items), items, images, token=token)


def _html(report, items, images, *, token=None):
    items = public_value(items)
    image_urls = {}
    for path, data in images.items():
        try:
            image_urls[path] = "data:image/png;base64," + base64.b64encode(display_png(data)).decode("ascii")
        except ValueError:
            continue
    overall = report["overall"]
    parts = [
        '<!doctype html><html lang="zh-CN"><meta charset="UTF-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>批次选稿对照</title><style>{STYLE}</style><body><main>',
        f'<h1>批次选稿对照</h1><p class="muted">批次 {escape(report["run_id"])} · {len(items)} 项</p>',
        f'<p>尝试耗时 ms（最小 / 平均 / 最大 / 总计） · {_duration_values(overall["attempt_elapsed_ms"])}</p>',
        f'<p>批次显存 · {escape(_vram_label(overall["vram"]))}</p>',
    ]
    if token is not None:
        parts.append('<p>导出汇总 <a href="/report.md">Markdown</a> · <a href="/report.json">JSON</a></p>')
    if report["grid_axes"]:
        parts.append('<nav><a href="#comparison-grid">二维对照</a> · <a href="#grouped-items">分组审核</a></nav>')
        parts.append(_matrix(report["grid_axes"], items, image_urls))
    parts.append('<div id="grouped-items">')
    for group in _groups(items):
        parts.append(f'<section><h2>{escape(_label(group[0]["parameter_group"]))}</h2><div class="cards">')
        for item in group:
            parts.append(f'<article id="item-{item["item_id"]}"><h3>第 {item["ordinal"]} 项</h3>')
            elapsed = f'{item["elapsed_ms"]} ms' if item["elapsed_ms"] is not None else "耗时未知"
            parts.append(
                f'<p>{escape(item["status"])} · {elapsed} · 重试 {max(item["attempts"] - 1, 0)} 次'
                f' · {REVIEW_LABELS[item["review_status"]]}</p>'
            )
            if item["error"]:
                parts.append(f'<p>{escape(item["error"])}</p>')
            parts.append(f'<p class="muted">{escape(_vram_label(item["vram"]))}</p>')
            if item["input_images"]:
                evidence = "".join(f'<li>{escape(_input_label(image))}</li>' for image in item["input_images"])
                parts.append(f'<details><summary>输入素材血缘</summary><ul class="muted">{evidence}</ul></details>')
            for output in item_outputs(item):
                path = output["path"]
                parts.append(_image(item, output, images.get(path), image_urls.get(path)))
            if item["item_attempts"]:
                evidence = json.dumps(item["item_attempts"], ensure_ascii=False, indent=2)
                parts.append(f'<details><summary>执行尝试 · {escape(_attempt_summary(item))}</summary>'
                             f'<pre>{escape(evidence)}</pre></details>')
            snapshot = json.dumps({"批量参数": item["parameters"], "提交摘要": item["snapshot"]},
                                  ensure_ascii=False, indent=2)
            parts.append(f'<details><summary>参数快照</summary><pre>{escape(snapshot)}</pre></details>')
            if token is not None and item["status"] == "succeeded":
                parts.append(_review_form(item, token))
            elif item["issue_tags"] or item["review_note"]:
                parts.append(f'<p>{escape("、".join(item["issue_tags"]))}</p><pre>{escape(item["review_note"])}</pre>')
            parts.append("</article>")
        parts.append("</div></section>")
    return "\n".join([*parts, "</div></main></body></html>"])


def export_review(store, run_id, directory):
    run, items, images = _review_snapshot(store, run_id, load_images=True)
    report = _report(run, items)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = (directory / "review.html", directory / "report.md", directory / "report.json")
    for path, content in zip(paths, (_html(report, items, images), report_markdown(report), report_json(report))):
        path.write_text(content, encoding="utf-8")
    return paths
