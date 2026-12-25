"""PNG text chunks and graph-based ComfyUI metadata inspection."""

import json
import re
import struct
import zlib
from pathlib import Path

from .workflow import IMAGE_INPUT_FIELDS
from .workflow import as_link, is_api_graph, is_sampler, json_text, node_kind, sampler_inputs, sha256_json, summarize_graph

SIGNATURE = b"\x89PNG\r\n\x1a\n"
TEXT_LIMIT = 8 * 1024 * 1024


def _chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _chunks(png):
    if not png.startswith(SIGNATURE):
        raise ValueError("缺少 PNG 签名")
    offset = len(SIGNATURE)
    first = True
    while offset + 12 <= len(png):
        size, kind = struct.unpack_from(">I4s", png, offset)
        end = offset + 12 + size
        if end > len(png):
            break
        data = png[offset + 8:end - 4]
        if zlib.crc32(kind + data) != struct.unpack_from(">I", png, end - 4)[0]:
            raise ValueError(f"PNG chunk 校验失败：{kind!r}")
        if first and (kind != b"IHDR" or len(data) != 13):
            raise ValueError("PNG 缺少有效 IHDR")
        first = False
        yield kind, data
        if kind == b"IEND":
            if data or end != len(png):
                raise ValueError("PNG IEND 无效")
            return
        offset = end
    raise ValueError("PNG chunk 截断或缺少 IEND")


def display_png(png):
    """Keep pixel, transparency, and standard color chunks in the review copy."""
    image_chunks = {b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"sRGB", b"gAMA", b"cHRM"}
    return SIGNATURE + b"".join(_chunk(kind, data) for kind, data in _chunks(png) if kind in image_chunks)


def _inflate_text(data):
    inflater = zlib.decompressobj()
    try:
        result = inflater.decompress(data, TEXT_LIMIT + 1)
    except zlib.error as error:
        raise ValueError("PNG 文本压缩流无效") from error
    if len(result) > TEXT_LIMIT or not inflater.eof or inflater.unused_data:
        raise ValueError("PNG 文本压缩流无效或超出大小限制")
    return result


def read_text_chunks(png):
    result = {}
    for kind, data in _chunks(png):
        if kind not in {b"tEXt", b"zTXt", b"iTXt"}:
            continue
        keyword, separator, rest = data.partition(b"\0")
        if not separator or not 1 <= len(keyword) <= 79:
            raise ValueError("PNG 文本关键字无效")
        if kind == b"tEXt":
            value = rest.decode("latin-1")
        elif kind == b"zTXt":
            if rest[:1] != b"\0":
                raise ValueError("PNG zTXt 压缩方法无效")
            value = _inflate_text(rest[1:]).decode("latin-1")
        else:
            if rest[:2] not in {b"\0\0", b"\1\0"}:
                raise ValueError("PNG iTXt 压缩标记无效")
            fields = rest[2:].split(b"\0", 2)
            if len(fields) != 3:
                raise ValueError("PNG iTXt 缺少文本字段")
            value = (_inflate_text(fields[2]) if rest[0] else fields[2]).decode("utf-8")
        result[keyword.decode("latin-1")] = value
    return result


def png_size(png):
    chunks = _chunks(png)
    _, header = next(chunks)
    width, height, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", header)
    channels, depths = {
        0: (1, {1, 2, 4, 8, 16}), 2: (3, {8, 16}), 3: (1, {1, 2, 4, 8}),
        4: (2, {8, 16}), 6: (4, {8, 16}),
    }.get(color, (0, set()))
    if not (0 < width < 2**31 and 0 < height < 2**31 and depth in depths
            and compression == filtering == 0 and interlace in (0, 1)):
        raise ValueError("PNG IHDR 参数无效")
    passes = ((0, 0, 1, 1),) if not interlace else (
        (0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
        (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2),
    )
    remaining = 0
    for x, y, dx, dy in passes:
        if x < width and y < height:
            columns = (width - x + dx - 1) // dx
            rows = (height - y + dy - 1) // dy
            remaining += rows * (1 + (columns * channels * depth + 7) // 8)

    inflater = zlib.decompressobj()
    try:
        for kind, data in chunks:
            if kind != b"IDAT":
                continue
            while data:
                remaining -= len(inflater.decompress(data, min(remaining + 1, 65536)))
                if remaining < 0 or inflater.unused_data:
                    raise ValueError("PNG IDAT 解压长度无效")
                data = inflater.unconsumed_tail
    except zlib.error as error:
        raise ValueError("PNG IDAT 压缩流无效") from error
    if remaining or not inflater.eof:
        raise ValueError("PNG IDAT 缺失、截断或解压长度无效")
    return width, height


def _text_chunk(keyword, value, encoding):
    key = keyword.encode("latin-1")
    if not 1 <= len(key) <= 79 or b"\0" in key:
        raise ValueError("PNG 文本关键字无效")
    if encoding == "tEXt":
        return _chunk(b"tEXt", key + b"\0" + value.encode("latin-1"))
    if encoding == "zTXt":
        return _chunk(b"zTXt", key + b"\0\0" + zlib.compress(value.encode("latin-1")))
    if encoding == "iTXt":
        return _chunk(b"iTXt", key + b"\0\0\0\0\0" + value.encode("utf-8"))
    if encoding == "iTXt-compressed":
        return _chunk(b"iTXt", key + b"\0\1\0\0\0" + zlib.compress(value.encode("utf-8")))
    raise ValueError(f"未知 PNG 文本编码：{encoding}")


def make_rgb_png(width, height, pixels, text=()):
    """Build an RGB PNG from raw pixels and (keyword, text, encoding) pairs."""
    if width <= 0 or height <= 0 or len(pixels) != width * height * 3:
        raise ValueError("RGB 像素数和 PNG 尺寸不匹配")
    stride = width * 3
    scanlines = b"".join(b"\0" + pixels[start:start + stride] for start in range(0, len(pixels), stride))
    return b"".join((
        SIGNATURE, _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)),
        *(_text_chunk(*entry) for entry in text),
        _chunk(b"IDAT", zlib.compress(scanlines)), _chunk(b"IEND", b""),
    ))


WIDGETS = {
    "cliptextencode": ("text",),
    "cliptextencodesdxl": ("width", "height", "crop_w", "crop_h", "target_width", "target_height", "text_g", "text_l"),
    "stringconcatenate": ("string_a", "string_b", "delimiter"),
    "textconcatenate": ("text_a", "text_b", "delimiter"),
    "checkpointloadersimple": ("ckpt_name",),
    "unetloader": ("unet_name", "weight_dtype"),
    "loraloader": ("lora_name", "strength_model", "strength_clip"),
    "loraloadermodelonly": ("lora_name", "strength_model"),
    "emptylatentimage": ("width", "height", "batch_size"),
    "ksampler": ("seed", None, "steps", "cfg", "sampler_name", "scheduler", "denoise"),
    "ksampleradvanced": ("add_noise", "noise_seed", None, "steps", "cfg", "sampler_name", "scheduler"),
    "randomnoise": ("noise_seed", None),
    "cfgguider": ("cfg",),
    "ksamplerselect": ("sampler_name",),
    "basicscheduler": ("scheduler", "steps", "denoise"),
    "primitivenode": ("value",),
    "primitivestring": ("value",),
    "primitivestringmultiline": ("value",),
}


def _ui_graph(workflow):
    if not isinstance(workflow, dict) or not isinstance(workflow.get("nodes"), list):
        return None
    raw_links = workflow.get("links", [])
    if not isinstance(raw_links, (list, dict)):
        return None
    links = {}
    for link in raw_links.values() if isinstance(raw_links, dict) else raw_links:
        if isinstance(link, list) and len(link) >= 3:
            links[str(link[0])] = [str(link[1]), link[2]]
        elif isinstance(link, dict) and {"id", "origin_id", "origin_slot"} <= link.keys():
            links[str(link["id"])] = [str(link["origin_id"]), link["origin_slot"]]
    graph = {}
    for node in workflow["nodes"]:
        if not isinstance(node, dict) or "id" not in node or not isinstance(node.get("type"), str):
            return None
        entry = {"class_type": node["type"], "inputs": {}}
        if isinstance(node.get("outputs"), list):
            entry["_output_count"] = len(node["outputs"])
        inputs = entry["inputs"]
        ports = node.get("inputs") or []
        if not isinstance(ports, list):
            return None
        ports = [port for port in ports if isinstance(port, dict) and isinstance(port.get("name"), str)]
        connected = {port["name"] for port in ports if port.get("link") is not None}
        widgets = node.get("widgets_values")
        kind = node_kind(entry)
        if isinstance(widgets, dict):
            inputs.update(widgets)
        elif isinstance(widgets, list):
            names = WIDGETS.get(kind)
            if names is not None:
                available = [name for name in names if name not in connected]
                if len(widgets) <= len(available) and len(available) < len(names):
                    names = available
            else:
                names = [port["name"] for port in ports if port.get("widget") and port["name"] not in connected]
            inputs.update({name: value for name, value in zip(names, widgets) if name is not None})
        for port in ports:
            if port["name"] in connected:
                inputs[port["name"]] = links.get(str(port["link"]))
        graph[str(node["id"])] = entry
    return graph or None


def _order_port(name):
    match = re.search(r"(\d+|[a-z])$", name.lower())
    if match and (match[1].isdigit() or name[-2:-1] in {"_", " "}):
        suffix = match[1]
        return int(suffix) if suffix.isdigit() else ord(suffix) - ord("a") + 1, name
    return 0, name


def _trace(value, graph, at, memo, active):
    if isinstance(value, str):
        return [value], value, []
    link = as_link(value, graph)
    if link is None or link in active:
        return [], None, [at]
    if link not in memo:
        active.add(link)
        try:
            memo[link] = _trace_node(link, graph, memo, active)
        finally:
            active.remove(link)
    return memo[link]


def _trace_node(link, graph, memo, active):
    node_id, slot = link
    node = graph[node_id]
    fields, kind = node["inputs"], node_kind(node)
    dual_conditioning = kind in {"controlnetapplyadvanced", "controlnetapplysd3"}
    if slot != 0 and not (slot == 1 and dual_conditioning):
        return [], None, [f"{node_id}:{kind}[{slot}]"]

    def trace_fields(names, separator="\n"):
        parts, groups, missing = [], [], []
        size = 0
        for name in names:
            branch, text, gaps = _trace(fields.get(name), graph, f"{node_id}.{name}", memo, active)
            if text is not None:
                size += len(text) + (len(separator) if groups else 0)
            if size > TEXT_LIMIT or len(parts) + len(branch) > 65536 or len(missing) + len(gaps) > 65536:
                return [], None, [f"{node_id}:文本展开超出限制"]
            parts.extend(branch)
            if text is not None:
                groups.append(text)
            missing.extend(gaps)
        return parts, separator.join(groups) if groups else None, missing

    if kind.startswith("cliptextencode"):
        names = [name for name in ("text", "text_g", "text_l", "clip_l", "t5xxl") if name in fields]
        return trace_fields(names or ["text"])
    if ("concatenate" in kind or "concat" in kind) and ("string" in kind or "text" in kind):
        names = [
            name for name in fields
            if re.fullmatch(r"(?:text|string|input)(?:[_ ]?(?:\d+|[a-z]))?", name.lower())
        ]
        separator = next((fields[name] for name in ("delimiter", "separator", "joiner") if name in fields), None)
        joiner, gaps = "\n", []
        if separator is not None:
            _, joiner, gaps = _trace(separator, graph, f"{node_id}.delimiter", memo, active)
        parts, text, missing = trace_fields(sorted(names, key=_order_port) or ["text"],
                                            "\n" if joiner is None else joiner)
        return parts, text, missing + gaps
    if kind in {"conditioningconcat", "conditioningcombine", "conditioningaverage"}:
        if kind == "conditioningcombine":
            names = ["conditioning_1", "conditioning_2"]
        else:
            names = ["conditioning_to", "conditioning_from"]
        return trace_fields(names)
    if kind == "reroute" or kind.startswith("primitive"):
        names = [name for name in ("value", "text", "string", "input", "") if name in fields]
        return trace_fields(names[:1] or list(fields)[:1] or ["value"])
    if dual_conditioning:
        return trace_fields([("positive", "negative")[slot]])
    if kind == "controlnetapply":
        return trace_fields(["conditioning"])
    return [], None, [f"{node_id}:{kind}"]


def _prompts(graph):
    results = []
    memo = {}
    for node_id, node in graph.items():
        if not is_sampler(node):
            continue
        result = {"node_id": node_id}
        fields = sampler_inputs(node, graph)
        for key in ("positive", "negative"):
            try:
                parts, display, missing = _trace(fields.get(key), graph, f"{node_id}.{key}", memo, set())
            except RecursionError:
                parts, display, missing = [], None, [f"{node_id}.{key}:文本链过深"]
            result[key] = display
            result[f"{key}_segments"] = parts
            result[f"{key}_status"] = "partial" if missing and parts else "missing" if missing else "present"
            result[f"{key}_missing"] = missing
        results.append(result)
    return results


def inspect_png_bytes(png):
    texts = read_text_chunks(png)
    result, graphs = {}, {}
    for key in ("prompt", "workflow"):
        value, status = None, "missing"
        if key in texts:
            status = "invalid"
            try:
                parsed = json.loads(texts[key], parse_constant=lambda token: None)
                graph = ((parsed if is_api_graph(parsed) else None) if key == "prompt" else _ui_graph(parsed))
                if graph is not None:
                    value, status = parsed, "present"
                    graphs[key] = graph
            except (ValueError, RecursionError):
                pass
        result[key] = value
        result[f"{key}_status"] = status
    source = next(iter(graphs), None)
    result["source"] = source
    result["prompt_sha256"] = sha256_json(graphs["prompt"]) if "prompt" in graphs else None
    result["parameters"] = summarize_graph(graphs[source]) if source else None
    result["prompts"] = _prompts(graphs[source]) if source else []
    result["workflow_parameters"] = (result["parameters"] if source == "workflow"
                                     else summarize_graph(graphs["workflow"]) if "workflow" in graphs else None)
    result["workflow_prompts"] = (result["prompts"] if source == "workflow"
                                  else _prompts(graphs["workflow"]) if "workflow" in graphs else [])
    return result


def _sampling_values(summary, prompts):
    if summary is None:
        return {}
    values = {sampler["node_id"]: {key: value for key, value in sampler.items()
                                  if key != "node_id" and value is not None}
              for sampler in summary["samplers"]}
    for prompt in prompts:
        values[prompt["node_id"]].update({key: prompt[key] for key in ("positive", "negative")
                                          if prompt[f"{key}_status"] == "present"})
    return values


def submitted_parameters(graph):
    return _sampling_values(summarize_graph(graph), _prompts(graph))


def submitted_references(graph):
    return {(node_id, field): (node["class_type"], node["inputs"][field])
            for node_id, node in graph.items()
            for field in IMAGE_INPUT_FIELDS.get(node["class_type"], ())
            if isinstance(node["inputs"].get(field), str) and node["inputs"][field]}


def compare_metadata(png, expected, references):
    meta = inspect_png_bytes(png)
    sources = [(meta["source"], meta["parameters"], meta["prompts"])]
    if meta["source"] == "prompt":
        sources.append(("workflow", meta["workflow_parameters"], meta["workflow_prompts"]))
    compared, mismatches = set(), []
    for source, summary, prompts in sources:
        actual = _sampling_values(summary, prompts)
        for node_id, fields in expected.items():
            observed = actual.get(node_id, {})
            if not observed and len(expected) == len(actual) == 1:
                observed = next(iter(actual.values()))
            for key in fields.keys() & observed.keys():
                compared.add((node_id, key))
                if fields[key] != observed[key]:
                    mismatches.append(f"{source} {node_id}.{key} 提交 {json_text(fields[key])}，"
                                      f"PNG {json_text(observed[key])}")
    missing_references = []
    prompt = meta["prompt"] or {}
    for (node_id, field), (kind, value) in references.items():
        node = prompt.get(node_id)
        target = f"prompt {node_id}.{field}"
        if node is not None and node["class_type"] != kind:
            mismatches.append(f'{target} 节点类型提交 {kind}，PNG {node["class_type"]}')
        elif node is None or node["inputs"].get(field) is None:
            missing_references.append(f"{target} 缺少参考图证据")
        elif node["inputs"][field] != value:
            mismatches.append(f'{target} 提交 {json_text(value)}，PNG {json_text(node["inputs"][field])}')
    if mismatches:
        return "mismatch", sorted(mismatches), missing_references
    complete = (compared or references) and len(compared) == sum(map(len, expected.values()))
    return ("present" if complete and not missing_references else "missing"), [], missing_references


def inspect_png(path):
    return inspect_png_bytes(Path(path).read_bytes())
