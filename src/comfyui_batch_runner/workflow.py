"""Expand batch parameters and summarize ComfyUI API graphs."""

import hashlib
import itertools
import json
import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

PLACEHOLDER = re.compile(r"\$\{([A-Za-z_]\w*)\}")
INPUT_SUBFOLDER = "comfyui_batch_runner"
IMAGE_INPUT_FIELDS = {"LoadImage": ("image",), "LoadImageMask": ("image",)}


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_json(value):
    return hashlib.sha256(json_text(value).encode("utf-8")).hexdigest()


def is_api_graph(graph):
    return isinstance(graph, dict) and bool(graph) and all(
        isinstance(key, str) and isinstance(node, dict)
        and isinstance(node.get("class_type"), str) and isinstance(node.get("inputs"), dict)
        for key, node in graph.items()
    )


def load_workflow(path):
    graph = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not is_api_graph(graph):
        raise ValueError("工作流须为 ComfyUI API 格式的节点字典")
    return graph


def _yaml_value(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        if text[:1] in ('"', "[", "{", "&", "*", "!", "|", ">"):
            raise ValueError(f"不支持的 YAML 值，行内容器须使用 JSON 语法：{text}") from None
        if text.startswith("'") and text.endswith("'"):
            return text[1:-1].replace("''", "'")
        return text


def _load_batch_yaml(source):
    """Read the YAML subset for batch mappings, sequences and scalars."""
    lines = []
    for number, raw in enumerate(source.splitlines(), 1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if raw[indent:][:1] == "\t":
            raise ValueError(f"YAML 第 {number} 行缩进须使用空格")
        lines.append((indent, raw[indent:].rstrip(), number))

    def entry(string):
        return re.fullmatch(r"([\w.\-]+):(?:\s+(.*))?", string)

    def block(index, indent):
        list_mode = lines[index][1] == "-" or lines[index][1].startswith("- ")
        result = [] if list_mode else {}
        while index < len(lines) and lines[index][0] == indent:
            _, content, number = lines[index]
            if list_mode:
                if content != "-" and not content.startswith("- "):
                    raise ValueError(f"YAML 第 {number} 行应为列表项")
                value = content[1:].lstrip()
                if entry(value):
                    lines[index] = (indent + 2, value, number)
                    value, index = block(index, indent + 2)
                else:
                    value, index = value_or_block(value, index + 1, indent)
                result.append(value)
            else:
                match = entry(content)
                if not match or match[1] in result:
                    raise ValueError(f"YAML 第 {number} 行键无效或重复")
                result[match[1]], index = value_or_block(match[2], index + 1, indent)
        return result, index

    def value_or_block(value, index, indent):
        if value:
            return _yaml_value(value), index
        if index >= len(lines) or lines[index][0] <= indent:
            return None, index
        return block(index, lines[index][0])

    if not lines:
        return {}
    batch, end = block(0, 0)
    if end != len(lines):
        raise ValueError(f"YAML 第 {lines[end][2]} 行缩进无效")
    return batch


def load_batch(path):
    path = Path(path)
    source = path.read_text(encoding="utf-8-sig")
    try:
        return json.loads(source)
    except json.JSONDecodeError:
        if path.suffix.lower() in {".yaml", ".yml"}:
            return _load_batch_yaml(source)
        raise


def _inject(graph, parameters):
    variables = {key: value for key, value in parameters.items() if "." not in key}
    used = set()

    def substitute(value):
        if isinstance(value, dict):
            return {key: substitute(child) for key, child in value.items()}
        if isinstance(value, list):
            return [substitute(child) for child in value]
        if not isinstance(value, str):
            return value

        def resolve(match):
            key = match[1]
            if key not in variables:
                raise ValueError(f"缺少占位符参数：{key}")
            used.add(key)
            return variables[key]

        whole = PLACEHOLDER.fullmatch(value)
        if whole:
            return resolve(whole)

        def interpolate(match):
            replacement = resolve(match)
            if isinstance(replacement, str):
                return replacement
            if isinstance(replacement, (dict, list)):
                raise ValueError(f"文本占位符须为标量：{match[1]}")
            return json_text(replacement)

        return PLACEHOLDER.sub(interpolate, value)

    injected = {key: {**node, "inputs": dict(node["inputs"])} for key, node in graph.items()}
    for key, value in parameters.items():
        if "." in key:
            node, field = key.split(".", 1)
            if node not in injected or field not in injected[node]["inputs"]:
                raise ValueError(f"参数指向不存在的输入：{key}")
            injected[node]["inputs"][field] = value
    injected = {key: {**node, "inputs": substitute(node["inputs"])} for key, node in injected.items()}
    if unused := variables.keys() - used:
        raise ValueError(f"工作流未使用参数：{', '.join(sorted(unused))}")
    return injected


@dataclass(frozen=True)
class BatchItem:
    item_key: str
    graph: dict
    workflow_sha256: str
    parameters: dict
    group: dict
    snapshot: dict
    input_images: list


def grid_axes(batch, parameters):
    names = dict.fromkeys(name for case in parameters for name in case)
    explicit = batch.get("grid_axes")
    if "grid_axes" in batch:
        if (not isinstance(explicit, list) or len(explicit) != 2
                or any(not isinstance(name, str) or name not in names for name in explicit)
                or explicit[0] == explicit[1]):
            raise ValueError("grid_axes 须为两个不同的批次参数名，依次指定行和列")
        return explicit
    varying = [name for name in names
               if len({json_text([name in case, case.get(name)]) for case in parameters}) > 1]
    return varying[:2] if len(varying) >= 2 else []


def image_input_suffix(header):
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if header.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return ".webp"
    raise ValueError("输入图片文件头须为 PNG / JPEG / WEBP")


def _prepare_images(graph, base_dir, digests, allow_external_inputs):
    images = []
    for node_id, node in sorted(graph.items()):
        fields = node["inputs"]
        for field, value in sorted(fields.items()):
            if not isinstance(value, str) or not value.startswith("@file:"):
                continue
            target = f"{node_id}.{field}"
            if field not in IMAGE_INPUT_FIELDS.get(node["class_type"], ()):
                raise ValueError(f"{target} 的 @file: 仅允许用于图片加载节点的图片字段")
            source = value.removeprefix("@file:")
            if not allow_external_inputs and (Path(source).anchor or PureWindowsPath(source).anchor):
                raise ValueError(f"{target} 的 @file: 须为基准目录内的相对路径")
            path = (base_dir / source).resolve()
            if not allow_external_inputs and not path.is_relative_to(base_dir):
                raise ValueError(f"{target} 的 @file: 须为基准目录内的相对路径")
            if path not in digests:
                if not path.is_file():
                    raise ValueError(f"{target} 的输入图片不存在或不是文件：{source}")
                with path.open("rb") as stream:
                    header = stream.read(12)
                    suffix = image_input_suffix(header)
                    digest = hashlib.sha256(header)
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                digests[path] = digest.hexdigest(), suffix
            digest, suffix = digests[path]
            name = digest + suffix
            images.append({"path": str(path), "source": source, "sha256": digest, "node_id": node_id, "field": field,
                           "upload_name": name, "remote": None})
            fields[field] = f"{INPUT_SUBFOLDER}/{name}"
    return images


def expand_batch(graph, batch, *, base_dir=None, allow_external_inputs=False):
    if not is_api_graph(graph) or not isinstance(batch, dict):
        raise ValueError("工作流和批次须为对象")
    if extra := batch.keys() - {"grid", "cases", "group_by", "grid_axes"}:
        raise ValueError(f"未知批次配置：{', '.join(sorted(extra))}")
    grid, cases, group_by = batch.get("grid", {}), batch.get("cases", []), batch.get("group_by", [])
    if not isinstance(grid, dict) or not all(isinstance(values, list) and values for values in grid.values()):
        raise ValueError("grid 的每个参数须提供非空列表")
    if not isinstance(cases, list) or not all(isinstance(case, dict) for case in cases):
        raise ValueError("cases 须为对象列表")
    if not isinstance(group_by, list) or not all(isinstance(key, str) and key for key in group_by):
        raise ValueError("group_by 须为参数名列表")
    if ("cases" in batch or "grid" in batch) and not (grid or cases):
        raise ValueError("批次没有有效项")
    if "grid_axes" in batch:
        grid_axes(batch, [grid, *cases])
    base_dir = Path(base_dir).resolve() if base_dir is not None else Path.cwd().resolve()
    matrix = (dict(zip(grid, values)) for values in itertools.product(*grid.values())) if grid else ()
    items, digests = {}, {}
    for parameters in itertools.chain(matrix, cases or ([{}] if not grid else [])):
        if not all(isinstance(key, str) and key for key in parameters):
            raise ValueError("参数名须为非空字符串")
        effective = _inject(graph, parameters)
        images = _prepare_images(effective, base_dir, digests, allow_external_inputs)
        digest = sha256_json(effective)
        origins = [(image["node_id"], image["field"], image["path"], image["sha256"]) for image in images]
        item_key = sha256_json([digest, origins]) if images else digest
        if item_key not in items:
            items[item_key] = BatchItem(
                item_key, effective, digest, parameters,
                {key: parameters.get(key) for key in group_by}, summarize_graph(effective), images,
            )
    return list(items.values())


def node_kind(node):
    return re.sub(r"[^a-z0-9]", "", node["class_type"].lower())


def is_sampler(node):
    kind = node_kind(node)
    return kind in {"ksampler", "ksampleradvanced", "samplercustomadvanced"} or (
        "sampler" in kind and {"positive", "negative"} <= node["inputs"].keys()
        and kind != "ksamplerselect"
    )


OUTPUT_COUNTS = {
    "checkpointloadersimple": 3, "checkpointloader": 3, "loraloader": 2,
    "controlnetapplyadvanced": 2, "controlnetapplysd3": 2,
    **dict.fromkeys(("unetloader", "loraloadermodelonly", "randomnoise", "cfgguider",
                     "basicguider", "ksamplerselect", "basicscheduler", "ksampler",
                     "ksampleradvanced", "reroute"), 1),
    "samplercustomadvanced": 2,
}


def as_link(value, graph):
    if (isinstance(value, (list, tuple)) and len(value) == 2
        and isinstance(value[0], (str, int)) and type(value[1]) is int and value[1] >= 0):
        node_id, slot = str(value[0]), value[1]
        if node_id in graph:
            node = graph[node_id]
            count = node.get("_output_count", OUTPUT_COUNTS.get(node_kind(node)))
            if count is None or slot < count:
                return node_id, slot
    return None


def sampler_inputs(node, graph):
    fields = node["inputs"]
    if node_kind(node) != "samplercustomadvanced":
        return fields

    def linked_inputs(port, kinds):
        link = as_link(fields.get(port), graph)
        if link and link[1] == 0 and node_kind(graph[link[0]]) in kinds:
            return graph[link[0]]["inputs"]
        return {}

    noise = linked_inputs("noise", {"randomnoise"})
    guider = linked_inputs("guider", {"cfgguider", "basicguider"})
    sampler = linked_inputs("sampler", {"ksamplerselect"})
    scheduler = linked_inputs("sigmas", {"basicscheduler"})
    return {
        "seed": noise.get("noise_seed"), "steps": scheduler.get("steps"), "cfg": guider.get("cfg"),
        "sampler_name": sampler.get("sampler_name"),
        "positive": guider.get("positive", guider.get("conditioning")), "negative": guider.get("negative"),
    }


def summarize_graph(graph):
    samplers, loras, models, resolutions = [], [], [], []
    upstream = set()
    pending = [node_id for node_id, node in graph.items() if is_sampler(node)]
    while pending:
        node_id = pending.pop()
        if node_id not in upstream:
            upstream.add(node_id)
            pending.extend(link[0] for value in graph[node_id]["inputs"].values()
                           if (link := as_link(value, graph)) is not None)

    for node_id, node in graph.items():
        kind, fields = node_kind(node), node["inputs"]

        def literal(*keys):
            for key in keys:
                if key in fields:
                    value = fields[key]
                    return value if isinstance(value, (str, int, float)) and not isinstance(value, bool) else None
            return None

        if is_sampler(node):
            fields = sampler_inputs(node, graph)
            samplers.append({"node_id": node_id, "seed": literal("seed", "noise_seed"),
                             "steps": literal("steps"), "cfg": literal("cfg"),
                             "sampler": literal("sampler_name", "sampler")})
            continue
        if node_id not in upstream:
            continue
        if "ckpt_name" in fields or "unet_name" in fields or "checkpointloader" in kind or kind == "unetloader":
            models.append({"node_id": node_id, "checkpoint": literal("ckpt_name"), "unet": literal("unet_name")})
        if "lora_name" in fields or kind.startswith("loraloader"):
            loras.append({"node_id": node_id, "name": literal("lora_name"),
                          "strength_model": literal("strength_model"), "strength_clip": literal("strength_clip")})
        if "latent" in kind and ("width" in fields or "height" in fields):
            resolutions.append({"node_id": node_id, "width": literal("width"), "height": literal("height")})

    def unanimous(records, field):
        values = {record[field] for record in records}
        return next(iter(values)) if len(values) == 1 else None

    return {
        **{key: unanimous(samplers, key) for key in ("seed", "steps", "cfg", "sampler")},
        **{key: unanimous(resolutions, key) for key in ("width", "height")},
        **{key: unanimous([model for model in models if model[key] is not None], key)
           for key in ("checkpoint", "unet")},
        "samplers": samplers, "models": models, "loras": loras, "resolutions": resolutions,
    }
