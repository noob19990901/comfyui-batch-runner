"""Persist before submitting, reconcile existing jobs, and guard saved artifacts."""

import hashlib
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from .client import ClientError
from .png_meta import compare_metadata, png_size, submitted_parameters, submitted_references
from .storage import utc_now
from .workflow import IMAGE_INPUT_FIELDS, INPUT_SUBFOLDER, expand_batch, image_input_suffix

RETRYABLE = {"pending", "failed"}
ARTIFACT_ERRORS = {"artifact_missing", "artifact_modified", "artifact_mismatch"}
UNKNOWN_ERRORS = {"submission_unknown", "history_missing", "result_unknown"}


def _vram_devices(stats):
    def byte_count(value):
        return value if type(value) is int and value >= 0 else None

    return [
        {"name": device.get("name"), "type": device["type"],
         "index": device["index"] if type(device.get("index")) is int else None,
         "free_bytes": byte_count(device.get("vram_free")), "total_bytes": byte_count(device.get("vram_total"))}
        for device in stats["devices"]
        if isinstance(device, dict) and isinstance(device.get("type"), str) and device["type"] != "cpu"
    ]


class Runner:
    def __init__(self, store, client, *, min_vram_mib=0):
        if min_vram_mib < 0:
            raise ValueError("最小空闲显存须大于或等于零")
        self.store = store
        self.client = client
        self.min_vram_mib = min_vram_mib

    def run_batch(self, graph, batch, *, base_dir=None, allow_external_inputs=False, force_new=False, on_open=None):
        specs = expand_batch(graph, batch, base_dir=base_dir, allow_external_inputs=allow_external_inputs)
        with self.store.execution():
            run_id = self.store.create_run(self.client.base_url, graph, batch, specs, force_new=force_new)
            if on_open:
                on_open(run_id)
            self._resume(run_id, retry_failed=False)
        return run_id

    def resume_batch(self, run_id, retry_missing=False, *, retry_unknown=False, on_open=None):
        with self.store.execution():
            self._resume(run_id, retry_missing=retry_missing, retry_unknown=retry_unknown, on_open=on_open)
        return run_id

    def _resume(self, run_id, *, retry_failed=True, retry_missing=False, retry_unknown=False, on_open=None):
        run, items = self.store.read_batch(run_id)
        if on_open:
            on_open(run_id)
        allowed = RETRYABLE if retry_failed else {"pending"}
        if retry_missing:
            allowed = allowed | ARTIFACT_ERRORS
        health_checked = False
        sampled = False
        uploaded = {}
        try:
            for item in items:
                status, kind = item["status"], item["error_kind"]
                if status in {"artifact_missing", "artifact_modified", "succeeded"}:
                    status = self._verify_artifacts(item)
                if status == "running":
                    self._require_run_server(run)
                    if item["prompt_id"] is not None and not sampled:
                        self._sample(run_id, "batch_before")
                        sampled = True
                    should_submit = self._reconcile(item, retry_failed, retry_unknown)
                elif kind in UNKNOWN_ERRORS:
                    should_submit = retry_unknown and status == "failed"
                else:
                    should_submit = status in allowed
                if should_submit:
                    self._require_run_server(run)
                    if not health_checked:
                        stats = self.client.health(self.min_vram_mib)
                        if not sampled:
                            self._sample(run_id, "batch_before", stats=stats)
                            sampled = True
                        health_checked = True
                    self._submit(item, uploaded)
        finally:
            if sampled:
                self._sample(run_id, "batch_after")

    def _require_run_server(self, run):
        if self.client.base_url != run["server_url"]:
            raise ValueError("续跑须使用创建批次时的 ComfyUI 地址")

    def _reconcile(self, item, retry_failed, retry_unknown):
        if item["prompt_id"] is None:
            if not item["submission_started"]:
                self._finish(item, "failed", "input_preparation_interrupted", "工作流提交前中断")
                return retry_failed
            self._finish(item, "failed", "submission_unknown", "进程中断时未取得 prompt_id，无法确认原提交是否已入队")
            return retry_unknown
        kind = self._collect(item)
        if kind == "history_missing" and retry_unknown:
            self._finish(item, "partial_error" if item["node_errors"] else "failed", kind,
                         f'history 未找到 {item["prompt_id"]}，已结束原尝试')
        return retry_unknown and kind in UNKNOWN_ERRORS

    def _sample(self, run_id, phase, *, item=None, stats=None, until=None):
        sample = {"phase": phase, "devices": [], "error_kind": None, "device_indices_reported": True}
        try:
            if stats is None:
                limit = time.monotonic() + 0.5
                stats = self.client.system_stats(until=min(limit, until) if until is not None else limit, retry=False)
            sample["devices"] = _vram_devices(stats)
        except ClientError as error:
            sample["error_kind"] = error.kind
        sample["at"] = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        self.store.add_vram_sample(run_id, sample, item=item)

    def _verify_artifacts(self, item):
        status, detail, _ = self.store.check_artifacts(item)
        if status != item["status"] or detail != item["error"]:
            self.store.update_artifact_state(item["item_id"], status, detail)
        return status

    def _submit(self, item, uploaded):
        images = [{**image, "remote": None} for image in item["input_images"]]
        started = self.store.start_item(item["item_id"], images)
        item = {**item, "attempts": item["attempts"] + 1, "started_at": started, "input_images": images}
        self._sample(item["run_id"], "item_before", item=item)
        try:
            graph = self._upload_inputs(item, uploaded)
            self.store.mark_submission(item["item_id"], graph)
            prompt_id, node_errors = self.client.submit(graph)
        except ClientError as error:
            self._finish(item, "partial_error" if error.node_errors else "failed",
                         error.kind, str(error), node_errors=error.node_errors)
            self._sample(item["run_id"], "item_after", item=item)
            return
        self.store.update_execution(item["item_id"], status="running", prompt_id=prompt_id, node_errors=node_errors)
        self._collect({**item, "graph": graph, "prompt_id": prompt_id, "node_errors": node_errors})

    def _upload_inputs(self, item, uploaded):
        if not item["input_images"]:
            return item["graph"]
        graph = deepcopy(item["graph"])
        for image in item["input_images"]:
            node = graph.get(image["node_id"], {})
            field = image["field"]
            if field not in IMAGE_INPUT_FIELDS.get(node.get("class_type"), ()) or field not in node["inputs"]:
                raise ClientError("input_target", f'{image["node_id"]}.{field} 不是受支持的图片加载字段')
            try:
                path = Path(image["path"])
                if path.resolve() != path or not path.is_file():
                    raise FileNotFoundError("文件不存在或不是普通文件")
                with path.open("rb") as stream:
                    header = stream.read(12)
                    suffix = image_input_suffix(header)
                    data = header + stream.read()
            except OSError as error:
                raise ClientError("input_read", f'无法读取输入图片：{image["source"]}') from error
            except ValueError as error:
                raise ClientError("input_format", f'{error}：{image["source"]}') from error
            if hashlib.sha256(data).hexdigest() != image["sha256"]:
                raise ClientError("input_modified", f'输入图片内容已变更：{image["source"]}')
            digest = image["sha256"]
            image["upload_name"] = digest + suffix
            key = (digest, INPUT_SUBFOLDER)
            if key not in uploaded:
                remote = self.client.upload_image(image["upload_name"], data, subfolder=INPUT_SUBFOLDER)
                uploaded[key] = {key: remote[key] for key in ("name", "subfolder", "type")}
            image["remote"] = remote = uploaded[key]
            node["inputs"][field] = "/".join(filter(None, (remote["subfolder"], remote["name"])))
            self.store.record_uploads(item["item_id"], item["input_images"])
        return graph

    def _collect(self, item):
        next_sample = time.monotonic() + 1

        def sample_while_waiting(until):
            nonlocal next_sample
            now = time.monotonic()
            if now >= next_sample and until - now > 0.1:
                self._sample(item["run_id"], "item_wait", item=item, until=until)
                next_sample = time.monotonic() + 1

        try:
            return self._collect_outputs(item, sample_while_waiting)
        finally:
            self._sample(item["run_id"], "item_after", item=item)

    def _collect_outputs(self, item, on_poll):
        execution_error = None
        try:
            try:
                history = self.client.wait(item["prompt_id"], on_poll=on_poll)
            except ClientError as error:
                if not (item["node_errors"] and error.history is not None):
                    raise
                execution_error, history = str(error), error.history
            outputs, mismatch, invalid, missing_references = self._save_outputs(item, history)
        except (ClientError, OSError, ValueError) as error:
            kind = error.kind if isinstance(error, ClientError) else "artifact_read"
            if isinstance(error, ClientError) and error.body_read_failed:
                # A prompt ID already exists. Require explicit permission to resubmit.
                self._finish(item, "partial_error" if item["node_errors"] else "failed", "result_unknown", str(error))
                return "result_unknown"
            if kind in {"execution", "no_png"}:
                detail = "；".join(filter(None, (execution_error, str(error))))
                self._finish(item, "partial_error" if item["node_errors"] else "failed", kind, detail)
            else:
                self.store.update_execution(item["item_id"], status="running", error_kind=kind, error=str(error))
                return kind
            return None

        metadata = ("mismatch" if mismatch else "missing" if not outputs or invalid
                    or any(output["metadata_status"] == "missing" for output in outputs) else "present")
        details = [*mismatch, *invalid, *missing_references]
        if item["node_errors"]:
            details.append("ComfyUI /prompt 返回部分节点错误")
        if execution_error:
            details.append(execution_error)
        if mismatch:
            status, kind = "artifact_mismatch", "artifact_mismatch"
        elif item["node_errors"]:
            status, kind = "partial_error", "node_errors"
        elif invalid:
            status, kind = "failed", "artifact_invalid"
        elif missing_references:
            status, kind = "failed", "reference_unverified"
        else:
            status, kind = "succeeded", None
        self._finish(item, status, kind, "；".join(details) or None, outputs=outputs, metadata_status=metadata)
        return None

    def _save_outputs(self, item, history):
        nodes = history.get("outputs")
        if not isinstance(nodes, dict):
            raise ClientError("protocol", "history outputs 格式无效")
        images = []
        for node_id, node in sorted(nodes.items()):
            if not isinstance(node, dict) or not isinstance(node.get("images", []), list):
                raise ClientError("protocol", f"history 节点 {node_id} 图片列表无效")
            for image in node.get("images", []):
                if not isinstance(image, dict) or not isinstance(image.get("filename"), str):
                    raise ClientError("protocol", f"history 节点 {node_id} 图片信息无效")
                if image["filename"].lower().endswith(".png"):
                    images.append((node_id, image))
        if not images:
            raise ClientError("no_png", "ComfyUI history 没有 PNG 输出")
        outputs, mismatch, invalid, missing_references = [], [], [], []
        expected = submitted_parameters(item["graph"])
        references = submitted_references(item["graph"])
        for index, (node_id, image) in enumerate(images, 1):
            data = self.client.download(image)
            try:
                width, height = png_size(data)
                metadata, differences, unverified = compare_metadata(data, expected, references)
            except ValueError as error:
                invalid.append(f'{image["filename"]}：{error}')
                continue
            mismatch.extend(f'{image["filename"]}：{difference}' for difference in differences)
            missing_references.extend(f'{image["filename"]}：{detail}' for detail in unverified)
            relative = (Path("artifacts") / item["run_id"] / f'{item["ordinal"]:04d}'
                        / f'attempt-{item["attempts"]}' / f'{index:02d}.png')
            path = self.store.artifact_path(relative.as_posix())
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".part")
            try:
                with temporary.open("wb") as stream:
                    stream.write(data)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            outputs.append({"path": relative.as_posix(), "sha256": hashlib.sha256(data).hexdigest(),
                            "node_id": node_id, "filename": image["filename"], "width": width, "height": height,
                            "metadata_status": metadata})
        return outputs, mismatch, invalid, missing_references

    def _finish(self, item, status, error_kind=None, error=None, *, outputs=None, metadata_status=None,
                node_errors=None):
        end = utc_now()
        elapsed = (datetime.fromisoformat(end) - datetime.fromisoformat(item["started_at"])).total_seconds()
        self.store.update_execution(item["item_id"], status=status, error_kind=error_kind, error=error,
                                    finished_at=end, elapsed_ms=max(0, round(elapsed * 1000)), outputs=outputs,
                                    metadata_status=metadata_status, node_errors=node_errors)
