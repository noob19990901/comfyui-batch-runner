"""ComfyUI transport. Only safe reads are retried automatically."""

import json
import math
import mimetypes
import time
import uuid
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class ClientError(Exception):
    def __init__(self, kind, message, transient=False, *, node_errors=None, history=None,
                 status_code=None, body_read_failed=False):
        super().__init__(message)
        self.kind = kind
        self.transient = transient
        self.node_errors = node_errors
        self.history = history
        self.status_code = status_code
        self.body_read_failed = body_read_failed


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class ComfyClient:
    def __init__(self, base_url, *, timeout=5, deadline=180, poll_interval=0.5, retries=2, backoff=0.2):
        url = urlsplit(base_url)
        if url.scheme not in {"http", "https"} or not url.hostname or url.query or url.fragment or url.username is not None:
            raise ValueError("ComfyUI 地址须为 HTTP(S) URL，且不含凭证、查询或片段")
        if (not all(math.isfinite(value) and value > 0 for value in (timeout, deadline, poll_interval))
            or retries < 0 or not math.isfinite(backoff) or backoff < 0):
            raise ValueError("超时、轮询、退避或重试设置无效")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.deadline = deadline
        self.poll_interval = poll_interval
        self.retries = retries
        self.backoff = backoff
        self.opener = build_opener(ProxyHandler({}), _NoRedirect())

    def _request_once(self, path, data, timeout, content_type):
        request = Request(self.base_url + path, data=data,
                          headers={"Content-Type": content_type} if data is not None else {})
        try:
            with self.opener.open(request, timeout=timeout) as response:
                return response.read()
        except HTTPError as error:
            transient = error.code in {408, 429} or error.code >= 500
            read_error = None
            try:
                with error:
                    raw = error.read() if path == "/prompt" else error.read(2048)
            except (OSError, HTTPException) as failure:
                raw, read_error = b"", failure
            detail = (f"读取错误响应体失败：{read_error}" if read_error is not None
                      else raw[:2048].decode("utf-8", errors="replace").strip())
            kind, node_errors = "http", None
            if error.code == 404 and path.startswith("/history/"):
                kind = "history_missing"
            if path == "/upload/image":
                kind = "upload_http"
            elif path == "/prompt":
                kind = "submission_unknown" if transient or error.code < 400 else "submission_rejected"
                try:
                    payload = json.loads(raw)
                    if isinstance(payload, dict):
                        node_errors = payload.get("node_errors")
                except (ValueError, RecursionError):
                    pass
            raise ClientError(kind, f"{path} HTTP {error.code} {detail}".strip(), transient,
                              node_errors=node_errors, status_code=error.code,
                              body_read_failed=read_error is not None) from (read_error or error)
        except (URLError, OSError, EOFError, HTTPException) as error:
            kind = {"/prompt": "submission_unknown", "/upload/image": "upload_transport"}.get(path, "transport")
            raise ClientError(kind, f"{path}：{error}", True) from error

    def _request(self, path, *, body=None, binary=False, until=None, content_type="application/json",
                 retry=True):
        data = json.dumps(body, allow_nan=False).encode() if content_type == "application/json" and body is not None else body
        limit = self.retries if data is None and retry else 0
        for attempt in range(limit + 1):
            remaining = until - time.monotonic() if until is not None else self.timeout
            if remaining <= 0:
                raise ClientError("poll_timeout", "等待 ComfyUI history 超时", True)
            try:
                raw = self._request_once(path, data, min(self.timeout, remaining), content_type)
                if binary:
                    return raw
                try:
                    result = json.loads(raw)
                    if not isinstance(result, dict):
                        raise ValueError("预期 JSON 对象")
                    return result
                except (ValueError, RecursionError) as error:
                    kind = {"/prompt": "submission_unknown", "/upload/image": "upload_protocol"}.get(path, "protocol")
                    raise ClientError(kind, f"{path} 返回无效 JSON", True) from error
            except ClientError as error:
                if not error.transient or attempt == limit:
                    raise
                delay = self.backoff * 2 ** min(attempt, 10)
                if until is not None:
                    delay = min(delay, max(0, until - time.monotonic()))
                time.sleep(delay)

    def system_stats(self, *, until=None, retry=True):
        result = self._request("/system_stats", until=until, retry=retry)
        if not isinstance(result.get("system"), dict) or not isinstance(result.get("devices"), list):
            raise ClientError("protocol", "system_stats 缺少 system 或 devices")
        return result

    def health(self, min_vram_mib=0):
        result = self.system_stats()
        if min_vram_mib:
            free = [device["vram_free"] for device in result["devices"] if isinstance(device, dict)
                    and isinstance(device.get("type"), str) and device["type"] != "cpu"
                    and type(device.get("vram_free")) is int]
            if not free or max(free) < min_vram_mib * 1024 ** 2:
                raise ClientError("vram", f"未发现空闲显存达到 {min_vram_mib} MiB 的设备")
        return result

    def upload_image(self, filename, data, *, subfolder="", type="input", overwrite=False):
        """Upload bytes already read by the caller and return the server's file metadata."""
        if not (_upload_path(filename) and _upload_path(subfolder, folder=True)
                and type in ("input", "temp", "output")):
            raise ValueError("上传文件名、子目录或类型无效")
        boundary = uuid.uuid4().hex
        fields = {"subfolder": subfolder, "type": type, "overwrite": "true" if overwrite else "false"}
        parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
                 for key, value in fields.items()]
        mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        parts.extend((
            (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{filename}"\r\n'
             f'Content-Type: {mime}\r\n\r\n').encode(),
            data, f"\r\n--{boundary}--\r\n".encode(),
        ))
        result = self._request("/upload/image", body=b"".join(parts),
                               content_type=f"multipart/form-data; boundary={boundary}")
        if not (_upload_path(result.get("name")) and _upload_path(result.get("subfolder"), folder=True)
                and result.get("type") == type):
            raise ClientError("upload_protocol", "/upload/image 返回无效文件名、子目录或类型")
        return result

    def submit(self, graph):
        result = self._request("/prompt", body={"prompt": graph})
        if not isinstance(result.get("prompt_id"), str) or not result["prompt_id"]:
            raise ClientError("submission_unknown", "/prompt 未返回有效 prompt_id",
                              node_errors=result.get("node_errors"))
        return result["prompt_id"], result.get("node_errors") or {}

    def wait(self, prompt_id, *, on_poll=None):
        until = time.monotonic() + self.deadline
        path = "/history/" + quote(prompt_id, safe="")
        saw_record = False
        saw_empty = False
        while True:
            try:
                result = self._request(path, until=until)
            except ClientError as error:
                if error.kind == "poll_timeout" and saw_empty and not saw_record:
                    raise ClientError("history_missing", f"等待超时，history 未找到 {prompt_id}") from error
                raise
            record = result.get(prompt_id)
            saw_empty |= prompt_id not in result
            if isinstance(record, dict):
                saw_record = True
                status = record.get("status") or {}
                if not isinstance(status, dict):
                    raise ClientError("protocol", "history status 格式无效")
                outcome = status.get("status_str")
                messages = status.get("messages") or []
                for message in messages if isinstance(messages, list) else []:
                    if isinstance(message, list) and len(message) == 2 and message[0] in {
                        "execution_error", "execution_interrupted",
                    }:
                        detail = message[1]
                        raise ClientError("execution", json.dumps(detail, ensure_ascii=False)[:2048], history=record)
                if outcome in {"error", "failed", "interrupted"}:
                    raise ClientError("execution", f"ComfyUI 执行失败：{outcome}", history=record)
                if outcome == "success" or status.get("completed") is True or (not status and "outputs" in record):
                    return record
            if on_poll is not None:
                on_poll(until)
            time.sleep(min(self.poll_interval, max(0, until - time.monotonic())))

    def download(self, image):
        fields = {key: image.get(key, default) for key, default in (
            ("filename", ""), ("subfolder", ""), ("type", "output")
        )}
        if not fields["filename"] or not all(isinstance(value, str) for value in fields.values()):
            raise ClientError("protocol", "history 图片路径字段无效")
        return self._request("/view?" + urlencode(fields), binary=True)


def _upload_path(value, *, folder=False):
    if not isinstance(value, str) or any(char in value for char in '\\:"\r\n\x00'):
        return False
    if folder and not value:
        return True
    parts = value.split("/")
    return (folder or len(parts) == 1) and all(part not in {"", ".", ".."} for part in parts)
