"""Loopback ComfyUI fixture shared by the demo and HTTP tests."""

import json
from collections import Counter
from contextlib import contextmanager
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import PurePosixPath
from threading import Thread
from urllib.parse import parse_qs, urlsplit

from .png_meta import make_rgb_png
from .workflow import INPUT_SUBFOLDER, as_link, json_text, sha256_json


@contextmanager
def serving(server):
    with server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def _workflow_metadata(graph):
    nodes, links = [], []
    for node_id, node in graph.items():
        inputs, widgets = [], {}
        for name, value in node["inputs"].items():
            link = as_link(value, graph)
            if link is None:
                widgets[name] = value
            else:
                source, slot = link
                link_id = len(links) + 1
                links.append([link_id, int(source), slot, int(node_id), len(inputs)])
                inputs.append({"name": name, "link": link_id})
        nodes.append({"id": int(node_id), "type": node["class_type"], "inputs": inputs,
                      "widgets_values": widgets})
    return {"nodes": nodes, "links": links}


def mock_comfy(fail_once=(), *, artifact_for=None, node_errors=None, history_status=None,
               uploads=None, upload_response=None, system_stats=None):
    submissions, polls = Counter(), Counter()
    jobs, images, uploaded = {}, {}, {}
    failures = set(fail_once)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, payload, status=200):
            body = payload if isinstance(payload, bytes) else json_text(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "image/png" if isinstance(payload, bytes) else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path == "/upload/image":
                self.upload_image()
                return
            if self.path != "/prompt":
                self.respond({}, 404)
                return
            graph = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["prompt"]
            for node in graph.values():
                image = node["inputs"].get("image")
                if (node["class_type"] == "LoadImage" and isinstance(image, str)
                        and (uploads is not None or image.startswith(INPUT_SUBFOLDER + "/")) and image not in uploaded):
                    self.respond({"error": "missing mock input image"}, 400)
                    return
            digest = sha256_json(graph)
            submissions[digest] += 1
            prompt_id = f"mock-{len(jobs) + 1}"
            if digest in failures and submissions[digest] == 1:
                record = {"status": {"status_str": "error", "completed": False, "messages": [
                    ["execution_error", {"exception_message": "模拟执行失败"}]
                ]}, "outputs": {}}
            else:
                filename = prompt_id + ".png"
                color = bytes.fromhex(digest[:6])
                default_image = make_rgb_png(96, 64, color * (96 * 64), (
                    ("prompt", json_text(graph), "iTXt"),
                    ("workflow", json_text(_workflow_metadata(graph)), "iTXt-compressed"),
                ))
                images[filename] = artifact_for(graph, default_image) if artifact_for else default_image
                record = {"status": {"status_str": "success", "completed": True}, "outputs": {
                    "9": {"images": [{"filename": filename, "subfolder": "mock", "type": "output"}]}
                }}
            jobs[prompt_id] = record
            self.respond({"prompt_id": prompt_id, "node_errors": node_errors or {}})

        def upload_image(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            headers = f'MIME-Version: 1.0\r\nContent-Type: {self.headers["Content-Type"]}\r\n\r\n'.encode()
            message = BytesParser(policy=policy.default).parsebytes(headers + raw)
            parts = {part.get_param("name", header="content-disposition"): part for part in message.iter_parts()}
            image = parts.get("image")
            if image is None or not image.get_filename():
                self.respond({"error": "missing image part"}, 400)
                return
            fields = {key: part.get_payload(decode=True).decode("utf-8")
                      for key, part in parts.items() if key != "image"}
            name = image.get_filename()
            folder, kind = fields.get("subfolder", ""), fields.get("type", "input")
            data = image.get_payload(decode=True)
            record = {**fields, "name": name, "data": data, "content_type": image.get_content_type()}
            if uploads is not None:
                uploads.append(record)
            forced = upload_response(record) if upload_response else None
            if isinstance(forced, int):
                self.respond({"error": "simulated upload failure"}, forced)
                return

            def locator(subfolder, filename):
                return str(PurePosixPath(subfolder, filename))

            original = PurePosixPath(name)
            suffix = 1
            while (fields.get("overwrite") != "true" and locator(folder, name) in uploaded
                   and uploaded[locator(folder, name)] != data):
                name = f"{original.stem} ({suffix}){original.suffix}"
                suffix += 1
            result = {"name": name, "subfolder": folder, "type": kind} if forced is None else forced
            if isinstance(result, dict) and isinstance(result.get("name"), str) and isinstance(result.get("subfolder"), str):
                uploaded[locator(result["subfolder"], result["name"])] = data
            self.respond(result)

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/system_stats":
                stats = system_stats() if system_stats else {"system": {}, "devices": []}
                if isinstance(stats, int):
                    self.respond({}, stats)
                else:
                    self.respond(stats)
            elif url.path.startswith("/history/"):
                prompt_id = url.path.rsplit("/", 1)[-1]
                polls[prompt_id] += 1
                forced = history_status(prompt_id) if history_status else None
                if forced is not None:
                    self.respond({}, forced)
                else:
                    self.respond({prompt_id: jobs[prompt_id]} if prompt_id in jobs and polls[prompt_id] > 1 else {})
            elif url.path == "/view":
                query = parse_qs(url.query)
                filename = query.get("filename", [None])[0]
                if query.get("subfolder") == ["mock"] and query.get("type") == ["output"] and filename in images:
                    self.respond(images[filename])
                else:
                    self.respond({}, 404)
            else:
                self.respond({}, 404)

        def log_message(self, *_):
            pass

    return serving(ThreadingHTTPServer(("127.0.0.1", 0), Handler)), submissions
