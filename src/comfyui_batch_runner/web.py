"""Serve the shared comparison grid, manual review forms and reports on loopback."""

import hmac
import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

from .review import make_report, public_value, report_json, report_markdown, review_html
from .storage import ReviewConflict


def make_server(store, run_id, port=8765):
    store.read_batch(run_id)
    token = secrets.token_urlsafe()

    class ReviewHandler(BaseHTTPRequestHandler):
        def send_content(self, status, content, content_type="text/plain", filename=None, location=None):
            body = content.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; img-src data:; "
                             "style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            if location:
                self.send_header("Location", location)
            self.end_headers()
            self.wfile.write(body)

        def valid_host(self):
            bound = self.server.server_port
            if self.headers.get("Host") not in {f"127.0.0.1:{bound}", f"localhost:{bound}"}:
                self.send_content(403, "仅接受本机审核请求")
                return False
            return True

        def do_GET(self):
            if not self.valid_host():
                return
            if self.path == "/":
                self.send_content(200, review_html(store, run_id, token=token), "text/html")
            elif self.path == "/report.json":
                self.send_content(200, report_json(make_report(store, run_id)), "application/json", "report.json")
            elif self.path == "/report.md":
                self.send_content(200, report_markdown(make_report(store, run_id)), "text/markdown", "report.md")
            else:
                self.send_content(404, "页面不存在")

        def do_POST(self):
            if not self.valid_host():
                return
            if self.path != "/review":
                self.send_content(404, "页面不存在")
                return
            is_json = self.headers.get_content_type() == "application/json"
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65536:
                    raise ValueError("审核请求大小无效")
                body = self.rfile.read(length).decode("utf-8")
                if is_json:
                    data = json.loads(body)
                    if not isinstance(data, dict):
                        raise ValueError("审核请求须为对象")
                    supplied_token = self.headers.get("X-Review-Token", "")
                elif self.headers.get_content_type() == "application/x-www-form-urlencoded":
                    fields = parse_qs(body, keep_blank_values=True, max_num_fields=12)
                    data = {key: values[0] for key, values in fields.items()}
                    data["issue_tags"] = fields.get("issue_tags", [])
                    supplied_token = data.get("token", "")
                else:
                    self.send_content(415, "审核请求格式无效")
                    return
                if not hmac.compare_digest(supplied_token.encode(), token.encode()):
                    self.send_content(403, "审核令牌无效，请刷新页面")
                    return
                item_id, attempt = int(data["item_id"]), int(data["attempt"])
                store.update_review(run_id, item_id, attempt, data["review_status"],
                                    data.get("issue_tags", []), data.get("review_note", ""))
            except ReviewConflict as error:
                self.send_content(409, public_value(str(error)))
                return
            except (KeyError, TypeError, ValueError, OverflowError):
                self.send_content(400, "审核输入无效")
                return
            if is_json:
                self.send_content(200, '{"saved":true}', "application/json")
            else:
                self.send_content(303, "", location=f"/#item-{item_id}")

        def log_message(self, format, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), ReviewHandler)
