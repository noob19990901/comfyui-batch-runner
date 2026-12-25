import base64
import hashlib
import itertools
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from copy import deepcopy
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from comfyui_batch_runner._mock_comfy import _workflow_metadata, mock_comfy, serving
from comfyui_batch_runner.cli import main
from comfyui_batch_runner.client import ClientError, ComfyClient
from comfyui_batch_runner.png_meta import SIGNATURE, _chunk, _chunks, inspect_png, inspect_png_bytes, make_rgb_png
from comfyui_batch_runner.review import _markdown, export_review, make_report
from comfyui_batch_runner.runner import Runner
from comfyui_batch_runner.storage import ITEMS_SCHEMA, RUNS_SCHEMA, Store
from comfyui_batch_runner.web import make_server
from comfyui_batch_runner.workflow import expand_batch, json_text, load_batch, load_workflow, sha256_json, summarize_graph


class RunnerEndToEnd(unittest.TestCase):
    def setUp(self):
        self.contexts = ExitStack()
        self.addCleanup(self.contexts.close)
        if os.name == "nt" and sys.version_info >= (3, 13):
            # Inherit the temp parent's ACL so the restricted Windows process can use the directory.
            mkdir = os.mkdir
            with patch("tempfile._os.mkdir", side_effect=lambda path, mode: mkdir(path)):
                directory = tempfile.TemporaryDirectory()
        else:
            directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.contexts.enter_context(directory))
        self.store = Store(self.directory / "batch.sqlite3")
        self.graph = load_workflow(ROOT / "examples" / "public_workflow.json")
        self.batch = load_batch(ROOT / "examples" / "public_batch.json")

    def start_batch(self, fail_once=()):
        runner, submissions = self.mock_runner(fail_once=fail_once)
        return runner, runner.run_batch(self.graph, self.batch), submissions

    def mock_runner(self, **options):
        server, submissions = mock_comfy(**options)
        url = self.contexts.enter_context(server)
        runner = Runner(self.store, ComfyClient(url, deadline=5, poll_interval=0.02))
        return runner, submissions

    def review_session(self, run_id):
        url = self.contexts.enter_context(serving(make_server(self.store, run_id, port=0)))
        http = build_opener(ProxyHandler({}))
        with http.open(url, timeout=5) as response:
            html = response.read().decode()
        match = re.search(r'name="token" value="([^"]+)"', html)
        return http, url, match.group(1) if match else None, html

    def keep(self, http, url, token, item, note=""):
        data = urlencode({"token": token, "item_id": item["item_id"], "attempt": item["attempts"],
                          "review_status": "keep", "review_note": note}).encode()
        return http.open(url + "/review", data=data, timeout=5)

    def assert_keep_conflict(self, http, url, token, item):
        with self.assertRaises(HTTPError) as caught:
            self.keep(http, url, token, item)
        with caught.exception as error:
            self.assertEqual(error.code, 409)

    def check_artifact(self, item):
        self.assertEqual(len(item["outputs"]), 1)
        artifact, = item["outputs"]
        self.assertEqual(artifact["path"], f'artifacts/{item["run_id"]}/{item["ordinal"]:04d}/'
                                           f'attempt-{item["attempts"]}/01.png')
        self.assertEqual(artifact["path"], item["output_path"])
        self.assertEqual(artifact["filename"], item["prompt_id"] + ".png")
        path = self.store.artifact_path(artifact["path"])
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), artifact["sha256"])
        self.assertEqual(artifact["sha256"], item["output_sha256"])
        metadata = inspect_png(path)
        self.assertEqual(metadata["prompt_sha256"], item["workflow_sha256"])
        self.assertEqual(metadata["prompt"], item["graph"])
        return path

    def test_six_items_persist_parameters_and_png_hashes(self):
        _, run_id, submissions = self.start_batch()
        run, items = Store(self.store.path).read_batch(run_id)
        self.assertEqual(run["workflow_sha256"], sha256_json(self.graph))
        self.assertEqual(json.loads(run["batch_json"]), self.batch)
        self.assertEqual(len(items), 6)
        self.assertEqual(dict(submissions), {item["workflow_sha256"]: 1 for item in items})
        paths, hashes = set(), set()
        for item, (seed, cfg) in zip(items, itertools.product((11, 22, 33), (6.0, 8.0))):
            with self.subTest(seed=seed, cfg=cfg):
                self.assertEqual(item["status"], "succeeded")
                self.assertEqual(item["attempts"], 1)
                self.assertEqual(item["parameters"], {"7.seed": seed, "7.cfg": cfg})
                self.assertEqual(item["parameter_group"], {"7.cfg": cfg})
                for key, value in {"seed": seed, "cfg": cfg, "steps": 20, "sampler": "euler",
                                   "checkpoint": "v1-5-pruned-emaonly.safetensors", "loras": []}.items():
                    self.assertEqual(item["snapshot"][key], value)
                self.assertTrue(item["started_at"] and item["finished_at"])
                self.assertGreaterEqual(item["elapsed_ms"], 0)
                paths.add(self.check_artifact(item))
                hashes.add(item["output_sha256"])
        self.assertEqual((len(paths), len(hashes)), (6, 6))

    def test_resume_submits_only_two_failed_items(self):
        specs = expand_batch(self.graph, self.batch)
        failures = {specs[1].workflow_sha256, specs[4].workflow_sha256}
        runner, run_id, submissions = self.start_batch(failures)
        _, before = self.store.read_batch(run_id)
        self.assertEqual([item["ordinal"] for item in before if item["status"] == "failed"], [2, 5])
        for item in before:
            self.assertEqual(submissions[item["workflow_sha256"]], 1)
            if item["workflow_sha256"] in failures:
                self.assertEqual(item["error_kind"], "execution")
                self.assertEqual(item["outputs"], [])
            else:
                self.check_artifact(item)
        runner.resume_batch(run_id)
        _, after = self.store.read_batch(run_id)
        self.assertEqual(len(after), 6)
        self.assertEqual(sum(submissions.values()), 8)
        for initial, final in zip(before, after):
            self.assertEqual(final["item_id"], initial["item_id"])
            digest = final["workflow_sha256"]
            expected = 2 if digest in failures else 1
            self.assertEqual(submissions[digest], expected)
            self.assertEqual(final["attempts"], expected)
            self.assertEqual(final["status"], "succeeded")
            self.check_artifact(final)
            if expected == 1:
                self.assertEqual(final["prompt_id"], initial["prompt_id"])
                self.assertEqual(final["outputs"], initial["outputs"])

    def test_resume_detects_missing_and_modified_before_explicit_retry(self):
        runner, run_id, submissions = self.start_batch()
        _, before = self.store.read_batch(run_id)
        missing = self.check_artifact(before[0])
        modified = self.check_artifact(before[1])
        missing.unlink()
        modified.write_bytes(self.check_artifact(before[2]).read_bytes())
        runner.resume_batch(run_id)
        _, flagged = self.store.read_batch(run_id)
        for item, status in zip(flagged[:2], ("artifact_missing", "artifact_modified")):
            self.assertEqual(item["status"], status)
            self.assertEqual(item["error_kind"], status)
            self.assertIn(item["output_path"], item["error"])
        self.assertEqual(flagged[2:], before[2:])
        self.assertEqual(sum(submissions.values()), 6)
        runner.resume_batch(run_id, retry_missing=True)
        _, restored = self.store.read_batch(run_id)
        self.assertEqual([item["attempts"] for item in restored], [2, 2, 1, 1, 1, 1])
        self.assertEqual(restored[2:], before[2:])
        for index, item in enumerate(restored):
            self.assertEqual(item["status"], "succeeded")
            self.assertIsNone(item["error_kind"])
            self.assertEqual(submissions[item["workflow_sha256"]], 2 if index < 2 else 1)
            self.check_artifact(item)

    def test_png_reconstructs_both_positive_segments_and_flags_legacy_workflow(self):
        _, run_id, _ = self.start_batch()
        _, items = self.store.read_batch(run_id)
        path = self.check_artifact(items[0])
        metadata = inspect_png(path)
        expected = ["Morning sunlight on a wooden table by a window",
                    "A ceramic coffee cup beside an open notebook, soft shadows"]
        self.assertEqual(metadata["prompt_status"], "present")
        self.assertEqual(metadata["workflow_status"], "present")
        for key in ("prompts", "workflow_prompts"):
            prompt, = metadata[key]
            self.assertEqual(prompt["positive_status"], "present")
            self.assertEqual(prompt["positive_segments"], expected)
            self.assertEqual(prompt["positive"], "\n".join(expected))
            self.assertEqual(prompt["negative"], "blurry, watermark")
        legacy = self.directory / "legacy.png"
        legacy.write_bytes(make_rgb_png(1, 1, b"\x00\x00\x00", [
            ("prompt", json.dumps(metadata["prompt"]), "tEXt")
        ]))
        result = inspect_png(legacy)
        self.assertEqual(result["workflow_status"], "missing")
        self.assertIsNone(result["workflow"])
        self.assertEqual(result["workflow_prompts"], [])
        self.assertEqual(result["prompts"][0]["positive_segments"], expected)

    def test_http_review_and_exports_persist_manual_decisions(self):
        _, run_id, _ = self.start_batch()
        _, items = self.store.read_batch(run_id)
        url = self.contexts.enter_context(serving(make_server(self.store, run_id, port=0)))
        http = build_opener(ProxyHandler({}))
        with http.open(url, timeout=5) as response:
            html = response.read().decode()
        token = re.search(r'name="token" value="([^"]+)"', html).group(1)
        decisions = (("keep", "构图", "窗光自然"), ("reject", "细节", "杯口轮廓模糊"))
        for item, (status, tag, note) in zip(items, decisions):
            data = urlencode({"token": token, "item_id": item["item_id"], "attempt": item["attempts"],
                              "review_status": status, "issue_tags": tag, "review_note": note}).encode()
            with http.open(url + "/review", data=data, timeout=5) as response:
                self.assertEqual(response.status, 200)
                self.assertIn(f'#item-{item["item_id"]}', response.url)
        _, saved = Store(self.store.path).read_batch(run_id)
        for item, (status, tag, note) in zip(saved, decisions):
            self.assertEqual((item["review_status"], item["issue_tags"], item["review_note"]),
                             (status, [tag], note))
        html_path, markdown, report_path = export_review(self.store, run_id, self.directory / "review")
        html = html_path.read_text(encoding="utf-8")
        self.assertEqual(html.count('src="data:image/png;base64,'), 12)
        self.assertEqual(html.count('class="matrix-thumb"'), 6)
        self.assertIn('行 7.seed · 列 7.cfg', html)
        for route, file in (("/report.md", markdown), ("/report.json", report_path)):
            with http.open(url + route, timeout=5) as response:
                self.assertEqual(response.read().decode(), file.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["overall"]["review_statuses"], {"keep": 1, "reject": 1, "pending": 4})
        self.assertEqual(report["overall"]["keep_rate"], 0.5)
        self.assertEqual(len(report["groups"]), 2)
        for _, tag, note in decisions:
            self.assertIn(note, markdown.read_text(encoding="utf-8"))
            self.assertEqual(report["overall"]["issue_distribution"][tag], 1)

    def test_demo_command(self):
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-m", "comfyui_batch_runner",
             "demo", "--output", str(self.directory / "demo")],
            cwd=ROOT, env=env, encoding="utf-8", capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        for key, expected in {"initial_succeeded": 4, "initial_failed": 2, "final_succeeded": 6,
                              "prompt_submissions": 8, "retried_items": 2,
                              "successful_items_resubmitted": 0}.items():
            self.assertEqual(summary[key], expected)
        _, items = Store(summary["database"]).read_batch(summary["run_id"])
        self.assertEqual([item["attempts"] for item in items], [1, 2, 1, 1, 2, 1])
        html, markdown, report = map(Path, summary["exports"])
        html_text = html.read_text(encoding="utf-8")
        self.assertEqual(html_text.count('src="data:image/png;base64,'), 12)
        self.assertEqual(html_text.count('class="matrix-thumb"'), 6)
        self.assertIn("6 / 6", markdown.read_text(encoding="utf-8"))
        self.assertEqual(json.loads(report.read_text(encoding="utf-8"))["overall"]["retry_count"], 2)

    def test_b1_contradictory_metadata_is_saved_but_blocked_and_missing_is_distinct(self):
        def artifact_for(graph, default):
            seed = graph["7"]["inputs"]["seed"]
            if seed == 22:
                return make_rgb_png(1, 1, b"RGB")
            if seed == 33:
                # Rebuild the IDAT CRC so only decompression catches the damage.
                return SIGNATURE + b"".join(_chunk(kind, b"broken zlib" if kind == b"IDAT" else data)
                                            for kind, data in _chunks(default))
            embedded = deepcopy(graph)
            embedded["7"]["inputs"].update(seed=999, steps=4, cfg=2, sampler_name="heun")
            embedded["2"]["inputs"]["text"] = "A red kite"
            key, value = ("workflow", _workflow_metadata(embedded)) if seed == 44 else ("prompt", embedded)
            return make_rgb_png(1, 1, b"RGB", [(key, json_text(value), "iTXt")])

        runner, submissions = self.mock_runner(artifact_for=artifact_for)
        run_id = runner.run_batch(self.graph, {"grid": {"7.seed": [11, 22, 33, 44]}})
        _, (mismatch, legacy, damaged, workflow_mismatch) = self.store.read_batch(run_id)
        self.assertEqual(mismatch["status"], "artifact_mismatch")
        self.assertEqual(mismatch["metadata_status"], "mismatch")
        for key in ("seed", "steps", "cfg", "sampler", "positive"):
            self.assertIn(f"prompt 7.{key}", mismatch["error"])
        self.assertIn("提交 11，PNG 999", mismatch["error"])
        data = self.store.artifact_path(mismatch["output_path"]).read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), mismatch["output_sha256"])
        self.assertEqual((legacy["status"], legacy["metadata_status"]), ("succeeded", "missing"))
        self.assertEqual((damaged["status"], damaged["error_kind"]), ("failed", "artifact_invalid"))
        self.assertIn("IDAT", damaged["error"])
        self.assertEqual(workflow_mismatch["status"], "artifact_mismatch")
        self.assertIn("workflow 7.seed", workflow_mismatch["error"])
        http, url, token, _ = self.review_session(run_id)
        self.assert_keep_conflict(http, url, token, mismatch)
        self.assertEqual(make_report(self.store, run_id)["overall"]["succeeded"], 1)
        self.assertEqual(sum(submissions.values()), 4)

    def test_b2_equivalent_effective_graphs_reuse_run_and_force_new_is_explicit(self):
        runner, submissions = self.mock_runner()
        batch = {"cases": [{}, {"7.seed": 11}, {"7.seed": 22}]}
        run_id = runner.run_batch(self.graph, batch)
        run, items = self.store.read_batch(run_id)
        self.assertEqual(len(items), 2)
        self.assertTrue(all(item["item_key"] == sha256_json(item["graph"]) for item in items))
        self.assertEqual(len(run["batch_fingerprint"]), 64)
        equivalent = {"grid": {"7.seed": [22, 11, 11]}}
        self.assertEqual(runner.run_batch(self.graph, equivalent), run_id)
        self.assertEqual(sum(submissions.values()), 2)

        stdout = StringIO()
        with redirect_stdout(stdout):
            result = main(["run", str(ROOT / "examples" / "public_workflow.json"),
                           "--case", '{"7.seed":22}', "--case", '{"7.seed":11}', "--force-new",
                           "--server", runner.client.base_url, "--db", str(self.store.path)])
        self.assertEqual(result, 0)
        forced = stdout.getvalue().splitlines()[0].removeprefix("run_id=")
        self.assertNotEqual(forced, run_id)
        self.assertEqual(self.store.read_batch(forced)[0]["batch_fingerprint"], run["batch_fingerprint"])
        self.assertEqual(sum(submissions.values()), 4)

    def test_b2_run_does_not_retry_failed_items_and_resume_does(self):
        runner, submissions = self.mock_runner(fail_once=[sha256_json(self.graph)])
        run_id = runner.run_batch(self.graph, {})
        self.assertEqual(runner.run_batch(self.graph, {"cases": [{"7.seed": 11}]}), run_id)
        self.assertEqual(sum(submissions.values()), 1)
        runner.resume_batch(run_id)
        self.assertEqual(sum(submissions.values()), 2)

    def test_b3_advanced_sampler_reads_real_chain_and_only_connected_models(self):
        graph = deepcopy(self.graph)

        def node(node_id, kind, **inputs):
            graph[node_id] = {"class_type": kind, "inputs": inputs}

        node("10", "RandomNoise", noise_seed=123)
        node("11", "CFGGuider", model=["15", 0], positive=["4", 0], negative=["5", 0], cfg=3.5)
        node("12", "KSamplerSelect", sampler_name="heun")
        node("13", "BasicScheduler", model=["15", 0], scheduler="normal", steps=10, denoise=1.0)
        node("14", "UNETLoader", unet_name="public-unet.safetensors")
        node("15", "LoraLoaderModelOnly", model=["14", 0], lora_name="public-style.safetensors", strength_model=0.65)
        node("16", "LoraLoaderModelOnly", model=["14", 0], lora_name="unused.safetensors", strength_model=1.0)
        node("17", "CheckpointLoaderSimple", ckpt_name="unused.safetensors")
        node("7", "SamplerCustomAdvanced", noise=["10", 0], guider=["11", 0],
             sampler=["12", 0], sigmas=["13", 0], latent_image=["6", 0])
        runner, _ = self.mock_runner()
        run_id = runner.run_batch(graph, {})
        _, (item,) = self.store.read_batch(run_id)
        self.assertEqual((item["status"], item["metadata_status"]), ("succeeded", "present"))
        snapshot = item["snapshot"]
        self.assertEqual(snapshot["samplers"],
                         [{"node_id": "7", "seed": 123, "steps": 10, "cfg": 3.5, "sampler": "heun"}])
        self.assertEqual([model["node_id"] for model in snapshot["models"]], ["1", "14"])
        self.assertEqual([lora["node_id"] for lora in snapshot["loras"]], ["15"])
        meta = inspect_png(self.check_artifact(item))
        for key in ("parameters", "workflow_parameters"):
            self.assertEqual(meta[key]["samplers"], snapshot["samplers"])
        for key in ("prompts", "workflow_prompts"):
            prompt, = meta[key]
            self.assertEqual(len(prompt["positive_segments"]), 2)
            self.assertEqual(prompt["negative"], "blurry, watermark")

        node("11", "BasicGuider", model=["15", 0], conditioning=["4", 0])
        workflow = _workflow_metadata(graph)
        widget_values = {"10": [123, "fixed"], "12": ["heun"], "13": ["normal", 10, 1.0]}
        for raw in workflow["nodes"]:
            if str(raw["id"]) in widget_values:
                raw["widgets_values"] = widget_values[str(raw["id"])]
        workflow_only = make_rgb_png(1, 1, b"RGB", [("workflow", json_text(workflow), "iTXt")])
        basic = inspect_png_bytes(workflow_only)
        self.assertEqual(basic["parameters"]["samplers"],
                         [{"node_id": "7", "seed": 123, "steps": 10, "cfg": None, "sampler": "heun"}])
        self.assertEqual(basic["prompts"][0]["positive_segments"], meta["prompts"][0]["positive_segments"])
        self.assertEqual(basic["prompts"][0]["negative_status"], "missing")
        graph["7"]["inputs"]["noise"][1] = 1
        graph["7"]["inputs"]["sampler"][1] = -1
        self.assertIsNone(summarize_graph(graph)["seed"])
        self.assertIsNone(summarize_graph(graph)["sampler"])

    def test_b3_prompt_concat_memoizes_subtrees_and_rejects_invalid_output_slots(self):
        graph = deepcopy(self.graph)
        previous = "plain"
        for number in range(10, 24):
            graph[str(number)] = {"class_type": "StringConcatenate", "inputs": {
                "string_a": previous, "string_b": "", "delimiter": ""
            }}
            previous = [str(number), 0]
        graph["2"]["inputs"]["text"] = previous
        graph["3"]["inputs"]["text"] = previous
        graph["7"]["inputs"]["negative"] = ["5", 1]
        image = make_rgb_png(1, 1, b"RGB", [("prompt", json_text(graph), "iTXt")])
        from comfyui_batch_runner import png_meta
        with patch.object(png_meta, "_trace_node", wraps=png_meta._trace_node) as trace_node:
            prompt, = inspect_png_bytes(image)["prompts"]
        self.assertEqual(prompt["positive"], "plain\nplain")
        self.assertEqual(prompt["negative_status"], "missing")
        self.assertLessEqual(trace_node.call_count, 18)

    def test_b4_restored_bytes_recover_without_submission_with_either_resume_mode(self):
        runner, submissions = self.mock_runner()
        run_id = runner.run_batch(self.graph, {"grid": {"7.seed": [11, 22]}})
        _, original = self.store.read_batch(run_id)
        paths = [self.check_artifact(item) for item in original]
        saved = [path.read_bytes() for path in paths]
        for retry_missing in (False, True):
            with self.subTest(retry_missing=retry_missing):
                paths[0].unlink()
                paths[1].write_bytes(saved[0])
                runner.resume_batch(run_id)
                _, broken = self.store.read_batch(run_id)
                self.assertEqual([item["status"] for item in broken], ["artifact_missing", "artifact_modified"])
                for path, data in zip(paths, saved):
                    path.write_bytes(data)
                runner.resume_batch(run_id, retry_missing=retry_missing)
                self.assertEqual(self.store.read_batch(run_id)[1], original)
                self.assertEqual(sum(submissions.values()), 2)

    def test_b5_attempt_history_keeps_first_failure_after_success_and_reports_time(self):
        runner, _ = self.mock_runner(fail_once=[sha256_json(self.graph)])
        run_id = runner.run_batch(self.graph, {})
        _, (before,) = self.store.read_batch(run_id)
        runner.resume_batch(run_id)
        store = Store(self.store.path)
        _, (after,) = store.read_batch(run_id)
        failure, success = after["item_attempts"]
        self.assertEqual([failure], before["item_attempts"])
        self.assertEqual((failure["attempt_no"], failure["prompt_id"], failure["status"], failure["error_kind"]),
                         (1, "mock-1", "failed", "execution"))
        self.assertIn("模拟执行失败", failure["error"])
        self.assertTrue(failure["started_at"] and failure["finished_at"])
        self.assertIsNone(failure["output_path"])
        self.assertEqual((success["attempt_no"], success["prompt_id"], success["status"]),
                         (2, "mock-2", "succeeded"))
        self.assertEqual(success["output_sha256"], after["output_sha256"])
        item, = make_report(store, run_id)["items"]
        self.assertEqual(item["cumulative_elapsed_ms"], failure["elapsed_ms"] + success["elapsed_ms"])
        self.assertEqual(item["first_failure"]["error"], failure["error"])
        html, markdown, _ = export_review(store, run_id, self.directory / "attempt-report")
        for path in (html, markdown):
            self.assertIn("累计耗时", path.read_text(encoding="utf-8"))
            self.assertIn("模拟执行失败", path.read_text(encoding="utf-8"))

    def test_b6_submission_unknown_and_retry_unknown_recovery(self):
        runner, submissions = self.mock_runner()
        db = ["--db", str(self.store.path)]
        workflow = str(ROOT / "examples" / "public_workflow.json")
        for use_cli in (True, False):
            with self.subTest(use_cli=use_cli):
                stdout = StringIO()
                previous_submissions = sum(submissions.values())

                def interrupt_before_post(_client, _graph):
                    flush.assert_called_once()
                    line, = stdout.getvalue().splitlines()
                    self.assertTrue(line.startswith("run_id="))
                    _, (running,) = self.store.read_batch(line.removeprefix("run_id="))
                    self.assertEqual((running["status"], running["prompt_id"]), ("running", None))
                    raise KeyboardInterrupt

                with (redirect_stdout(stdout), patch.object(stdout, "flush", wraps=stdout.flush) as flush,
                      patch.object(ComfyClient, "submit", interrupt_before_post)):
                    self.assertEqual(main(["run", workflow, "--force-new", "--server",
                                           runner.client.base_url, *db]), 130)
                run_id = stdout.getvalue().strip().removeprefix("run_id=")
                for _ in range(2):
                    with redirect_stdout(StringIO()) as resume_output:
                        self.assertEqual(main(["resume", run_id, *db]), 1)
                    self.assertEqual(resume_output.getvalue().splitlines()[0], f"run_id={run_id}")
                    _, (unknown,) = self.store.read_batch(run_id)
                    self.assertEqual((unknown["error_kind"], unknown["attempts"]), ("submission_unknown", 1))
                    self.assertEqual(sum(submissions.values()), previous_submissions)

                if use_cli:
                    with redirect_stdout(StringIO()):
                        self.assertEqual(main(["resume", run_id, "--retry-unknown", *db]), 0)
                else:
                    self.assertEqual(runner.resume_batch(run_id, retry_unknown=True), run_id)
                _, (finished,) = Store(self.store.path).read_batch(run_id)
                self.assertEqual((finished["status"], finished["attempts"]), ("succeeded", 2))
                self.assertEqual(finished["item_attempts"][0]["error_kind"], "submission_unknown")
                self.assertEqual(sum(submissions.values()), previous_submissions + 1)
                self.check_artifact(finished)

    def test_b6_status_lists_runs_without_run_id(self):
        runner, _ = self.mock_runner()
        with patch("comfyui_batch_runner.storage.utc_now", return_value="2026-01-01T00:00:00+00:00"):
            older = runner.run_batch(self.graph, {})
        with patch("comfyui_batch_runner.storage.utc_now", return_value="2026-01-02T00:00:00+00:00"):
            newer = runner.run_batch(self.graph, {"grid": {"7.seed": [11, 22]}})

        def status(*args):
            with redirect_stdout(StringIO()) as stdout:
                self.assertEqual(main(["status", *args, "--db", str(self.store.path)]), 0)
            return json.loads(stdout.getvalue())

        runs = status()
        self.assertEqual([(run["run_id"], run["total"]) for run in runs], [(newer, 2), (older, 1)])
        for run in runs:
            saved, _ = self.store.read_batch(run["run_id"])
            self.assertEqual(run["workflow_sha256"], sha256_json(self.graph))
            self.assertRegex(run["batch_fingerprint"], r"^[0-9a-f]{64}$")
            self.assertEqual(run["batch_fingerprint"], saved["batch_fingerprint"])
        self.assertNotEqual(runs[0]["batch_fingerprint"], runs[1]["batch_fingerprint"])
        detail = status(older)
        self.assertEqual(status("--run-id", older), detail)
        self.assertEqual(detail["run_id"], older)
        self.assertEqual(detail["overall"]["total"], 1)
        item, = detail["items"]
        self.assertEqual((item["status"], item["workflow_sha256"]), ("succeeded", sha256_json(self.graph)))

    def test_b7_partial_node_errors_blocked_from_success_and_keep(self):
        node_errors = {"10": {"class_type": "SaveImage", "dependent_outputs": ["10"],
                              "errors": [{"type": "required_input_missing", "message": "Missing images"}]}}
        runner, submissions = self.mock_runner(node_errors=node_errors)
        run_id = runner.run_batch(self.graph, {})
        _, (item,) = Store(self.store.path).read_batch(run_id)
        self.assertEqual((item["status"], item["error_kind"]), ("partial_error", "node_errors"))
        self.assertEqual(item["node_errors"], node_errors)
        self.assertEqual(item["item_attempts"][0]["node_errors"], node_errors)
        png = self.check_artifact(item)
        saved_bytes = png.read_bytes()
        report = make_report(self.store, run_id)
        self.assertEqual((report["overall"]["total"], report["overall"]["succeeded"]), (1, 0))
        self.assertEqual(report["items"][0]["node_errors"], node_errors)

        runner.resume_batch(run_id)
        self.assertEqual(sum(submissions.values()), 1)
        self.assertEqual(self.store.read_batch(run_id)[1], [item])
        token = "test-review-token"
        with patch("comfyui_batch_runner.web.secrets.token_urlsafe", return_value=token):
            http, url, form_token, _ = self.review_session(run_id)
        self.assertIsNone(form_token)
        self.assert_keep_conflict(http, url, token, item)
        self.assertEqual(self.store.read_batch(run_id)[1], [item])
        self.assertEqual(png.read_bytes(), saved_bytes)

    def test_upload_multipart_fields_overwrite_and_protocol_errors(self):
        uploads = []

        def forced(record):
            if record["name"] == "bad.png":
                return {"name": "bad.png", "subfolder": "", "type": "output"}
            if record["name"] == "unavailable.png":
                return 503

        runner, _ = self.mock_runner(uploads=uploads, upload_response=forced)
        client = runner.client
        fields = {"subfolder": "refs/nested", "type": "temp"}
        data = make_rgb_png(1, 1, b"RGB")
        first = client.upload_image("山景.png", data, **fields)
        self.assertEqual(first, {"name": "山景.png", **fields})
        self.assertEqual(uploads[0], {**first, "data": data, "content_type": "image/png", "overwrite": "false"})
        updated = make_rgb_png(1, 1, b"RBG")
        self.assertEqual(client.upload_image("山景.png", updated, **fields)["name"], "山景 (1).png")
        self.assertEqual(client.upload_image("山景.png", updated, overwrite=True, **fields), first)
        self.assertEqual(uploads[-1]["overwrite"], "true")
        self.assertEqual(uploads[-1]["data"], updated)
        with self.assertRaises(ValueError):
            client.upload_image("bad\r\nname.png", data)
        for name, kind in (("bad.png", "upload_protocol"), ("unavailable.png", "upload_http")):
            with self.subTest(name=name), self.assertRaises(ClientError) as caught:
                client.upload_image(name, data)
            self.assertEqual(caught.exception.kind, kind)
        self.assertEqual(len(uploads), 5)

    def test_review_b1_reference_mismatch_and_missing_prompt_evidence(self):
        graph = load_workflow(ROOT / "examples" / "public_img2img_workflow.json")
        batch = {"grid": {"10.image": ["@file:public_reference.png"], "7.seed": [11, 22, 33]}}
        wrong = True
        uploads = []

        def artifact_for(submitted, default):
            seed = submitted["7"]["inputs"]["seed"]
            if seed == 22:
                return make_rgb_png(1, 1, b"RGB", [
                    ("workflow", json_text(_workflow_metadata(submitted)), "iTXt")])
            if seed == 11 and wrong:
                embedded = deepcopy(submitted)
                embedded["10"]["inputs"]["image"] = "other/incorrect.png"
                return make_rgb_png(1, 1, b"RGB", [("prompt", json_text(embedded), "iTXt")])
            return default

        def rename(record):
            return {"name": f'ref-{len(uploads)}.png', "subfolder": record["subfolder"], "type": "input"}

        runner, submissions = self.mock_runner(artifact_for=artifact_for, uploads=uploads, upload_response=rename)
        run_id = runner.run_batch(graph, batch, base_dir=ROOT / "examples")
        _, (mismatch, unknown, good) = self.store.read_batch(run_id)
        self.assertEqual((mismatch["status"], mismatch["metadata_status"]), ("artifact_mismatch", "mismatch"))
        self.assertIn("prompt 10.image", mismatch["error"])
        self.assertIn("other/incorrect.png", mismatch["error"])
        self.assertTrue(self.store.artifact_path(mismatch["output_path"]).is_file())
        self.assertEqual((unknown["status"], unknown["metadata_status"]), ("failed", "missing"))
        self.assertIn("10.image", unknown["error"])
        self.assertEqual((good["status"], good["metadata_status"]), ("succeeded", "present"))
        http, url, token, _ = self.review_session(run_id)
        self.assert_keep_conflict(http, url, token, mismatch)
        self.assert_keep_conflict(http, url, token, unknown)
        self.assertEqual(make_report(self.store, run_id)["overall"]["succeeded"], 1)
        wrong = False
        runner.resume_batch(run_id, retry_missing=True)
        _, (retried, still_unknown, unchanged) = self.store.read_batch(run_id)
        self.assertEqual((retried["status"], retried["attempts"]), ("succeeded", 2))
        self.assertEqual(still_unknown["metadata_status"], "missing")
        self.assertEqual(unchanged, good)
        self.assertEqual(sum(submissions.values()), 5)
        self.assertEqual(len(uploads), 2)
        _, markdown, _ = export_review(self.store, run_id, self.directory / "review")
        first_item = markdown.read_text(encoding="utf-8").split("- 第 2 项", 1)[0]
        self.assertRegex(first_item, r"第 1 次 · artifact_mismatch[^\n]*\n    - 输入素材[^\n]*ref-1\.png")
        self.assertRegex(first_item, r"第 2 次 · succeeded[^\n]*\n    - 输入素材[^\n]*ref-2\.png")

    def test_review_b2_reference_targets_headers_and_directory(self):
        graph = load_workflow(ROOT / "examples" / "public_img2img_workflow.json")
        base = self.directory / "batch"
        base.mkdir()
        (self.directory / "README.md").write_text("not an image", encoding="utf-8")
        reference = self.directory / "outside.png"
        reference.write_bytes(make_rgb_png(1, 1, b"RGB"))
        (base / "fake.png").write_bytes(b"not a PNG")
        (base / "inside.png").write_bytes(reference.read_bytes())
        for target, source, error in [
            ("10.image", "../README.md", "基准目录"),
            ("10.image", "../outside.png", "基准目录"),
            ("10.image", str(reference), "基准目录"),
            ("10.image", "fake.png", "PNG / JPEG / WEBP"),
            ("2.text", "inside.png", "图片加载"),
        ]:
            with self.subTest(target=target, source=source), self.assertRaisesRegex(ValueError, error):
                expand_batch(graph, {"cases": [{target: "@file:" + source}]}, base_dir=base)
        graph["2"]["inputs"]["text"] = "${subject}"
        with self.assertRaisesRegex(ValueError, "图片加载"):
            expand_batch(graph, {"cases": [{"subject": "@file:inside.png"}]}, base_dir=base)
        graph["10"]["class_type"] = "LoadImageMask"
        for source in ("../outside.png", str(reference)):
            with self.subTest(source=source):
                specs = expand_batch(graph, {"cases": [{"10.image": "@file:" + source, "subject": "ridge"}]},
                                     base_dir=base, allow_external_inputs=True)
                self.assertEqual(specs[0].input_images[0]["path"], str(reference.resolve()))
        config = base / "batch.json"
        config.write_text(json_text({"cases": [{"10.image": "@file:" + str(reference)}]}), encoding="utf-8")
        uploads = []
        runner, submissions = self.mock_runner(uploads=uploads)
        arguments = ["run", str(ROOT / "examples" / "public_img2img_workflow.json"), "--batch", str(config),
                     "--server", runner.client.base_url, "--db", str(self.store.path)]
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as stderr:
            self.assertEqual(main(arguments), 2)
            self.assertIn("基准目录", stderr.getvalue())
            self.assertFalse(uploads)
            self.assertEqual(main([*arguments, "--allow-external-inputs"]), 0)
        self.assertEqual(len(uploads), 1)
        self.assertEqual(sum(submissions.values()), 1)

    def test_review_b3_absolute_paths_are_absent_from_exports_and_web(self):
        graph = load_workflow(ROOT / "examples" / "public_img2img_workflow.json")
        reference = self.directory / "reference.png"
        reference.write_bytes(make_rgb_png(1, 1, b"RGB"))
        posix_path = "/" + "Users" + "/private-parent/subject asset.png"
        windows_path = "D:" + chr(92) + "private-parent" + chr(92) + "alternate asset.png"
        raw_error = f'加载失败："{windows_path}" and {posix_path}'
        node_errors = {"10": {"details": [windows_path, posix_path, f"reason:{posix_path}"]}}
        runner, _ = self.mock_runner(node_errors=node_errors)
        batch = {"cases": [{"10.image": "@file:" + str(reference), "2.text": posix_path},
                           {"10.image": "@file:" + str(reference), "2.text": windows_path}],
                 "grid_axes": ["10.image", "2.text"], "group_by": ["10.image", "2.text"]}
        run_id = runner.run_batch(graph, batch, allow_external_inputs=True)
        _, (first, _) = self.store.read_batch(run_id)
        self.store.update_execution(first["item_id"], status="partial_error", error=raw_error)
        _, (persisted, _) = self.store.read_batch(run_id)
        self.assertEqual(persisted["parameters"]["10.image"], "@file:" + str(reference))
        self.assertEqual(persisted["parameter_group"]["2.text"], posix_path)
        self.assertEqual(persisted["item_attempts"][0]["error"], raw_error)
        self.assertEqual(persisted["item_attempts"][0]["node_errors"], node_errors)
        self.assertEqual(persisted["input_images"][0]["path"], str(reference.resolve()))
        outputs = export_review(self.store, run_id, self.directory / "private-export")
        http, url, _, page = self.review_session(run_id)
        contents = [page, *(path.read_text(encoding="utf-8") for path in outputs)]
        for name in ("/report.json", "/report.md"):
            with http.open(url + name, timeout=5) as response:
                contents.append(response.read().decode())
        for content in contents:
            self.assertNotIn("private-parent", content)
            self.assertNotIn(self.directory.name, content)
            for label in ("reference.png", "subject asset.png", "alternate asset.png"):
                self.assertIn(label, content)
            for encoded in re.findall(r'data:image/png;base64,([^"]+)', content):
                metadata = inspect_png_bytes(base64.b64decode(encoded))
                self.assertNotIn("private-parent", json_text(metadata))

    def test_review_b4_timeout_reading_http_503_finishes_attempt_and_continues(self):
        runner, submissions = self.mock_runner()
        open_request = runner.client.opener.open
        failures = iter((TimeoutError("read timed out"), OSError("read failed")))
        caught = []

        def open_with_failed_error_body(request, **kwargs):
            if request.selector == "/prompt" and (error := next(failures, None)) is not None:
                body = BytesIO()
                caught.append(body)
                body.read = Mock(side_effect=error)
                raise HTTPError(request.full_url, 503, "Service Unavailable", {}, body)
            return open_request(request, **kwargs)

        with patch.object(runner.client.opener, "open", side_effect=open_with_failed_error_body):
            run_id = runner.run_batch(self.graph, {"grid": {"7.seed": [11, 22, 33]}})
        _, (*failed, succeeded) = self.store.read_batch(run_id)
        for item, body in zip(failed, caught, strict=True):
            attempt, = item["item_attempts"]
            self.assertEqual((item["status"], attempt["status"], attempt["error_kind"]),
                             ("failed", "failed", "submission_unknown"))
            self.assertIn("HTTP 503", attempt["error"])
            self.assertIsNotNone(attempt["finished_at"])
            self.assertIsNotNone(attempt["elapsed_ms"])
            self.assertTrue(body.closed)
        self.assertEqual(succeeded["status"], "succeeded")
        self.assertEqual(sum(submissions.values()), 1)

        def history_with_failed_error_body(request, **kwargs):
            if request.selector == "/history/mock-2":
                body = BytesIO()
                body.read = Mock(side_effect=TimeoutError("history read timed out"))
                raise HTTPError(request.full_url, 503, "Service Unavailable", {}, body)
            return open_request(request, **kwargs)

        with patch.object(runner.client.opener, "open", side_effect=history_with_failed_error_body):
            run_id = runner.run_batch(self.graph, {"grid": {"7.seed": [44, 55]}})
        _, (unavailable, unaffected) = self.store.read_batch(run_id)
        self.assertEqual((unavailable["status"], unavailable["error_kind"], unavailable["prompt_id"]),
                         ("failed", "result_unknown", "mock-2"))
        self.assertIn("HTTP 503", unavailable["item_attempts"][0]["error"])
        self.assertEqual(unaffected["status"], "succeeded")
        runner.resume_batch(run_id)
        self.assertEqual(sum(submissions.values()), 3)

    def test_review_b5_unindexed_and_differently_named_devices_are_not_merged(self):
        first = {"type": "cuda", "name": "GPU A", "vram_total": 16_000, "vram_free": 1_000}
        second = {"type": "cuda", "name": "GPU B", "index": 0, "vram_total": 8_000, "vram_free": 7_000}
        third = {"type": "cuda", "name": "GPU C", "index": 0, "vram_total": 4_000, "vram_free": 2_000}
        samples = iter(([first, second], [second, first], [third, second], [second, first]))
        runner, _ = self.mock_runner(system_stats=lambda: {"system": {}, "devices": next(samples)})
        run_id = runner.run_batch(self.graph, {})
        report = make_report(self.store, run_id)
        self.assertIsNone(report["vram_samples"][0]["devices"][0]["index"])
        devices = report["overall"]["vram"]["devices"]
        self.assertEqual([(d["name"], d["index"], d["total_bytes"], d["peak_used_bytes"]) for d in devices], [
            ("GPU A", None, 16_000, 15_000), ("GPU B", 0, 8_000, 1_000),
            ("GPU A", None, 16_000, 15_000), ("GPU C", 0, 4_000, 2_000), ("GPU A", None, 16_000, 15_000),
        ])
        legacy = deepcopy(report["vram_samples"][0])
        legacy["devices"][0]["index"] = 0
        with self.store.connect() as db:
            db.execute("UPDATE runs SET vram_samples=? WHERE run_id=?", (json_text([legacy]), run_id))
        legacy_sample, = make_report(self.store, run_id)["vram_samples"]
        self.assertEqual([d["index"] for d in legacy_sample["devices"]], [None, None])

    def test_public_img2img_cli_tracks_input_and_replaces_batch_when_bytes_change(self):
        sample = ROOT / "examples" / "public_img2img_batch.json"
        config = self.directory / sample.name
        config.write_bytes(sample.read_bytes())
        reference = self.directory / "public_reference.png"
        data = (sample.parent / reference.name).read_bytes()
        reference.write_bytes(data)
        uploads = []

        def rename(record):
            return {"name": "fixture-" + record["name"], "subfolder": "returned", "type": "input",
                    "asset": {"size": len(record["data"])}}

        runner, submissions = self.mock_runner(uploads=uploads, upload_response=rename)
        arguments = ["run", str(sample.parent / "public_img2img_workflow.json"), "--batch", str(config),
                     "--server", runner.client.base_url, "--db", str(self.store.path)]

        def run_cli():
            with redirect_stdout(StringIO()) as stdout:
                self.assertEqual(main(arguments), 0)
            return stdout.getvalue().splitlines()[0].removeprefix("run_id=")

        run_id = run_cli()
        run, items = self.store.read_batch(run_id)
        self.assertEqual(len(items), 4)
        digest = hashlib.sha256(data).hexdigest()
        sent, = uploads
        self.assertEqual(sent["name"], digest + ".png")
        self.assertEqual(sent["data"], data)
        self.assertEqual(sent["overwrite"], "false")
        for item in items:
            image, = item["input_images"]
            self.assertEqual((image["path"], image["sha256"], image["node_id"], image["field"]),
                             (str(reference.resolve()), digest, "10", "image"))
            self.assertEqual(item["item_attempts"][0]["input_images"], [image])
            remote = image["remote"]
            self.assertEqual(item["graph"]["10"]["inputs"]["image"], f'{remote["subfolder"]}/{remote["name"]}')
            self.assertEqual(remote["name"], "fixture-" + sent["name"])
            self.assertEqual((item["status"], item["metadata_status"]), ("succeeded", "present"))
            self.check_artifact(item)
        self.assertEqual(run_cli(), run_id)
        self.assertEqual(len(uploads), 1)
        html, markdown, report_path = export_review(self.store, run_id, self.directory / "lineage")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["grid_axes"], ["7.seed", "7.cfg"])
        self.assertEqual(report["items"][0]["input_images"][0]["sha256"], digest)
        for path in (html, markdown, report_path):
            content = path.read_text(encoding="utf-8")
            self.assertIn(digest, content)
            self.assertIn(reference.name, content)
            self.assertNotIn(str(self.directory), content)
        reference.write_bytes(make_rgb_png(1, 1, b"NEW"))
        newer = run_cli()
        new_run, new_items = self.store.read_batch(newer)
        self.assertNotEqual(newer, run_id)
        self.assertNotEqual(new_run["batch_fingerprint"], run["batch_fingerprint"])
        self.assertTrue({item["item_key"] for item in new_items}.isdisjoint(item["item_key"] for item in items))
        self.assertEqual(sum(submissions.values()), 8)
        self.assertEqual(len(uploads), 2)
        self.assertEqual(self.store.read_batch(run_id)[1], items)

    def test_upload_failure_resumes_only_original_bytes_and_leaves_other_item_untouched(self):
        graph = load_workflow(ROOT / "examples" / "public_img2img_workflow.json")
        a, b = self.directory / "ridge.png", self.directory / "lake.png"
        original = make_rgb_png(1, 1, b"RGB")
        a.write_bytes(original)
        b.write_bytes(make_rgb_png(1, 1, b"BGR"))
        uploads = []
        runner, submissions = self.mock_runner(uploads=uploads, upload_response=lambda _: 503 if len(uploads) == 1 else None)
        batch = {"cases": [{"10.image": "@file:ridge.png", "7.cfg": 3.5},
                           {"10.image": "@file:lake.png", "7.cfg": 5.0}], "group_by": ["7.cfg"]}
        run_id = runner.run_batch(graph, batch, base_dir=self.directory)
        _, (failed, kept) = self.store.read_batch(run_id)
        self.assertEqual((failed["status"], failed["error_kind"], failed["prompt_id"]), ("failed", "upload_http", None))
        self.assertIsNone(failed["input_images"][0]["remote"])
        self.assertEqual(kept["status"], "succeeded")
        self.assertEqual(sum(submissions.values()), 1)
        a.write_bytes(make_rgb_png(1, 1, b"NEW"))
        runner.resume_batch(run_id)
        self.assertEqual(self.store.read_batch(run_id)[1][0]["error_kind"], "input_modified")
        self.assertEqual(len(uploads), 2)
        a.write_bytes(original)
        runner.resume_batch(run_id)
        _, (done, unchanged) = self.store.read_batch(run_id)
        self.assertEqual([attempt["error_kind"] for attempt in done["item_attempts"]], ["upload_http", "input_modified", None])
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual(unchanged, kept)
        self.assertEqual(sum(submissions.values()), 2)
        self.check_artifact(done)

    def test_interrupted_input_preparation_uses_normal_resume(self):
        graph = load_workflow(ROOT / "examples" / "public_img2img_workflow.json")
        batch = {"cases": [{"10.image": "@file:public_reference.png"}]}
        runner, submissions = self.mock_runner()
        opened = []
        with patch.object(runner.client, "upload_image", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            runner.run_batch(graph, batch, base_dir=ROOT / "examples", on_open=opened.append)
        run_id, = opened
        self.assertEqual(sum(submissions.values()), 0)
        runner.resume_batch(run_id)
        _, (done,) = self.store.read_batch(run_id)
        self.assertEqual([a["error_kind"] for a in done["item_attempts"]], ["input_preparation_interrupted", None])
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual(sum(submissions.values()), 1)

    def test_reference_grid_renders_axis_values_statuses_and_manual_decision(self):
        graph = load_workflow(ROOT / "examples" / "public_img2img_workflow.json")
        lake = make_rgb_png(1, 1, b"BGR")
        for name, pixel in (("ridge.png", b"RGB"), ("lake.png", b"BGR")):
            (self.directory / name).write_bytes(make_rgb_png(1, 1, pixel))
        runner, _ = self.mock_runner(upload_response=lambda record: 400 if record["data"] == lake else None)
        batch = {"cases": [{"10.image": "@file:ridge.png", "7.cfg": 3.5, "7.seed": 11},
                           {"10.image": "@file:ridge.png", "7.cfg": 3.5, "7.seed": 22},
                           {"10.image": "@file:lake.png", "7.cfg": 5.0, "7.seed": 33}],
                 "grid_axes": ["10.image", "7.cfg"], "group_by": ["7.cfg"]}
        run_id = runner.run_batch(graph, batch, base_dir=self.directory)
        _, items = self.store.read_batch(run_id)
        http, url, token, page = self.review_session(run_id)
        self.assertIn("succeeded · 待定", page)
        with self.keep(http, url, token, items[0]) as response:
            web = response.read().decode()
        offline, markdown, _ = export_review(self.store, run_id, self.directory / "matrix")
        for content in (web, offline.read_text(encoding="utf-8")):
            matrix = content.split('<table class="matrix">', 1)[1].split("</table>", 1)[0]
            for fragment in ('行 10.image · 列 7.cfg', 'scope="col">3.5', 'scope="row">ridge.png',
                             'scope="row">lake.png', 'succeeded · 保留', 'succeeded · 待定', 'failed · 待定'):
                self.assertIn(fragment, matrix)
            self.assertEqual(matrix.count('class="matrix-thumb"'), 2)
            self.assertEqual(matrix.count("—"), 2)
            self.assertIn('id="grouped-items"', content)
        md = markdown.read_text(encoding="utf-8")
        self.assertIn("7.cfg = 3.5", md)
        self.assertIn("7.seed = 11", md)
        self.assertIn("7.seed = 22", md)
        self.assertNotIn("7&#46;cfg", md)
        self.assertNotIn("&#61;", md)
        self.assertEqual(_markdown("a|<b> &\nnext"), "a&#124;&#60;b&#62; &#38; next")

    def test_vram_samples_during_polling_and_reports_attempt_durations(self):
        mib = 1024 ** 2
        free_values = [6000, 5500, 2300, 5100, 6200]
        observed = []

        def stats():
            free = free_values[min(len(observed), len(free_values) - 1)]
            observed.append(free)
            return {"system": {}, "devices": [{"type": "cuda", "index": 0, "name": "Mock GPU",
                                               "vram_total": 8192 * mib, "vram_free": free * mib},
                                              {"type": "cuda", "index": 1, "name": "Unknown GPU"},
                                              {"type": "cpu", "vram_total": 32000 * mib},
                                              {"type": [], "vram_free": 32000 * mib}]}

        def history_status(_):
            return 200 if len(observed) < 3 else None

        runner, _ = self.mock_runner(system_stats=stats, history_status=history_status)
        runner.min_vram_mib = 1024
        run_id = runner.run_batch(self.graph, {})
        report = make_report(self.store, run_id)
        self.assertEqual([sample["phase"] for sample in report["vram_samples"]], ["batch_before", "batch_after"])
        item, = report["items"]
        attempt, = item["item_attempts"]
        self.assertEqual([sample["phase"] for sample in attempt["vram_samples"]],
                         ["item_before", "item_wait", "item_after"])
        self.assertEqual(report["overall"]["attempt_elapsed_ms"],
                         {"count": 1, **dict.fromkeys(("min", "average", "max", "total"), attempt["elapsed_ms"])})
        gpu, unknown = report["overall"]["vram"]["devices"]
        self.assertEqual((gpu["total_bytes"], gpu["last_free_bytes"], gpu["min_free_bytes"], gpu["peak_used_bytes"]),
                         (8192 * mib, 6200 * mib, 2300 * mib, 5892 * mib))
        self.assertIsNone(unknown["peak_used_bytes"])
        self.assertEqual(item["vram"]["devices"][0]["last_free_bytes"], 5100 * mib)
        html, markdown, _ = export_review(self.store, run_id, self.directory / "vram")
        for path in (html, markdown):
            content = path.read_text(encoding="utf-8")
            self.assertIn("采样峰值占用 5,892.0 MiB", content)
            self.assertIn("最低可用 2,300.0 MiB", content)
            self.assertIn("最近可用 未知", content)
            self.assertIn("最小 / 平均 / 最大 / 总计", content)

    def test_missing_vram_telemetry_is_unknown_and_does_not_fail_jobs(self):
        responses = iter(({"system": {}, "devices": []}, 503, {"system": {}, "devices": []}, 503))
        runner, _ = self.mock_runner(system_stats=lambda: next(responses))
        run_id = runner.run_batch(self.graph, {})
        report = make_report(self.store, run_id)
        self.assertEqual(report["overall"]["succeeded"], 1)
        self.assertEqual(report["overall"]["vram"], {"status": "unknown", "snapshot_count": 4, "devices": []})
        self.assertEqual(report["vram_samples"][-1]["error_kind"], "http")
        html, markdown, _ = export_review(self.store, run_id, self.directory / "unknown-vram")
        for path in (html, markdown):
            self.assertIn("显存未知", path.read_text(encoding="utf-8"))

    def test_repository_static_privacy(self):
        path_pattern = re.compile(
            r"(?i)(?:\b[a-z]:[\\/]|\\\\[\w.-]+[\\/]+[\w.-]+"
            r"|(?<![\w/])/(?:users|home|mnt|private|tmp)/[\w.-]+)"
        )
        secret_pattern = re.compile(
            r"(?:\b(?:sk-(?:proj-)?|gh[pousr]_|github_pat_|hf_|xox[baprs]-)[A-Za-z0-9_-]{20,}"
            r"|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"
            r"|(?i:authorization:\s*bearer\s+)[A-Za-z0-9._=-]{20,})"
        )
        generated = {".git", ".agents", ".codex", ".aws", "__pycache__", "demo-output",
                     "batch-output", "build", "dist"}
        for directory, dirs, files in os.walk(ROOT):
            dirs[:] = [name for name in dirs if name not in generated and not name.startswith(".test-runner-")
                       and not name.endswith(".egg-info")]
            for name in files:
                path = Path(directory, name)
                if path.suffix not in {".py", ".json", ".md", ".toml", ".yaml", ".yml", ".txt"} and name != ".gitignore":
                    continue
                with self.subTest(path=path.relative_to(ROOT)):
                    source = path.read_text(encoding="utf-8-sig")
                    self.assertIsNone(path_pattern.search(source))
                    self.assertIsNone(secret_pattern.search(source))


if __name__ == "__main__":
    unittest.main()
