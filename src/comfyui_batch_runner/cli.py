"""Command-line entry points for batch execution and manual review."""

import hashlib
import json
import sqlite3
import sys
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from ._mock_comfy import mock_comfy
from .client import ClientError, ComfyClient
from .png_meta import inspect_png
from .review import export_review, make_report
from .runner import Runner
from .storage import Store
from .web import make_server
from .workflow import expand_batch, load_batch, load_workflow


def _print_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def _execution_client(args, server):
    return ComfyClient(server, timeout=args.timeout, deadline=args.deadline)


def _execution_result(store, run_id):
    report = make_report(store, run_id)
    _print_json(report)
    return int(report["overall"]["succeeded"] != report["overall"]["total"])


def _print_run_id(run_id):
    print(f"run_id={run_id}", flush=True)


def _demo(output):
    graph = load_workflow(Path("examples") / "public_workflow.json")
    batch = load_batch(Path("examples") / "public_batch.json")
    specs = expand_batch(graph, batch)
    if len(specs) != 6:
        raise RuntimeError("演示批次应恰有六项")
    failed = {specs[index].workflow_sha256 for index in (1, 4)}
    server, submissions = mock_comfy(failed)
    store = Store(output / "batch.sqlite3")
    with server as url:
        runner = Runner(store, ComfyClient(url, deadline=5, poll_interval=0.02))
        run_id = runner.run_batch(graph, batch, force_new=True)
        _, initial = store.read_batch(run_id)
        if Counter(item["status"] for item in initial) != {"succeeded": 4, "failed": 2}:
            raise RuntimeError("演示首轮应成功四项、失败两项")
        if set(submissions) != {spec.workflow_sha256 for spec in specs} or set(submissions.values()) != {1}:
            raise RuntimeError("演示首轮每项应恰好提交一次")
        runner.resume_batch(run_id)
        _, final = store.read_batch(run_id)

    for before, after in zip(initial, final):
        digest = after["workflow_sha256"]
        expected = 2 if digest in failed else 1
        if after["status"] != "succeeded" or submissions[digest] != expected or after["attempts"] != expected:
            raise RuntimeError("演示续跑结果或提交次数有误")
        if expected == 1 and before["outputs"] != after["outputs"]:
            raise RuntimeError("演示续跑改变了已成功项的输出记录")
        for artifact in after["outputs"]:
            path = store.artifact_path(artifact["path"])
            if (hashlib.sha256(path.read_bytes()).hexdigest() != artifact["sha256"]
                    or inspect_png(path)["prompt_sha256"] != digest):
                raise RuntimeError("演示成品与提交记录不匹配")

    paths = export_review(store, run_id, output / "review" / run_id)
    _print_json({"run_id": run_id, "initial_succeeded": 4, "initial_failed": 2,
                 "final_succeeded": 6, "prompt_submissions": sum(submissions.values()),
                 "retried_items": 2, "successful_items_resubmitted": 0,
                 "database": str(store.path), "exports": [str(path) for path in paths]})
    return 0


def _parser():
    parser = ArgumentParser(description="本机 ComfyUI 批量生成、恢复和人工选稿")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="执行或复用同指纹批次")
    run.add_argument("workflow", type=Path, help="API 格式工作流")
    config = run.add_mutually_exclusive_group()
    config.add_argument("--batch", type=Path, help="JSON 或简易 YAML 批次配置")
    config.add_argument("--case", action="append", type=json.loads, help="一项 JSON 参数对象，可重复")
    run.add_argument("--server", default="http://127.0.0.1:8188")
    run.add_argument("--force-new", action="store_true", help="为同指纹工作流显式创建新批次")
    run.add_argument("--allow-external-inputs", action="store_true", help="允许 @file: 使用绝对路径或基准目录外的图片")
    resume = commands.add_parser("resume", help="检查成品并恢复未完成项")
    resume.add_argument("--retry-missing", action="store_true", help="同时重做缺失、被修改或元数据冲突的成品")
    resume.add_argument("--retry-unknown", action="store_true", help="人工核实后重提提交或历史记录不明的项")
    status = commands.add_parser("status", help="查询已落盘的批次状态")
    status.add_argument("run_id_positional", nargs="?", metavar="RUN_ID")
    status.add_argument("--run-id", help="指定批次 ID，省略时列出库内批次")
    png = commands.add_parser("inspect-png", help="读取 PNG 内嵌工作流和参数")
    png.add_argument("path", type=Path)
    export = commands.add_parser("export-review", help="导出离线比较页和报告")
    export.add_argument("--output", type=Path, required=True)
    serve = commands.add_parser("serve", help="启动本机人工审核页")
    serve.add_argument("--port", type=int, default=8765)
    demo = commands.add_parser("demo", help="用本机模拟服务演示批处理和失败恢复")
    demo.add_argument("--output", type=Path, default=Path("demo-output"))
    for command in (run, resume, status, export, serve):
        command.add_argument("--db", type=Path, default=Path("batch-output") / "batch.sqlite3")
        if command in (resume, export, serve):
            command.add_argument("run_id")
    for command in (run, resume):
        command.add_argument("--timeout", type=float, default=5)
        command.add_argument("--deadline", type=float, default=180)
        command.add_argument("--min-vram-mib", type=int, default=0)
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            return _demo(args.output)
        if args.command == "inspect-png":
            _print_json(inspect_png(args.path))
            return 0
        if args.command != "run" and not args.db.is_file():
            raise FileNotFoundError(args.db)
        store = Store(args.db)
        if args.command == "run":
            graph = load_workflow(args.workflow)
            batch = load_batch(args.batch) if args.batch else {"cases": args.case} if args.case else {}
            runner = Runner(store, _execution_client(args, args.server), min_vram_mib=args.min_vram_mib)
            run_id = runner.run_batch(graph, batch, base_dir=args.batch.parent if args.batch else None,
                                      allow_external_inputs=args.allow_external_inputs, force_new=args.force_new,
                                      on_open=_print_run_id)
            return _execution_result(store, run_id)
        if args.command == "resume":
            run, _ = store.read_batch(args.run_id)
            runner = Runner(store, _execution_client(args, run["server_url"]), min_vram_mib=args.min_vram_mib)
            run_id = runner.resume_batch(args.run_id, retry_missing=args.retry_missing,
                                         retry_unknown=args.retry_unknown, on_open=_print_run_id)
            return _execution_result(store, run_id)
        if args.command == "status":
            if args.run_id and args.run_id_positional and args.run_id != args.run_id_positional:
                raise ValueError("两种方式传入的批次 ID 不一致")
            run_id = args.run_id or args.run_id_positional
            _print_json(make_report(store, run_id) if run_id else store.list_runs())
        elif args.command == "export-review":
            _print_json([str(path) for path in export_review(store, args.run_id, args.output)])
        elif args.command == "serve":
            with make_server(store, args.run_id, args.port) as server:
                print(f"http://127.0.0.1:{server.server_port}/", flush=True)
                server.serve_forever()
        return 0
    except KeyboardInterrupt:
        return 0 if args.command == "serve" else 130
    except (ClientError, KeyError, OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 2
