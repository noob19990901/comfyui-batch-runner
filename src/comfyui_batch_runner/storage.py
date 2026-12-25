"""SQLite storage for submitted graphs, execution state, and manual review."""

import hashlib
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .workflow import grid_axes, json_text, sha256_json, summarize_graph

RUNS_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    server_url TEXT NOT NULL,
    workflow_sha256 TEXT NOT NULL,
    batch_json TEXT NOT NULL,
    batch_fingerprint TEXT NOT NULL,
    grid_axes TEXT,
    vram_samples TEXT NOT NULL DEFAULT '[]'
)
"""
ITEMS_SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    item_id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    ordinal INTEGER NOT NULL,
    item_key TEXT NOT NULL,
    workflow_sha256 TEXT NOT NULL,
    graph TEXT NOT NULL,
    parameters TEXT NOT NULL,
    snapshot TEXT NOT NULL,
    parameter_group TEXT NOT NULL,
    prompt_id TEXT,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending','running','succeeded','failed','artifact_missing','artifact_modified',
                          'artifact_mismatch','partial_error')),
    attempts INTEGER NOT NULL DEFAULT 0,
    started_at TEXT,
    finished_at TEXT,
    elapsed_ms INTEGER,
    output_path TEXT,
    output_sha256 TEXT,
    outputs TEXT NOT NULL DEFAULT '[]',
    error_kind TEXT,
    error TEXT,
    metadata_status TEXT,
    node_errors_json TEXT NOT NULL DEFAULT '{}',
    input_images TEXT NOT NULL DEFAULT '[]',
    submission_started INTEGER NOT NULL DEFAULT 1,
    review_status TEXT NOT NULL DEFAULT 'pending' CHECK (review_status IN ('pending','keep','reject')),
    issue_tags TEXT NOT NULL DEFAULT '[]',
    review_note TEXT NOT NULL DEFAULT '',
    UNIQUE (run_id, item_key),
    UNIQUE (run_id, ordinal)
)
"""
ATTEMPTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS item_attempts (
    run_id TEXT NOT NULL,
    item_key TEXT NOT NULL,
    attempt_no INTEGER NOT NULL,
    prompt_id TEXT,
    status TEXT NOT NULL,
    error_kind TEXT,
    error TEXT,
    started_at TEXT,
    finished_at TEXT,
    elapsed_ms INTEGER,
    output_path TEXT,
    output_sha256 TEXT,
    node_errors_json TEXT NOT NULL DEFAULT '{}',
    input_images TEXT NOT NULL DEFAULT '[]',
    vram_samples TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (run_id, item_key, attempt_no),
    FOREIGN KEY (run_id, item_key) REFERENCES items(run_id, item_key)
)
"""
JSON_FIELDS = ("graph", "parameters", "snapshot", "parameter_group", "outputs", "issue_tags",
               "input_images", "vram_samples")
REVIEW_STATUSES = ("keep", "reject", "pending")
ISSUE_TAGS = ("构图", "细节", "一致性", "提示词偏移", "其他")


class ReviewConflict(LookupError):
    pass


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _item(row):
    return {**{key: json.loads(row[key]) if key in JSON_FIELDS else row[key]
               for key in row.keys() if key != "node_errors_json"},
            "node_errors": json.loads(row["node_errors_json"])}


def batch_fingerprint(workflow_sha256, effective_hashes):
    return sha256_json([workflow_sha256, sorted(set(effective_hashes))])


def item_outputs(item):
    if item["outputs"]:
        return item["outputs"]
    if item["output_path"] and item["output_sha256"]:
        return [{"path": item["output_path"], "sha256": item["output_sha256"]}]
    return []


class Store:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("BEGIN IMMEDIATE")
            db.execute(RUNS_SCHEMA)
            db.execute(ITEMS_SCHEMA)
            legacy = "metadata_status" not in {row["name"] for row in db.execute("PRAGMA table_info(items)")}
            if legacy:
                self._migrate_items(db)
            if "batch_fingerprint" not in {row["name"] for row in db.execute("PRAGMA table_info(runs)")}:
                db.execute("ALTER TABLE runs ADD COLUMN batch_fingerprint TEXT")
                for run in db.execute("SELECT run_id, workflow_sha256 FROM runs").fetchall():
                    hashes = db.execute("SELECT workflow_sha256 FROM items WHERE run_id=?", (run["run_id"],))
                    fingerprint = batch_fingerprint(run["workflow_sha256"], (row[0] for row in hashes))
                    db.execute("UPDATE runs SET batch_fingerprint=? WHERE run_id=?", (fingerprint, run["run_id"]))
            db.execute("CREATE INDEX IF NOT EXISTS runs_fingerprint ON runs(batch_fingerprint)")
            db.execute(ATTEMPTS_SCHEMA)
            self._add_columns(db, "runs", {"grid_axes": "TEXT", "vram_samples": "TEXT NOT NULL DEFAULT '[]'"})
            self._add_columns(db, "items", {"input_images": "TEXT NOT NULL DEFAULT '[]'",
                                            "submission_started": "INTEGER NOT NULL DEFAULT 1"})
            self._add_columns(db, "item_attempts", {"input_images": "TEXT NOT NULL DEFAULT '[]'",
                                                    "vram_samples": "TEXT NOT NULL DEFAULT '[]'"})
            if legacy:
                db.execute("""
                    INSERT INTO item_attempts
                        (run_id, item_key, attempt_no, prompt_id, status, error_kind, error, started_at,
                         finished_at, elapsed_ms, output_path, output_sha256)
                    SELECT run_id, item_key, attempts, prompt_id, status, error_kind, error, started_at,
                           finished_at, elapsed_ms, output_path, output_sha256
                    FROM items WHERE attempts > 0
                """)

    @staticmethod
    def _add_columns(db, table, definitions):
        existing = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
        for name, definition in definitions.items():
            if name not in existing:
                db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")

    @staticmethod
    def _migrate_items(db):
        # The original status CHECK must be replaced before storing new terminal states.
        db.execute("ALTER TABLE items RENAME TO items_legacy")
        db.execute(ITEMS_SCHEMA)
        columns = ", ".join(row["name"] for row in db.execute("PRAGMA table_info(items_legacy)"))
        db.execute(f"INSERT INTO items ({columns}) SELECT {columns} FROM items_legacy")
        db.execute("DROP TABLE items_legacy")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    @contextmanager
    def execution(self):
        """Serialize writers of execution state across processes; release on exit."""
        lock = self.path.with_name(self.path.name + ".lock")
        with lock.open("a+b") as handle:
            handle.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise ValueError("已有执行进程占用该数据库") from error
            yield

    def create_run(self, server_url, graph, batch, items, *, force_new=False):
        graph_hash = sha256_json(graph)
        fingerprint = batch_fingerprint(graph_hash, (item.item_key for item in items))
        axes = batch.get("grid_axes", grid_axes({}, [item.parameters for item in items]))
        run_id = uuid.uuid4().hex
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if not force_new:
                previous = db.execute("""
                    SELECT run_id FROM runs WHERE batch_fingerprint=?
                    ORDER BY created_at, rowid LIMIT 1
                """, (fingerprint,)).fetchone()
                if previous is not None:
                    return previous["run_id"]
            db.execute("""
                INSERT INTO runs (run_id, created_at, server_url, workflow_sha256, batch_json, batch_fingerprint, grid_axes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (run_id, utc_now(), server_url, graph_hash, json_text(batch), fingerprint, json_text(axes)))
            db.executemany("""
                INSERT INTO items (run_id, ordinal, item_key, workflow_sha256,
                                   graph, parameters, snapshot, parameter_group, input_images)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, [
                (run_id, ordinal, item.item_key, item.workflow_sha256, json_text(item.graph),
                 json_text(item.parameters), json_text(item.snapshot), json_text(item.group), json_text(item.input_images))
                for ordinal, item in enumerate(items, 1)
            ])
        return run_id

    def read_batch(self, run_id):
        with self.connect() as db:
            db.execute("BEGIN")
            run = db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if run is None:
                raise KeyError(run_id)
            rows = db.execute("SELECT * FROM items WHERE run_id=? ORDER BY ordinal", (run_id,))
            items = {row["item_key"]: {**_item(row), "item_attempts": []} for row in rows}
            attempts = db.execute("SELECT * FROM item_attempts WHERE run_id=? ORDER BY attempt_no", (run_id,))
            for row in attempts:
                items[row["item_key"]]["item_attempts"].append(_item(row))
            return dict(run), list(items.values())

    def list_runs(self):
        with self.connect() as db:
            rows = db.execute("""
                SELECT runs.run_id, runs.created_at, runs.server_url, runs.workflow_sha256, runs.batch_fingerprint,
                       COUNT(items.item_id) AS total
                FROM runs LEFT JOIN items USING (run_id)
                GROUP BY runs.run_id ORDER BY runs.created_at DESC, runs.rowid DESC
            """)
            return [dict(row) for row in rows]

    def start_item(self, item_id, input_images):
        started = utc_now()
        with self.connect() as db:
            db.execute("""
                UPDATE items
                SET status='running', attempts=attempts+1, started_at=?, finished_at=NULL,
                    elapsed_ms=NULL, prompt_id=NULL, output_path=NULL, output_sha256=NULL,
                    outputs='[]', error_kind=NULL, error=NULL, metadata_status=NULL, node_errors_json='{}',
                    review_status='pending', input_images=?, submission_started=0,
                    issue_tags='[]', review_note=''
                WHERE item_id=?
            """, (started, json_text(input_images), item_id))
            db.execute("""
                INSERT INTO item_attempts (run_id, item_key, attempt_no, status, started_at, input_images)
                SELECT run_id, item_key, attempts, status, started_at, input_images FROM items WHERE item_id=?
            """, (item_id,))
        return started

    def record_uploads(self, item_id, input_images):
        data = json_text(input_images)
        with self.connect() as db:
            db.execute("UPDATE items SET input_images=? WHERE item_id=?", (data, item_id))
            db.execute("""
                UPDATE item_attempts SET input_images=? WHERE (run_id, item_key, attempt_no) =
                    (SELECT run_id, item_key, attempts FROM items WHERE item_id=?)
            """, (data, item_id))

    def mark_submission(self, item_id, graph):
        with self.connect() as db:
            db.execute("""
                UPDATE items SET submission_started=1, graph=?, workflow_sha256=?, snapshot=? WHERE item_id=?
            """, (json_text(graph), sha256_json(graph), json_text(summarize_graph(graph)), item_id))

    def add_vram_sample(self, run_id, sample, *, item=None):
        if item is None:
            table, condition, keys = "runs", "run_id=?", (run_id,)
        else:
            table, condition, keys = ("item_attempts", "run_id=? AND item_key=? AND attempt_no=?",
                                      (run_id, item["item_key"], item["attempts"]))
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(f"SELECT vram_samples FROM {table} WHERE {condition}", keys).fetchone()
            samples = json.loads(row["vram_samples"])
            samples.append(sample)
            db.execute(f"UPDATE {table} SET vram_samples=? WHERE {condition}", (json_text(samples), *keys))

    def update_execution(self, item_id, *, status, error_kind=None, error=None, finished_at=None,
                         elapsed_ms=None, outputs=None, prompt_id=None, metadata_status=None, node_errors=None):
        path = outputs[0]["path"] if outputs else None
        digest = outputs[0]["sha256"] if outputs else None
        node_errors_json = json_text(node_errors) if node_errors is not None else None
        with self.connect() as db:
            db.execute("""
                UPDATE items SET status=?, error_kind=?, error=?,
                    finished_at=COALESCE(?,finished_at), elapsed_ms=COALESCE(?,elapsed_ms),
                    prompt_id=COALESCE(?,prompt_id), outputs=COALESCE(?,outputs),
                    output_path=COALESCE(?,output_path), output_sha256=COALESCE(?,output_sha256),
                    metadata_status=COALESCE(?,metadata_status), node_errors_json=COALESCE(?,node_errors_json)
                WHERE item_id=?
            """, (
                status, error_kind, error, finished_at, elapsed_ms, prompt_id,
                json_text(outputs) if outputs is not None else None,
                path, digest, metadata_status, node_errors_json, item_id,
            ))
            db.execute("""
                UPDATE item_attempts SET status=?, error_kind=COALESCE(?,error_kind), error=COALESCE(?,error),
                    finished_at=COALESCE(?,finished_at), elapsed_ms=COALESCE(?,elapsed_ms),
                    prompt_id=COALESCE(?,prompt_id), output_path=COALESCE(?,output_path),
                    output_sha256=COALESCE(?,output_sha256), node_errors_json=COALESCE(?,node_errors_json)
                WHERE (run_id, item_key, attempt_no) =
                      (SELECT run_id, item_key, attempts FROM items WHERE item_id=?)
            """, (status, error_kind, error, finished_at, elapsed_ms, prompt_id, path, digest,
                  node_errors_json, item_id))

    def update_artifact_state(self, item_id, status, detail):
        with self.connect() as db:
            db.execute("UPDATE items SET status=?, error_kind=?, error=? WHERE item_id=?",
                       (status, status if detail else None, detail, item_id))

    def update_review(self, run_id, item_id, attempt, status, tags, note):
        if status not in REVIEW_STATUSES or not isinstance(tags, list) or any(tag not in ISSUE_TAGS for tag in tags):
            raise ValueError("审核状态或问题标签无效")
        if not isinstance(note, str) or len(note) > 4000:
            raise ValueError("备注最多 4000 字")
        selected = [tag for tag in ISSUE_TAGS if tag in tags]
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""
                SELECT * FROM items WHERE run_id=? AND item_id=? AND status='succeeded' AND attempts=?
            """, (run_id, item_id, attempt)).fetchone()
            if row is None or (status == "keep" and self.check_artifacts(_item(row))[0] != "succeeded"):
                raise ReviewConflict("当前版本的图片不可审核，请刷新")
            db.execute("""
                UPDATE items SET review_status=?, issue_tags=?, review_note=?
                WHERE item_id=?
            """, (status, json_text(selected), note, item_id))

    def check_artifacts(self, item, *, load=False):
        """Use the same hash check for execution, reports, and review submissions."""
        missing, modified, images = [], [], {}
        outputs = item_outputs(item)
        for output in outputs:
            name = output["path"]
            try:
                path = self.artifact_path(name)
                with path.open("rb") as file:
                    if load:
                        data = file.read()
                        digest = hashlib.sha256(data).hexdigest()
                    else:
                        sha = hashlib.sha256()
                        for block in iter(lambda: file.read(1024 * 1024), b""):
                            sha.update(block)
                        digest = sha.hexdigest()
            except (FileNotFoundError, NotADirectoryError):
                missing.append(name)
            except (OSError, ValueError):
                modified.append(name)
            else:
                if digest != output["sha256"]:
                    modified.append(name)
                elif load:
                    images[name] = data
        if not outputs:
            return "artifact_missing", "没有已记录的成品", images
        if missing or modified:
            detail = "；".join(f"{label}：{', '.join(paths)}"
                              for label, paths in (("缺失", missing), ("不可读或哈希变更", modified)) if paths)
            return ("artifact_missing" if missing else "artifact_modified"), detail, images
        return "succeeded", None, images

    def artifact_path(self, path):
        root = self.path.parent / "artifacts"
        target = (self.path.parent / path).resolve()
        if root not in target.parents:
            raise ValueError("输出路径超出批次产物目录")
        return target
