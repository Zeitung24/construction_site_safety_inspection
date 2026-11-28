"""Two-entry local application for photo reports and officer-reviewed work orders."""

import argparse
import atexit
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import timedelta
from functools import wraps
import hashlib
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import secrets
import sqlite3
import threading
import time
import uuid
import warnings
from zoneinfo import ZoneInfo

from flask import Flask, abort, jsonify, redirect, render_template, request, send_file, session, url_for
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import HTTPException
from werkzeug.security import check_password_hash, generate_password_hash

from hazard_annotations import render_annotations
from hazard_recognizer import Ollama, RULES, load_knowledge, localize_hazards, recognize_photo
from ollama_runtime import OllamaModelSession
from q_and_a import DEFAULT_AUDIT_MODEL, DEFAULT_DATASET, DEFAULT_MAIN_MODEL, answer_question, load_qa_knowledge
from work_orders import (
    display_time, edit_work_order, export_word, issue_work_order, make_work_order, now_iso,
    parse_time, refresh_deadlines,
)


ROOT = Path(__file__).resolve().parent
THANK_YOU = "感谢您的反馈，我们将尽快完成审核和整改！"
JOB_LABELS = {"queued": "排队中", "processing": "分析中", "completed": "已完成", "failed": "处理失败"}


def create_app(config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_mapping(
        DATA_DIR=os.environ.get("APP_DATA_DIR", str(ROOT / "instance")),
        DATASET=str(DEFAULT_DATASET), OLLAMA_URL=os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"),
        MAIN_MODEL=os.environ.get("MAIN_MODEL", DEFAULT_MAIN_MODEL),
        AUDIT_MODEL=os.environ.get("AUDIT_MODEL", DEFAULT_AUDIT_MODEL),
        MAIN_DEVICE=os.environ.get("MAIN_DEVICE", "auto"), AUDIT_DEVICE=os.environ.get("AUDIT_DEVICE", "auto"),
        MODEL_CPU_FALLBACK=os.environ.get("MODEL_CPU_FALLBACK", "1") != "0",
        CPU_MODEL_TIMEOUT=float(os.environ.get("CPU_MODEL_TIMEOUT", "900")),
        MODEL_CONTEXT=int(os.environ.get("MODEL_CONTEXT", "8192")),
        MODEL_TIMEOUT=float(os.environ.get("MODEL_TIMEOUT", "240")),
        APP_TIMEZONE=os.environ.get("APP_TIMEZONE", "Europe/Luxembourg"),
        OFFICER_USERNAME=os.environ.get("OFFICER_USERNAME", "officer"),
        OFFICER_PASSWORD=os.environ.get("OFFICER_PASSWORD", "123"),
        SECRET_KEY=os.environ.get("APP_SECRET_KEY"),
        MAX_CONTENT_LENGTH=13 * 1024 * 1024, PROCESS_JOBS=True,
        SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE", "0") == "1",
        PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
    )
    if config:
        app.config.update(config)
    if app.config["MAIN_DEVICE"] not in ("auto", "cpu") or app.config["AUDIT_DEVICE"] not in ("auto", "cpu"):
        raise ValueError("MAIN_DEVICE 和 AUDIT_DEVICE 只能为 auto 或 cpu")
    if app.config["MODEL_CONTEXT"] <= 0 or app.config["CPU_MODEL_TIMEOUT"] <= 0:
        raise ValueError("上下文长度和 CPU 调用超时必须为正数")
    ZoneInfo(app.config["APP_TIMEZONE"])
    data_dir = Path(app.config["DATA_DIR"])
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "uploads").mkdir(exist_ok=True)
    (data_dir / "annotations").mkdir(exist_ok=True)
    app.config["DATABASE"] = str(data_dir / "reports.sqlite3")
    if not app.config["SECRET_KEY"]:
        secret_path = data_dir / ".secret_key"
        try:
            with os.fdopen(os.open(secret_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as secret_file:
                secret_file.write(secrets.token_hex(32))
        except FileExistsError:
            pass
        app.config["SECRET_KEY"] = secret_path.read_text().strip()
    app.config["OFFICER_PASSWORD_HASH"] = generate_password_hash(app.config.pop("OFFICER_PASSWORD"))

    @contextmanager
    def db():
        connection = sqlite3.connect(app.config["DATABASE"], timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    app.extensions["database"] = db
    with db() as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS submissions (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE,
                kind TEXT NOT NULL, description TEXT NOT NULL, image_path TEXT, original_name TEXT,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL, status TEXT NOT NULL,
                token_hash TEXT NOT NULL, result_json TEXT, error TEXT
            );
            CREATE TABLE IF NOT EXISTS orders (
                id INTEGER PRIMARY KEY AUTOINCREMENT, submission_id TEXT NOT NULL UNIQUE
                REFERENCES submissions(id), status TEXT NOT NULL, data_json TEXT NOT NULL,
                revision INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, order_id INTEGER NOT NULL REFERENCES orders(id),
                actor TEXT NOT NULL, action TEXT NOT NULL, created_at TEXT NOT NULL, detail_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS submissions_status ON submissions(status, sequence DESC);
            CREATE INDEX IF NOT EXISTS orders_status ON orders(status, id DESC);
        """)

    def event(connection, order_id, action, detail, *, actor="officer"):
        connection.execute("INSERT INTO events(order_id, actor, action, created_at, detail_json) VALUES(?,?,?,?,?)",
                           (order_id, actor, action, now_iso(), json.dumps(detail, ensure_ascii=False)))

    def create_order(connection, record, prediction):
        prediction = {**prediction, "sources": load_knowledge(Path(app.config["DATASET"]))[1]}
        order = make_work_order(prediction, "", record["created_at"])
        if order is None:
            return None
        at = now_iso()
        cursor = connection.execute(
            "INSERT INTO orders(submission_id,status,data_json,created_at,updated_at) VALUES(?,?,?,?,?)",
            (record["id"], "待确认", "{}", at, at),
        )
        date = parse_time(record["created_at"]).astimezone(ZoneInfo(app.config["APP_TIMEZONE"])).strftime("%Y%m%d")
        order["number"] = f"JC-AQ-{date}-{cursor.lastrowid:05d}"
        connection.execute("UPDATE orders SET data_json=? WHERE id=?", (json.dumps(order, ensure_ascii=False), cursor.lastrowid))
        event(connection, cursor.lastrowid, "生成待确认工单", order, actor="system")
        return cursor.lastrowid

    class JobRunner:
        def __init__(self):
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hazard-ai")
            self.knowledge = None
            self.model_session = OllamaModelSession([app.config["MAIN_MODEL"], app.config["AUDIT_MODEL"]])

        def client(self, model, device, context):
            return Ollama(app.config["OLLAMA_URL"], model, app.config["MODEL_TIMEOUT"], user_prompt=context,
                          device=device, cpu_fallback=app.config["MODEL_CPU_FALLBACK"],
                          cpu_timeout=app.config["CPU_MODEL_TIMEOUT"], context_length=app.config["MODEL_CONTEXT"],
                          memory_session=self.model_session)

        def release_models(self):
            try:
                self.model_session.release()
            except (OSError, RuntimeError, ValueError) as error:
                logging.getLogger(__name__).warning("Unable to release application models: %s", error)

        def submit(self, identifier):
            self.pool.submit(self.process, identifier)

        def process(self, identifier):
            with db() as connection:
                cursor = connection.execute("UPDATE submissions SET status='processing',updated_at=? WHERE id=? AND status='queued'",
                                            (now_iso(), identifier))
                if cursor.rowcount != 1:
                    return
                record = dict(connection.execute("SELECT * FROM submissions WHERE id=?", (identifier,)).fetchone())
            result = None
            try:
                context = record["description"] if record["kind"] == "image" else ""
                main = self.client(app.config["MAIN_MODEL"], app.config["MAIN_DEVICE"], context)
                reviewer = self.client(app.config["AUDIT_MODEL"], app.config["AUDIT_DEVICE"], context)
                if record["kind"] == "image":
                    result = recognize_photo(data_dir / "uploads" / record["image_path"], main, reviewer, Path(app.config["DATASET"]))
                else:
                    if self.knowledge is None:
                        self.knowledge = load_qa_knowledge(Path(app.config["DATASET"]))
                    result = answer_question(record["description"], main, reviewer, self.knowledge)
                if result.get("error"):
                    raise RuntimeError(result["error"])
                if record["kind"] == "question" and not result.get("answer"):
                    raise RuntimeError("问答服务没有返回有效答案")
                if record["kind"] == "image" and not result.get("prediction"):
                    raise RuntimeError("识别服务没有返回有效判断")
                if record["kind"] == "image":
                    prediction = result["prediction"]
                    overview = render_annotations(data_dir / "uploads" / record["image_path"],
                                                  prediction["hazards"] + prediction.get("pending_review", []), data_dir / "annotations")
                    prediction["annotated_image"] = overview
                    prediction["annotation_status"] = result.get("localization", {}).get("status", "unavailable")
                with db() as connection:
                    connection.execute("UPDATE submissions SET status='completed',result_json=?,error=NULL,updated_at=? WHERE id=?",
                                       (json.dumps(result, ensure_ascii=False), now_iso(), identifier))
                    if record["kind"] == "image":
                        create_order(connection, record, result["prediction"])
            except Exception as error:
                logging.getLogger(__name__).exception("Submission %s failed", identifier)
                with db() as connection:
                    connection.execute("UPDATE submissions SET status='failed',result_json=?,error=?,updated_at=? WHERE id=?",
                                       (json.dumps(result, ensure_ascii=False) if result else None, str(error)[:3000], now_iso(), identifier))
            finally:
                self.release_models()

        def submit_annotation(self, identifier, job_id):
            self.pool.submit(self.process_annotation, identifier, job_id)

        def process_annotation(self, identifier, job_id):
            try:
                with db() as connection:
                    connection.execute("BEGIN IMMEDIATE")
                    row = connection.execute("SELECT * FROM orders WHERE id=?", (identifier,)).fetchone()
                    if row is None:
                        return
                    order = json.loads(row["data_json"])
                    if order.get("annotation_job_id") != job_id or order.get("annotation_status") not in ("queued", "processing"):
                        return
                    revision = row["revision"]
                    order["annotation_status"] = "processing"
                    connection.execute("UPDATE orders SET data_json=? WHERE id=?", (json.dumps(order, ensure_ascii=False), identifier))
                    record = dict(connection.execute("SELECT * FROM submissions WHERE id=?", (row["submission_id"],)).fetchone())
                image = data_dir / "uploads" / record["image_path"]
                main = self.client(app.config["MAIN_MODEL"], app.config["MAIN_DEVICE"], record["description"])
                localized, log = localize_hazards(image.read_bytes(), main, order["hazards"])
                overview = render_annotations(image, localized, data_dir / "annotations")
                with db() as connection:
                    connection.execute("BEGIN IMMEDIATE")
                    latest = connection.execute("SELECT * FROM orders WHERE id=?", (identifier,)).fetchone()
                    current = json.loads(latest["data_json"])
                    if current.get("annotation_job_id") != job_id:
                        return
                    if latest["revision"] != revision:
                        current.update(annotation_status="failed", annotation_error="工单内容已变化，请重新生成标注")
                    else:
                        current.update(hazards=localized, annotated_image=overview, annotation_status=log["status"],
                                       annotation_error=log.get("error"), annotation_log=log)
                    connection.execute("UPDATE orders SET data_json=?,revision=revision+1,updated_at=? WHERE id=?",
                                       (json.dumps(current, ensure_ascii=False), now_iso(), identifier))
                    event(connection, identifier, "主 Agent 生成隐患红框标注" if overview else "隐患区域未能完成定位",
                          {"status": current["annotation_status"], "model_calls": log["model_calls"]},
                          actor=current.get("annotation_requested_by", "officer"))
            except Exception as error:
                logging.getLogger(__name__).exception("Order %s annotation failed", identifier)
                with db() as connection:
                    connection.execute("BEGIN IMMEDIATE")
                    row = connection.execute("SELECT * FROM orders WHERE id=?", (identifier,)).fetchone()
                    if row:
                        order = json.loads(row["data_json"])
                        if order.get("annotation_job_id") == job_id:
                            order.update(annotation_status="failed", annotation_error=str(error)[:1000])
                            connection.execute("UPDATE orders SET data_json=?,revision=revision+1,updated_at=? WHERE id=?",
                                               (json.dumps(order, ensure_ascii=False), now_iso(), identifier))
            finally:
                self.release_models()

    runner = JobRunner() if app.config["PROCESS_JOBS"] else None
    app.extensions["job_runner"] = runner
    if runner:
        with db() as connection:
            connection.execute("UPDATE submissions SET status='queued' WHERE status='processing'")
            pending = connection.execute("SELECT id FROM submissions WHERE status='queued' ORDER BY sequence").fetchall()
        for record in pending:
            runner.submit(record["id"])
        with db() as connection:
            annotation_jobs = []
            for row in connection.execute("SELECT id,data_json FROM orders").fetchall():
                order = json.loads(row["data_json"])
                if order.get("annotation_status") in ("queued", "processing") and order.get("annotation_job_id"):
                    order["annotation_status"] = "queued"
                    connection.execute("UPDATE orders SET data_json=? WHERE id=?", (json.dumps(order, ensure_ascii=False), row["id"]))
                    annotation_jobs.append((row["id"], order["annotation_job_id"]))
        for identifier, job_id in annotation_jobs:
            runner.submit_annotation(identifier, job_id)
        atexit.register(runner.pool.shutdown, wait=False, cancel_futures=True)

    def csrf_token():
        if "csrf" not in session:
            session["csrf"] = secrets.token_urlsafe(32)
        return session["csrf"]

    def officer_required(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if session.get("officer") != app.config["OFFICER_USERNAME"]:
                if request.path.startswith("/api/"):
                    abort(401, description="请先登录安全员工作台")
                return redirect(url_for("login_page"))
            return function(*args, **kwargs)
        return wrapped

    @app.before_request
    def check_csrf():
        if request.method in ("POST", "PATCH", "PUT", "DELETE"):
            token = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token", "")
            if not token or not secrets.compare_digest(str(token), str(session.get("csrf", ""))):
                abort(403, description="页面会话已更新，请刷新页面后重试")

    @app.after_request
    def security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; "
            "connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'"
        )
        if not request.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(HTTPException)
    def http_error(error):
        message = "图片和表单总大小不能超过 13 MB，单张图片请控制在 12 MB 内" if error.code == 413 else error.description
        if request.path.startswith("/api/"):
            return jsonify(error=message), error.code
        return render_template("error.html", message=message, code=error.code), error.code

    @app.errorhandler(ValueError)
    def validation_error(error):
        return jsonify(error=str(error)), 422

    @app.context_processor
    def template_context():
        return {"csrf_token": csrf_token, "job_labels": JOB_LABELS, "timezone_name": app.config["APP_TIMEZONE"],
                "time_label": lambda value: display_time(value, app.config["APP_TIMEZONE"])}

    def get_record(connection, identifier):
        row = connection.execute("SELECT * FROM submissions WHERE id=?", (identifier,)).fetchone()
        if row is None:
            abort(404, description="未找到该提交记录")
        return dict(row)

    def get_order(connection, identifier):
        row = connection.execute("SELECT * FROM orders WHERE id=?", (identifier,)).fetchone()
        if row is None:
            abort(404, description="未找到该工单")
        return dict(row)

    def public_number(record):
        return f"FB-{record['sequence']:06d}"

    def order_view(row):
        order = refresh_deadlines(json.loads(row["data_json"]))
        if order.get("annotated_image") or any(h.get("bounding_boxes") or h.get("annotated_image") for h in order["hazards"]):
            with db() as connection:
                record = get_record(connection, row["submission_id"])
            order["annotated_image"] = render_annotations(data_dir / "uploads" / record["image_path"], order["hazards"], data_dir / "annotations")
            if order.get("annotation_status") not in ("queued", "processing", "failed"):
                located = sum(bool(h.get("annotated_image")) for h in order["hazards"])
                order["annotation_status"] = "completed" if order["hazards"] and located == len(order["hazards"]) else "partial" if located else "unavailable"
        order.update(id=row["id"], revision=row["revision"], submission_id=row["submission_id"])
        order["overdue"] = bool(order["status"] != "已闭环" and order["due_at"] and parse_time(order["due_at"]) < parse_time(now_iso()))
        return order

    def record_view(record):
        result = json.loads(record["result_json"]) if record["result_json"] else {}
        record = {k: v for k, v in record.items() if k not in ("token_hash", "result_json")}
        record.update(number=public_number(record), result=result)
        return record

    def save_image(file):
        if not file or not file.filename:
            raise ValueError("请选择照片")
        suffix = Path(file.filename).suffix.casefold()
        if suffix not in (".jpg", ".jpeg", ".png", ".webp"):
            raise ValueError("支持 JPG、PNG、WebP 照片，请将 HEIC 照片转换后上传")
        content = file.read(12 * 1024 * 1024 + 1)
        if not content or len(content) > 12 * 1024 * 1024:
            raise ValueError("照片不能为空，且不能超过 12 MB")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(BytesIO(content)) as source:
                    if source.format not in ("JPEG", "PNG", "WEBP") or source.width * source.height > 40_000_000:
                        raise ValueError("照片格式无效或分辨率过大（最多 4000 万像素）")
                    source.load()
                    photo = ImageOps.exif_transpose(source)
                    photo.thumbnail((2400, 2400), Image.Resampling.LANCZOS)
                    if photo.mode in ("RGBA", "LA") or (photo.mode == "P" and "transparency" in photo.info):
                        rgba = photo.convert("RGBA")
                        photo = Image.new("RGB", rgba.size, "white")
                        photo.paste(rgba, mask=rgba.getchannel("A"))
                    else:
                        photo = photo.convert("RGB")
                    filename = f"{uuid.uuid4().hex}.jpg"
                    photo.save(data_dir / "uploads" / filename, format="JPEG", quality=93)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
            raise ValueError("无法读取这张照片，请使用有效的 JPG、PNG 或 WebP 文件") from error
        return filename

    @app.get("/")
    def public_page():
        return render_template("public.html", page="public")

    @app.post("/api/submissions")
    def submit_report():
        description = request.form.get("description", "").strip()
        if len(description) > 4000:
            raise ValueError("文字说明请控制在 4000 字以内")
        photo = request.files.get("photo")
        has_photo = photo is not None and bool(photo.filename)
        if not has_photo and not description:
            raise ValueError("请上传一张照片，或输入您想咨询的问题")
        with db() as connection:
            count = connection.execute("SELECT COUNT(*) FROM submissions WHERE status IN ('queued','processing')").fetchone()[0]
        if count >= 100:
            abort(503, description="当前等待处理的提交较多，请稍后再试")
        image_path = save_image(photo) if has_photo else None
        identifier, token, created = uuid.uuid4().hex, secrets.token_urlsafe(32), now_iso()
        try:
            with db() as connection:
                cursor = connection.execute(
                    "INSERT INTO submissions(id,kind,description,image_path,original_name,created_at,updated_at,status,token_hash) VALUES(?,?,?,?,?,?,?,?,?)",
                    (identifier, "image" if has_photo else "question", description, image_path,
                     Path(photo.filename).name[:200] if has_photo else None, created, created, "queued", hashlib.sha256(token.encode()).hexdigest()),
                )
                number = f"FB-{cursor.lastrowid:06d}"
        except Exception:
            if image_path:
                (data_dir / "uploads" / image_path).unlink(missing_ok=True)
            raise
        if runner:
            runner.submit(identifier)
        return jsonify(id=identifier, number=number, access_token=token, kind="image" if has_photo else "question",
                       status="queued", message=THANK_YOU if has_photo else "问题已收到，正在查询知识库"), 202

    @app.get("/api/submissions/<identifier>")
    def public_result(identifier):
        with db() as connection:
            record = get_record(connection, identifier)
        token = request.headers.get("X-Submission-Token", "")
        if not secrets.compare_digest(hashlib.sha256(token.encode()).hexdigest(), record["token_hash"]):
            abort(404, description="未找到该提交记录")
        result = json.loads(record["result_json"]) if record["result_json"] else {}
        answer = result.get("answer") if record["kind"] == "question" else None
        return jsonify(id=identifier, number=public_number(record), kind=record["kind"], status=record["status"],
                       answer=answer, message=THANK_YOU if record["kind"] == "image" else "",
                       error="服务暂时未能完成回答，您的问题已保存，请稍后重新咨询。" if record["status"] == "failed" else None)

    failed_logins, login_lock = {}, threading.Lock()

    @app.get("/officer/login")
    def login_page():
        if session.get("officer"):
            return redirect(url_for("dashboard"))
        return render_template("login.html", page="login")

    @app.post("/api/officer/login")
    def officer_login():
        body = request.get_json(silent=True) or {}
        ip = request.remote_addr or "unknown"
        with login_lock:
            attempts = [stamp for stamp in failed_logins.get(ip, []) if time.monotonic() - stamp < 600]
            failed_logins[ip] = attempts
            if len(attempts) >= 10:
                abort(429, description="登录尝试过于频繁，请在 10 分钟后重试")
        username, password = body.get("username", ""), body.get("password", "")
        valid_password = isinstance(password, str) and check_password_hash(app.config["OFFICER_PASSWORD_HASH"], password)
        if not valid_password or username != app.config["OFFICER_USERNAME"]:
            with login_lock:
                failed_logins[ip].append(time.monotonic())
            abort(401, description="用户名或密码不正确")
        with login_lock:
            failed_logins.pop(ip, None)
        session.clear()
        session["officer"] = username
        session.permanent = True
        return jsonify(ok=True, csrf_token=csrf_token())

    @app.post("/api/officer/logout")
    @officer_required
    def logout():
        session.clear()
        return jsonify(ok=True)

    def stats(connection):
        records = dict(connection.execute("SELECT status,COUNT(*) FROM submissions GROUP BY status").fetchall())
        orders = dict(connection.execute("SELECT status,COUNT(*) FROM orders GROUP BY status").fetchall())
        return {"total": sum(records.values()), "processing": records.get("queued", 0) + records.get("processing", 0),
                "pending": orders.get("待确认", 0), "active": orders.get("待整改", 0),
                "review": orders.get("待复核", 0), "closed": orders.get("已闭环", 0), "failed": records.get("failed", 0)}

    @app.get("/officer/orders")
    @app.get("/officer")
    @officer_required
    def dashboard():
        view = "orders" if request.path.endswith("/orders") else "records"
        query, kind, status = request.args.get("q", "").strip()[:200], request.args.get("kind", ""), request.args.get("status", "")
        try:
            page_number = max(1, int(request.args.get("page", "1")))
        except ValueError:
            page_number = 1
        where, values = [], []
        if view == "records":
            table = "submissions s LEFT JOIN orders o ON o.submission_id=s.id"
            if query:
                where.append("(s.description LIKE ? OR s.original_name LIKE ? OR o.data_json LIKE ? OR printf('FB-%06d',s.sequence) LIKE ?)")
                values.extend([f"%{query}%"] * 4)
            if kind in ("image", "question"):
                where.append("s.kind=?")
                values.append(kind)
            if status in JOB_LABELS:
                where.append("s.status=?")
                values.append(status)
            columns = "s.*,o.id AS order_id,o.status AS order_status"
            sort = "s.sequence DESC"
        else:
            table = "orders o JOIN submissions s ON s.id=o.submission_id"
            if query:
                where.append("(o.data_json LIKE ? OR s.description LIKE ?)")
                values.extend([f"%{query}%"] * 2)
            if status in ("待确认", "待整改", "待复核", "已闭环"):
                where.append("o.status=?")
                values.append(status)
            columns, sort = "o.*", "o.id DESC"
        condition = " WHERE " + " AND ".join(where) if where else ""
        with db() as connection:
            counts = stats(connection)
            total = connection.execute(f"SELECT COUNT(*) FROM {table}{condition}", values).fetchone()[0]
            pages = max(1, (total + 14) // 15)
            page_number = min(page_number, pages)
            rows = connection.execute(f"SELECT {columns} FROM {table}{condition} ORDER BY {sort} LIMIT 15 OFFSET ?",
                                      [*values, (page_number - 1) * 15]).fetchall()
        items = [record_view(dict(row)) if view == "records" else order_view(dict(row)) for row in rows]
        return render_template("dashboard.html", page="dashboard", view=view, items=items, stats=counts,
                               query=query, kind=kind, status=status, total=total, page_number=page_number, pages=pages)

    @app.get("/officer/records/<identifier>")
    @officer_required
    def record_detail(identifier):
        with db() as connection:
            record = record_view(get_record(connection, identifier))
            row = connection.execute("SELECT * FROM orders WHERE submission_id=?", (identifier,)).fetchone()
            counts = stats(connection)
        return render_template("detail.html", page="detail", view="records", record=record,
                               order=order_view(dict(row)) if row else None, stats=counts)

    @app.get("/api/officer/records/<identifier>")
    @officer_required
    def record_api(identifier):
        with db() as connection:
            record = record_view(get_record(connection, identifier))
            row = connection.execute("SELECT * FROM orders WHERE submission_id=?", (identifier,)).fetchone()
        return jsonify(record=record, order=order_view(dict(row)) if row else None)

    @app.get("/api/officer/records/<identifier>/image")
    @officer_required
    def report_image(identifier):
        with db() as connection:
            record = get_record(connection, identifier)
        if not record["image_path"]:
            abort(404)
        return send_file(data_dir / "uploads" / record["image_path"], mimetype="image/jpeg")

    def send_annotation(filename):
        if not isinstance(filename, str) or Path(filename).name != filename or not filename.endswith(".png"):
            abort(404, description="该隐患暂无红框标注图")
        path = data_dir / "annotations" / filename
        if not path.is_file():
            abort(404, description="标注图不存在，请重新生成")
        return send_file(path, mimetype="image/png")

    @app.get("/api/officer/records/<identifier>/annotated-image")
    @officer_required
    def annotated_report_image(identifier):
        with db() as connection:
            record = get_record(connection, identifier)
            row = connection.execute("SELECT * FROM orders WHERE submission_id=?", (identifier,)).fetchone()
        data = order_view(row) if row else (json.loads(record["result_json"] or "{}").get("prediction") or {})
        return send_annotation(data.get("annotated_image"))

    @app.get("/api/officer/orders/<int:identifier>/hazards/<int:hazard_index>/image")
    @officer_required
    def hazard_image(identifier, hazard_index):
        with db() as connection:
            row = get_order(connection, identifier)
        order = order_view(row)
        if hazard_index >= len(order["hazards"]):
            abort(404)
        filename = order["hazards"][hazard_index].get("annotated_image")
        if request.args.get("v") and request.args["v"] != filename:
            abort(404, description="隐患条目已更新，请刷新标注图")
        return send_annotation(filename)

    @app.get("/api/officer/catalog")
    @officer_required
    def catalog_api():
        catalog, sources, _ = load_knowledge(Path(app.config["DATASET"]))
        return jsonify(catalog=[{"code": code, "name": name, "remediation": RULES[code].remediation,
                                 "conditions": list(RULES[code].conditions)} for code, name in catalog.items()], sources=sources,
                       timezone=app.config["APP_TIMEZONE"])

    @app.get("/api/officer/health")
    @officer_required
    def model_health():
        try:
            info = Ollama(app.config["OLLAMA_URL"], app.config["MAIN_MODEL"], 3).request("/api/tags")
            models = {m["name"] for m in info.get("models", [])}
            available = all(m in models for m in (app.config["MAIN_MODEL"], app.config["AUDIT_MODEL"]))
            return jsonify(available=available, main_model=app.config["MAIN_MODEL"], audit_model=app.config["AUDIT_MODEL"],
                           main_device=app.config["MAIN_DEVICE"], audit_device=app.config["AUDIT_DEVICE"],
                           cpu_fallback=app.config["MODEL_CPU_FALLBACK"])
        except (OSError, RuntimeError, ValueError):
            return jsonify(available=False, main_model=app.config["MAIN_MODEL"], audit_model=app.config["AUDIT_MODEL"])

    @app.post("/api/officer/records/<identifier>/retry")
    @officer_required
    def retry_record(identifier):
        with db() as connection:
            connection.execute("BEGIN IMMEDIATE")
            record = get_record(connection, identifier)
            if record["status"] != "failed":
                abort(409, description="只有处理失败的记录可以重新分析")
            if connection.execute("SELECT 1 FROM orders WHERE submission_id=?", (identifier,)).fetchone():
                abort(409, description="该记录已有人工工单，请直接处理工单")
            connection.execute("UPDATE submissions SET status='queued',error=NULL,updated_at=? WHERE id=?", (now_iso(), identifier))
        if runner:
            runner.submit(identifier)
        return jsonify(ok=True)

    @app.post("/api/officer/records/<identifier>/order")
    @officer_required
    def manual_order(identifier):
        with db() as connection:
            connection.execute("BEGIN IMMEDIATE")
            record = get_record(connection, identifier)
            if record["kind"] != "image" or record["status"] not in ("completed", "failed"):
                abort(409, description="只能为已完成分析或分析失败的照片手动建单")
            if connection.execute("SELECT 1 FROM orders WHERE submission_id=?", (identifier,)).fetchone():
                abort(409, description="一张照片只能生成一张工单")
            identifier = create_order(connection, record, {"hazards": [], "requires_manual_review": True})
        return jsonify(id=identifier), 201

    def get_revision(body, row):
        if body.get("revision") != row["revision"]:
            abort(409, description="工单已在其他页面更新，请刷新后再操作")
        if json.loads(row["data_json"]).get("annotation_status") in ("queued", "processing"):
            abort(409, description="正在生成隐患红框，请等待标注完成后操作工单")

    def persist_order(connection, row, order, action):
        connection.execute("UPDATE orders SET data_json=?,status=?,revision=revision+1,updated_at=? WHERE id=?",
                           (json.dumps(order, ensure_ascii=False), order["status"], now_iso(), row["id"]))
        event(connection, row["id"], action, order, actor=session["officer"])
        return {**refresh_deadlines(order), "id": row["id"], "submission_id": row["submission_id"], "revision": row["revision"] + 1}

    @app.get("/api/officer/orders/<int:identifier>")
    @officer_required
    def order_api(identifier):
        with db() as connection:
            order = order_view(get_order(connection, identifier))
            events = [dict(row) for row in connection.execute("SELECT actor,action,created_at FROM events WHERE order_id=? ORDER BY id", (identifier,))]
        return jsonify(order=order, events=events)

    @app.patch("/api/officer/orders/<int:identifier>")
    @officer_required
    def update_order(identifier):
        body = request.get_json(silent=True) or {}
        catalog, sources, _ = load_knowledge(Path(app.config["DATASET"]))
        with db() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = get_order(connection, identifier)
            get_revision(body, row)
            order = edit_work_order(json.loads(row["data_json"]), body, catalog, sources)
            record = get_record(connection, row["submission_id"])
            order["annotated_image"] = render_annotations(data_dir / "uploads" / record["image_path"], order["hazards"], data_dir / "annotations")
            order = persist_order(connection, row, order, "编辑工单")
        return jsonify(order=order)

    @app.post("/api/officer/orders/<int:identifier>/annotate")
    @officer_required
    def annotate_order(identifier):
        body = request.get_json(silent=True) or {}
        with db() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = get_order(connection, identifier)
            get_revision(body, row)
            order = json.loads(row["data_json"])
            if not order["hazards"]:
                raise ValueError("请先填写并保存隐患内容，再生成红框标注")
            job_id = uuid.uuid4().hex
            order.update(annotation_status="queued", annotation_job_id=job_id, annotation_error=None,
                         annotation_requested_by=session["officer"])
            order = persist_order(connection, row, order, "请求主 Agent 标注隐患区域")
        if runner:
            runner.submit_annotation(identifier, job_id)
        return jsonify(order=order), 202

    @app.post("/api/officer/orders/<int:identifier>/confirm")
    @officer_required
    def confirm_order(identifier):
        body = request.get_json(silent=True) or {}
        with db() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = get_order(connection, identifier)
            get_revision(body, row)
            order = issue_work_order(json.loads(row["data_json"]), manually_verified=body.get("manually_verified") is True,
                                     confirmed_by=session["officer"])
            order = persist_order(connection, row, order, "安全员确认并下发")
        return jsonify(order=order)

    @app.post("/api/officer/orders/<int:identifier>/complete")
    @officer_required
    def complete_order(identifier):
        note = request.form.get("note", "").strip()
        if not note or len(note) > 2000:
            raise ValueError("请填写 1 至 2000 字的整改记录")
        after_photo = save_image(request.files.get("photo"))
        try:
            with db() as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = get_order(connection, identifier)
                get_revision({"revision": request.form.get("revision", type=int)}, row)
                order = json.loads(row["data_json"])
                if order["status"] != "待整改":
                    abort(409, description="只有待整改工单可以提交复核")
                order.update(status="待复核", completion_note=note, after_photo=after_photo, completed_at=now_iso())
                order = persist_order(connection, row, order, "提交整改记录及照片，等待复核")
        except Exception:
            (data_dir / "uploads" / after_photo).unlink(missing_ok=True)
            raise
        return jsonify(order=order)

    @app.post("/api/officer/orders/<int:identifier>/review")
    @officer_required
    def review_order(identifier):
        body = request.get_json(silent=True) or {}
        note = body.get("note", "")
        if not isinstance(note, str) or not note.strip() or len(note) > 2000:
            raise ValueError("请填写复核结果（1 至 2000 字）")
        if body.get("decision") not in ("pass", "return"):
            raise ValueError("复核结论无效")
        with db() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = get_order(connection, identifier)
            get_revision(body, row)
            order = json.loads(row["data_json"])
            if order["status"] != "待复核":
                abort(409, description="只有待复核工单可以执行复核")
            order.update(status="已闭环" if body["decision"] == "pass" else "待整改", review_note=note.strip(), reviewed_at=now_iso())
            # Returning does not reset the original remediation clocks.
            order = persist_order(connection, row, order, "复核通过，工单闭环" if body["decision"] == "pass" else "复核未通过，退回整改")
        return jsonify(order=order)

    @app.get("/api/officer/orders/<int:identifier>/after-image")
    @officer_required
    def after_image(identifier):
        with db() as connection:
            order = json.loads(get_order(connection, identifier)["data_json"])
        if not order.get("after_photo"):
            abort(404)
        return send_file(data_dir / "uploads" / order["after_photo"], mimetype="image/jpeg")

    @app.get("/api/officer/orders/<int:identifier>/word")
    @officer_required
    def download_word(identifier):
        with db() as connection:
            row = get_order(connection, identifier)
            order = order_view(row)
            record = get_record(connection, row["submission_id"])
        return send_file(export_word(order, data_dir / "uploads" / record["image_path"], app.config["APP_TIMEZONE"],
                                     submission=record),
                         as_attachment=True, download_name=f"整改工单_{order['number']}.docx",
                         mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document")

    @app.get("/officer/orders/<int:identifier>/print")
    @officer_required
    def print_order(identifier):
        with db() as connection:
            order = order_view(get_order(connection, identifier))
            record = get_record(connection, order["submission_id"])
        return render_template("print.html", page="print", order=order, record=record)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="局域网手机访问时使用 0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    app = create_app()
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
