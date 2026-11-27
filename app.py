"""SpendWise AI - Flask application (single integrated backend).

Run:  python app.py      then open  http://127.0.0.1:5000
"""
from __future__ import annotations

import csv
import io
import re
import uuid
from urllib.parse import urlparse

from flask import Flask, Response, jsonify, render_template, request, session

from config import Config
from services.analytics_service import AnalyticsService
from services.assistant_service import AssistantService
from services.budget_service import BudgetService
from services.constants import CATEGORY_LABELS, FILTER_COLUMNS, NON_TUITION_CATEGORIES
from services.db import Database
from services.document_service import save_pdf, validate_upload
from services.errors import DocumentError, GeminiError, ServiceError, ValidationError
from services.gemini_service import GeminiService
from services.ml_service import MLService
from services.rag_service import RagService
from services.utils import format_money

DOC_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def create_app(overrides: dict | None = None, *, llm=None, embeddings=None) -> Flask:
    """App factory. `overrides`, `llm` and `embeddings` exist so tests can run offline."""
    cfg = type("RuntimeConfig", (Config,), dict(overrides or {}))
    app = Flask(__name__)
    app.config.from_object(cfg)
    for d in (cfg.UPLOAD_DIR, cfg.CHROMA_DIR, cfg.MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    db = Database(cfg.DB_PATH)
    analytics = AnalyticsService(cfg.DATA_PATH, cfg.CURRENCY_SYMBOL)
    ml = MLService(cfg.MODELS_DIR, cfg.CURRENCY_SYMBOL)
    budget = BudgetService(analytics, cfg.CURRENCY_SYMBOL)
    gemini = GeminiService(cfg, llm=llm)
    rag = RagService(cfg, db, embeddings=embeddings)
    assistant = AssistantService(cfg, analytics, ml, budget, rag, gemini, db)
    app.extensions["spendwise"] = {"db": db, "analytics": analytics, "ml": ml, "budget": budget,
                                   "gemini": gemini, "rag": rag, "assistant": assistant, "cfg": cfg}

    # ------------------------------------------------------------------ helpers
    def sid() -> str:
        if "sid" not in session:
            session["sid"] = uuid.uuid4().hex
        return session["sid"]

    def filters_from_args() -> dict:
        return {c: request.args.get(c) for c in FILTER_COLUMNS if request.args.get(c)}

    def json_body() -> dict:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ValidationError("Send a JSON object in the request body.")
        return data

    @app.context_processor
    def inject_globals():
        return {"currency": cfg.CURRENCY_SYMBOL, "gemini_ready": gemini.configured,
                "app_name": "SpendWise AI"}

    @app.before_request
    def same_origin_guard():
        """Basic CSRF defence: reject cross-site browser POST/DELETE requests."""
        if request.method in ("POST", "DELETE", "PUT", "PATCH"):
            origin = request.headers.get("Origin")
            if origin and urlparse(origin).netloc != request.host:
                return jsonify(error="Cross-origin request blocked."), 403

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        return resp

    # ------------------------------------------------------------------ errors
    def wants_json() -> bool:
        return request.path.startswith("/api/") or request.method != "GET" or request.is_json \
            or request.path in ("/documents", "/chat-history", "/health")

    @app.errorhandler(ServiceError)
    def handle_service_error(exc: ServiceError):
        if wants_json():
            return jsonify(error=exc.message, details=exc.details), exc.status_code
        return render_template("setup_error.html", message=exc.message, active=""), exc.status_code

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error=f"Upload too large. Each PDF may be up to {cfg.MAX_UPLOAD_MB} MB."), 413

    @app.errorhandler(404)
    def not_found(_):
        if wants_json():
            return jsonify(error="Not found."), 404
        return render_template("setup_error.html", message="That page does not exist.", active=""), 404

    @app.errorhandler(Exception)
    def unexpected(exc):
        app.logger.exception("Unhandled error")
        if wants_json():
            return jsonify(error="Something went wrong on the server. Check the terminal for details."), 500
        return render_template("setup_error.html", message="Something went wrong on the server.", active=""), 500

    # ------------------------------------------------------------------ pages
    @app.get("/")
    def index():
        return render_template("index.html", active="home")

    @app.get("/dashboard")
    def dashboard():
        return render_template("dashboard.html", active="dashboard", filters=analytics.filter_options())

    @app.get("/prediction")
    def prediction():
        perf = ml.performance()
        return render_template("prediction.html", active="prediction", options=ml.form_options(), perf=perf,
                               r2_map={m["model"]: m["R2"] for m in perf["metrics"]})

    @app.get("/analytics")
    def analytics_page():
        return render_template("analytics.html", active="analytics", filters=analytics.filter_options())

    @app.get("/assistant")
    def assistant_page():
        return render_template("assistant.html", active="assistant", last_prediction=session.get("last_prediction"),
                               docs=db.list_documents(), max_mb=cfg.MAX_UPLOAD_MB)

    @app.get("/budget")
    def budget_page():
        cats = [{"key": c, "label": CATEGORY_LABELS[c]} for c in NON_TUITION_CATEGORIES]
        return render_template("budget.html", active="budget", cats=cats,
                               last_prediction=session.get("last_prediction"))

    @app.get("/model-performance")
    def model_performance():
        return render_template("model_performance.html", active="performance", perf=ml.performance())

    @app.get("/about")
    def about():
        return render_template("about.html", active="about", cfg=cfg)

    # ------------------------------------------------------------------ JSON APIs
    @app.get("/api/dashboard")
    def api_dashboard():
        return jsonify(analytics.dashboard(filters_from_args()))

    @app.get("/api/analytics")
    def api_analytics():
        return jsonify(analytics.analytics(filters_from_args(), request.args.get("group_by", "major")))

    @app.post("/api/summary")
    def api_summary():
        body = request.get_json(silent=True) or {}
        filters = {c: body.get(c) for c in FILTER_COLUMNS if body.get(c)}
        return jsonify(summary=assistant.dashboard_summary(filters))

    @app.post("/predict")
    def predict():
        result = ml.predict(json_body())
        session["last_prediction"] = {"amount": result["prediction"], "model": result["model"],
                                      "reliability": result["reliability"]}
        return jsonify(result)

    # ---- documents / RAG
    @app.post("/upload-document")
    def upload_document():
        files = [f for f in request.files.getlist("files") if f and f.filename]
        if not files:
            raise DocumentError("Choose at least one PDF file to upload.")
        max_bytes = cfg.MAX_UPLOAD_MB * 1024 * 1024
        results = []
        for f in files:
            name = f.filename
            try:
                display, data = validate_upload(f, max_bytes)
                doc_id, path = save_pdf(data, cfg.UPLOAD_DIR)
                db.add_document(doc_id, display, path.name, len(data), None)
                try:
                    info = rag.ingest_pdf(doc_id, display, path)
                except ServiceError:
                    rag.delete_document(doc_id, cfg.UPLOAD_DIR)  # remove file + record of the failed upload
                    raise
                results.append({"filename": display, "ok": True, "doc_id": doc_id, **info})
            except ServiceError as exc:
                results.append({"filename": name, "ok": False, "error": exc.message})
        ok = any(r["ok"] for r in results)
        return jsonify(results=results, documents=db.list_documents()), (200 if ok else 400)

    @app.get("/documents")
    def documents():
        return jsonify(documents=db.list_documents())

    @app.delete("/documents/<doc_id>")
    def delete_document(doc_id):
        if not DOC_ID_RE.match(doc_id):
            raise ValidationError("Invalid document id.")
        if not rag.delete_document(doc_id, cfg.UPLOAD_DIR):
            return jsonify(error="Document not found."), 404
        return jsonify(ok=True, documents=db.list_documents())

    @app.post("/rag-chat")
    def rag_chat():
        body = json_body()
        result = assistant.chat(sid(), body.get("message"), body.get("profile"),
                                bool(body.get("use_documents", True)), session.get("last_prediction"))
        return jsonify(result)

    @app.get("/chat-history")
    def chat_history():
        return jsonify(messages=db.messages(sid()))

    @app.post("/clear-chat")
    def clear_chat():
        assistant.clear(sid())
        return jsonify(ok=True)

    # ---- budget
    def _plan_from(body: dict) -> dict:
        return budget.generate(
            body.get("monthly_income"), body.get("savings_target"), body.get("expected_expenses"),
            body.get("include_tuition", False), body.get("prioritize"), body.get("reduce"))

    @app.post("/budget/generate")
    def budget_generate():
        body = json_body()
        plan = _plan_from(body)
        narrative, narrative_error = None, None
        if body.get("explain", True):
            try:
                narrative = assistant.budget_narrative(plan)
            except GeminiError as exc:
                narrative_error = exc.message
        return jsonify(plan=plan, narrative=narrative, narrative_error=narrative_error)

    @app.post("/budget/export")
    def budget_export():
        body = json_body()
        plan = _plan_from(body)  # recomputed server-side; never trust client-sent numbers
        narrative = str(body.get("narrative") or "")[:4000]
        if body.get("format") == "csv":
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["Category", "Group", "Estimated current", "Suggested budget", "Change"])
            for r in plan["rows"]:
                w.writerow([r["label"], r["group"], r["estimated_current"], r["suggested_budget"], r["change"]])
            w.writerow(["TOTAL", "", plan["expected_total"], plan["total_budget"], ""])
            return Response(buf.getvalue(), mimetype="text/csv",
                            headers={"Content-Disposition": "attachment; filename=spendwise_budget.csv"})
        html = render_template("budget_report.html", plan=plan, narrative=narrative,
                               fm=lambda v: format_money(v, cfg.CURRENCY_SYMBOL))
        return Response(html, mimetype="text/html",
                        headers={"Content-Disposition": "attachment; filename=spendwise_budget_report.html"})

    # ---- health
    @app.get("/health")
    def health():
        return jsonify(dataset_loaded=analytics.ready, models_loaded=ml.ready, gemini_key_configured=gemini.configured,
                       documents=len(db.list_documents(only_ready=True)), chat_model=cfg.GEMINI_CHAT_MODEL,
                       embedding_model=cfg.GEMINI_EMBEDDING_MODEL)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
