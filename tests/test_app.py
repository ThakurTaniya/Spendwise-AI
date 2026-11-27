import io
import json

import pytest

from conftest import FakeLLM, GUIDE_PAGES, make_pdf

PROFILE_OK = {"age": 21, "gender": "Female", "year_in_school": "Senior", "major": "Economics",
              "monthly_income": 1200, "financial_aid": 400, "preferred_payment_method": "Cash"}
PAGES = ["/", "/dashboard", "/prediction", "/analytics", "/assistant", "/budget", "/model-performance", "/about"]


def post(client, url, body):
    return client.post(url, json=body)


def upload(client, name="guide.pdf", data=None):
    data = data if data is not None else make_pdf(GUIDE_PAGES)
    return client.post("/upload-document", data={"files": (io.BytesIO(data), name)}, content_type="multipart/form-data")


@pytest.mark.parametrize("url", PAGES)
def test_pages_load(make_app, url):
    r = make_app().test_client().get(url)
    assert r.status_code == 200 and b"SpendWise" in r.data


def test_unknown_page_is_404(make_app):
    assert make_app().test_client().get("/nope").status_code == 404


def test_health(make_app):
    d = make_app().test_client().get("/health").get_json()
    assert d["dataset_loaded"] and d["models_loaded"] and d["gemini_key_configured"] is False


def test_dashboard_values_come_from_dataset(make_app):
    d = make_app().test_client().get("/api/dashboard").get_json()
    assert d["stats"]["total_students"] == 1000
    assert d["stats"]["avg_total_expenses"] == pytest.approx(6315.48, abs=0.01)
    assert d["stats"]["highest_expenses"] == 8266 and d["stats"]["lowest_expenses"] == 4453
    assert len(d["categories"]) == 10 and sum(c["share_pct"] for c in d["categories"]) == pytest.approx(100, abs=0.1)


def test_dashboard_filters(make_app):
    c = make_app().test_client()
    d = c.get("/api/dashboard?major=Biology&gender=Male").get_json()
    assert 0 < d["n"] < 1000 and d["filters"] == {"major": "Biology", "gender": "Male"}
    assert c.get("/api/dashboard?major=Nonsense").status_code == 400


def test_analytics_group_by(make_app):
    c = make_app().test_client()
    d = c.get("/api/analytics?group_by=year_in_school").get_json()
    assert {g["group"] for g in d["groups"]} == {"Freshman", "Sophomore", "Junior", "Senior"}
    assert c.get("/api/analytics?group_by=evil").status_code == 400


def test_predict_ok_and_remembered(make_app):
    c = make_app().test_client()
    r = post(c, "/predict", PROFILE_OK)
    assert r.status_code == 200 and isinstance(r.get_json()["prediction"], float)
    assert b"Linear Regression" in c.get("/assistant").data  # last prediction shows on assistant page


@pytest.mark.parametrize("bad", [{"age": "x"}, {"gender": "??"}, {"monthly_income": -5}])
def test_predict_invalid(make_app, bad):
    r = post(make_app().test_client(), "/predict", {**PROFILE_OK, **bad})
    assert r.status_code == 400 and r.get_json()["details"]


def test_predict_requires_json(make_app):
    assert make_app().test_client().post("/predict", data="nope").status_code == 400


def test_budget_generate_and_export(make_app):
    llm = FakeLLM("Your budget fits comfortably.")
    c = make_app(llm=llm).test_client()
    body = {"monthly_income": 15000, "savings_target": 2000, "expected_expenses": 16000}
    r = post(c, "/budget/generate", body).get_json()
    assert r["plan"]["status"] == "needs_reduction" and r["plan"]["total_budget"] == 13000
    assert sum(x["suggested_budget"] for x in r["plan"]["rows"]) == 13000
    assert r["narrative"] == "Your budget fits comfortably."
    assert "13,000" in llm.last_text  # the numbers handed to Gemini are the computed ones
    html = post(c, "/budget/export", {**body, "narrative": "<script>x</script>", "format": "html"})
    assert html.status_code == 200 and b"attachment" in html.headers["Content-Disposition"].encode()
    assert b"<script>x</script>" not in html.data  # narrative is escaped
    csv = post(c, "/budget/export", {**body, "format": "csv"})
    assert csv.mimetype == "text/csv" and b"Housing" in csv.data


def test_budget_still_works_without_gemini(make_app):
    r = post(make_app().test_client(), "/budget/generate", {"monthly_income": 15000, "savings_target": 2000})
    d = r.get_json()
    assert r.status_code == 200 and d["narrative"] is None and "GOOGLE_API_KEY" in d["narrative_error"]


@pytest.mark.parametrize("body", [{"monthly_income": 0, "savings_target": 1}, {"monthly_income": 1000, "savings_target": 2000},
                                  {"monthly_income": "abc", "savings_target": 1}, {"monthly_income": 1000, "savings_target": 10, "prioritize": ["food"], "reduce": ["food"]}])
def test_budget_invalid(make_app, body):
    assert post(make_app().test_client(), "/budget/generate", body).status_code == 400


def test_chat_without_api_key_is_clear_error(make_app):
    r = post(make_app().test_client(), "/rag-chat", {"message": "hi"})
    assert r.status_code == 503 and "GOOGLE_API_KEY" in r.get_json()["error"]


def test_chat_validation(make_app):
    c = make_app(llm=FakeLLM()).test_client()
    assert post(c, "/rag-chat", {"message": "   "}).status_code == 400
    assert post(c, "/rag-chat", {"message": "x" * 2001}).status_code == 400
    assert post(c, "/rag-chat", {"message": "hi", "profile": {"monthly_income": "lots"}}).status_code == 400


def test_full_rag_flow_with_sources(make_app):
    llm = FakeLLM("Keep three months of expenses in an emergency fund [1].")
    c = make_app(llm=llm).test_client()
    up = upload(c)
    assert up.status_code == 200 and up.get_json()["results"][0]["ok"]
    r = post(c, "/rag-chat", {"message": "How big should my emergency fund savings account be?", "use_documents": True}).get_json()
    assert r["documents_searched"] and r["grounded"]
    top = r["sources"][0]
    assert top["doc_name"] == "guide.pdf" and top["page"] == 2 and top["cited"] is True
    assert "Emergency fund basics" in llm.last_text  # retrieved text really reached the prompt
    assert "[1] (document: guide.pdf, page 2)" in llm.last_text


def test_no_relevant_chunks_is_reported_honestly(make_app):
    llm = FakeLLM("Your documents do not cover that.")
    c = make_app(llm=llm).test_client()
    upload(c)
    r = post(c, "/rag-chat", {"message": "quantum chromodynamics lattice gauge theory"}).get_json()
    assert r["documents_searched"] and r["grounded"] is False and r["sources"] == []
    assert "NO sufficiently relevant excerpts" in llm.last_text


def test_documents_toggle_off_and_no_docs(make_app):
    llm = FakeLLM("ok")
    c = make_app(llm=llm).test_client()
    r = post(c, "/rag-chat", {"message": "How do I budget?"}).get_json()
    assert r["documents_searched"] is False and "not searched" in llm.last_text
    upload(c)
    r = post(c, "/rag-chat", {"message": "emergency fund savings", "use_documents": False}).get_json()
    assert r["documents_searched"] is False and r["sources"] == []


def test_student_context_reaches_the_prompt(make_app):
    llm = FakeLLM("Here is a plan.")
    c = make_app(llm=llm).test_client()
    post(c, "/predict", PROFILE_OK)
    prof = {"monthly_income": 15000, "predicted_expenses": 12000, "savings_goal": 2000}
    post(c, "/rag-chat", {"message": "How can I save 2000?", "profile": prof})
    t = llm.last_text
    assert "PREDICTED expenses" in t and "₹12,000" in t and "Predicted surplus" in t and "₹3,000" in t
    assert "Savings goal per month: ₹2,000" in t and "Budget plan (computed by the app)" in t
    assert "Dataset average monthly income" in t and "Do not compare raw dataset amounts" in t


def test_follow_up_uses_history_and_clear(make_app):
    llm = FakeLLM("First answer")
    c = make_app(llm=llm).test_client()
    post(c, "/rag-chat", {"message": "What is a budget?"})
    llm.reply = "Second answer"
    post(c, "/rag-chat", {"message": "And why does it matter?"})
    assert "What is a budget?" in llm.last_text and "First answer" in llm.last_text
    hist = c.get("/chat-history").get_json()["messages"]
    assert [m["role"] for m in hist] == ["user", "assistant", "user", "assistant"]
    assert post(c, "/clear-chat", {}).get_json()["ok"]
    assert c.get("/chat-history").get_json()["messages"] == []


def test_chat_history_is_per_session(make_app):
    app = make_app(llm=FakeLLM("hi"))
    a, b = app.test_client(), app.test_client()
    post(a, "/rag-chat", {"message": "private question"})
    assert b.get("/chat-history").get_json()["messages"] == []


@pytest.mark.parametrize("err,status,word", [
    (RuntimeError("429 RESOURCE_EXHAUSTED quota"), 429, "rate limit"),
    (RuntimeError("API key not valid"), 503, "API key"),
    (RuntimeError("404 model not found"), 503, "check_gemini"),
    (RuntimeError("connection timeout"), 503, "internet"),
])
def test_gemini_errors_become_friendly_messages(make_app, err, status, word):
    r = post(make_app(llm=FakeLLM(error=err)).test_client(), "/rag-chat", {"message": "hello"})
    assert r.status_code == status and word.lower() in r.get_json()["error"].lower()


def test_upload_rejections(make_app):
    c = make_app().test_client()
    assert c.post("/upload-document", data={}, content_type="multipart/form-data").status_code == 400
    r = upload(c, "notes.txt", b"hello world")
    assert r.status_code == 400 and "not a PDF" in r.get_json()["results"][0]["error"]
    r = upload(c, "scan.pdf", make_pdf(["", ""]))
    assert r.status_code == 400 and "OCR" in r.get_json()["results"][0]["error"]
    assert c.get("/documents").get_json()["documents"] == []  # failed uploads leave no record


def test_upload_multiple_and_delete(make_app, tmp_path):
    c = make_app().test_client()
    data = {"files": [(io.BytesIO(make_pdf(GUIDE_PAGES)), "one.pdf"), (io.BytesIO(make_pdf(GUIDE_PAGES)), "two.pdf")]}
    r = c.post("/upload-document", data=data, content_type="multipart/form-data")
    docs = r.get_json()["documents"]
    assert len(docs) == 2 and all(d["status"] == "ready" for d in docs)
    d = c.delete(f"/documents/{docs[0]['id']}")
    assert d.status_code == 200 and len(d.get_json()["documents"]) == 1
    assert c.delete("/documents/" + "0" * 32).status_code == 404
    assert c.delete("/documents/..%2F..%2Fetc").status_code in (400, 404)


def test_cross_origin_post_blocked(make_app):
    r = make_app().test_client().post("/clear-chat", json={}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403


def test_dashboard_ai_summary(make_app):
    llm = FakeLLM("Students spend most on tuition.")
    r = post(make_app(llm=llm).test_client(), "/api/summary", {"major": "Biology"})
    assert r.get_json()["summary"] == "Students spend most on tuition."
    assert "Students in view:" in llm.last_text
