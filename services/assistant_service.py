"""Orchestrates the context-aware assistant: dataset facts + student profile + ML prediction + RAG."""
from __future__ import annotations

import re

from services.constants import DATASET_NOTE
from services.errors import GeminiError, ValidationError
from services.utils import format_money, to_number

PROFILE_FIELDS = {
    "monthly_income": "Monthly income",
    "actual_expenses": "Actual monthly expenses",
    "predicted_expenses": "Predicted expenses",
    "savings_goal": "Savings goal",
}


class AssistantService:
    def __init__(self, config, analytics, ml, budget, rag, gemini, db):
        self.cfg, self.analytics, self.ml = config, analytics, ml
        self.budget, self.rag, self.gemini, self.db = budget, rag, gemini, db

    # ---------- profile ----------
    def parse_profile(self, raw) -> dict:
        raw = raw if isinstance(raw, dict) else {}
        profile = {}
        for key, label in PROFILE_FIELDS.items():
            val = to_number(raw.get(key), label, minimum=0, maximum=10_000_000, required=False)
            if val is not None:
                profile[key] = val
        return profile

    def _profile_lines(self, p: dict, last_prediction: dict | None) -> list[str]:
        fm = lambda v: format_money(v, self.cfg.CURRENCY_SYMBOL)  # noqa: E731
        if not p:
            return ["No student profile numbers were entered."]
        lines = []
        inc, act, pred, goal = (p.get(k) for k in ("monthly_income", "actual_expenses", "predicted_expenses", "savings_goal"))
        if inc is not None:
            lines.append(f"Monthly income (entered by student): {fm(inc)}")
        if act is not None:
            lines.append(f"ACTUAL monthly expenses (entered by student): {fm(act)}")
            if inc is not None:
                lines.append(f"Actual surplus (income - actual expenses): {fm(inc - act)}")
        if pred is not None:
            note = ""
            if last_prediction and abs(last_prediction.get("amount", -1) - pred) < 0.5:
                note = (f" - from the {last_prediction['model']} model; reliability: {last_prediction['reliability']}"
                        " (a low-reliability estimate is only a rough reference)")
            lines.append(f"PREDICTED expenses (ML estimate, not a measured value){note}: {fm(pred)}")
            if inc is not None:
                lines.append(f"Predicted surplus (income - predicted expenses): {fm(inc - pred)}")
        if goal is not None:
            lines.append(f"Savings goal per month: {fm(goal)}")
            base = act if act is not None else pred
            if inc is not None and base is not None:
                needed = goal - (inc - base)
                basis = "actual" if act is not None else "predicted"
                lines.append(f"Reduction needed to reach the goal (based on {basis} expenses): {fm(max(0, needed))}"
                             + (" (already on track)" if needed <= 0 else ""))
                try:
                    plan = self.budget.generate(inc, goal, base)
                    lines += self.budget.summary_lines(plan)
                except ValidationError as exc:
                    lines.append(f"Budget plan not computed: {exc.message}")
        return lines

    # ---------- context ----------
    def build_context(self, profile: dict, last_prediction: dict | None, chunks: list[dict], docs_searched: bool) -> str:
        fm = lambda v: format_money(v, self.cfg.CURRENCY_SYMBOL)  # noqa: E731
        ref = self.analytics.reference_numbers()
        shares = ", ".join(f"{k.replace('_', ' ')} {v * 100:.1f}%" for k, v in
                           sorted(ref["shares_excluding_tuition"].items(), key=lambda t: t[1], reverse=True))
        parts = ["== STUDENT PROFILE ==", *self._profile_lines(profile, last_prediction), "",
                 f"== DATASET REFERENCE ({ref['students']} students; currency/period not specified) ==",
                 f"Dataset average monthly income: {ref['avg_monthly_income']:,.0f}; average financial aid: {ref['avg_financial_aid']:,.0f}; "
                 f"average total expenses incl. tuition: {ref['avg_total_expenses']:,.0f}; excluding tuition: {ref['avg_non_tuition_expenses']:,.0f}.",
                 f"Share of non-tuition spending by category: {shares}.",
                 f"Note: {DATASET_NOTE} Do not compare raw dataset amounts with the student's own figures; use the percentage shares.",
                 "", "== DOCUMENT EXCERPTS =="]
        if not docs_searched:
            parts.append("Documents were not searched for this message (none uploaded or the option is off).")
        elif not chunks:
            parts.append("Documents were searched but NO sufficiently relevant excerpts were found. "
                         "Tell the student their documents did not contain a relevant answer.")
        else:
            for i, c in enumerate(chunks, 1):
                parts.append(f"[{i}] (document: {c['doc_name']}, page {c['page']})\n{c['text']}")
        return "\n".join(parts)

    # ---------- chat ----------
    def chat(self, session_id: str, message: str, profile_raw=None, use_documents: bool = True,
             last_prediction: dict | None = None) -> dict:
        message = (message or "").strip() if isinstance(message, str) else ""
        if not message:
            raise ValidationError("Please type a message.")
        if len(message) > self.cfg.MAX_MESSAGE_CHARS:
            raise ValidationError(f"Messages are limited to {self.cfg.MAX_MESSAGE_CHARS} characters.")
        if not self.gemini.configured:
            self.gemini._get_llm()  # raises the helpful "set GOOGLE_API_KEY" error
        profile = self.parse_profile(profile_raw)
        history = self.db.history(session_id, self.cfg.HISTORY_TURNS)

        chunks, searched = [], bool(use_documents) and self.rag.has_documents()
        if searched:
            query = self.gemini.condense(history, message)
            chunks = self.rag.retrieve(query)

        context = self.build_context(profile, last_prediction, chunks, searched)
        answer = self.gemini.answer(context, history, message)

        cited = {int(n) for n in re.findall(r"\[(\d{1,2})\]", answer) if 1 <= int(n) <= len(chunks)}
        sources = [{"n": i, "doc_name": c["doc_name"], "page": c["page"], "chunk_id": c["chunk_id"],
                    "similarity": c["similarity"], "snippet": c["text"][:240] + ("…" if len(c["text"]) > 240 else ""),
                    "cited": i in cited} for i, c in enumerate(chunks, 1)]
        self.db.add_message(session_id, "user", message)
        self.db.add_message(session_id, "assistant", answer, sources)
        return {"answer": answer, "sources": sources, "documents_searched": searched,
                "grounded": bool(chunks), "profile_used": profile}

    def clear(self, session_id: str):
        self.db.clear_history(session_id)

    # ---------- summaries / narratives ----------
    def dashboard_summary(self, filters: dict | None = None) -> str:
        d = self.analytics.dashboard(filters)
        if d.get("empty"):
            raise ValidationError("No students match these filters.")
        s = d["stats"]
        facts = [f"Students in view: {d['n']}", f"Average monthly income: {s['avg_monthly_income']:,.0f}",
                 f"Average total expenses: {s['avg_total_expenses']:,.0f} (excluding tuition {s['avg_non_tuition_expenses']:,.0f})",
                 "Category shares of total spending: " + ", ".join(f"{c['label']} {c['share_pct']}%" for c in d["categories"]),
                 "Insights computed from the data:", *[f"- {i}" for i in d["insights"]], f"Caveat: {d['note']}"]
        return self.gemini.explain(
            "Write a short, friendly summary (4-6 sentences) of what these student spending statistics show, then "
            "two practical takeaways for students. Mention one caveat about the data. Use only the facts given.", "\n".join(facts))

    def budget_narrative(self, plan: dict) -> str:
        facts = "\n".join(self.budget.summary_lines(plan) + ["Recommendations: " + " ".join(plan["recommendations"])]
                          + ["Notes: " + " ".join(plan["notes"])])
        return self.gemini.explain(
            "Explain this budget to the student in plain language (about 120-180 words): why the amounts look this way, "
            "where the biggest changes are, and 2-3 habits to stay on track. Quote the amounts exactly as given; do not "
            "change or recompute any number.", facts)
