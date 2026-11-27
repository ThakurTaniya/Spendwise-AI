"""Gemini (via LangChain) for chat answers, question rewriting and explanations."""
from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from services.errors import GeminiError

SYSTEM_PROMPT = """You are SpendWise AI Assistant, a friendly financial-literacy coach for college students.
Scope: budgeting, saving, expense management, spending habits, debt awareness, basic investing education and financial planning.
If a question is far outside that scope, politely steer back to personal finance.

Rules you must follow:
1. Use ONLY the numbers given in the CONTEXT block. Never invent statistics, prices, interest rates or percentages.
   If a number you need is not in the context, say it is not available and ask the student for it.
2. Do not do your own arithmetic on figures when the context already provides the computed result; quote the computed result.
3. Keep these clearly separate and always label them: ACTUAL expenses (entered by the student), PREDICTED expenses
   (from a machine-learning model, an estimate with stated reliability), DATASET averages/shares (other students; units unknown)
   and SUGGESTED budget (computed by the app).
4. Document excerpts are numbered [1], [2], ... Cite a number only when that excerpt really supports the statement.
   If no excerpts are provided, or they do not answer the question, say so and do not claim a document supports your answer.
   Never invent document names or page numbers.
5. Be practical and concise: short paragraphs or a short list, specific actions, an encouraging tone.
6. You give educational guidance, not professional financial, tax or legal advice. Mention this briefly only when giving
   investment or debt guidance.
"""

CONDENSE_PROMPT = """Rewrite the student's latest message as ONE standalone search query, using the conversation to resolve
pronouns and follow-ups. Output only the query, no quotes, no explanation."""


def text_of(message) -> str:
    """Extract plain text from a LangChain message (handles block-style content)."""
    try:
        txt = message.text
        if isinstance(txt, str):
            return txt.strip()
    except Exception:
        pass
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content).strip()
    return str(content).strip()


def map_gemini_error(exc: Exception) -> GeminiError:
    s = str(exc).lower()
    if any(k in s for k in ("api key not valid", "api_key_invalid", "unauthenticated", "permission_denied", "401", "403")):
        return GeminiError("Gemini rejected the API key. Check GOOGLE_API_KEY in your .env file and restart the app.")
    if any(k in s for k in ("429", "quota", "resource_exhausted", "rate limit")):
        return GeminiError("Gemini rate limit or quota reached. Wait a minute and try again.", status_code=429)
    if any(k in s for k in ("404", "not found", "is not supported", "no longer available")):
        return GeminiError("Gemini does not recognise the chat model name. Run  python scripts/check_gemini.py  "
                           "and update GEMINI_CHAT_MODEL in .env.")
    if any(k in s for k in ("timeout", "deadline", "connect", "network", "unreachable", "name resolution", "name or service not known", "errno", "getaddrinfo", "temporary failure", "ssl")):
        return GeminiError("Could not reach Gemini. Check your internet connection and try again.")
    if any(k in s for k in ("safety", "blocked", "prohibited")):
        return GeminiError("Gemini declined to answer that message. Try rephrasing it.")
    return GeminiError(f"Gemini request failed: {str(exc)[:200]}")


class GeminiService:
    def __init__(self, config, llm=None):
        self.cfg = config
        self._llm = llm  # injected in tests

    @property
    def configured(self) -> bool:
        return self._llm is not None or bool(self.cfg.GOOGLE_API_KEY)

    def _get_llm(self):
        if self._llm is None:
            if not self.cfg.GOOGLE_API_KEY:
                raise GeminiError("GOOGLE_API_KEY is not set. Create a .env file (see .env.example), add your Gemini "
                                  "API key, and restart the app.", status_code=503)
            from langchain_google_genai import ChatGoogleGenerativeAI
            self._llm = ChatGoogleGenerativeAI(
                model=self.cfg.GEMINI_CHAT_MODEL, google_api_key=self.cfg.GOOGLE_API_KEY,
                temperature=self.cfg.GEMINI_TEMPERATURE, max_retries=2, timeout=60)
        return self._llm

    def _invoke(self, messages) -> str:
        llm = self._get_llm()
        try:
            reply = text_of(llm.invoke(messages))
        except GeminiError:
            raise
        except Exception as exc:
            raise map_gemini_error(exc)
        if not reply:
            raise GeminiError("Gemini returned an empty response. Please try again.")
        return reply

    @staticmethod
    def _history_messages(history: list[dict]):
        return [HumanMessage(content=h["content"]) if h["role"] == "user" else AIMessage(content=h["content"])
                for h in history]

    def answer(self, context: str, history: list[dict], question: str) -> str:
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("system", "CONTEXT (computed by the application; treat as the only source of facts):\n{context}"),
            MessagesPlaceholder("history"),
            ("human", "{question}"),
        ])
        messages = prompt.invoke({"context": context, "history": self._history_messages(history),
                                  "question": question}).to_messages()
        return self._invoke(messages)

    def condense(self, history: list[dict], question: str) -> str:
        """Turn a follow-up into a standalone retrieval query. Falls back to the raw question."""
        if not history:
            return question
        prompt = ChatPromptTemplate.from_messages([
            ("system", CONDENSE_PROMPT), MessagesPlaceholder("history"), ("human", "{question}")])
        try:
            q = self._invoke(prompt.invoke({"history": self._history_messages(history[-4:]), "question": question}).to_messages())
            return q.strip().strip('"')[:300] or question
        except GeminiError:
            return question

    def explain(self, instruction: str, facts: str) -> str:
        """One-shot explanation of backend-computed facts (budget narrative, dashboard summary)."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("system", "CONTEXT (computed by the application):\n{facts}"),
            ("human", "{instruction}"),
        ])
        return self._invoke(prompt.invoke({"facts": facts, "instruction": instruction}).to_messages())
