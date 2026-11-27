"""Check your Gemini API key and list the model names you can use.

Run from the project folder:   python scripts/check_gemini.py
Then copy the names you want into .env (GEMINI_CHAT_MODEL / GEMINI_EMBEDDING_MODEL).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Config  # noqa: E402

if not Config.GOOGLE_API_KEY:
    sys.exit("GOOGLE_API_KEY is not set. Create a .env file (copy .env.example) and add your key.")

from google import genai  # noqa: E402  (installed with langchain-google-genai)

client = genai.Client(api_key=Config.GOOGLE_API_KEY)
chat, embed = [], []
try:
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        name = m.name.replace("models/", "")
        if "generateContent" in actions:
            chat.append(name)
        if "embedContent" in actions:
            embed.append(name)
except Exception as exc:
    sys.exit(f"Could not list models: {exc}")

print("Chat models (use one for GEMINI_CHAT_MODEL):")
print("\n".join(f"  {n}" for n in sorted(chat)))
print("\nEmbedding models (use one for GEMINI_EMBEDDING_MODEL):")
print("\n".join(f"  {n}" for n in sorted(embed)))
print(f"\nCurrently configured: chat={Config.GEMINI_CHAT_MODEL}  embedding={Config.GEMINI_EMBEDDING_MODEL}")
