"""
One-off diagnostic: ping every model listed in LLM_MODEL with a tiny
prompt and report which ones actually respond. Not part of the app —
just for figuring out which deployments are live today.

Run:
    python tests/probe_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
from langchain_openai import ChatOpenAI

from config.settings import settings

if __name__ == "__main__":
    print("=" * 60)
    print("Probing the models in LLM_MODEL...")
    print("=" * 60)

    for model_name in (m.strip() for m in settings.llm_model.split(",") if m.strip()):
        http_client = httpx.Client(verify=settings.genai_ssl_verify)
        try:
            client = ChatOpenAI(
                base_url=settings.genai_base_url,
                api_key=settings.genai_api_key,
                model=model_name,
                max_tokens=10,
                http_client=http_client,
            )
            result = client.invoke([("human", "Say OK.")])
            print(f"LIVE     {model_name}  ->  {result.content!r}")
        except Exception as exc:
            reason = str(exc).splitlines()[0][:120]
            print(f"DEAD     {model_name}  ->  {reason}")

    print("\nDone. Keep only LIVE models in LLM_MODEL in .env.")