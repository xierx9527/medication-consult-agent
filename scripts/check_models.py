#!/usr/bin/env python3
"""Run a minimal, secret-free check of the optional OpenAI-compatible models.

This does not build the full knowledge-base index. After configuring `.env` or
environment variables, run::

    python scripts\\check_models.py

It exits non-zero when a configured chat/embedding request fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from medagent.config import Settings  # noqa: E402
from medagent.model_clients import (  # noqa: E402
    ModelClientError,
    build_chat_model,
    build_embedding_provider,
)


def main() -> int:
    settings = Settings.from_env()
    failed = False

    chat = build_chat_model(settings)
    if chat is None:
        print("chat: disabled (rule-based intent)")
    else:
        print(f"chat: enabled (model={chat.model})")
        try:
            intent = chat.classify_intent("布洛芬缓释胶囊怎么用")
            print(f"chat: ok (sample intent={intent})")
        except ModelClientError as exc:
            print(f"chat: FAILED ({exc})")
            failed = True

    provider = build_embedding_provider(settings)
    print(f"embedding: provider={provider.kind} model={provider.model}")
    if provider.kind == "openai-compatible":
        try:
            provider.embed_query("布洛芬缓释胶囊")
            print(f"embedding: ok (dimension={provider.dimension})")
        except ModelClientError as exc:
            print(f"embedding: FAILED ({exc})")
            failed = True
    else:
        print(f"embedding: ok (local hashing dimension={provider.dimension})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
