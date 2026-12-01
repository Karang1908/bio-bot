"""Language layer: a language model reads a typed situation and drafts plan options.

Calls the Antigravity CLI (`agy -p`) with the scene and the action vocabulary from
language_prompt.md, and returns the model's JSON. The planner validates every step
before anything runs; on any failure it falls back to the rule-based planner.
Settings: STUDIO_LLM=off disables it; STUDIO_LLM_MODEL picks the model.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

PROMPT = Path(__file__).with_name("language_prompt.md")
MODEL = os.environ.get("STUDIO_LLM_MODEL", "gemini-4-hydrogen-low")   # ~12-16 s; -high took 35-48 s
TIMEOUT_S = float(os.environ.get("STUDIO_LLM_TIMEOUT", "75"))
_WORKDIR = tempfile.mkdtemp(prefix="studio-llm-")   # empty folder: the CLI gets no project files


def _cli() -> str | None:
    if os.environ.get("STUDIO_LLM", "agy").lower() in ("off", "0", "none", "rules"):
        return None
    return shutil.which("agy") or next((str(p) for p in [Path.home() / ".local/bin/agy"] if p.exists()), None)


def available() -> bool:
    return _cli() is not None


def _first_json(text: str) -> dict:
    """The outermost {...} in the text (models sometimes wrap JSON in prose or fences)."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the model's reply")
    return json.loads(text[start:end + 1])


def draft(scene: dict, text: str) -> dict:
    cli = _cli()
    if cli is None:
        raise RuntimeError("language model disabled")
    prompt = (PROMPT.read_text() + "\nSCENE:\n" + json.dumps(scene, separators=(",", ":")) +
              "\n\nPERSON TYPED:\n" + text.strip()[:600] + "\n")
    out = subprocess.run(
        [cli, "-p", prompt, "--model", MODEL, "--output-format", "json", "--disable-slash-commands",
         "--print-timeout", f"{int(TIMEOUT_S)}s"],
        cwd=_WORKDIR, capture_output=True, text=True, timeout=TIMEOUT_S + 15)
    if out.returncode != 0:
        raise RuntimeError(f"agy exited {out.returncode}: {out.stderr.strip()[:300]}")
    envelope = _first_json(out.stdout)
    if envelope.get("status") not in (None, "SUCCESS"):
        raise RuntimeError(f"agy status {envelope.get('status')}")
    body = envelope.get("response", envelope)
    return _first_json(body) if isinstance(body, str) else body
