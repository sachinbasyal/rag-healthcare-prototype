from __future__ import annotations
import os
import json
import argparse
import time
from typing import List, Dict, Any
from dotenv import load_dotenv
import ollama
# from openai import OpenAI - if using openai

from retrieve import retrieve
from guardrails import should_abstain
from utils import append_csv, ensure_dir

# pip install ollama - installs the Python client library.
# Need to install Ollama server binary (ollama command).
# Install Ollama desktop/CLI
# - Download and install Ollama for Windows from the official Ollama site.
# - Complete installer with default settings.

# After Ollama desktop/CLI installation: you can connect to the cloud using your email-account
# Run CMD> ollama pull qwen2.5:7b-instruct
# test > ollama run qwen2.5:7b-instruct "Say hello in JSON"

SYSTEM_PROMPT = """You are a grounded assistant.
Rules:
1) Use ONLY the provided context.
2) Every factual sentence must be supported by at least one citation from provided sources.
3) If no support, abstain.
4) Return strictly valid JSON with schema:
{
"answer": "string",
"citations": [{"source":"string","page": number}],
"confidence": number,
"abstain": boolean,
"reason_if_abstain": "string"
}
"""


def build_context(hits: List[Dict[str, Any]]) -> str:
  lines = []
  for i, h in enumerate(hits, start=1):
      lines.append(
          f"[{i}] source={h['source_file']} page={h['page']} score={h['score']:.4f}\n{h['chunk_text']}\n"
      )
  return "\n".join(lines)

def extract_json_block(text: str) -> str:
    """
    Extract a JSON object from text if the model adds extra wrapper text/markdown.
    """
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start:end + 1]
    return text

def parse_or_repair_json(raw_text: str, model: str) -> Dict[str, Any]:
    """
    Parse JSON directly; if it fails, ask model to repair to strict JSON.
    """
    try:
        return json.loads(extract_json_block(raw_text))
    except Exception:
        repair_prompt = (
            "Convert the following into STRICT valid JSON only.\n"
            "No markdown, no comments, no explanation.\n\n"
            f"{raw_text}"
        )
        fix = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": "You are a JSON formatter."},
                {"role": "user", "content": repair_prompt},
            ],
            options={"temperature": 0.0},
        )
        fixed_text = fix["message"]["content"].strip()
        return json.loads(extract_json_block(fixed_text))


def validate_output_schema(output: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ensure required keys exist and types are safe for downstream logging/use.
    """
    if not isinstance(output, dict):
        output = {}

    # defaults
    output.setdefault("answer", "")
    output.setdefault("citations", [])
    output.setdefault("confidence", 0.0)
    output.setdefault("abstain", False)
    output.setdefault("reason_if_abstain", "")

    # type safety
    if not isinstance(output["answer"], str):
        output["answer"] = str(output["answer"])

    if not isinstance(output["citations"], list):
        output["citations"] = []

    # normalize citation objects
    clean_citations = []
    for c in output["citations"]:
        if isinstance(c, dict):
            src = str(c.get("source", "")).strip()
            pg = c.get("page", "")
            # page can be int/float/string; keep as-is but clean source
            clean_citations.append({"source": src, "page": pg})
    output["citations"] = clean_citations

    try:
        output["confidence"] = float(output["confidence"])
    except Exception:
        output["confidence"] = 0.0

    output["abstain"] = bool(output["abstain"])

    if not isinstance(output["reason_if_abstain"], str):
        output["reason_if_abstain"] = str(output["reason_if_abstain"])

    return output

#OpenAI model: gpt-4o-mini
# Ollama model: qwen2.5:7b-instruct
def call_llm(question: str, context: str, model: str = "qwen2.5:7b-instruct") -> Dict[str, Any]:
    user_prompt = f"""Question: {question}

Context:
{context}

Return JSON only.
"""

    resp = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": 0.1},
    )
    raw_text = resp["message"]["content"].strip()
    parsed = parse_or_repair_json(raw_text, model=model)
    return validate_output_schema(parsed)


if __name__ == "__main__":
    
    load_dotenv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--index_dir", required=True)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--emb_model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--llm_model", default="qwen2.5:7b-instruct")
    parser.add_argument("--min_score", type=float, default=0.35)
    parser.add_argument("--log_csv", default="artifacts/logs/query_logs.csv")
    args = parser.parse_args()

    ensure_dir(os.path.dirname(args.log_csv))

    # Retrieve
    t0 = time.perf_counter()
    hits = retrieve(args.query, args.index_dir, args.emb_model, top_k=args.top_k)
    t1 = time.perf_counter()

    # Guardrail: abstain before generation if weak retrieval
    abstain, reason = should_abstain(hits, min_score=args.min_score)
    if abstain:
        output = {
            "answer": "",
            "citations": [],
            "confidence": 0.0,
            "abstain": True,
            "reason_if_abstain": reason,
        }
        t2 = time.perf_counter()
    else:
        context = build_context(hits)
        output = call_llm(args.query, context, model=args.llm_model)

        # Soft safety: if no citations, abstain
        if not output.get("citations"):
            output["abstain"] = True
            output["reason_if_abstain"] = "No citations returned."
            output["confidence"] = 0.0

        t2 = time.perf_counter()

    retrieval_ms = int((t1 - t0) * 1000)
    generation_ms = int((t2 - t1) * 1000)
    total_ms = int((t2 - t0) * 1000)

    print(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"\nLatency: retrieval={retrieval_ms}ms generation={generation_ms}ms total={total_ms}ms")

    append_csv(args.log_csv, {
        "question": args.query,
        "top_k": args.top_k,
        "retrieval_ms": retrieval_ms,
        "generation_ms": generation_ms,
        "total_ms": total_ms,
        "abstain": output.get("abstain", False),
        "confidence": output.get("confidence", None),
        "answer": output.get("answer", ""),
        "citations": json.dumps(output.get("citations", []), ensure_ascii=False),
    })