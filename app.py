from __future__ import annotations

import json
import time
from typing import List, Dict, Any

import streamlit as st
import ollama

# Import your existing retrieval function
from src.retrieve import retrieve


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

def should_abstain(hits: List[Dict[str, Any]], min_score: float = 0.35) -> tuple[bool, str]:
    if not hits:
        return True, "No retrieval hits."
    top1 = float(hits[0]["score"])
    if top1 < min_score:
        return True, f"Low retrieval confidence (top1={top1:.4f} < {min_score:.2f})."
    return False, ""


def build_context(hits: List[Dict[str, Any]]) -> str:
    lines = []
    for i, h in enumerate(hits, start=1):
        lines.append(
            f"[{i}] source={h['source_file']} page={h['page']} score={h['score']:.4f}\n"
            f"{h['chunk_text']}\n"
        )
    return "\n".join(lines)


def extract_json_block(text: str) -> str:
    text = text.strip()
    s = text.find("{")
    e = text.rfind("}")
    if s != -1 and e != -1 and e > s:
        return text[s:e + 1]
    return text


def parse_or_repair_json(raw_text: str, model: str) -> Dict[str, Any]:
    try:
        return json.loads(extract_json_block(raw_text))
    except Exception:
        fix = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": "You are a JSON formatter. Return strict JSON only."},
                {"role": "user", "content": raw_text},
            ],
            options={"temperature": 0.0},
        )
        return json.loads(extract_json_block(fix["message"]["content"]))


def normalize_output(output: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(output, dict):
        output = {}

    output.setdefault("answer", "")
    output.setdefault("citations", [])
    output.setdefault("confidence", 0.0)
    output.setdefault("abstain", False)
    output.setdefault("reason_if_abstain", "")

    if not isinstance(output["citations"], list):
        output["citations"] = []

    try:
        output["confidence"] = float(output["confidence"])
    except Exception:
        output["confidence"] = 0.0

    output["abstain"] = bool(output["abstain"])
    output["answer"] = str(output["answer"])
    output["reason_if_abstain"] = str(output["reason_if_abstain"])
    return output


def citation_matches_hits(citations: List[Dict[str, Any]], hits: List[Dict[str, Any]]) -> bool:
    """
    Checks if every citation source/page pair is present in retrieved hits.
    """
    allowed = {(h["source_file"], int(h["page"])) for h in hits}
    for c in citations:
        if not isinstance(c, dict):
            return False
        src = str(c.get("source", "")).strip()
        try:
            pg = int(c.get("page", -1))
        except Exception:
            return False
        if (src, pg) not in allowed:
            return False
    return True


def call_llm(question: str, context: str, model: str, temperature: float, num_predict: int) -> Dict[str, Any]:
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
        options={"temperature": temperature, "num_predict": num_predict},
    )
    raw = resp["message"]["content"].strip()
    parsed = parse_or_repair_json(raw, model=model)
    return normalize_output(parsed)


# ------------------------- Streamlit UI -------------------------

st.set_page_config(page_title="RAG Demo (FAISS + Ollama)", page_icon="🧠", layout="wide")
st.title("🧠 RAG Demo: Grounded QA with Citations")
st.caption("FAISS retrieval + Ollama generation + JSON guardrails")

with st.sidebar:
    st.header("Settings")
    index_dir = st.text_input("FAISS index directory", value="artifacts/faiss_index")
    emb_model = st.text_input("Embedding model", value="sentence-transformers/all-MiniLM-L6-v2")
    llm_model = st.text_input("LLM model (Ollama)", value="qwen2.5:7b-instruct")
    top_k = st.slider("Top-K retrieval", min_value=1, max_value=10, value=5, step=1)
    min_score = st.slider("Abstain threshold (top1 score)", min_value=0.0, max_value=1.0, value=0.35, step=0.01)
    temperature = st.slider("LLM temperature", min_value=0.0, max_value=1.0, value=0.1, step=0.05)
    num_predict = st.slider("Max generation tokens", min_value=64, max_value=1024, value=256, step=32)
    require_citation_match = st.checkbox("Require citations to match retrieved source/page", value=True)
    show_context = st.checkbox("Show retrieved chunk text", value=True)

question = st.text_input(
    "Ask a question",
    value="What are prior authorization denial reasons?"
)

col1, col2 = st.columns([1, 1])
with col1:
    run_btn = st.button("Run RAG", type="primary")
with col2:
    clear_btn = st.button("Clear")

if clear_btn:
    st.session_state.question = ""   # clears textbox
    st.rerun()

if run_btn:
    if not question.strip():
        st.warning("Please enter a question.")
        st.stop()

    # Retrieval
    t0 = time.perf_counter()
    try:
        hits = retrieve(question, index_dir, emb_model, top_k=top_k)
    except Exception as e:
        st.error(f"Retrieval failed: {e}")
        st.stop()
    t1 = time.perf_counter()

    abstain, reason = should_abstain(hits, min_score=min_score)

    if abstain:
        output = {
            "answer": "",
            "citations": [],
            "confidence": 0.0,
            "abstain": True,
            "reason_if_abstain": reason
        }
        t2 = time.perf_counter()
    else:
        context = build_context(hits)
        try:
            output = call_llm(
                question=question,
                context=context,
                model=llm_model,
                temperature=temperature,
                num_predict=num_predict
            )
        except Exception as e:
            st.error(f"Generation failed: {e}")
            st.stop()

        # guardrails
        if not output.get("citations"):
            output["abstain"] = True
            output["reason_if_abstain"] = "No citations returned."
            output["confidence"] = 0.0

        if require_citation_match and output.get("citations"):
            if not citation_matches_hits(output["citations"], hits):
                output["abstain"] = True
                output["reason_if_abstain"] = "Citations do not match retrieved source/page."
                output["confidence"] = 0.0

        t2 = time.perf_counter()

    retrieval_ms = int((t1 - t0) * 1000)
    generation_ms = int((t2 - t1) * 1000)
    total_ms = int((t2 - t0) * 1000)

    # Output panel
    st.subheader("Model Output")
    st.json(output)

    # Latency
    st.subheader("Latency")
    c1, c2, c3 = st.columns(3)
    c1.metric("Retrieval (ms)", retrieval_ms)
    c2.metric("Generation (ms)", generation_ms)
    c3.metric("Total (ms)", total_ms)

    # Retrieval panel
    st.subheader("Retrieved Hits")
    if not hits:
        st.info("No hits retrieved.")
    else:
        for i, h in enumerate(hits, start=1):
            with st.expander(
                f"[{i}] {h['chunk_id']} | {h['source_file']} p.{h['page']} | score={h['score']:.4f}",
                expanded=(i == 1)
            ):
                if show_context:
                    st.write(h["chunk_text"])
                else:
                    st.write(h["chunk_text"][:300] + "...")
