from __future__ import annotations
import os
import argparse
import json
import pandas as pd
from tqdm import tqdm
import mlflow

from retrieve import retrieve
from guardrails import should_abstain


def parse_gold_sources(s: str):
  if pd.isna(s) or not str(s).strip():
      return []
  return [x.strip() for x in str(s).split(",") if x.strip()]


def recall_at_k(retrieved_chunk_ids, gold_chunk_ids):
  if not gold_chunk_ids:
      return None
  return 1.0 if any(g in retrieved_chunk_ids for g in gold_chunk_ids) else 0.0


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--qa_file", required=True, help="csv with qid,question,gold_sources")
  parser.add_argument("--index_dir", required=True)
  parser.add_argument("--top_k", type=int, default=5)
  parser.add_argument("--emb_model", default="sentence-transformers/all-MiniLM-L6-v2")
  parser.add_argument("--min_score", type=float, default=0.35)
  parser.add_argument("--out_csv", default="artifacts/eval_results/eval_results.csv")
  parser.add_argument("--use_mlflow", type=int, default=1)
  args = parser.parse_args()

  os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

  qa = pd.read_csv(args.qa_file)
  rows = []

  if args.use_mlflow:
      mlflow.set_experiment("rag-eval")
      mlflow.start_run()
      mlflow.log_params({
          "top_k": args.top_k,
          "emb_model": args.emb_model,
          "min_score": args.min_score,
      })

  recalls = []
  abstains = 0

  for _, r in tqdm(qa.iterrows(), total=len(qa)):
      qid = r["qid"]
      question = r["question"]
      gold = parse_gold_sources(r.get("gold_sources", ""))

      hits = retrieve(question, args.index_dir, args.emb_model, args.top_k)
      retrieved_ids = [h["chunk_id"] for h in hits]
      rec = recall_at_k(retrieved_ids, gold)
      if rec is not None:
          recalls.append(rec)

      abstain, reason = should_abstain(hits, min_score=args.min_score)
      if abstain:
          abstains += 1

      rows.append({
          "qid": qid,
          "question": question,
          "gold_sources": ",".join(gold),
          "retrieved_chunk_ids": json.dumps(retrieved_ids),
          "top_score": hits[0]["score"] if hits else 0.0,
          "recall_at_k": rec if rec is not None else "",
          "abstain": abstain,
          "abstain_reason": reason
      })

  out = pd.DataFrame(rows)
  out.to_csv(args.out_csv, index=False)

  recall_mean = sum(recalls) / len(recalls) if recalls else 0.0
  abstain_rate = abstains / len(qa) if len(qa) else 0.0

  print(f"[OK] Saved eval rows: {args.out_csv}")
  print(f"Recall@{args.top_k}: {recall_mean:.4f}")
  print(f"Abstain rate: {abstain_rate:.4f}")

  if args.use_mlflow:
      mlflow.log_metric(f"recall_at_{args.top_k}", recall_mean)
      mlflow.log_metric("abstain_rate", abstain_rate)
      mlflow.end_run()
