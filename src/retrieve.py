from __future__ import annotations
import os
import argparse
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer


def l2_normalize(x: np.ndarray) -> np.ndarray:
  norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
  return x / norms


def retrieve(query: str, index_dir: str, model_name: str, top_k: int = 5):
  index = faiss.read_index(os.path.join(index_dir, "faiss.index"))
  meta = pd.read_parquet(os.path.join(index_dir, "metadata.parquet"))

  model = SentenceTransformer(model_name)
  q = model.encode([query], convert_to_numpy=True).astype("float32")
  q = l2_normalize(q)

  scores, ids = index.search(q, top_k)

  hits = []
  for score, idx in zip(scores[0], ids[0]):
      if idx < 0:
          continue
      row = meta.iloc[int(idx)]
      hits.append({
          "chunk_id": row["chunk_id"],
          "source_file": row["source_file"],
          "page": int(row["page"]),
          "score": float(score),
          "chunk_text": row["chunk_text"],
      })
  return hits


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--query", required=True)
  parser.add_argument("--index_dir", required=True)
  parser.add_argument("--top_k", type=int, default=5)
  parser.add_argument("--model_name", default="sentence-transformers/all-MiniLM-L6-v2")
  args = parser.parse_args()

  hits = retrieve(args.query, args.index_dir, args.model_name, args.top_k)
  for i, h in enumerate(hits, start=1):
      print(
          f"\n[{i}] chunk_id={h['chunk_id']} | "
          f"{h['source_file']} p.{h['page']} | score={h['score']:.4f}"
      )
      print(h["chunk_text"][:350], "...")

# Gold label format: file::p1::c0   
# file: file_name
# p1: page_no.
# c0: chunk_no