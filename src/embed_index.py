from __future__ import annotations
import os
import argparse
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from utils import ensure_dir

# Note: pip install sentence-transformers
# Sentence-Transformers is a library built on top of Hugging Face Transformers (plus PyTorch), mainly for getting sentence/paragraph embeddings.

def l2_normalize(x: np.ndarray) -> np.ndarray:
  norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
  return x /norms

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--chunks", required=True)
  parser.add_argument("--index_dir", required=True)
  parser.add_argument("--model_name", default="sentence-transformers/all-MiniLM-L6-v2") # model hosted on Hugging Face Hub
  args = parser.parse_args()
  
  ensure_dir(args.index_dir)

  df = pd.read_parquet(args.chunks)
  texts = df["chunk_text"].tolist()

  model = SentenceTransformer(args.model_name)
  emb = model.encode(texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
  emb = emb.astype("float32")
  emb = l2_normalize(emb)

  d = emb.shape[1]
  index = faiss.IndexFlatIP(d)  # cosine via normalized vectors + inner product
  index.add(emb)

  index_path = os.path.join(args.index_dir, "faiss.index")
  meta_path = os.path.join(args.index_dir, "metadata.parquet")
  
  # faiss.index → fast vector similarity search
  # metadata.parquet → mapping from returned vector IDs to chunk text/source/doc info

  faiss.write_index(index, index_path)
  df.reset_index(drop=True).to_parquet(meta_path, index=False)

  print(f"[OK] Index saved: {index_path}")
  print(f"[OK] Metadata saved: {meta_path}")
  print(f"[OK] Vectors indexed: {index.ntotal}")
