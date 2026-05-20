from __future__ import annotations
import argparse
import pandas as pd
import os
from utils import ensure_dir

def chunk_text(text:str, chunk_size:int=1200, overlap: int=250):
  chunks=[]
  start=0
  n= len(text)
  while start<n:
    end= min(start+chunk_size,n)
    chunks.append(text[start:end])
    if end==n:
      break
    start = max(0, end-overlap)
  return chunks

if __name__ =="__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--input", required=True, help="raw records parquet")
  parser.add_argument("--out", required=True, help="chunks parquet")
  parser.add_argument("--chunk_size", type=int, default=1200)
  parser.add_argument("--overlap", type=int, default=250)
  args = parser.parse_args()
  
  
df = pd.read_parquet(args.input)
rows = []
for _, r in df.iterrows():
  chunks = chunk_text(r["raw_text"], chunk_size=args.chunk_size, overlap=args.overlap)
  for i, ch in enumerate(chunks):
      rows.append({
          "chunk_id": f'{r["doc_id"]}::p{r["page"]}::c{i}',
          "doc_id": r["doc_id"],
          "source_file": r["source_file"],
          "page": int(r["page"]),
          "chunk_text": ch
      })

out_df = pd.DataFrame(rows)
ensure_dir(os.path.dirname(args.out) if "/" in args.out else ".")
out_df.to_parquet(args.out, index=False)
print(f"[OK] Saved {len(out_df)} chunks to {args.out}")