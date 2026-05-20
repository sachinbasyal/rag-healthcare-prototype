from __future__ import annotations
import argparse
import os
from typing import List, Dict
import pandas as pd
from pypdf import PdfReader
from docx import Document
from utils import clean_text, ensure_dir

def read_pdf(file_path: str) -> List[Dict]:
  rows=[]
  reader = PdfReader(file_path)
  for i, page in enumerate(reader.pages):
    txt = page.extract_text() or ""
    txt = clean_text(txt)
    if(txt):
      rows.append({
        "doc_id": os.path.basename(file_path),
        "source_file": os.path.basename(file_path),
        "page":i+1,
        "raw_text": txt
      })
  return rows

def read_docx(file_path:str) -> List[Dict]:
  doc = Document(file_path)
  full_text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
  txt = clean_text(full_text)
  return[{
    "doc_id": os.path.basename(file_path),
    "source_file": os.path.basename(file_path),
    "page":1,
    "raw_text": txt
  }] if txt else []
  
def read_txt_like(file_path:str) ->List[Dict]:
  with open(file_path, "r", encoding="utf-8", errors="ignone") as f:
    txt = clean_text(f.read())
  return [{
    "doc_id": os.path.basename(file_path),
    "source_file": os.path.basename(file_path),
    "page": 1,
    "raw_text": txt
  }] if txt else []
  
def ingest(input_dir:str) -> pd.DataFrame:
  rows =[]
  for root,_,files in os.walk(input_dir):
    for fn in files:
      fp = os.path.join(root, fn)
      low = fn.lower()
      try:
        if low.endswith(".pdf"):
          rows.extend(read_pdf(fp))
        
        elif low.endswith(".docx"):
          rows.extend(read_docx(fp))
        
        elif low.endswith(".txt") or low.endswith(".md"):
          rows.extend(read_txt_like(fp))
      except Exception as e:
        print(f"[WARN] Failed to read {fp}: {e}")
      
  df = pd.DataFrame(rows)
  if df.empty:
    print("[INFO] No readable documents found.")
  return df


if __name__ =="__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--input_dir", required=True)
  parser.add_argument("--out", required=True)
  args = parser.parse_args()
  
  ensure_dir(os.path.dirname(args.out))
  df = ingest(args.input_dir)
  df.to_parquet(args.out, index=False)
  print(f"[OK] Saved {len(df)} rows to {args.out}")