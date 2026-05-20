import streamlit as st
import subprocess
import json

st.title("RAG Prototype Demo")
query = st.text_input("Ask a question")
if st.button("Run") and query.strip():
  cmd = [
      "python", "src/generate.py",
      "--query", query,
      "--index_dir", "artifacts/faiss_index",
      "--top_k", "5"
  ]
  result = subprocess.run(cmd, capture_output=True, text=True)
  st.code(result.stdout)
  if result.stderr:
      st.error(result.stderr)
