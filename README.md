# LOCAL RAG ASSISTANT (PROTOTYPE)
I am building a local RAG assistant that:
- Ingests 20–50 documents
- Chunks + embeds them
- Stores vectors in FAISS
- Retrieves top-k chunks for a question
- Generates an answer with citations (using Ollama - `qwen2.5:7b-instruct` model)
- Logs latency + retrieval scores
- Enforces guardrails (source-only, JSON output, abstain)

## Project Folder Structure

    rag-healthcare-prototype/
    │
    ├── data/
    │   ├── raw/                 # 20–50 docs
    │   ├── processed/           # cleaned/chunked text
    │   └── qa/                  # evaluation Q&A set
    │
    ├── src/
    │   ├── ingest.py
    │   ├── chunk.py
    │   ├── embed_index.py
    │   ├── retrieve.py
    │   ├── generate.py
    │   ├── guardrails.py
    │   ├── evaluate.py
    │   └── utils.py
    │
    ├── app/
    │   └── streamlit_app.py
    │
    ├── artifacts/
    │   ├── faiss_index/
    │   |           |- metadata.parquet
    |   |           |- faiss.index
    │   ├── logs/
    │   └── eval_results/
    |   └── chunks.parquet
    |   └── raw_records.parquet
    │
    ├── notebooks/
    │   └── quick_exploration.ipynb
    │
    ├── requirements.txt
    ├── README.md
    └── .env

## Setup Steps:
#### Step 1: Create environment
    python -m venv .venv
#### Windows
    .\.venv\Scripts\activate

#### Mac/Linux
    source .venv/bin/activate

#### Step 2: Install necessary packages
python -m pip install -r requirements.txt

### Minimal "Starter Command Flow" - Example

#### 1) Ingest docs
    python src/ingest.py --input_dir data/raw --out artifacts/raw_records.parquet

#### 2) Chunk
    python src/chunk.py --input artifacts/raw_records.parquet --out artifacts/chunks.parquet --chunk_size 1200 --overlap 250
    -OR-
    python src/chunk.py --input artifacts/raw_records.parquet --out artifacts/chunks.parquet --chunk_size 900 --overlap 150

#### 3) Embed + Index
    python src/embed_index.py --chunks artifacts/chunks.parquet --index_dir artifacts/faiss_index

#### 4) Ask question (e.g. qid 3 (from eval_qa.csv))
    python src/retrieve.py --query "What are prior authorization denial reasons?" --index_dir artifacts/faiss_index --top_k 5

You’ll get top 5 chunks with scores:

    [1] chunk_id=policy_claim_denials.md::p1::c2 | policy_claim_denials.md p.1 | score=0.6125
    billing details
        - Prior decision notice (for appeals)

    ## Denial Reasons for Prior Authorization
    Prior authorization denials may occur for the following reasons:
    1. Missing prior authorization for services requiring pre-approval (D001)
    2. Incomplete supporting clinical documentation (D002)
    3. Non-covered service under current plan policy (D003)
    4.  ...

    [2] chunk_id=policy_claim_denials.md::p1::c0 | policy_claim_denials.md p.1 | score=0.5422
    # Policy: Claim Denials

    ## Purpose
    Defines denial reasons, coding standards, and rework expectations.
    ...
  
  Thus, we can insert the gold_sources as (qid-3):

      3,"What are prior authorization denial reasons?","policy_claim_denials.md::p1::c2"

#### 5) Generate grounded answer for the same query and check if citations include policy claim denials
    python src/generate.py --query "What are prior authorization denial reasons?" --index_dir artifacts/faiss_index --top_k 5

    Results:

    {
        "answer": "Prior authorization denials can occur for the following reasons: 1. Missing prior authorization for services requiring pre-approval (D001), 2. Incomplete supporting clinical documentation (D002), 3. Non-covered service under current plan policy (D003), 4. Duplicate submission for same member/date/service (D004), and 5. Missing referral or precertification where required (D005).",
        "citations": [
            {
                "source": "policy_claim_denials.md",
                "page": 1
            }
        ],
    "confidence": 0.6125,
    "abstain": false,
    "reason_if_abstain": ""
    }

    Latency: retrieval=1213ms generation=191205ms total=192419ms

#### 6) Run evaluation
    python src/evaluate.py --qa_file data/qa/eval_qa.csv --index_dir artifacts/faiss_index --top_k 5 --use_mlflow 1

## How to fill gold_sources quickly (practical method)

After you run ingest → chunk → embed_index:
- For each eval question, run retrieval top_k=5.
- Pick the best matching chunk_id (or 2 IDs) from output.
- Fill that in gold_sources.

Note: 
- Similarity score alone can mis-rank relevant docs.
- It's always recommended to use human-reviewed gold sources to improve evaluation quality.”

## Streamlit App for showcase:
        streamlit run app.py
        
## Conclusion:
- I built a modular RAG pipeline with separate ingestion, chunking, indexing, retrieval, generation, and evaluation scripts.”

- I used FAISS + sentence embeddings for semantic retrieval and measured recall@k.

- I added guardrails: source-only answering, JSON schema output, and abstention below a retrieval-confidence threshold.

- I tracked run parameters and metrics with MLflow for reproducibility.”