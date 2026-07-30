# ETF RAG System — Build Spec

**Purpose**: Learning RAG from primitives over 5 ETF documents. No LangChain, no LlamaIndex. Every component hand-built.  
**Funds**: VOO, QQQ, AGG, JEPI, VNQ  
**Read this at the start of each milestone.**

---

## Corpus

```
data/raw/
  prospectus/
    voo.pdf
    qqq.pdf
    ishares.pdf        ← AGG
    jepi.pdf
    vnq.pdf
  holdings/
    voo_holdings_071426.csv
    qqq_trust,_series_1-Complete_Holdings_071426.csv
    agg_holdings_071426.csv
    vnq_holdings_071426.csv
    jepi_holdings_071426.pdf  ← PDF, needs pdfplumber table extraction
  seeds/
    funds.yaml         ← hand-entered metrics (expense_ratio, mgmt_fee, etc.)
```

Column names differ per holdings CSV issuer — normalize on ingest, don't assume consistent headers.  
AGG has ~13k bond line items; duplicate issuer names are common — key holdings on `(ticker, as_of, cusip)`, never `security_name`.

---

## Architecture Decisions

### Storage

- **Postgres 16 + pgvector** in Docker, port `5433` (not 5432 — avoids collision with local installs)
- Single DB for: vector store, keyword index, structured facts
- No separate vector DB (Pinecone, Chroma, etc.)

### Embeddings

- **Model**: `BAAI/bge-base-en-v1.5` via `sentence-transformers`
- **Dimensions**: 768
- **CRITICAL GOTCHA**: BGE requires instruction prefix on **queries only**, not passages.
  - Query: `"Represent this sentence for searching relevant passages: {query}"`
  - Passage (chunk at index time): raw text, no prefix

### Keyword Search

- **BM25 hand-implemented** — do NOT use Postgres `ts_rank`
- `ts_rank` is TF-IDF, not BM25; it lacks document-length normalization (`|D| / avgdl` term)
- Implement BM25 in Python over tokenized chunks stored in DB

### Hybrid Retrieval Pipeline

```
Query
  ├─ Dense retrieval (pgvector cosine) → top-40
  └─ BM25 keyword search               → top-40
          │
          ▼
  Reciprocal Rank Fusion (k=60)
          │
          ▼
  ~80 fused candidates
          │
          ▼
  Cross-encoder rerank (BAAI/bge-reranker-base) → top-6
```

RRF score formula: `Σ 1 / (k + rank_i)` where `k=60`

### Reranker

- **Model**: `BAAI/bge-reranker-base` (cross-encoder, not bi-encoder)
- Scores each (query, chunk) pair jointly; more expensive but higher precision
- Target output: ~6 chunks passed to generation

### Generation & Eval

| Role | Model |
|------|-------|
| Generator | `claude-sonnet-4-6` (Sonnet-class) |
| Eval judge | `claude-haiku-4-5-20251001` (Haiku-class) |

### Query Router

Classify each query before retrieval. Three routes:

| Route | Condition | Action |
|-------|-----------|--------|
| `structured` | Numeric lookup (expense ratio, AUM, date) | SQL over `fund_metrics` / `holdings` |
| `unstructured` | Conceptual / descriptive (strategy, risk factors) | Retrieval over prospectus chunks |
| `both` | Hybrid (e.g. "which fund tracking the S&P 500 has lowest fee") | SQL + retrieval, merge results |

**Why router exists**: Semantic search is bad at numeric equality. "expense ratio" embedded near "cost" but querying `expense_ratio < 0.10` needs a WHERE clause, not cosine similarity.

### Ticker Metadata Filtering

**Non-negotiable**. Always filter chunks by `ticker` before or during retrieval.

**Why**: Fund prospectuses are near-identical boilerplate (risk disclosures, fee tables, legal text). Without filtering, retrieval for "VOO expense ratio" may return AGG chunks with higher cosine similarity due to shared boilerplate text. This cross-fund contamination breaks answer fidelity.

Implementation: `chunks.ticker` column is denormalized (redundant with `documents.ticker`) specifically to enable efficient index-filtered vector search without a join.

---

## Schema

```sql
-- Core fund registry
CREATE TABLE funds (
    ticker        TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    issuer        TEXT,
    cik           TEXT,
    inception_date DATE,
    index_tracked  TEXT,
    is_active      BOOLEAN DEFAULT TRUE
);

-- Long-format metrics (one row per metric per fund)
CREATE TABLE fund_metrics (
    id         SERIAL PRIMARY KEY,
    ticker     TEXT REFERENCES funds(ticker),
    metric     TEXT NOT NULL,          -- e.g. 'expense_ratio', 'management_fee'
    value      NUMERIC NOT NULL,
    unit       TEXT,                   -- e.g. '%', 'USD'
    as_of      DATE,
    source_url TEXT,
    UNIQUE (ticker, metric, as_of)
);

-- Holdings (bond dedup via CUSIP, not security_name)
CREATE TABLE holdings (
    id             SERIAL PRIMARY KEY,
    ticker         TEXT REFERENCES funds(ticker),
    as_of          DATE NOT NULL,
    cusip          TEXT,
    security_name  TEXT,
    weight_pct     NUMERIC,
    market_value   NUMERIC,
    shares         NUMERIC,
    asset_class    TEXT,
    UNIQUE (ticker, as_of, cusip)
);

-- Source documents
CREATE TABLE documents (
    id          SERIAL PRIMARY KEY,
    ticker      TEXT REFERENCES funds(ticker),
    doc_type    TEXT,                  -- 'prospectus' | 'holdings'
    source_path TEXT NOT NULL,
    ingested_at TIMESTAMPTZ DEFAULT NOW()
);

-- Chunks with embeddings
CREATE TABLE chunks (
    id          SERIAL PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id),
    ticker      TEXT NOT NULL,         -- denormalized for filter performance
    section     TEXT,
    page_start  INTEGER,
    page_end    INTEGER,
    text        TEXT NOT NULL,
    embedding   vector(768),           -- BAAI/bge-base-en-v1.5
    bm25_tokens TSVECTOR              -- for keyword index; BM25 computed in Python
);

CREATE INDEX ON chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
CREATE INDEX ON chunks (ticker);
CREATE INDEX ON chunks USING GIN (bm25_tokens);
```

---

## Milestones & Pass Conditions

Execute in order. Measure delta at each retrieval milestone — baseline before any improvement.

### M1 — Ingest: Structured Data

Seed `funds` from `funds.yaml`. Parse holdings CSVs (normalize column names per issuer). Extract JEPI holdings from PDF via `pdfplumber`. Load `fund_metrics`.

**Pass**: `SELECT COUNT(*) FROM holdings WHERE ticker='JEPI'` returns rows. All 5 funds in `funds`. All metrics from `funds.yaml` in `fund_metrics`.

---

### M2 — Chunk: Prospectus Ingestion

Parse 5 prospectus PDFs. Chunk by section/page boundary. Store in `documents` + `chunks` (no embeddings yet). Populate `ticker`, `section`, `page_start`, `page_end`, `text`.

**Pass**: `chunks` has rows for all 5 tickers. Random spot-check: chunk text is coherent (no garbled PDF artifacts). `SELECT ticker, COUNT(*) FROM chunks GROUP BY ticker` shows reasonable distribution.

---

### M3 — Embed: Naive Dense Retrieval

Load `BAAI/bge-base-en-v1.5` locally. Embed all chunks (no prefix). Embed queries with prefix. Update `chunks.embedding`. Build IVFFlat index. Implement cosine top-k retrieval function.

**Pass**: Query "What is VOO's expense ratio?" with `ticker='VOO'` filter returns chunks containing expense ratio text in top-5. Embedding shape is (768,). IVFFlat index exists.

---

### M4 — Eval Harness

Write 20–30 question/answer pairs by hand, covering:
- Numeric lookups (expense ratios, inception dates)
- Conceptual (fund strategy, index tracked, risk factors)
- Comparative (cross-fund questions routable to SQL)

Implement:
- `recall@k` (k=1,3,5,10): fraction of goldset questions where correct chunk appears in top-k
- `MRR` (Mean Reciprocal Rank): `mean(1/rank)` of first correct chunk

**Pass**: Harness runs end-to-end. Produces `recall@1`, `recall@5`, `MRR` numbers for naive dense retrieval (M3). These are the baseline to beat.

---

### M5 — Ticker Filter

Enforce ticker filter on all retrieval. Confirm no cross-fund chunks appear in results.

**Pass**: Re-run eval harness. Recall@5 improves over M3 baseline (or stays flat — it should not regress). Manually verify: query about JEPI returns no VOO/AGG chunks.

---

### M6 — BM25 + RRF

Implement BM25 in Python over `chunks.text`. Store token stats (term frequencies, doc lengths, corpus avgdl) in DB or in-memory cache. Implement RRF fusion with k=60 over dense top-40 and BM25 top-40.

**Pass**: Re-run eval harness. Record `recall@k` and `MRR` delta vs M5. BM25 alone should outperform dense on exact-term queries (e.g. "12b-1 fee"). Hybrid ≥ either alone on goldset.

---

### M7 — Cross-Encoder Rerank

Load `BAAI/bge-reranker-base`. Re-score RRF top-~80 candidates, keep top-6. Wire into retrieval pipeline.

**Pass**: Re-run eval harness with reranked top-6. `recall@6` and `MRR` vs M6 baseline. Reranker should lift precision (better chunks in top positions).

---

### M8 — Query Router

Implement classifier (LLM prompt or rule-based) to label each query: `structured` | `unstructured` | `both`.  
Wire `structured` → SQL on `fund_metrics`/`holdings`.  
Wire `unstructured` → retrieval pipeline (M7).  
Wire `both` → run both, merge.

**Pass**: 5 manually-crafted structured queries (e.g. "What is AGG's expense ratio?") resolve via SQL with correct numeric answer, no retrieval needed. 5 unstructured queries still route to retrieval. 5 hybrid queries return both structured data and retrieved text.

---

### M9 — Generation with Citations

Wire retrieval (or SQL) output into Claude Sonnet generation prompt. Require model to cite chunk `id` or SQL result in response. Implement basic answer grading: Haiku judge scores generated answer vs goldset answer (0/1 or 0–2 rubric).

**Pass**: 10 goldset questions answered end-to-end. Haiku judge scores ≥ 7/10. Citations present in responses. No hallucinated fund names or metrics.

---

### M10 — Contextual Retrieval (Stretch)

Prepend chunk-level context summaries (generated by LLM at index time) to each chunk before embedding, following Anthropic's contextual retrieval approach. Re-embed all chunks. Re-run eval harness.

**Pass**: `recall@k` and `MRR` delta vs M7 baseline measured and documented. Determine if contextual embeddings justify the index-time LLM cost for this corpus size.

---

## Invariants (enforce at every milestone)

1. **Ticker filter always on** for retrieval — never query `chunks` without `WHERE ticker = ?`
2. **BGE prefix on queries, not passages** — validate this whenever reindexing
3. **BM25 not ts_rank** — Postgres full-text search functions are banned for keyword scoring
4. **Eval before improvement** — run harness at current state before making retrieval changes; record delta
5. **One variable at a time** — don't combine two retrieval changes in one milestone
