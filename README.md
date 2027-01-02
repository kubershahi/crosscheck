# CrossCheck

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/Tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![Data](https://img.shields.io/badge/Data-SEC%20EDGAR-1F3B73)
![Vector DB](https://img.shields.io/badge/Vector%20DB-Qdrant-DC244C?logo=qdrant&logoColor=white)
![Embeddings](https://img.shields.io/badge/Embeddings-BGE--M3-FFB000?logo=huggingface&logoColor=white)
![Reranker](https://img.shields.io/badge/Reranker-Pinecone-000000)
![LLM](https://img.shields.io/badge/LLM-Gemini-8E75B2?logo=googlegemini&logoColor=white)
![Demo](https://img.shields.io/badge/Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

Cross-document RAG that checks earnings-call claims against the same company-quarter’s SEC filing.

Executives describe results on a call; the 10-Q or 10-K states them in audited tables. CrossCheck retrieves filing passages for each claim and classifies the pair as **Consistent**, **Contradictory**, or **Unverifiable**, with citations, confidence, and reasoning. The label is scored on a 160-claim golden set; a direct retrieval metric is in progress.

**Result:** on a 160-claim golden set, 91.9% NLI label accuracy (147/160): 89.2% on Consistent and Contradictory claims (107/120) and 100% on Unverifiable (40/40).

## Overview

```text
Transcript claim  →  hybrid retrieve 10-Q / 10-K  →  rerank  →  NLI
                     (same ticker + year + quarter)
```

Q1–Q3 claims search that quarter’s 10-Q. Q4 claims use two stacks: the FY 10-K and the Q3 10-Q, four passages from each. Dense embeddings stay local (`BAAI/bge-m3`). Reranking defaults to Pinecone Inference (`bge-reranker-v2-m3`), with a local Torch fallback on MPS.

Evaluated on FY2025 Q1–Q4 for AAPL, AMZN, GOOGL, META, and NVDA.

![CrossCheck overview: corpus build, per-claim hybrid retrieval and Gemini NLI on an AAPL Mac revenue claim, and golden eval metrics](assets/project-overview.png)

## Project structure

```text
.
├── src/crosscheck/
│   ├── ingest/            # EDGAR HTML + transcript scrape
│   ├── chunking/          # section/table filings, speaker-turn transcripts
│   ├── retrieval/         # BGE-M3, Qdrant hybrid, query expansion, rerank
│   ├── analysis/          # claim extraction, NLI, prompts, LLM client
│   ├── eval/              # golden loader, sampler, retrieval-hit rule, metrics
│   ├── config.py
│   └── models.py
├── scripts/
│   ├── fetch_corpus.py
│   ├── build_chunks.py
│   ├── build_indices.py
│   ├── extract_claims.py
│   ├── run_nli.py
│   └── eval/              # candidate loop, golden eval, backfill, recompute
├── tests/
├── streamlit_app.py       # Demo (golden metrics) + About
├── data/manifests/companies.yml
└── README.md
```

Generated corpora, indices, reports, and eval JSONL live under `data/` and are gitignored. Qdrant Cloud holds the filings and transcripts collections.

## Pipeline

| Stage              | What it does                                                                                                            | Script                                |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------- | ------------------------------------- |
| **Fetch**          | 10-Q / 10-K HTML from EDGAR; earnings-call transcript from the manifest URL                                             | `scripts/fetch_corpus.py`             |
| **Chunk**          | Filings split on Item/PART headers; each HTML table is one Markdown chunk. Transcripts split on speaker turns           | `scripts/build_chunks.py`             |
| **Index**          | Local BGE-M3 vectors plus Qdrant BM25, upserted with full chunk payload                                                 | `scripts/build_indices.py`            |
| **Claims**         | One Gemini call per transcript; numeric, current-quarter assertions                                                     | `scripts/extract_claims.py`           |
| **Retrieve + NLI** | Period filter, hybrid search, rerank, then a structured NLI judgment. Citations come from retrieval, not from the model | `scripts/run_nli.py`                  |
| **Golden set**     | Draft labels → live verify → promote matches into `data/eval/golden/`                                                   | `scripts/eval/run_eval_candidates.py` |
| **Golden eval**    | Live retrieve + NLI on curated claims; write period reports and metric CSV/JSON                                         | `scripts/eval/run_golden_eval.py`     |

Shared flags on the retrieve + NLI scripts: `--reranker {pinecone,mps}` and `--nli-model gemini`.

## Labels

| Label             | Meaning                                               |
| ----------------- | ----------------------------------------------------- |
| **Consistent**    | The retrieved filing supports the claim               |
| **Contradictory** | The filing states a conflicting figure or fact        |
| **Unverifiable**  | The passages do not contain enough evidence to decide |

## Evaluation metrics

- **Evidence-in-reasoning (proxy for recall)** — on Consistent and Contradictory claims, a hit when more than half of the truth tokens appear in the NLI reasoning. Truth tokens are dollar and percent figures from the ground-truth reference (section numbers such as “Item 2” are ignored) plus keywords from the claim. Unverifiable claims are excluded. It checks the reasoning, not the retrieved passages, so it is loose: the claim text alone passes 116 of 120. It is kept for the record, not as a retrieval score.
- **NLI accuracy (C/X)** — predicted label matches the golden label on Consistent and Contradictory claims.
- **NLI accuracy (all)** — same, including Unverifiable.
- **Buckets** — `both_ok`, `nli_hallucination` (proxy hit, NLI wrong), `lucky_nli`, `both_fail`. They inherit the proxy's looseness.

`matched_passage_indices` records which retrieved passages the reasoning cites (`Passage N`, plus the model’s chosen index on a live run).

## Quick start

### Install

```bash
conda create -n crosscheck python=3.11 -y
conda activate crosscheck
pip install -e ".[dev]"
cp .env.example .env
```

Required in `.env`:

```bash
SEC_USER_AGENT="CrossCheck Your Name you@domain.com"
GOOGLE_API_KEY=...
QDRANT_ENDPOINT=...
QDRANT_API_KEY=...
PINECONE_API_KEY=...
```

Optional: `CROSSCHECK_EMBEDDING_DEVICE=mps`, `CROSSCHECK_RERANK_BACKEND=pinecone`.

### Run the pipeline

Companies and quarters to fetch are listed in `data/manifests/companies.yml`. Later stages discover files already on disk.

```bash
python scripts/fetch_corpus.py --year 2025
python scripts/build_chunks.py --year 2025
python scripts/build_indices.py --corpus filings --force --batch-size 32
python scripts/extract_claims.py --year 2025 --n 6
python scripts/run_nli.py --ticker AAPL --year 2025 --quarter Q1
```

### Golden eval

```bash
python scripts/eval/run_golden_eval.py --full
python scripts/eval/backfill_golden_reports.py
python scripts/eval/recompute_golden_metrics.py \
  --out-dir data/runs/golden/eval_20260827_074408
```

`--full` scores every golden claim (8 per period). The default mini sample is 2 Consistent + 1 Contradictory + 1 Unverifiable per period.

### Demo and tests

```bash
streamlit run streamlit_app.py
python -m pytest tests/ -q
```

The Demo tab reads `data/reports/golden/` and `data/runs/golden/`. About describes the pipeline and metrics.

## Key findings

1. **NLI is strong on this set.** 91.9% label accuracy overall (147/160), 89.2% on Consistent and Contradictory claims (107/120), and 100% on Unverifiable (40/40).
2. **Retrieval isn't measured yet.** A first passage-token rule that required every extracted number, including “Item 2”, was too strict (40.8%). The current rule looks for the figures in the NLI reasoning instead of the retrieved passages and is too loose: the claim text alone passes 116 of 120. Scoring retrieval needs hand-marked evidence passages per claim; that is in progress.
3. **Most of the 13 label errors come from three places.** Q4 claims need the full year minus nine months across two filings (5 of the 6 Consistent claims wrongly called Unverifiable). Two Amazon claims lost “excluding foreign exchange” in extraction, so the golden label was wrong, not the judge. Others are arithmetic: an altered total whose parts were right got through, and $30B passed for $31.4B.

## Golden eval results

Run `eval_20260827_074408`. Live retrieve + Gemini NLI on 160 FY2025 claims (5 companies × 4 quarters × 8: 4 Consistent, 2 Contradictory, 2 Unverifiable). Reranker: Pinecone `bge-reranker-v2-m3`. Proxy figures use the evidence-in-reasoning rule above.

| Metric                            | Result              |
| --------------------------------- | ------------------- |
| NLI accuracy (all)                | **91.9%** (147/160) |
| NLI accuracy (C/X)                | **89.2%** (107/120) |
| Unverifiable NLI                  | **100%** (40/40)    |
| Evidence-in-reasoning proxy (C/X) | 95.8% (115/120)     |

### Proxy × NLI (C/X only)

| Bucket            | Count |
| ----------------- | ----: |
| both_ok           |   104 |
| nli_hallucination |    11 |
| lucky_nli         |     3 |
| both_fail         |     2 |

### Confusion matrix (counts)

| Expected \ predicted | Consistent | Contradictory | Unverifiable |
| -------------------- | ---------- | ------------- | ------------ |
| Consistent           | 69         | 5             | 6            |
| Contradictory        | 2          | 38            | 0            |
| Unverifiable         | 0          | 0             | 40           |

Period reports: `data/reports/golden/{year}/{TICKER}/`. Aggregates: `data/runs/golden/eval_20260827_074408/` (`summary.csv`, `confusion_matrix.csv`, `error_buckets.csv`, `per_claim.csv`, `metrics.json`).
