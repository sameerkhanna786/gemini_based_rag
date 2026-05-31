# Gemini PDF RAG Starter

A small, standalone Python project that shows students how to build a Retrieval
Augmented Generation (RAG) workflow over local PDFs.

This repo is intentionally simple:

- PDF text is extracted with `pypdf`.
- Chunks are sentence-aware, page-aware, and overlap enough for context continuity.
- Retrieval uses a local TF-IDF index, so it runs on a laptop or Hugging Face Space
  without GPUs, vector databases, model downloads, or embedding API quota.
- Gemini is used only for final grounded answer generation.
- The model is instructed to answer only from retrieved chunks and to cite each
  factual claim with context labels like `[C1]`.

The fetal brain MRI papers in this workspace are an example corpus. The code itself is
generic enough to reuse with other PDF folders.

## What Gets Committed

The repo commits a ready-to-use teaching corpus:

- source code, manifests, tests, and JSON reports
- canonical PDFs under `papers/REF_###.pdf`
- the numbered corpus view under `papers/numbered/`
- the rebuilt lightweight TF-IDF index under `vector_db/fetal_mri/`

It does not commit:

- `.env.local` or any API key
- ad hoc duplicate publisher downloads with non-canonical filenames
- scratch indexes outside `vector_db/fetal_mri/`

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env.local
```

Edit `.env.local` and set:

```bash
GEMINI_API_KEY=your_key_here
GEMINI_GENERATION_MODEL=gemini-2.5-flash-lite
RAG_RETRIEVAL_BACKEND=tfidf
RAG_INDEX_DIR=vector_db/fetal_mri
```

## Add PDFs

Put PDFs in a local `papers/` directory. Filenames that match manifest IDs produce cleaner
citations:

```text
papers/
  REF_002.pdf
  REF_003.pdf
  REF_014.pdf
```

For this example corpus, `papers/numbered/` is a numbered-only view of the canonical
reference PDFs. It is committed so the included index can be used immediately.

## Download Open PDFs

The manifest for the numbered reference list is:

```text
data/numbered_reference_manifest.json
```

Best-effort download of open/direct PDFs:

```bash
python3 -m fetal_rag fetch-references \
  --manifest data/numbered_reference_manifest.json \
  --pdf-dir papers \
  --report data/numbered_pdf_download_report.json
```

The fetcher does not bypass paywalls, login walls, or bot-gated publisher pages. Failures are
recorded in the report so you can add PDFs manually if you have access and permission.

If you download publisher-named PDFs manually, add their mapping to
`data/pdf_aliases.json` and refresh the canonical numbered corpus:

```bash
python3 scripts/sync_numbered_papers.py
```

## Build The RAG Index

```bash
python3 -m fetal_rag build \
  --pdf-dir papers/numbered \
  --index-dir vector_db/fetal_mri \
  --manifest data/numbered_reference_manifest.json \
  --retrieval-backend tfidf
```

Default chunking is designed for RAG:

- `chunk_words=450`
- `overlap_words=80`
- sentence-aware boundaries when possible
- long table-like text is split so chunks stay bounded
- every chunk stores source ID, source title, page range, word count, and strategy metadata

Committed index files:

```text
vector_db/fetal_mri/chunks.jsonl
vector_db/fetal_mri/tfidf_vectors.jsonl
vector_db/fetal_mri/tfidf_meta.json
```

Check the index:

```bash
python3 -m fetal_rag health --index-dir vector_db/fetal_mri
```

## Retrieve Before You Generate

Use retrieval-only mode to see whether the right PDF chunks are found:

```bash
python3 -m fetal_rag retrieve \
  "What ventricular width is considered normal in fetal MRI?" \
  --index-dir vector_db/fetal_mri \
  --top-k 5
```

This is the most useful debugging step in a RAG project. If retrieval is wrong, the LLM answer
will usually be wrong too.

## Ask Gemini With Retrieved Context

```bash
python3 -m fetal_rag ask \
  "What ventricular width is considered normal in fetal MRI?" \
  --index-dir vector_db/fetal_mri \
  --top-k 6 \
  --show-context
```

The answer prompt tells Gemini to:

- use only retrieved PDF excerpts and optional calculator data
- cite factual claims with `[C1]`, `[C2]`, etc.
- say evidence is insufficient when the retrieved chunks do not support an answer
- avoid patient identifiers

## Use From Python

```python
from fetal_rag import TfidfRagEngine

engine = TfidfRagEngine.from_index("vector_db/fetal_mri")

answer = engine.answer(
    "What ventricular width is considered normal in fetal MRI?",
    top_k=6,
)

print(answer.answer)
for context in answer.contexts:
    print(context.rank, context.chunk.citation_label(), context.score)
```

## Evaluate The RAG

The project includes a small grounded QA evaluator. It reads questions from
`data/qa_eval_questions.json` and can run in two modes:

- deterministic mode checks that expected source PDFs were retrieved and required facts
  are present in the retrieved PDF chunks
- optional live mode asks Gemini, then checks citations and required answer facts

Run deterministic retrieval and context-fact checks:

```bash
python3 scripts/evaluate_grounded_qa.py \
  --retrieval-only \
  --validate-context-terms \
  --index-dir vector_db/fetal_mri \
  --questions data/qa_eval_questions.json \
  --report data/qa_eval_retrieval_only_report.json
```

Run full LLM checks:

```bash
python3 scripts/evaluate_grounded_qa.py \
  --index-dir vector_db/fetal_mri \
  --questions data/qa_eval_questions.json \
  --report data/qa_eval_live_report.json
```

The script sleeps between LLM calls by default to stay friendlier to free-tier rate limits.
Free-tier Gemini quota can still stop the live evaluation; the deterministic retrieval/context
check is the committed CI-friendly gate.

Run the full corpus audit:

```bash
python3 scripts/audit_corpus.py
```

## Current Example Corpus Status

Current local reports show:

- 49 numbered references in the manifest
- 44 PDFs committed locally
- 44 PDFs chunked successfully
- 930 chunks in the rebuilt TF-IDF index
- 21,665 TF-IDF vocabulary terms
- title-based retrieval validation passed 44/44 checks
- deterministic grounded QA retrieval/context validation passed 10/10 checks
- no live Gemini calls are required for the committed test suite
- 5 references remain unresolved: `REF_020`, `REF_029`, `REF_036`, `REF_039`, `REF_044`

Detailed reports:

```text
data/corpus_summary.json
data/numbered_pdf_coverage_report.json
data/numbered_pdf_download_report.json
data/retrieval_validation_report.json
data/qa_eval_report.json
data/qa_eval_retrieval_only_report.json
```

## Hugging Face Spaces

This repo can run as a Docker Space.

1. Create a Hugging Face Space with SDK set to Docker.
2. Add `GEMINI_API_KEY` as a Space secret.
3. Set `RAG_INDEX_DIR=vector_db/fetal_mri`.
4. Set `RAG_RETRIEVAL_BACKEND=tfidf`.
5. Use the committed `vector_db/fetal_mri` index, or rebuild it in the Space if you change
   the PDFs.

The web app entrypoint is `app.py`, served on port `7860`.

## Development Checks

```bash
python3 -m unittest discover -s tests
python3 -m compileall fetal_rag tests scripts
python3 -m fetal_rag health --index-dir vector_db/fetal_mri
python3 scripts/audit_corpus.py
```

The unit tests do not call Gemini. The live evaluator is opt-in because it uses live API
quota.

## Notes For Students

Good RAG systems are mostly retrieval systems. Start by checking chunks and retrieval before
changing prompts. A practical loop is:

1. Put a small set of known PDFs in `papers/`.
2. Build the TF-IDF index.
3. Run `retrieve` for questions whose source paper you know.
4. Adjust chunk size or filenames/manifest metadata if retrieval is poor.
5. Only then call `ask` and evaluate the generated answer.
