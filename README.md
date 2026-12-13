# RAG Pipeline Grid Search

Systematic comparison of RAG pipeline hyperparameters over a corpus of
corporate annual reports: **chunking strategy × embedding model × retrieval
method**, scored with standard IR metrics, with the best configuration
identified by grid search.

**Corpus:** [Enterprise RAG Challenge](https://www.kaggle.com/datasets/rrr3try/enterprise-rag-markdown)
(TimeToAct, Feb 2025) — 100 annual reports (SEC 10-Ks and international),
shipped as both PDFs and Docling markdown conversions, plus `subset.json`
metadata and 100 human-authored questions.

---

## Setup

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt_tab')"

# Download the dataset (~534 MB, extracts to ~728 MB)
python -c "import kagglehub; print(kagglehub.dataset_download('rrr3try/enterprise-rag-markdown'))"

cp .env.example .env     # add OPENAI_API_KEY
```

## Usage

```bash
python run.py corpus                  # show the document subset
python run.py parsers --n-docs 5      # compare PDF extraction libraries
python run.py grid --mock             # verify the pipeline offline, no API cost
python run.py grid                    # the real run
python run.py real                    # counter-test on human questions
python tests/test_metrics.py          # metric correctness
```

Useful flags: `--n-docs`, `--n-qa`, `--chunking`, `--embedding-models`,
`--include-table-aware`, `--parser`, `--no-cache`.

---

## Architecture

![Architecture](docs/architecture.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart LR
    subgraph ING["Ingestion"]
        PDF[("100 annual reports<br/>PDF + Docling markdown")] --> PARSE["parsing<br/>pdfplumber · pypdf · pymupdf · docling"]
        PARSE --> CHUNK["chunking<br/>fixed_256 · fixed_512 · sentence · semantic"]
    end
    subgraph EMB["Embedding"]
        CHUNK --> EMBED["embedding<br/>text-embedding-3-small / large"]
        EMBED --> CACHE[("content-addressed<br/>cache")]
        EMBED --> FAISS[("FAISS IndexFlatIP")]
    end
    subgraph QA["Ground truth"]
        CHUNK --> QAGEN["qagen<br/>Instructor + LLM"]
        QAGEN --> GOLD[("QA pairs +<br/>gold chunk ids")]
    end
    subgraph RET["Retrieval"]
        GOLD --> Q["questions"]
        Q --> BM25["BM25"]
        Q --> VEC["vector"]
        FAISS --> VEC
        BM25 --> RRF["hybrid (RRF, k=60)"]
        VEC --> RRF
    end
    subgraph EVAL["Evaluation"]
        BM25 & VEC & RRF --> MET["metrics<br/>Recall@K · P@K · MRR · MAP · NDCG"]
        GOLD --> MET
        MET --> REP["report<br/>leaderboard + best config"]
    end
    GRID{{"grid.py: 4 chunking × 2 embedding × 3 retrieval = 24 runs"}} -.->|"drives"| CHUNK & EMBED & RET
```

</details>

```
Ingestion    PDFs ──> parser (pdfplumber | pypdf | pymupdf | docling)
                 └──> 4 chunking strategies ──> chunks + metadata + char spans

Embedding    chunks ──> text-embedding-3-{small,large} ──> FAISS IndexFlatIP
                        (content-addressed cache, batched + threaded)

QA           chunks ──> Instructor + LLM ──> QA pairs w/ gold chunk ids
                        (one question set per chunking config)

Retrieval    questions ──> BM25 | vector | hybrid (RRF) ──> ranked chunk ids

Evaluation   ranked ids + gold ids ──> Recall@K, Precision@K, MRR, MAP, NDCG@K
                                   ──> leaderboard + best configuration
```

`src/rag_grid/` — `config` (grid definition) · `corpus` · `parsing` ·
`chunking` · `embedding` · `store` · `qagen` · `retrieval` · `metrics` ·
`grid` · `report`

### Grid

| Axis | Values | Count |
|---|---|---|
| Chunking | `fixed_256_50`, `fixed_512_100`, `sentence_512`, `semantic_p90` | 4 |
| Embedding | `text-embedding-3-small`, `text-embedding-3-large` | 2 |
| Retrieval | BM25, vector, hybrid (RRF) | 3 |

**24 experiments.** A 5th chunking config, `table_aware_512`, is available via
`--include-table-aware` (30 experiments).

Loop nesting matters: retrieval methods reuse a built index, so the grid costs
**8 index builds, not 24**.

```
for chunking:              # chunk once, generate QA once
    for embedding:         # build FAISS index once   <- the expensive step
        for retrieval:     # free
            evaluate
```

---

## Defaults, and why

| Setting | Default | Rationale |
|---|---|---|
| Documents | **12**, stratified by industry | Corpus skews Financial Services 23 / Tech 21 / Healthcare 17 of 100; round-robin keeps the tail represented. 12 docs ≈ 33k chunks of distractors while keeping embedding spend and index size sane. |
| QA per config | **120** | The spec floor of 20 gives roughly ±0.05–0.08 standard error on MRR — too coarse to rank 24 configs. 120 is still cheap. |
| Grid source | **`docling` markdown** | Table structure survives. On raw PyMuPDF text only 29 of 4,872 chunks classify as tabular, versus 2,318 from markdown — and `table_aware` has no tables to preserve at all. Since 58% of the real questions are numeric, losing tables discards the corpus's main signal. The PDF-extraction comparison is its own deliverable (`run.py parsers`). |
| Semantic boundary model | **pinned to `3-small`** | Semantic chunking needs embeddings to find breakpoints. Letting that vary with the embedding axis would entangle two factors and break the factorial design. |
| FAISS index | **`IndexFlatIP`**, L2-normalized | Exact search. HNSW would inject approximate-nearest-neighbour error into the very effects being measured. |
| Fusion | **RRF**, k=60 | Rank-based, so BM25 scores never need normalising against cosine similarities. |

---

## PDF extraction comparison

`python run.py parsers --n-docs 2 --no-cache`, scored against the bundled
Docling markdown as a silver standard:

| parser | numeric recall | table row recall | word validity | broken/1k words |
|---|---|---|---|---|
| pymupdf | 0.997 | **0.104** | 0.984 | 0.6 |
| pypdf | 0.997 | 0.486 | 0.984 | 0.6 |
| pdfplumber | 0.997 | **0.500** | 0.984 | 0.3 |

These are native-text PDFs — checkbox glyphs survive conversion intact — so
all three recover essentially every digit (a 3-way tie at 0.997, spread
0.0000). Character counts agree to within 1.4%.

**The discriminator is layout, not content.** PyMuPDF recovers the numbers
while destroying the tabular structure around them (0.104 vs 0.500 row
recall). On this corpus that is the difference between retrieving
`| 1,234 | 5,678 |` with its column header and fiscal year attached, and
retrieving two orphaned figures. Ranking parsers on numeric recall alone would
call this a tie and pick arbitrarily; `run.py parsers` tie-breaks on table row
recall and recommends **pdfplumber**, at roughly 3× pypdf's runtime and far
slower than PyMuPDF.

Timings are only valid with `--no-cache` — parsed text is cached to disk, so a
warm run reports 0.0s for everything.

---

## Reading the results

Three things the leaderboard does not say on its own.

### 1. The four primary metrics are one metric

With exactly one gold chunk per question:

- AP for a single relevant item at rank *r* = precision@*r* = **1/r** = RR,
  so **MAP is mathematically identical to MRR**
- **NDCG@5** = 1/log₂(*r*+1) — a monotone transform of the same rank
- **Recall@5** = fraction with *r* ≤ 5
- **Precision@K** = Recall@K / K, hence capped at 1/K

All four are views of the rank distribution of the gold chunk. The spec's own
reference table shows it: MRR 0.963 and MAP 0.963 are the same number.
`tests/test_metrics.py::test_reference_reconstruction` reproduces the full
reference row (MRR 0.963 / NDCG@5 0.975 / Recall@5 1.000) from a single
assumption — ~93% of questions at rank 1, the remainder at rank 2 — which is
what those numbers encode.

Report all four; don't optimise them separately.

### 2. Scores compare within a chunking config, not across

Each chunking config is scored on QA generated from **its own** chunks, so the
gold chunk is known by construction and no annotation is needed. The cost is
that each config faces a different question set:

| Comparison | Valid | Why |
|---|---|---|
| Best embedding model | ✅ | Same questions, same chunks |
| Best retrieval method | ✅ | Same questions, same index |
| Best chunking strategy | ❌ | Different question sets — a score gap conflates pipeline quality with question difficulty |

To make the chunking row meaningful you need one **shared** question set,
mapped to each config's chunks by character-span overlap. Every chunk carries
`start_char`/`end_char` for exactly that purpose; the mapping itself is not
implemented.

### 3. Corpus size is an uncontrolled difficulty knob

Fewer documents means fewer distractors means higher MRR. The document count
is printed in every report and stored in `results/grid_results.json`.
Comparing against another implementation is only meaningful at equal
document count.

### Diagnostics to check first

- **`q/gold lexical overlap`** — how much question vocabulary is copied from
  its gold chunk. Above ~0.6 is flagged, and means a BM25 win reflects
  vocabulary overlap rather than retrieval quality. The generator is
  instructed to paraphrase for this reason.
- **Content-type breakdown** — MRR split by whether the gold chunk is prose,
  table, or mixed. Fixed-size chunking orphans table header rows, so a
  retrieved chunk reads `| 1,234 | 5,678 |` with no column labels or fiscal
  year: retrieval scores a hit while the answer is unusable. Averaging hides
  this; `table_aware_512` is the control.
- **Paired bootstrap** — vector vs BM25 on per-question scores. Valid because
  the question set is identical within a chunking config. Differences inside
  the confidence interval are noise.

### Expected outcome

`fixed_256_50` should win — 256 characters is ~40 words, which gives a
question nowhere to draw vocabulary from except its gold chunk, making
retrieval near-trivial. Watch for `3-small` matching or beating `3-large`:
that is a ceiling effect, not evidence about the models. `python run.py real`
exists to check the winner against questions it cannot have been tuned to.

---

## Cost

Embedding dominates. The corpus is 66.6M characters (~16.6M tokens by char/4,
likely 20–25M actual — dense digits and pipes tokenize worse than prose;
measure with `tiktoken` before committing). Per (chunking × model) pass costs
roughly the corpus token count × ~1.15 for overlap.

At the 12-document default that is ~2.5M tokens per pass, ~20M across the
grid. `text-embedding-3-large` is several times `3-small` per token and
dominates the bill — check current pricing rather than trusting an estimate
here. Every vector is cached by `hash(text + model + dimensions)`, so reruns
are free for already-embedded chunks.

Index size: `3-large` is 3,072-dim, so 33k chunks ≈ 400 MB per index, one per
chunking config.

## Known limitations

- The shared cross-chunking question set (§2) is not implemented, so the
  chunking axis of the leaderboard is not a fair comparison.
- `run.py real` measures document-level routing only. The 100 human questions
  ship without answers, so chunk-level IR metrics on them would require
  annotating evidence spans (~2–4 hours).
- Turbopuffer is implemented but not wired into the grid; with identical
  embeddings it returns the same ranking as FAISS modulo ANN parameters.
- `table_aware` chunking requires markdown input and falls back to sentence
  chunking per document when no pipe tables are present.
