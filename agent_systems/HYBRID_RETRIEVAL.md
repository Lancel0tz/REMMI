# REMMI agent hybrid retrieval

New `org_remmi*` sandboxes use `memory/search.py` as a **client**, backed by
`agent_systems.hybrid_service`. The model process stays outside the per-question
workspace and shares loaded models/indexes across queries and agents. It reads
only memory and raw media, never QA files or gold labels.

The reconstructed default pipeline follows the retrieval section of `palm2026/main.tex` and
the frozen configuration documented in `dissertation/Chapter4/chapter4.tex`:

- metadata + BM25 + MiniLM-L6 dense text + CLIP ViT-L/14 image retrieval;
- `HybridRetriever` weighted RRF, using `config/best_routing_config_hard.json`
  by default (`--split standard` selects `best_routing_config.json`);
- adaptive vision weight 0.25 for visual hints, 0 otherwise, funded from dense;
- Qwen3-Reranker-4B rescores the fused top 20; default output is top 10.

The retained offline driver uses **MiniLM-L6**. This is the reconstruction default;
the unavailable server's exact checkpoint cannot be independently verified.
`--text-model` can select another sentence-transformers-compatible model, but
that is a different experimental configuration. The default reranker truncation
is 512 tokens, matching `scripts/eval_with_best_config_complete.py`.
The original BO configs were tuned on the reporting splits; this integration
does not change that evaluation limitation or establish new benchmark scores.

## Reconstruction status

The author recalls a hybrid service on the previous, unavailable server. The
surviving local sandboxes have BM25-only tools; they do not establish what ran
on that server. `config/paper_hybrid_runtime.json` is an explicit reconstruction
from retained drivers/BO configs, not a recovered historical snapshot. Its
model/routing defaults are shared by the service and `scripts/run_paper_pipeline.py`.

To restore both paper modes without touching historical directories:

```bash
python3 scripts/restore_agent_hybrid.py
```

This prepares `agent_systems/restored_hybrid/org_remmi9` (REMMI) and
`agent_systems/restored_hybrid/org_remmi8` (REMMI-SCAFFOLD), each with a
`reconstruction.json`. Start one service over the v9 memory directory; the two
roots have the same memory identity. Run an agent with, for example:

```bash
python3 -m agent_systems.hybrid_service \
  --memory-dir agent_systems/restored_hybrid/org_remmi9/memory \
  --image-root data/raw_memory/image --video-root data/raw_memory/video --device cuda
# Separate terminal, after the service prints Ready:
AGSYS_MEMORY_MODE=org_remmi9 \
AGSYS_EVAL_ROOT=agent_systems/restored_hybrid/org_remmi9 \
AGSYS_RUN_TAG=hybrid-reconstructed-r1 AGSYS_CODEX_MODEL=gpt-5.5 \
bash agent_systems/scripts/codex/run_codex.sh
```

For the scaffold, use `org_remmi8` for both mode and root. `org_dynamic` is the
native-search-only timeline control; it does not use this service. Each new
question run saves `output/retrieval_backend.json` with the live service's
identity and effective parameters; pre-existing answers are not relabelled.

## Prepare and run

Use a Python environment with the repository retrieval dependencies installed
(including `rank-bm25`, torch, sentence-transformers, and a transformers version
supporting Qwen3, e.g. >=4.51). A CUDA host is recommended for the 4B reranker.
Model weights are downloaded by the existing model loaders unless cached.

From the repository root, create a **new** sandbox (keep previous runs intact):

```bash
export AGSYS_MEMORY_MODE=org_remmi9
export AGSYS_EVAL_ROOT=agent_systems/eval_root_hybrid
export AGSYS_RETRIEVAL_ENDPOINT=http://127.0.0.1:8765/search
python3 agent_systems/prepare_sandbox.py
```

Start the model service on the same host, in a separate terminal:

```bash
python3 -m agent_systems.hybrid_service \
  --memory-dir agent_systems/eval_root_hybrid/memory \
  --image-root data/raw_memory/image \
  --video-root data/raw_memory/video \
  --split hard --device cuda
```

Use the actual raw media roots for your installation. Missing raw media causes
startup failure rather than silently dropping the vision channel. Wait for
`Ready`, then check and run the agent with the same environment variables:

```bash
python3 agent_systems/eval_root_hybrid/memory/search.py --health
bash agent_systems/scripts/codex/run_codex.sh
```

For another host, set `AGSYS_RETRIEVAL_ENDPOINT` **when preparing the sandbox**
and make that address reachable from the runner. The server defaults to
loopback; `--host` can change the bind address. This is a trusted-host service,
with no built-in authentication/TLS; use an SSH tunnel for remote GPU access.
The prepared `search_config.json` stores the endpoint, so isolated environments
do not depend on forwarding host environment variables.

Codex enables sandbox network access for hybrid workspaces. This grants network
access at the sandbox level, not an endpoint-only firewall rule; the prompts
permit only the configured memory service through `search.py`. The Linux bwrap
runners retain their existing shared network namespace. Codex/Pi/Claude Code/
OpenCode copy the complete search bundle; OpenClaw already copies all memory.
All runners preflight the service before running REMMI questions.

Old prepared sandboxes contain the old BM25 executable. Rebuild into a new root;
the runner rejects legacy REMMI sandboxes that lack `search_config.json`.
Existing evaluation results and prepared roots are not migrated automatically.

## Implementation details accompanying Appendix B

Appendix B provides a brief overview and links here for the full configuration.
The values below describe the released reconstruction, whose provenance and
historical limitations are stated above.

### Models and retrieval budgets

The shared [runtime profile](../config/paper_hybrid_runtime.json) specifies:

| Component | Released setting |
|---|---|
| Dense encoder | `sentence-transformers/all-MiniLM-L6-v2` |
| Visual encoder | `openai/clip-vit-large-patch14` |
| Reranker | `Qwen/Qwen3-Reranker-4B` |
| Reranker maximum input length | 512 tokens |
| Reranking candidate count | 20 |
| Default returned item count | 10 |

### Fusion weights, tuning, and routing

Weighted reciprocal-rank fusion assigns each item `sum_c w_c / (60 + rank_c)`.
Weights are not normalised to sum to one and are not percentages.

| Split | Metadata | BM25 | Dense | Visual | BO trials | Stored optimisation R@10 |
|---|---:|---:|---:|---:|---:|---:|
| Standard | 0.19 | 0.39 | 0.56 | 0.05 | 50 | 0.775 |
| Hard | 0.11 | 0.28 | 0.72 | 0.12 | 30 | 0.385 |

Sources: [Standard BO output](../config/best_routing_config.json) and
[Hard BO output](../config/best_routing_config_hard.json). The recall values are
recorded optimisation scores, not new measurements of the reconstructed service.
BO optimised R@10 on each reporting split; these are within-split tuning results,
not held-out estimates of weight-selection performance. The retrieval configuration
is subsequently held fixed across tool-equipped organisation conditions.

The table contains stored weights **before** adaptive routing. The deterministic
runtime router detects visual cues using regular expressions for photo/image/video/
screenshot/selfie terms and a predefined vocabulary of objects and scenes. It sets
the visual weight to 0.25 for matching queries and 0 otherwise, then subtracts that
assigned weight from the stored dense weight with a lower bound of zero. Metadata
and BM25 weights remain unchanged. Exploratory signal thresholds in the BO JSON
files are not used by this released routing rule.

### Channel implementation

- Metadata matching uses month-name and numeric-date patterns and capitalised-token
  location hints. The retained driver supplies no gazetteer. Soft metadata scoring
  does not itself exclude non-matching items; explicit CLI filters restrict candidates.
- BM25 uses `rank_bm25.BM25Okapi` with `k1=1.5`, `b=0.75`, and `epsilon=0.25`.
  Tokens are lowercased `[A-Za-z0-9]+` matches, without stemming or stopword removal.
  Indexed text concatenates the SGM text with timestamp, location, and subject.
- Dense encoding augments text with item ID, timestamp, location, and short caption.
  Both dense and CLIP embeddings are L2-normalised. Videos use their first extracted
  frame; CLIP images use the processor's 224×224 input. Items without a valid image
  use a zero vector rather than a visual embedding.
- The offline evaluator retains up to 200 fused candidates for recall reporting
  and reranks the first 20. The agent service returns ten items by default.
- The paper's `Search/Q` and `Inspect/Q` columns count item-search and record-inspection
  calls, respectively. The scaffold requests inspection through projected records.

## CLI behavior and provenance

```bash
python3 memory/search.py "photos of a red bicycle" "cycling trip" --top-k 10
python3 memory/search.py "booking confirmation" --type email --start 2023-01-01
python3 memory/search.py --show id1,id2 --full
```

Each positional query is searched independently. The command accepts `--top-k N`,
`--start YYYY-MM-DD`, `--end YYYY-MM-DD`, `--city <substring>`, and
`--type image|video|email|any`. Each result exposes rank, score, item ID, type,
timestamp, city, a text snippet, and a score-kind label. Optional `--events`
searches event titles; `--event <id>` lists an event's members when a local
`organized_memory.json` index is available.

Explicit date/city/type filters are applied before choosing the top-20 candidate
pool. A request above 20 returns the reranked first 20 followed by the RRF tail
(up to 200); these extra results are not all reranked. The last output column
labels each score `reranker` or `rrf`; scores across stages are not comparable.
`--show`, `--event` and `--events` stay local. `--show --full` means the
expanded **projection**, not an untruncated source record: caption 400 characters,
OCR 600, email detail 500 (the indexed email text separately retains 600 detail
characters), location 160, tags/entities 10 each. It does not recover omitted fields. Event-title search is a separate
BM25 convenience index, not the four-channel item retriever.

`--health` reports loaded model names, effective weights, channels, and the
SHA-256 identity of the full memory input files. Save this JSON alongside a run
when recording experimental provenance. Every query verifies the same memory
identity; mismatched sandboxes, unreachable services, or failed model inference
produce a nonzero exit. There is no sparse-only fallback. Embedding caches also
include rendered SGM and media file path/size/mtime identity.

## Tests

```bash
python3 -m unittest agent_systems.test_hybrid_search remmi.test_hybrid_retriever -v
```

The integration tests use the real hybrid fusion, deterministic neural-channel
and reranker doubles, an actual localhost HTTP server, and a copied standalone
CLI. They cover batching, routing, candidate size/order, filters, corpus
mismatch, service failure, and local record lookup. They do not download models
or substitute for a GPU inference smoke test.
