# Qwen3.5-0.8B on Ascend 910 — training, serving, and a grounded science skill

This repository adapts **Qwen3.5-0.8B** (24 text layers: 18 GatedDeltaNet
linear-attention + 6 full-attention; 0.8B parameters) to **Ascend 910** with
MindSpeed-MM FSDP2 training, a KV-cache/batched OpenAI-compatible server, and an
Agent Skill for automated NPU migration/deployment and a grounded scientific
idea-stage workflow. It also contains the verification artifacts from the 2026
C4-AI Ascend track.

The guiding rule is simple: **only quote numbers that a command in this repo
can reproduce.** The older AI-generated reports in the git history are not
sources of truth; the corrected numbers are in `reports/`.

## 获奖与公开发布

| 项 | 内容 |
|---|---|
| 赛队名称 | 不可思议 |
| 作品名称 | 不可思议sciforge（GitCode 显示名；Slug 为 `bukesiyi-sciforge`） |
| 参赛学校 | 天津商业大学 |
| 获奖等级 | 第九届（2026）中国高校计算机大赛—人工智能创意赛 · 昇腾 AI 创新大赛 **全国总决赛三等奖** |

- **获奖作品开源仓（推荐入口）**：<https://gitcode.com/GewisLab/bukesiyi-sciforge>
- **CANN 社区竞赛仓 PR**：<https://gitcode.com/cann/cann-ops-competitions/merge_requests/3620>
- **本开发 / 归档仓**：<https://atomgit.com/GewisLab/qwen3_5_0.8B_ascend>

本仓保留开发与归档过程中的历史目录名、报告和原始产物；正式对外发布以
`GewisLab/bukesiyi-sciforge` 为准。两个仓的 `main` 分支都是可审计的最终交付。

## Verified results (2026-10-23)

> A 5-page summary PDF with all final numbers: `reports/final/FINAL_REPORT.pdf`;
> the 3-page write-up is `reports/FINAL_REPORT_2026.md` / `.pdf`.
> The two submission reports are `reports/PRECISION_REPORT.md` and
> `reports/PERFORMANCE_REPORT.md`.

| Item | Result | Evidence |
|---|---|---|
| End-to-end training A/B | **5.25x** (eager 4787.6 ms → Triton 912.1 ms steady median, 60 iters, same 2-chip host; recipe-level) | `reports/experiments/training_gdn_triton_vs_eager.json` |
| Triton GDN vs eager | **10.56x median** (16.60 → 1.57 ms, B=1,T=1024,H=16,dk=dv=128; cross-session 9.8–11.5x), rel_l2 4.99e-4 | `tests/triton/gdn_bench.py`, `gdn_eager_vs_triton.py` |
| Triton GDN decode vs eager | **5.78x** at 1 token (0.633 → 0.110 ms), 9.38x at 2, 12.78x at 4; out cos 0.99999 | `tests/triton/fused_recurrent_bench.py` |
| Triton causal_conv1d vs eager | **0.92x (slower)**, not the old 1.85x; correctness fix only | `tests/triton/gdn_bench.py` |
| Fused RMSNorm / RoPE / SiLU | **2.67x / 3.98x / 1.11x**, all max_abs 0.0 vs CPU | `tests/triton/fused_operator_tuning.py` |
| FlashAttention causal fix | cos 1.0 (was 0.518 with `sparse_mode=3`), 1.09x vs SDPA | `reports/final/fused_operator_tuning.json` |
| KV cache, batch 1, in-process | 4.13 → **26.14 tok/s** decode (6.3x) | `reports/final/kv_cache_benchmark.json` |
| KV cache, HTTP batch 1 / 8 | bf16 short-prompt **22.4 / 166.2 tok/s** aggregate; historical fp32 **16.2 / 116.4** | `reports/experiments/SERVING_BF16.md`, `kv_cache_notes.md` |
| Long context + quality | **250k prompt** prefill **14.84 s** (16,860 tok/s) steady-state, 47.3 GB after run with bf16; 262k NIAH 4/4; eager historical 70.83 s | `reports/experiments/long_context_prefill_bf16.json`, `reports/final/niah.json` |
| Official 100-iter multimodal run (final env) | loss **1.925482 → 1.448867**, steady median **735.5 ms** (official 1.924621 → 1.448866) | `reports/final/precision_100iter_final.log` |
| End-to-end HF logits (final model) | cosine **0.999797**, rel_l2 **1.32%**, top-1 **93.5%**, top-5 **1.0** (bf16) | `reports/migration/run-003/hf_alignment.json` |
| COCO official caption (200 images) | base → **caption SFT**: BLEU-4 **0.1277 → 0.2037**, ROUGE-L **0.4066 → 0.4485**, CIDEr **0.4090 → 0.5724** | `reports/final/COCO_EVAL.md`, `coco_official_caption.json` |
| App-idea SFT (final app model) | Chinese 25 held-out groups: survey ref-token-F1 **0.269 → 0.491**; critic verdict match **0.792 → 0.833** | `reports/final/AGENTIC_EVAL.md`, `agentic25_appidea.json` |
| arXiv retrieval + DOI | live query → 8 real papers, DOI from arXiv API; per-run provenance cache (query + timestamp), no committed DOI corpus | `scripts/retrieval/fetch_arxiv.py`, `.runs/retrieval/`, `reports/experiments/retrieval/*.json` |
| Learned verifier (decision model) | pairwise **0.852** vs 0.669 mechanical; top-3 recall **0.92** vs 0.72 (25 held-out groups) | `reports/experiments/VERIFIER.md`, `verifier_heldout_metrics.json` |
| HTTP concurrency scaling (27-token prompt, 32 new, bf16/Triton) | c1 / c4 / c8 = **33.89 / 124.29 / 241.32 tok/s** aggregate | `reports/migration/run-003/MIGRATION_REPORT.json` (`http_benchmark`) |
| Concurrency scaling c1/c2/c4/c8/c16, cap 8 vs 16 | c1–c8 no measurable difference; c16 cap 16 **424.48** vs cap 8 241.49 tok/s (cap 8 queues) | `reports/experiments/conc_ab.json` |
| Public scientific benchmarks (full) | app-idea SFT beats base on ROUGE-L for all four: SciTLDR .1936→**.2137**, QASPER .0403→**.1311**, proposals .1304→**.1408**, OpenReview .1218→**.1507**; QASPER token-F1 .0497→**.1557** | `data/eval/`, `reports/final/FULL_BENCHMARKS.md` |
| **server.py --mtp (batch 1)** | 31.30 → **44.48 tok/s**, TPOT 28.5 → **19.1 ms**, 84.1% acceptance, 64/64 token equivalence; batch>1 falls back | `reports/final/SERVER_MTP.md` |
| **Migration Skill (`qwen35-ascend-migrate` v1.1)** | env gate + NPU load **228.07 s**（冷编译缓存）+ smoke **0.11 s** + HF cosine **0.999797** / rel_l2 **1.32%** / top-1 **93.5%** / top-5 **1.0** + operator **5 passed** + HTTP c1/c4/c8 **33.89 / 124.29 / 241.32 tok/s (bf16)** | `reports/migration/run-003/MIGRATION_REPORT.json` |

What we **do not** claim:

- No 11x end-to-end training speedup. The 100-iter run is communication-bound
  (~2135 ms exposed HCCL per step vs ~1083 ms device compute).
- The 10.56x chunk-kernel number is **prefill**; the decode step uses the
  separate fused-recurrent kernel (5.78x over the eager reference). Both are
  Triton, and both run in `server.py` today — no eager GDN on the NPU path.
- No 65 tok/s single-stream. 65-ish tok/s is only reachable as **batched HTTP**
  throughput (bf16 22.4 at c1, 166.2 at c8; historical fp32 60.5 at batch 4, 116.4 at batch 8); single-stream HTTP was 16.2 on fp32.
- No claim that 0.8B generates novel research ideas. The skill treats it as a
  grounded proposal writer/extractor, and the critic is mechanical.

## Automated migration Skill (competition main Skill)

`.agents/skills/qwen35-ascend-migrate` is the runnable Skill required by the
Ascend track. It migrates/validates a Qwen3.5 checkpoint on this repository's
NPU inference path and writes a report from real commands:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 .agents/skills/qwen35-ascend-migrate/scripts/migrate.py \
  --model-path save_path_app_idea/hf_export \
  --device npu:0 --out reports/migration/run-003
```

It checks `npu-smi` / CANN / `torch_npu`, loads the checkpoint on the NPU,
performs a real HTTP inference smoke test, runs the 5 strict operator tests,
benchmarks concurrency 1/4/8, and writes `MIGRATION_REPORT.json/.md`. It fails
loudly if the NPU, CANN, or checkpoint is missing; there is no CPU fallback and
no mock metric.

For a persistent one-click deployment with a real configuration sweep:

```bash
python3 .agents/skills/qwen35-ascend-migrate/scripts/deploy.py \
  --tune --device npu:0 --port 18120 --model-path save_path_app_idea/hf_export --out reports/deployment/run-003
```

It starts the real server configs that the checkpoint supports (max_batch_size
8 / 16; `mtp` is skipped when the export has no `mtp.*` weights),
measures c1/c8 HTTP throughput, keeps the best measured config, and leaves the
server running. The original single-session c8 comparison is retired (not
reproduced under alternating session order); the cap-selection claim lives in
`reports/experiments/conc_ab.json`. `--status` / `--stop` manage it.

## Benchmark matrix

See `reports/BENCHMARK_MATRIX.md` for every measured area, n, result and raw artifact.

Random bilingual end-to-end check: `reports/experiments/random_bilingual_eval.md` runs 20
unique questions (10 English + 10 Chinese) through live arXiv → Qwen proposals →
critic. The question file contains only inputs; papers, DOIs, titles and
proposals are generated per run and every quote is re-checked against the fetched
abstract.

## Final local model stack

- **Base Qwen3.5-0.8B** — Chinese→English arXiv query rewrite, problem-anchor
  enrichment and the guarded Chinese display translation. It keeps these
  language tasks because the idea SFT loses Chinese rewrite.
- **App-idea SFT** (`save_path_app_idea/hf_export`) — the post-trained model
  actually loaded by the UI for `IDEA / PROPOSAL / CITE`. Same-papers A/B on 20
  held-out questions: **19/20 vs 19/20** critic PASS (one shared failure), **58 vs 55**
  proposals, **1 vs 1** bad spans (that shared failure), **0 vs 0** empty runs;
  local 0.8B verifier **8–7–4** (parity). Public
  retention improves on all four measured sets (SciTLDR .1941→.2167, QASPER
  .0257→.1363, proposals .1295→.1407, OpenReview .1239→.1524 ROUGE-L).
- **App-idea SFT structured retention** — full 25-group Chinese check: survey
  ref-token-F1 **.269 → .491**, critic verdict **.792 → .833**.
- **Verifier** — frozen base encoder + `data/verifier/verifier.pt`, run on
  npu:0; it re-ranks the proposal pool, it does not generate.

`start.sh` runs the base model on `:18120` (npu:0) and the idea model on
`:18130` (npu:1); the UI routes rewrite/anchor/translation to base and
proposals to the SFT. Base weights are Git LFS; the app-idea SFT is the release attachment fetched
by `scripts/fetch_assets.sh`.

## Reproduce

One command per stage: see `docs/REPRODUCE.md`.

```bash
bash scripts/bootstrap.sh          # checks + installs + fetches SFT release weights
WITH_CAPTION=1 bash scripts/fetch_assets.sh  # optional COCO caption export
bash scripts/reproduce_quick.sh    # CPU-only: metrics, SciForge dry-run, docs claims
bash scripts/reproduce_npu.sh all  # operators / 100-iter / eval / COCO / long / MTP
```

Model weights: base weights are Git LFS; the SFT and COCO-caption exports are
attachments under the asset-only `latest` Release (not a version tag). Code is
always `main`.

Evaluation is self-contained: the four public held-out slices are frozen in
`data/eval/` (3.1 MB, SHA256 in `MANIFEST.json`), so `eval_public.py --slice`
does not need the external `agentic_data` tree. SFT and COCO caption exports are
release assets, not ordinary Git objects; base weights and the verifier head are
Git LFS. Anonymous release downloads may require AtomGit access. COCO images are tracked for
offline replay; `data/COCO/IMAGE_IDS.json` + `scripts/fetch_coco_images.py`
re-download the exact subset from the official COCO host if they are removed.

Submission PDFs (README, precision, performance, proposal, technical summary)
are built from the Markdown sources by `bash scripts/build_deliverables.sh` and
live in `submission/`. Repository: https://atomgit.com/GewisLab/qwen3_5_0.8B_ascend; model/data licenses are
in `MODEL_CARD.md`, `DATA_LICENSE.md` and `THIRD_PARTY_NOTICES.md`.

## Quick start

```bash
# 0) Environment: see docs/ENVIRONMENT.md (CANN 9.1.0-beta.3, torch 2.7.1,
#    torch_npu 2.7.1.post10, transformers 5.13.1, triton-ascend 3.2.1)
pip install -r requirements.txt
pip install -e .
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 1) Start the supported server (KV cache + batched scheduling)
python3 server.py --port 8100 --max-batch-size 8 --max-model-len 32768
curl -s http://127.0.0.1:8100/health
curl -s http://127.0.0.1:8100/metrics

# 2) Text inference (single request; ~16 tok/s over HTTP, ~26 in-process)
curl -s -X POST http://127.0.0.1:8100/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"用一句话介绍昇腾NPU。"}],"max_tokens":64,"temperature":0}'

# 3) Reproduce the operator numbers
python3 tests/triton/gdn_eager_vs_triton.py
python3 tests/triton/gdn_bench.py

# 4) Reproduce the official 100-iter precision run
torchrun --nproc_per_node 2 mindspeed_mm/fsdp/train/trainer.py \
  examples/qwen3_5/qwen3_5_0.8B_precision_100iter.yaml
```

## Training

### App-idea SFT (the model the UI actually runs)

`scenario/agentic/build_app_idea_data.py` regenerates the app's two exact prompt
formats (abstracts → `IDEA/PROPOSAL/CITE`; two spans → 3 sentences) in English
and Chinese from 597 paper groups. 1,490 train / 165 val samples pass citation,
length, number and dedup checks. The mix is the 6,257 structured samples + 3×
app samples = 10,727; 2,640 iterations, 2 chips.

```bash
python3 scenario/agentic/build_app_idea_data.py --workers 8
python3 scenario/agentic/build_app_mix.py --repeat 3
bash scripts/train_agentic.sh scenario/agentic/finetune_app_idea.yaml 2 6002
```

The export is `save_path_app_idea/hf_export`. Same-papers A/B on 20 held-out
questions: 19/20 vs 19/20 critic PASS, 58 vs 55 proposals, 1 vs 1 bad spans
(the shared q14 failure), local 0.8B verifier 8–7–4 (parity); public retention
improves. Full protocol:
`reports/experiments/APP_IDEA_SFT.md`.

### Official multimodal SFT (COCO2017 + captions)

The released multimodal model is a COCO caption SFT: 9000 captions / 1799
images, rebuilt byte-for-byte from the official COCO captions, bf16, mbs 4,
GBS 8, 1125 iters, vision tower frozen:

```bash
python3 data/COCO/build_caption_data.py --verify-existing
bash scripts/train_coco.sh examples/qwen3_5/qwen3_5_0.8B_coco_caption_sft.yaml
```

COCO caption (200 held-out images, official 5 references): BLEU-4 0.2037,
ROUGE-L 0.4485, CIDEr 0.5724. This is general image captioning, not scientific
reasoning. `attn_implementation=sdpa`, not `flash_attention_2`, because CANN
beta's `aclnnFlashAttentionVarLenScore` tiling fails with 161001.

## Serving and deployment

`server.py` provides an OpenAI-compatible endpoint with:

- real KV cache (prefill once, incremental decode);
- bounded request queue, batched prefill (left padding, mixed lengths),
  batched decode, continuous admission, `--max-batch-size`;
- `--max-model-len` (default 32768), `--max-prefill-tokens`, `/metrics`;
- `--dtype bfloat16` (default; the old implicit float32 path is retained for comparison);
- runtime fallback to the no-cache path if a cache op fails;
- optional `--no-cache` baseline;
- **`--mtp`** batch-1 greedy MTP speculative decoding (1 draft token) using the
  checkpoint's own `mtp.*` head; 64/64 token equivalence, 1.42x throughput,
  TPOT 28.5→19.1 ms, 84.1% acceptance; batch>1/sampling fall back, failures
  disable MTP without crashing. See `reports/final/SERVER_MTP.md`.

Measured on one Ascend 910 chip: see `reports/P11_DEPLOYMENT_METRICS.md`.
Remaining gaps: no paged KV cache, no chunked prefill/overlap, single chip.

## Finals demo video

`demo/sciforge-oss-demo.mp4` — 2:25, 1920×1080 real UI recording. It covers the
research mode end-to-end: Chinese question → local rewrite + live arXiv
retrieval → anchor/evidence/gaps/matches → app-idea SFT proposals → guarded
Chinese translation → critic/verifier → human selection → artifacts. The intro
card shows the two-model split (base for language, SFT for proposals); the outro
shows the held-out A/B numbers. `demo/record_demo.mjs` replays it; no mock or
edited numbers.

## Repository layout

```
models/Qwen3.5-0.8B/          HF weights (LFS)
mindspeed_mm/                 MindSpeed-MM FSDP2 training code + Triton GDN
server.py                     cache/batched OpenAI-compatible serving
scenario/agentic/             agentic + app-idea data generation, training configs, mixes
scripts/retrieval/            arXiv retrieval → DOI-tagged paper corpus
scripts/kb/                   local PDF/DOCX/MD/TXT ingestion (no cloud)
.agents/skills/qwen35-ascend-migrate/  automated Qwen3.5 → Ascend NPU migration Skill
.agents/skills/sciforge-*/    reduced SciForge idea-stage skills
.agents/skills/_sciforge_common/sciforge.py  deterministic SciForge engine
frontend/sciforge-oss/       evidence-first console; Qwen proposals + critic + verifier (:18121)
demo/                         finals UI recording + voiceover script
data/agentic/                 generated SFT data, app_ideas/, held-out benchmark
data/COCO/                    2000 COCO images + 9000 caption / 200x5 refs
evaluation/final/             real-tokenizer agentic + COCO evaluation
tests/triton/                 reproducible GDN/conv1d precision + speed
reports/                      corrected metrics; `reports/final/` raw results
docs/ENVIRONMENT.md           exact versions, install, deviations
```

## Known limitations

- The 0.8B model is a grounded proposal writer, not an autonomous scientist;
  human/expert screening is required for novelty.
- `causal_conv1d` Triton is slower than eager on this baseline; the old 1.85x
  claim is not reproducible.
- The official 100-iter run uses `sdpa`, not `flash_attention_2`.
- Paged KV cache, chunked prefill and tensor parallel are not implemented.
  MTP **is** implemented in `server.py` (`--mtp`, batch-1 greedy).
- COCO is general VQA, not a scientific benchmark; it is a multimodal replay,
  not evidence of scientific reasoning.
- The local knowledge base reads text-layer PDFs/DOCX/MD/TXT; scanned image-only
  PDFs without a text layer are rejected. Only the extracted text is used.
- SciForge-OSS needs the local Qwen server for the proposal stage; there is no
  deterministic/offline proposal fallback. If Qwen is down, the run fails visibly.
- A Chinese question over English evidence produces an English proposal plus a
  model-written Chinese display translation; the translation is not evidence, the
  English spans stay verbatim, and the UI labels it explicitly.
- The app-idea SFT is specialized for proposals and loses Chinese→English query
  rewrite; the app therefore keeps the base model for rewrite/anchor/translation
  and uses the SFT only for `IDEA / PROPOSAL / CITE`.

- The verifier is trained on reference labels, not human gold; it re-ranks
  deterministic candidates and cannot create new ideas.
- Batch 16/32 numbers are aggregate throughput on one chip; single-stream HTTP
  remains ~16-19 tok/s.

## License

Code: MIT. The Qwen3.5 model weights are Apache-2.0 (see MODEL_README.md); CANN
components retain Huawei's license. See `LICENSE` and `MODEL_README.md`.
