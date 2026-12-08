# MarianMT EN→TL Translation Pipeline

DIMER-oriented inference and fine-tuning wrapper for **Helsinki-NLP/opus-mt-en-tl** (OPUS-MT Marian transformer, English → Tagalog, Apache-2.0), pinned to an immutable Hugging Face revision. The repository exposes batched English-to-Tagalog translation — direction EN→TL only — with beam search by default (the upstream `generation_config.json` setting), a supply-chain check of the local weight snapshot that matters more than usual here because the upstream weight file is a **pickle** (`pytorch_model.bin`, no SafeTensors upstream), machine-readable provenance, and a bounded adaptation contract: a digest-pinned real parallel corpus (Tatoeba en–tl via OPUS), corpus chrF and BLEU with a copy-source baseline, supervised fine-tuning of the last decoder blocks with validation-chrF epoch selection, and a safetensors adapter that reloads onto the digest-verified base.

## Upstream alignment

- Model: `Helsinki-NLP/opus-mt-en-tl`
- Revision: `e46e1761492cb6a6fb9515a72bb55ca654815ca5`
- Upstream weight license: Apache-2.0
- Upstream task: machine translation, source `en`, target `tl` (`tokenizer_config.json`); `transformer-align` model trained on the `opus+bt` dataset, SentencePiece pre-processing (pinned README)
- Repository adaptation: bounded supervised fine-tuning of the last *k* decoder blocks (`adapt`, default 2 of 6 = 8,408,064 of 74,037,760 parameters) on caller-supplied or pinned Tatoeba pairs; the encoder, embeddings and vocabulary are never modified; the adapter carries only the trained tensors and is bound to the base pickle's SHA-256

## Quick start

```python
from marianmt_translation_pipeline import MarianMTTranslationPipeline

pipe = MarianMTTranslationPipeline.from_pretrained()   # verifies weights/opus-mt-en-tl first (incl. the pickle's SHA-256)
result = pipe.translate(["The house is wonderful.", "Where is the nearest hospital?"])
for item in result["translations"]:
    print(item["source"], "->", item["text"])   # CPU smoke: 'Ang bahay ay kahanga - hanga.' / 'Nasaan ang pinakamalapit na ospital?'
```

Adaptation on the pinned Tatoeba sample (CPU, about two minutes of model time after the snapshot is staged):

```python
from marianmt_translation_pipeline import (
    MarianMTTranslationPipeline, copy_source_baseline, fetch_sample_dataset, check_split_disjoint,
)

splits = fetch_sample_dataset()            # one pinned 312 KB zip from OPUS, digest-verified, cached under weights/tatoeba-en-tl/
check_split_disjoint(splits)               # 1,200 / 200 / 300 records, no source shared between splits
pipe = MarianMTTranslationPipeline.from_pretrained()
print(copy_source_baseline(splits['test'])['chrf'], pipe.evaluate(splits['test'])['chrf'])   # 11.28, 56.46 in the recorded run
pipe.adapt(splits['train'], splits['validation'])                                            # last 2 decoder blocks, 2 epochs, best validation chrF kept
print(pipe.evaluate(splits['test'])['chrf'])                                                 # 59.36 in the recorded run
artifact = pipe.save_artifact('outputs/adapter')                                             # adapter.safetensors (33.6 MB) + manifest.json
again = MarianMTTranslationPipeline.from_artifact(artifact)                                  # verifies base digest + artifact digest before applying
```

`translate(texts, *, max_new_tokens=128, num_beams=4)` takes 1..16 non-empty English strings (`MAX_BATCH`) of at most 4,000 characters each (`MAX_TEXT_CHARS`) that tokenise to at most 512 SentencePiece tokens including `</s>` (`MAX_INPUT_TOKENS`; longer inputs are rejected, not truncated), `max_new_tokens` in 1..512 (`MAX_NEW_TOKENS`) and `num_beams` in 1..8 (`MAX_NUM_BEAMS`; the default 4 is the snapshot's `generation_config.json` value). The result carries one `translations` entry per input, in order — `source`, `text`, `input_tokens`, `generated_tokens`, `stopped_by` (`eos` or `max_new_tokens`) — plus `n`, `direction` (`en->tl`), the `generation` settings (`max_new_tokens`, `num_beams`, `do_sample=False`, `decision_rule`), `device`, `source`, `model_id` and `model_revision`. `evaluate(records)` scores a validated `{id, source, target}` dataset with corpus chrF and BLEU (own implementations in `metrics.py`, sacrebleu-style, not sacrebleu-identical); `evaluation_report(result, references)` scores supplied references (`measured` / `measured-small-sample`) and still returns `not-measurable` without them; `adapt(train, val, *, epochs=2, lr=1e-4, batch_size=16, trainable_decoder_layers=2, seed=0)` fine-tunes the last decoder blocks and keeps the best-validation-chrF epoch; `save_artifact` / `from_artifact` export and reload the trained tensors as safetensors with a manifest bound to the base weight digest. Dataset helpers (`fetch_corpus`, `build_sample_dataset`, `validate_dataset`, `split_dataset`, `check_split_disjoint`, `load_byod_dataset`, `write_dataset_csv`) live in `samples.py`; records are 8–20,000 `{id, source, target}` mappings and every ceiling is a refusal, never a silent cut, except the 128-piece truncation applied to training pairs only.

## Weights layout

```
weights/opus-mt-en-tl/
  config.json  generation_config.json  pytorch_model.bin  source.spm  target.spm  tokenizer_config.json  vocab.json
  README.md  dimer-base-manifest.json  (no model.safetensors upstream at this revision)
```

`from_pretrained()` calls `stage_missing_files()` (fetches absent manifest entries at the pinned revision, only with `allow_download=True`) then `verify_snapshot()` (size + SHA-256 of every entry — including the 296 MB pickle — before `torch` is imported), converts the verified pickle once (`torch.load(weights_only=True)`) into `model.converted.safetensors` (SHA-256 `1c7747e1f1da…`, pinned, git-ignored), and serves the model only from the safetensors conversion: `verify_converted` checks its pinned SHA-256, `MarianMTModel` is built from the verified `config.json` (with the snapshot's `generation_config.json`) with no Hub access and no repository code, and the conversion is loaded with `load_state_dict(strict=True)`; the serving path never calls `torch.load`, and once the conversion exists `pytorch_model.bin` is neither required nor read. `MarianTokenizer` reads `source.spm`/`target.spm`/`vocab.json` (needs `sentencepiece`, pinned). Without a manifest it raises. See `docs/WEIGHTS.md`.

`sacremoses` is not a dependency of this repository: `MarianTokenizer` then warns `Recommended: pip install sacremoses.` once and skips the optional source-side Moses punctuation normalisation (the normaliser is the identity function); the smoke ran in that configuration.

## Tests

```
pip install -e . --no-deps
pytest -q -o addopts= tests
```

Tests are offline: they use an injected fake runner, token counter and corpus fetcher plus temporary manifests, never the weights (35 tests). `tests/test_model_backed.py` (2 tests: `evaluate` against references, a one-epoch adaptation of the last decoder block with an artifact round trip) runs only when `weights/opus-mt-en-tl/` is staged.

## Tutorial

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kurtvalcorza/marianmt-en-tl-translation-pipeline/blob/main/tutorials/marianmt_translation_colab.ipynb)

`tutorials/marianmt_translation_colab.ipynb` — *English–Tagalog Translation — Preserving Meaning Across Languages*, a Level 2 (applied tasks) guided curriculum unit for learners with basic Python and Colab and no prior machine-learning experience, built around the question *a translation sounds fluent — but did it preserve the meaning?* Around the pipeline below it adds orientation, prediction prompts, English / reference / output comparisons chosen by fixed rules, sentence-level before-and-after views that keep the sentences adaptation made worse, surface meaning checks (negation, numbers, names, length) calibrated on the human references, a controlled minimal-pair activity on seven instructional probes, five checkpoints with sample answers, an evidence-based conclusion drafted from the run's numbers, troubleshooting and a glossary (see `tutorials/README.md`). It is declared `E2E` (mode `GUIDED`) under DIMER Notebook Specification 2.2 and is **standalone** (§4): generated by `tools/build_notebook.py`, it carries the three pipeline modules, model identity, manifest digests and runtime pins, so the exported notebook runs without this repository (parity enforced by `tests/test_notebook_parity.py`; see `tutorials/README.md`). Its default path fetches one pinned Tatoeba en–tl zip from OPUS (312 KB, CC BY 2.0 FR, refused on any digest mismatch) and cuts it into 1,200 / 200 / 300 source-disjoint records with four refusal probes, stages the git-ignored `pytorch_model.bin` with `stage_missing_files(..., allow_download=True)` and digest-verifies it before the pickle is opened with `weights_only=True`, exercises the inference contract with its input manifest and sanity checks, scores the copy-source baseline and the frozen model on the test split (chrF 11.28 / 56.46 in the recorded run), fine-tunes the last two decoder blocks for two epochs with validation-chrF epoch selection (56 s on CPU), re-scores the test split (chrF 59.36, BLEU 27.13 → 33.75), translates six unseen sentences with a `measured-small-sample` report, exports a 33.6 MB safetensors adapter and reloads it with 8/8 identical translations. Every number is one seeded split with no dispersion estimate. BYOD (`{id, source, target}` CSV / JSON / JSONL, by upload or `BYOD_PATH`) is optional and gated off by default. See `docs/release-verification.md` for the release gate.

## Release status

**Candidate** — the current blob is `c4688caa` (branch `deps/transformers-5.20.2` at `1fa7ace`, the transformers 5.20.2 / huggingface-hub 1.32.0 / tokenizers 0.23.3 lock; not yet on `main`). Its default path passed on a hosted Colab Tesla T4 on 2026-12-08 (Colab CLI 0.8.0 `colab exec -f`, not a browser `Run all`; 19 code cells, exit 0, 0 errors, 181.6 s), and every printed metric and translation equals the 2026-11-03 run of `4a3cd4f3` under transformers 4.57.6. No DAT20 refusal run was made on this blob. The hosted runs of earlier blobs, including `4a3cd4f3`, are history for it (REL14). REL12 (a hosted BYOD run) and REL2 (a browser `Run all`) stay open for this blob, then the maintainer's release decision.

Previous blob (2026-11-03; history, REL14): the blob `4a3cd4f3` (the current blob on 2026-11-03, `main` at `7c5f3a9`, after the 2026-11 lock upgrades; history since the transformers 5.20.2 lock) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stops Run all at that cell. Its default path (2026-11-03; 19 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-03; `USE_BYOD=True;BYOD_PATH=/content/sample_data/california_housing_test.csv`: exactly one `Refused:` line at cell `marianmt_translation-20`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including `8bd20e90`, are history for it (REL14). REL12 (a hosted BYOD run) and REL2 (a browser `Run all`) stay open for this blob, then the maintainer's release decision.

History (REL14): the blob `8bd20e90` (the current blob on 2026-10-29; history since the 2026-11 lock upgrades) (DAT20 refusal fix, code commit `3c5cf4e`, PR #13 head `99c72cf`) passed its default path (19/19 code cells, one pass, no restart, 0 errors) and a scripted DAT20 refusal (one `Refused:` line, no traceback) in Colab CLI sequential executions on a fresh Colab T4 on 2026-10-29; remaining gates REL12 (hosted BYOD) and REL2 (browser Run all). Earlier blob `dd9cfa50` (commit `905c0af`, tier C wording; history, REL14) has one recorded hosted run: Colab CLI, fresh Colab T4, 2026-10-25, 19/19 code cells in one pass with no restart and 0 errors, default settings only, the same scores as the previous blob; remaining gates REL12 (hosted BYOD) and REL2 (browser Run all). Previous blob `d50bbae3` (commit `5f63115`, model served from the pinned safetensors conversion): Colab CLI, fresh Colab T4, 2026-10-24, 19/19 code cells in one pass with no restart and 0 errors, default settings only, the same scores as before; remaining gates REL12 (hosted BYOD) and REL2 (browser Run all). History: the 2026-10-06 review fixes (review PR #9: findings MMT-M1, MMT-M2, MMT-m1..m8) produced a new blob again — an isolated, hash-locked uv runtime in place of the in-kernel install (Linux x86_64 only), re-runs that always start from the published model, BYOD size bounds checked in Section 4, and recorded verdicts instead of quality assertions — and that blob `e0e46e88` (commit `ade8b40`) passed a Colab CLI sequential execution on a fresh Colab Tesla T4 VM on 2026-10-06 in one pass with no restart and 0 errors (19/19 code cells, default settings only; not a browser `Run all`); see `docs/release-verification.md`. The previous blob `6ae2ce15` passed a clean hosted Kaggle Tesla T4 `Run all` on 2026-09-27 in one pass with no restart (17/17 code cells), and `1adc963a` (committed at `292d4fa`) ran on Kaggle on 2026-09-19 only after a restart following the install cell; both records are history, not evidence for the current blob. Promotion remains the maintainer's decision; see `docs/release-verification.md` for the remaining gates. Static and unit checks — including the standalone generator parity checks and a local CPU pre-flight — are necessary but are not the evidence; the hosted run is.

## Licensing

This repository's code is Apache-2.0 (`LICENSE`). The packaged upstream weights are Apache-2.0; see `docs/WEIGHTS.md` and `MODEL_CARD.md`.

## AI Assistance Disclosure

This repository’s code and accompanying documentation were developed with generative AI assistance for code development and technical writing under maintainer direction. The maintainer remains responsible for reviewing the implementation, validating results, and making release decisions. AI assistance does not constitute independent verification, provider endorsement, or release approval.
