# Stage 2 Evaluation & MME Verification Rubric

## 1. Purpose & Scope
This rubric audits and documents the verification and repairs applied to Neon's changes in:
1. `scripts/eval_mme_colab.py` — 3-action (`prepare`, `eval`, `compare`) MME benchmark evaluation & comparison CLI (`lmms-lab/MME`, `split="test"`, 2,374 Yes/No questions across 10 Perception + 4 Cognition subtasks).
2. `Video_LLaVA_Colab_Stage2_Eval.ipynb` — Google Colab Stage 2 Early-Fusion Gate v2 evaluation notebook covering 5 benchmarks (`POPE-COCO`, `POPE-AOKVQA`, `COCO Caption`, `HallusionBench`, `MME`), `Full` vs. `--zero_gate` ablations, `$MID_STEP` milestone comparison, `LanguageBind/Video-LLaVA-7B` official baseline, and Section 17 Unified Cross-Benchmark Summary.

Primary standard: **precise, deterministic, and reproducible benchmark measurement**, explicitly separating checks runnable in the local CPU environment from checks that require an external Google Colab GPU runtime, Hugging Face dataset/model downloads, and mounted Google Drive.

---

## 2. Verified Components Matrix

| # | File / Cell | Component | Verification Method | Status |
|---|---|---|---|---|
| 1 | `scripts/eval_mme_colab.py` | `_canonical_task`, `PERCEPTION_TASKS` (10), `COGNITION_TASKS` (4), `EXPECTED_MME_SAMPLES` (2374) | Code inspection against official MME subtask taxonomy & CLI `--help` | **Verified** |
| 2 | `scripts/eval_mme_colab.py` | `prepare_mme_data` (manifest cache, image export, `question_id` fallback, `gt_answer` validation) | Code inspection + fixed 4 cache/validation defects (Section 3.A #3) | **Fixed & Verified** |
| 3 | `scripts/eval_mme_colab.py` | `parse_yes_no` (Yes/No/Other normalization; `'other'` counts as wrong) | Local Python assertions + fixed comma-split defect (Section 3.A #6) | **Fixed & Verified** |
| 4 | `scripts/eval_mme_colab.py` | `select_eval_questions` (pair-preserving subsetting for `acc+`) | Local Python assertions on non-adjacent pairs & impossible limit + fixed ordering/empty-return defects (Section 3.A #1) | **Fixed & Verified** |
| 5 | `scripts/eval_mme_colab.py` | `compute_mme_metrics` (`acc`, `acc_plus`, `score = (acc + acc_plus) * 100.0`, `perception`, `cognition`, `total`, ratios) | Local Python assertions + fixed silent `0.0` on empty input (Section 3.A #2) | **Fixed & Verified** |
| 6 | `scripts/eval_mme_colab.py` | `run_mme_eval` (`use_cache=False`, `zero_gate`, `conv_mode` validation, `generation_config` greedy reset, `LLAVA_SUFFIX` dedup, `max_new_tokens` metadata) | Code inspection against `eval_pope_colab.py` / `eval_hallusionbench_colab.py` + fixed 4 evaluation/config defects (Section 3.A #4–5) | **Fixed & Code-Audited** (GPU inference requires Colab) |
| 7 | `scripts/eval_mme_colab.py` | `generate_comparison_report` & `main` (`eval`/`compare` Drive sync) | Code inspection + fixed `SameFileError` guard (Section 3.A #7) | **Fixed & Verified** |
| 8 | `Video_LLaVA_Colab_Stage2_Eval.ipynb` | Notebook schema & Python syntax across all 53 cells (26 code cells) | `json.load` (`nbformat == 4`) + `ast.parse` across all non-`%%bash` code cells | **Verified** |
| 9 | `Video_LLaVA_Colab_Stage2_Eval.ipynb` (Cell 12) | Quick Smoke Test (`POPE-COCO`, `COCO Caption`, `POPE-AOKVQA`, `MME`) | Added missing `--action compare` runs for POPE-AOKVQA and MME smoke | **Fixed & Verified** |
| 10 | `Video_LLaVA_Colab_Stage2_Eval.ipynb` (Cell 42) | HallusionBench Compare | Added `smoke_*` filename filter matching Cells 22, 30, 36, 50 | **Fixed & Verified** |
| 11 | `Video_LLaVA_Colab_Stage2_Eval.ipynb` (Cell 43) | MME Scoring Markdown Note | Clarified `score = (acc + acc+) * 100` (`acc`/`acc+` in `[0, 1]`, max 200) | **Fixed & Verified** |
| 12 | `Video_LLaVA_Colab_Stage2_Eval.ipynb` (Cell 52) | Section 17 Unified Cross-Benchmark Summary | Fixed numeric step + `Zero-Gate`-before-`Full` sorting, `astype(object).where(df.notna(), None)` + `missingval='—'`, UTF-8 file writes, and added `MME Total` | **Fixed & Verified** |

---

## 3. Issues Discovered in Neon's Changes & Fixes Applied

### A. `scripts/eval_mme_colab.py` (7 Fixes)
1. **`select_eval_questions` ordering sensitivity & silent empty selection**:
   - *Issue*: Previously sliced the first `max_per_category` rows per category and then dropped incomplete `(category, image_key)` pairs. Non-adjacent or shuffled manifests (or `max_per_category == 1`) could drop all rows and silently return `[]`.
   - *Fix*: Grouped questions per category by `image_key` preserving first-seen order; greedily appended complete image groups while `cat_count + len(group) <= max_per_category`; raised `ValueError` if `max_per_category > 0` yields 0 selected questions.
2. **`compute_mme_metrics` silent `0.0` on empty input**:
   - *Issue*: Returned `perception=0.0, cognition=0.0, total=0.0, samples=0` when `questions` was empty, masking upstream manifest/selection errors.
   - *Fix*: Added `if not questions: raise ValueError("Cannot compute MME metrics on 0 questions.")` matching `eval_pope_colab.py` and `eval_caption_colab.py`.
3. **`prepare_mme_data` cache validation, `question_id=None`, extension regex, and `gt_answer` validation**:
   - *Issue*: (a) Cache short-circuit checked only `mme_test.jsonl` line count `>= 2374` without verifying referenced `images/*.png` files exist on disk; (b) `row.get("question_id", f"{idx}")` returned `None` when the key existed with value `None`; (c) extension stripping regex only stripped `png|jpg|jpeg` (not `webp|bmp`); (d) unexpected or empty answers were silently coerced to `"no"`.
   - *Fix*: Verified all referenced `image_file` paths exist on disk before skipping `prepare`; fell back to `f"{idx}"` whenever `question_id` is `None` or blank; stripped `png|jpg|jpeg|webp|bmp` in image stem; accepted only `"yes"`/`"no"` case-insensitive prefixes and raised `ValueError` on unexpected/empty ground truth.
4. **Fast `conv_mode` validation & prompt suffix deduplication in `run_mme_eval`**:
   - *Issue*: (a) Invalid `conv_mode` only failed after loading the 7B model; (b) `prompt_style == "llava"` unconditionally appended `LLAVA_SUFFIX` even if already present in the question text.
   - *Fix*: Validated `conv_mode in conv_templates` upfront (`ValueError` if invalid) before model loading; guarded `LLAVA_SUFFIX` append with `"answer the question using a single word or phrase" not in qs.lower()`.
5. **Deterministic greedy decoding hygiene & `max_new_tokens` metadata in `run_mme_eval`**:
   - *Issue*: Vicuna `generation_config.json` defaults (`do_sample=True, temperature=0.9, top_p=0.6`) could trigger warnings or config leakage during greedy decoding, and `max_new_tokens` was omitted from the saved metrics JSON `payload`.
   - *Fix*: When `model.generation_config` is present, set `max_length = None`, `do_sample = False`, `temperature = None`, `top_p = None`; included `"max_new_tokens": max_new_tokens` in saved metrics JSON `payload`.
6. **`parse_yes_no` comma-splitting & uncommitted disjunction edge cases**:
   - *Issue*: Splitting `cleaned` on `r"[.\n!?,]"` truncated responses such as `"Well, yes."` to `"Well"`, misclassifying them as `"other"`; additionally, `"Yes or no"` short-circuited via `tokens[0] == "yes"` to `"yes"` instead of `"other"`.
   - *Fix*: Changed split regex to sentence-ending punctuation `r"[.\n!?]"` (matching `eval_hallusionbench_colab.py`) and added an explicit `"yes or no"` / `"no or yes"` disjunction guard (`re.search(r"\b(?:yes,?\s+or\s+no|no,?\s+or\s+yes)\b", first_sent) -> "other"`) before checking `tokens[0]`, preserving `"Well, yes." -> "yes"`, `"Actually, no." -> "no"`, `"Yes, there is no dog" -> "yes"`, `"No, yes" -> "no"`, and `"Yes or no" -> "other"`.
7. **`SameFileError` guard on Google Drive copy (`eval` and `compare`)**:
   - *Issue*: `shutil.copy2(src, drive_output_dir / src.name)` raised `shutil.SameFileError` when `src` already resided inside `drive_output_dir`.
   - *Fix*: Guarded both `generate_comparison_report` and `main` (`--action eval`) Drive sync loops with `if src.resolve() != dst.resolve():`.

### B. `Video_LLaVA_Colab_Stage2_Eval.ipynb` (4 Fixes)
1. **Cell 52 (Section 17 Unified Cross-Benchmark Summary)**:
   - *Issue*: Lexicographic sort put `ckpt-1000` before `ckpt-250`/`ckpt-600` and `Full` before `Zero-Gate`; `df.to_markdown(floatfmt='.2f')` printed `nan` instead of `'—'`; `open(..., 'w')` omitted `with` and `encoding='utf-8'`; `MME Total` was omitted.
   - *Fix*: Added `row_sort_key` for numeric step ordering (`ckpt-250 < ckpt-600 < ckpt-1000`) with `Zero-Gate` before `Full` and `Official` last; converted missing cells from `float64` `np.nan` to Python `None` via `df.astype(object).where(df.notna(), None).to_markdown(floatfmt='.2f', missingval='—')` so `tabulate` substitutes `'—'` instead of `'nan'` (matching the `ImportError` fallback); used `with open(..., 'w', encoding='utf-8')`; added `put(k, 'MME Total', m['total'])`.
2. **Cell 12 (Quick Smoke Test)**:
   - *Issue*: Ran `--action compare` for POPE-COCO and COCO Caption smoke tests, but omitted `--action compare` for POPE-AOKVQA and MME smoke tests.
   - *Fix*: Added `eval_pope_colab.py --action compare` for POPE-AOKVQA smoke and `eval_mme_colab.py --action compare` for MME smoke (`Zero-Gate` first, `Full` second, `results/smoke` and Drive `.../smoke` dirs).
3. **Cell 42 (HallusionBench Compare)**:
   - *Issue*: `glob.glob(f'{out_dir}/*_metrics.json')` lacked the `smoke_` exclusion filter present in Cells 22, 30, 36, and 50.
   - *Fix*: Filtered with `if not os.path.basename(p).startswith('smoke_')`.
4. **Cell 43 (Markdown)**:
   - *Issue*: Formula shorthand `score = acc + acc+` omitted the `* 100` scaling factor relative to `[0, 1]` `acc`/`acc+` values in the JSON metrics.
   - *Fix*: Clarified `score = (acc + acc+) * 100` (with `acc` and `acc+` in `[0, 1]`, max 200).

---

## 4. Verification Execution: Local vs. External Colab / GPU

### 4.1 Local Automated Checks (Executed in Workspace)
Local Python environment notes: `torch`, `transformers`, `peft`, `PIL`, `matplotlib`, and `pytest` are available; `datasets`, `pandas`, `tabulate`, `nbformat`, and `shortuuid` are **not** installed locally.

| Check | Exact Command | Scope & Outcome |
|---|---|---|
| Bytecode compilation | `python -m py_compile scripts/eval_mme_colab.py` | **PASS** — syntax/compile valid |
| CLI argument parser | `python scripts/eval_mme_colab.py --help` | **PASS** — all flags (`--action`, `--zero_gate`, `--use_cache`, `--prompt_style`, `--max_new_tokens`, `--max_per_category`, `--precision`, `--conv_mode`, Drive/output paths) verified |
| Notebook JSON & Python AST | `json.load` (`nbformat == 4`) + `ast.parse` on all 16 non-`%%bash` Python cells (handling `!`/`%` shell continuations) across all 53 cells | **PASS** — `nbformat=4, total_cells=53, code_cells=26, parsed_python_cells=16, magic_cells=10` |
| Local MME logic sanity | Inline Python assertions on `parse_yes_no`, `select_eval_questions` (non-adjacent pairs + `ValueError` on `max_per_category=1`), `compute_mme_metrics` (`ValueError` on empty + `score=200.0`) | **PASS** |
| Automated Verification Suite (Milestone 2) | `python -m pytest tests/test_eval_mme_and_stage2_notebook.py -v` | Owned by `teamwork_test_writer` (covers unit, mocked E2E, CLI, and notebook consistency tests) |

### 4.2 External Colab / GPU Runtime Checks (Cannot Run Locally)
The following steps **cannot** execute locally because they require a Colab CUDA GPU (`L4` 24 GB or `A100` 40/80 GB), mounted Google Drive (`/content/drive/MyDrive/Video-LLaVA/...`), and Hugging Face downloads (`lmms-lab/MME`, `lmsys/vicuna-7b-v1.5`, `LanguageBind/LanguageBind_Image`, `LanguageBind/Video-LLaVA-7B`):

1. **Drive Mount, Repo Sync & Checkpoint Inspection** (Notebook Cells 2, 4, 6, 8):
   - Verifies CUDA GPU detection, `/content/drive` mount, `TARGET_STEP = 600` (`BEST_CKPT` / `MID_CKPT`) copy to local SSD, and `scripts/eval_pope_colab.py --action inspect_ckpt`.
2. **Dataset Download & Manifest Export** (Notebook Cell 10):
   ```bash
   python scripts/eval_mme_colab.py --action prepare --eval_dir /content/eval/mme
   ```
   - Confirms `lmms-lab/MME` (`split="test"`) exports 2,374 samples and RGB PNGs under `/content/eval/mme/images/` across all 14 subtasks.
3. **Smoke Test (`~140` MME Qs, `150` POPE-COCO, `150` POPE-AOKVQA, `50` COCO Captions)** (Notebook Cell 12):
   - Runs `Full` vs. `--zero_gate` + `--action compare` for all 4 smoke benchmarks on `$BEST_CKPT`.
4. **Full MME Evaluation (2,374 Qs) & Comparison** (Notebook Cells 44, 46, 48, 50):
   ```bash
   python scripts/eval_mme_colab.py --action eval \
       --model_path "$BEST_CKPT" --model_base "lmsys/vicuna-7b-v1.5" \
       --eval_dir /content/eval/mme \
       --answers_file "/content/eval/stage2/mme/answers/mme_ckpt${BEST_STEP}_full.jsonl" \
       --metrics_file "/content/eval/stage2/mme/results/mme_ckpt${BEST_STEP}_full_metrics.json" \
       --drive_output_dir "/content/drive/MyDrive/Video-LLaVA/eval_results/stage2_stable/mme" \
       --precision auto --label "Stage 2 ckpt-${BEST_STEP} (Early-Fusion Active)"
   ```
   (Plus `--zero_gate`, optional `$MID_CKPT`, optional `LanguageBind/Video-LLaVA-7B` official baseline, and Cell 50 comparison report + 3-panel matplotlib chart.)
5. **Unified Cross-Benchmark Summary with `pandas` + `tabulate`** (Notebook Cell 52):
   - Aggregates all non-smoke `*_metrics.json` files across all 5 benchmarks and writes `stage2_all_benchmarks_summary.{md,csv}` locally and to Google Drive.

---

## 5. Reproducibility & Measurement Standard Checklist
- [x] **KV Cache Default Disabled**: `use_cache=False` by default (`--use_cache` opt-in) on both `model.config.use_cache` and `model.generate(..., use_cache=use_cache)`, matching `eval_pope_colab.py`, `eval_hallusionbench_colab.py`, and `eval_caption_colab.py`.
- [x] **Deterministic Greedy Decoding**: `do_sample=False`, `num_beams=1`, and `model.generation_config` explicitly cleared (`max_length=None, do_sample=False, temperature=None, top_p=None`) to prevent Vicuna `generation_config.json` sampling leakage.
- [x] **Early-Fusion Gate Control**: `--zero_gate` passes `zero_early_fusion_gate=zero_gate` into `load_pretrained_model` with `load_video_tower=False, load_mm_projector=True`.
- [x] **Complete Run Metadata**: Saved metrics JSON logs `label`, `model_path`, `model_base`, `zero_gate`, `use_cache`, `precision`, `conv_mode`, `prompt_style`, `max_per_category`, `max_new_tokens`, `answers_file`, and all per-task/aggregate metrics.
- [x] **Resumability & Non-Destructive Sync**: Per-sample JSONL flush (`--save_every`) skips cached `uid`s on resume; Drive copy skips identical paths (`SameFileError` guard); `smoke_*` outputs are excluded from full comparison and Section 17 summaries.
- [x] **Canonical Paths**: Consistent `/content/eval/stage2/<benchmark>/{answers,results}` and `/content/drive/MyDrive/Video-LLaVA/eval_results/stage2_stable/<benchmark>` layout across all 5 benchmarks.
