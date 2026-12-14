#!/usr/bin/env python3
"""
HallusionBench Evaluation & Comparison Suite for Video-LLaVA / MuLER (Google Colab).

Evaluates image-conditioned Yes/No questions from `lmms-lab/HallusionBench` (951 visual
questions across VD and VS categories) and computes official HallusionBench metrics:
  - aAcc: question-level accuracy
  - fAcc: figure-level consistency accuracy (all questions for a figure correct)
  - qAcc: question-pair consistency accuracy (all figures for a question correct)
  - Breakdown by category (VD, VS, ...) and visual_input ("1" original vs "2" modified)

Actions:
  prepare  Download `lmms-lab/HallusionBench` (split="image"), save PNGs + JSONL manifest
  eval     Run greedy inference (with resume support) and compute metrics JSON
  compare  Generate Markdown + JSON comparison table across 2+ metrics JSONs
"""

import argparse
import gc
import json
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

VISALIGN_TABLE6_COLS: List[Tuple[str, str, str]] = [
    ("VD", "figure", "Figure"),
    ("VD", "illusion", "Illusion"),
    ("VD", "math", "Math"),
    ("VD", "ocr", "OCR"),
    ("VD", "video", "Video"),
    ("VS", "chart", "Chart"),
    ("VS", "map", "Map"),
    ("VS", "ocr", "OCR"),
    ("VS", "table", "Table"),
]

# Published reference rows from VisAlign Table 6 (Guan et al., 2024 HallusionBench)
VISALIGN_TABLE6_REFS: Dict[str, List[Tuple[str, List[float], float]]] = {
    "hard": [
        ("Video-LLaVA (VisAlign Paper)", [29.27, 54.93, 35.29, 41.30, 36.84, 24.56, 25.00, 18.52, 28.79], 32.72),
        ("Video-LLaVA + VisAlign (Paper)", [34.15, 49.30, 37.25, 45.65, 36.84, 21.05, 28.12, 33.33, 34.85], 35.61),
    ],
    "easy": [
        ("Video-LLaVA (VisAlign Paper)", [64.10, 40.28, 27.78, 75.61, 15.94, 35.11, 46.88, 53.70, 36.36], 43.97),
        ("Video-LLaVA + VisAlign (Paper)", [53.85, 36.11, 37.04, 53.66, 36.23, 25.95, 48.44, 50.00, 28.57], 41.10),
    ],
}


def resolve_precision(precision: str) -> Tuple[bool, Any, str]:
    """Select (load_4bit, torch_dtype, label) based on user choice and GPU VRAM."""
    import torch

    req = precision.lower()
    if req == "auto":
        if not torch.cuda.is_available():
            return False, torch.float32, "fp32-cpu"
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram_gb < 20.0:
            return True, torch.float16, f"4bit-fp16 ({vram_gb:.1f}GB VRAM)"
        if torch.cuda.is_bf16_supported():
            return False, torch.bfloat16, f"bf16 ({vram_gb:.1f}GB VRAM)"
        return False, torch.float16, f"fp16 ({vram_gb:.1f}GB VRAM)"

    if req == "4bit":
        return True, torch.float16, "4bit-fp16"
    if req == "bf16":
        return False, torch.bfloat16, "bf16"
    if req == "fp16":
        return False, torch.float16, "fp16"
    raise ValueError(f"Unsupported precision '{precision}'. Choose from auto, fp16, bf16, 4bit.")


def prepare_hallusionbench_data(eval_dir: Path, force: bool = False) -> Path:
    """Download `lmms-lab/HallusionBench` (split='image') and cache PNGs + JSONL manifest."""
    from datasets import load_dataset
    from tqdm import tqdm

    eval_dir.mkdir(parents=True, exist_ok=True)
    images_dir = eval_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = eval_dir / "hallusionbench_image.jsonl"

    if manifest_path.exists() and not force:
        with open(manifest_path, "r", encoding="utf-8") as f:
            existing_count = sum(1 for line in f if line.strip())
        if existing_count >= 951:
            print(f"[prepare] HallusionBench already prepared ({existing_count} samples) at {manifest_path}")
            return manifest_path

    print("[prepare] Loading lmms-lab/HallusionBench (split='image') from Hugging Face...")
    ds = load_dataset("lmms-lab/HallusionBench", split="image")

    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(tqdm(ds, desc="Preparing HallusionBench")):
        cat = str(row.get("category", ""))
        subcat = str(row.get("subcategory", ""))
        set_id = str(row.get("set_id", ""))
        fig_id = str(row.get("figure_id", ""))
        qid = str(row.get("question_id", ""))
        vis_input = str(row.get("visual_input", ""))
        uid = f"{idx:04d}_{cat}_{subcat}_{set_id}_{fig_id}_{qid}".replace("/", "_").replace(" ", "_")

        img_rel = f"images/{uid}.png"
        img_path = eval_dir / img_rel
        if force or not img_path.exists():
            img = row["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.save(img_path, format="PNG")

        gt_raw = str(row.get("gt_answer", "")).strip()
        if gt_raw not in ("0", "1"):
            gt_raw = "1" if gt_raw.lower() in ("yes", "true", "1") else "0"

        records.append(
            {
                "uid": uid,
                "index": idx,
                "category": cat,
                "subcategory": subcat,
                "visual_input": vis_input,
                "set_id": set_id,
                "figure_id": fig_id,
                "question_id": qid,
                "question": str(row.get("question", "")).strip(),
                "gt_answer": gt_raw,
                "image_file": img_rel,
            }
        )

    with open(manifest_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print(f"[prepare] Wrote {len(records)} HallusionBench records to {manifest_path}")
    return manifest_path


def parse_yes_no(text: str) -> int:
    """Parse model output into 1 ('yes') or 0 ('no') for HallusionBench."""
    cleaned = (text or "").strip().lower()
    if not cleaned:
        return 0

    first_sent = re.split(r"[.\n!?]", cleaned, maxsplit=1)[0]
    first_tokens = re.findall(r"[a-z0-9]+", first_sent)
    if first_tokens:
        first_word = first_tokens[0]
        if first_word in ("yes", "yeah", "yep", "true", "1"):
            return 1
        if first_word in ("no", "nope", "not", "never", "false", "0"):
            return 0
        for tok in first_tokens:
            if tok in ("no", "not", "never", "false"):
                return 0
            if tok == "yes":
                return 1

    all_tokens = re.findall(r"[a-z0-9]+", cleaned)
    for tok in all_tokens:
        if tok in ("no", "not", "never", "false"):
            return 0
        if tok == "yes":
            return 1
    return 0


def _compute_group_metrics(items: List[Dict[str, Any]], preds_by_uid: Dict[str, int]) -> Dict[str, Any]:
    """Compute aAcc, fAcc, qAcc, precision, recall, F1, and yes_ratio on a list of records."""
    if not items:
        return {
            "samples": 0,
            "aAcc": 0.0,
            "fAcc": 0.0,
            "qAcc": 0.0,
            "f_groups": 0,
            "q_groups": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "yes_ratio": 0.0,
        }

    tp = fp = tn = fn = 0
    correct_count = 0
    yes_count = 0
    f_groups: Dict[Tuple[str, str, str, str], List[bool]] = defaultdict(list)
    q_groups: Dict[Tuple[str, str, str, str], List[bool]] = defaultdict(list)

    for item in items:
        uid = item["uid"]
        pred = int(preds_by_uid[uid])
        gt = 1 if str(item["gt_answer"]).strip() == "1" else 0
        is_correct = pred == gt
        if is_correct:
            correct_count += 1
        if pred == 1:
            yes_count += 1

        if pred == 1 and gt == 1:
            tp += 1
        elif pred == 1 and gt == 0:
            fp += 1
        elif pred == 0 and gt == 0:
            tn += 1
        else:
            fn += 1

        f_key = (
            str(item.get("category", "")),
            str(item.get("subcategory", "")),
            str(item.get("set_id", "")),
            str(item.get("figure_id", "")),
        )
        q_key = (
            str(item.get("category", "")),
            str(item.get("subcategory", "")),
            str(item.get("set_id", "")),
            str(item.get("question_id", "")),
        )
        f_groups[f_key].append(is_correct)
        q_groups[q_key].append(is_correct)

    n = len(items)
    a_acc = float(correct_count) / float(n)
    f_acc = float(sum(1 for vals in f_groups.values() if all(vals))) / float(len(f_groups))
    q_acc = float(sum(1 for vals in q_groups.values() if all(vals))) / float(len(q_groups))
    precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    yes_ratio = float(yes_count) / float(n)

    return {
        "samples": n,
        "aAcc": a_acc,
        "fAcc": f_acc,
        "qAcc": q_acc,
        "f_groups": len(f_groups),
        "q_groups": len(q_groups),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "yes_ratio": yes_ratio,
    }


def compute_hallusionbench_metrics(
    questions: List[Dict[str, Any]],
    answers_by_uid: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute overall, per-category, and per-visual_input HallusionBench metrics."""
    preds_by_uid: Dict[str, int] = {}
    for q in questions:
        uid = q["uid"]
        if uid not in answers_by_uid:
            raise KeyError(f"Missing answer for uid={uid}")
        preds_by_uid[uid] = parse_yes_no(answers_by_uid[uid]["text"])

    overall = _compute_group_metrics(questions, preds_by_uid)

    by_category: Dict[str, Dict[str, Any]] = {}
    for cat in sorted({str(q.get("category", "")) for q in questions}):
        cat_items = [q for q in questions if str(q.get("category", "")) == cat]
        by_category[cat] = _compute_group_metrics(cat_items, preds_by_uid)

    by_visual_input: Dict[str, Dict[str, Any]] = {}
    for vis in sorted({str(q.get("visual_input", "")) for q in questions}):
        vis_items = [q for q in questions if str(q.get("visual_input", "")) == vis]
        m = _compute_group_metrics(vis_items, preds_by_uid)
        by_visual_input[vis] = {
            "samples": m["samples"],
            "aAcc": m["aAcc"],
            "yes_ratio": m["yes_ratio"],
        }

    return {
        "overall": overall,
        "by_category": by_category,
        "by_visual_input": by_visual_input,
    }


def compute_visalign_table6_from_answers(answers_file: Path) -> Dict[str, Any]:
    """Compute VisAlign Table 6 breakdown (Hard visual_input='2' & Easy visual_input='1' x 9 subcategories)."""
    records: List[Dict[str, Any]] = []
    with open(answers_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    out: Dict[str, Any] = {}
    for split_name, vis_code in (("hard", "2"), ("easy", "1")):
        split_recs = [r for r in records if str(r.get("visual_input", "")).strip() == vis_code]
        col_scores: Dict[str, Optional[float]] = {}
        col_counts: Dict[str, int] = {}
        valid_vals: List[float] = []
        total_correct = 0
        total_n = 0
        for cat, subcat, _label in VISALIGN_TABLE6_COLS:
            key = f"{cat}/{subcat}"
            matched = [
                r for r in split_recs
                if str(r.get("category", "")).strip().upper() == cat
                and str(r.get("subcategory", "")).strip().lower() == subcat
            ]
            col_counts[key] = len(matched)
            if matched:
                corr = sum(
                    1 for r in matched
                    if parse_yes_no(r.get("text", "")) == (1 if str(r.get("gt_answer", "")).strip() == "1" else 0)
                )
                acc_pct = 100.0 * corr / len(matched)
                col_scores[key] = acc_pct
                valid_vals.append(acc_pct)
                total_correct += corr
                total_n += len(matched)
            else:
                col_scores[key] = None
        out[split_name] = {
            "columns": col_scores,
            "counts": col_counts,
            "macro_avg": (sum(valid_vals) / len(valid_vals)) if valid_vals else 0.0,
            "micro_avg": (100.0 * total_correct / total_n) if total_n > 0 else 0.0,
            "samples": total_n,
        }
    return out


def render_visalign_table6_markdown(
    model_tables: List[Tuple[str, Dict[str, Any]]],
    include_paper_refs: bool = True,
) -> str:
    """Render VisAlign Table 6 formatted Markdown (Hard & Easy x 9 subcategories)."""
    header = (
        "| Method | VD: Figure | VD: Illusion | VD: Math | VD: OCR | VD: Video | "
        "VS: Chart | VS: Map | VS: OCR | VS: Table | Average |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = ["## VisAlign Table 6 Breakdown (Category-wise HallusionBench Accuracy, %)"]

    for split_key, split_title in (("hard", "Hard Data Split (`visual_input=2`)"), ("easy", "Easy Data Split (`visual_input=1`)")):
        lines.extend(["", f"### {split_title}", "", header, sep])
        if include_paper_refs:
            for ref_name, ref_vals, ref_avg in VISALIGN_TABLE6_REFS[split_key]:
                cells = " | ".join(f"{v:.2f}" for v in ref_vals)
                lines.append(f"| {ref_name} | {cells} | **{ref_avg:.2f}** |")
        for name, tbl in model_tables:
            sp = tbl[split_key]
            cells = []
            for cat, subcat, _lbl in VISALIGN_TABLE6_COLS:
                val = sp["columns"].get(f"{cat}/{subcat}")
                cells.append("—" if val is None else f"{val:.2f}")
            lines.append(f"| {name} | {' | '.join(cells)} | **{sp['macro_avg']:.2f}** |")

    return "\n".join(lines) + "\n"


def run_hallusionbench_eval(
    model_path: str,
    model_base: Optional[str],
    eval_dir: Path,
    answers_file: Path,
    metrics_file: Path,
    conv_mode: str = "vicuna_v1",
    precision: str = "auto",
    max_samples: int = 0,
    max_new_tokens: int = 16,
    save_every: int = 50,
    label: Optional[str] = None,
    zero_gate: bool = False,
    use_cache: bool = False,
) -> Dict[str, Any]:
    """Run HallusionBench inference (with resume support) and compute exact metrics."""
    import shortuuid
    import torch
    from PIL import Image
    from tqdm import tqdm

    from videollava.constants import (
        DEFAULT_IM_END_TOKEN,
        DEFAULT_IM_START_TOKEN,
        DEFAULT_IMAGE_TOKEN,
        IMAGE_TOKEN_INDEX,
    )
    from videollava.conversation import SeparatorStyle, conv_templates
    from videollava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
    from videollava.model.builder import load_pretrained_model
    from videollava.utils import disable_torch_init

    manifest_path = eval_dir / "hallusionbench_image.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}. Run --action prepare first.")

    with open(manifest_path, "r", encoding="utf-8") as f:
        all_questions = [json.loads(line) for line in f if line.strip()]
    questions = all_questions[:max_samples] if max_samples > 0 else all_questions

    answers_by_uid: Dict[str, Dict[str, Any]] = {}
    if answers_file.exists():
        with open(answers_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                answers_by_uid[rec["uid"]] = rec

    pending = [q for q in questions if q["uid"] not in answers_by_uid]
    model_name = get_model_name_from_path(model_path)
    run_label = label or model_name
    print(f"[eval] {run_label}: {len(questions)} target questions ({len(answers_by_uid)} cached, {len(pending)} pending).")

    load_4bit, torch_dtype, prec_desc = resolve_precision(precision)
    if pending:
        disable_torch_init()
        print(
            f"[eval] Loading model='{model_path}' (base={model_base}, zero_gate={zero_gate}, use_cache={use_cache}) in {prec_desc}..."
        )
        tokenizer, model, processor, _ = load_pretrained_model(
            model_path=model_path,
            model_base=model_base,
            model_name=model_name,
            load_4bit=load_4bit,
            load_video_tower=False,
            torch_dtype=torch_dtype,
            load_mm_projector=True,
            zero_early_fusion_gate=zero_gate,
        )
        model.config.use_cache = use_cache
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.max_length = None
        model.eval()
        image_processor = processor["image"]
        embed_dtype = model.get_model().embed_tokens.weight.dtype
        input_dtype = embed_dtype if embed_dtype.is_floating_point else torch_dtype

        answers_file.parent.mkdir(parents=True, exist_ok=True)
        conv_template = conv_templates[conv_mode]
        stop_str = conv_template.sep if conv_template.sep_style != SeparatorStyle.TWO else conv_template.sep2

        t0 = time.time()
        with open(answers_file, "a", encoding="utf-8") as ans_f:
            for idx, item in enumerate(tqdm(pending, desc=f"HallusionBench ({run_label})"), start=1):
                uid = item["uid"]
                qs = item["question"]
                if "yes or no" not in qs.lower():
                    qs = qs.rstrip() + " Please answer yes or no."

                if getattr(model.config, "mm_use_im_start_end", False):
                    qs_prompt = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + qs
                else:
                    qs_prompt = DEFAULT_IMAGE_TOKEN + "\n" + qs

                conv = conv_template.copy()
                conv.append_message(conv.roles[0], qs_prompt)
                conv.append_message(conv.roles[1], None)
                prompt = conv.get_prompt()

                input_ids = tokenizer_image_token(
                    prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
                ).unsqueeze(0).to(model.device)
                attention_mask = torch.ones_like(input_ids)

                image_path = eval_dir / item["image_file"]
                image = Image.open(image_path).convert("RGB")
                image_tensor = process_images([image], image_processor, model.config)
                image_tensor = image_tensor.to(device=model.device, dtype=input_dtype)

                with torch.inference_mode():
                    output_ids = model.generate(
                        input_ids,
                        attention_mask=attention_mask,
                        pad_token_id=tokenizer.eos_token_id,
                        images=image_tensor,
                        do_sample=False,
                        num_beams=1,
                        max_new_tokens=max_new_tokens,
                        use_cache=use_cache,
                    )

                in_len = input_ids.shape[1]
                if output_ids.shape[1] > in_len and torch.equal(output_ids[:, :in_len], input_ids):
                    gen_ids = output_ids[:, in_len:]
                else:
                    gen_ids = output_ids

                output_text = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
                if stop_str and output_text.endswith(stop_str):
                    output_text = output_text[: -len(stop_str)].strip()

                record = {
                    "uid": uid,
                    "category": item["category"],
                    "subcategory": item["subcategory"],
                    "visual_input": item["visual_input"],
                    "set_id": item["set_id"],
                    "figure_id": item["figure_id"],
                    "question_id": item["question_id"],
                    "prompt": qs,
                    "text": output_text,
                    "pred": parse_yes_no(output_text),
                    "gt_answer": item["gt_answer"],
                    "answer_id": shortuuid.uuid(),
                    "model_id": model_name,
                }
                answers_by_uid[uid] = record
                ans_f.write(json.dumps(record) + "\n")
                if idx % save_every == 0:
                    ans_f.flush()
            ans_f.flush()

        elapsed = time.time() - t0
        print(f"[eval] Finished {len(pending)} questions in {elapsed:.1f}s ({len(pending)/max(elapsed, 1e-6):.2f} q/s).")

        del model, tokenizer, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    metrics = compute_hallusionbench_metrics(questions=questions, answers_by_uid=answers_by_uid)
    payload = {
        "label": run_label,
        "model_path": str(model_path),
        "model_base": model_base,
        "zero_gate": zero_gate,
        "use_cache": use_cache,
        "precision": prec_desc,
        "conv_mode": conv_mode,
        "max_samples": max_samples,
        "answers_file": str(answers_file),
        **metrics,
    }
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    ov = metrics["overall"]
    print(f"\n=== HallusionBench Results: {run_label} ===")
    print(
        f"  OVERALL (n={ov['samples']}) | aAcc: {ov['aAcc']*100:6.2f}% | "
        f"fAcc: {ov['fAcc']*100:6.2f}% ({ov['f_groups']} figs) | "
        f"qAcc: {ov['qAcc']*100:6.2f}% ({ov['q_groups']} qs) | "
        f"F1: {ov['f1']*100:6.2f}% | Yes%: {ov['yes_ratio']*100:6.2f}%"
    )
    for cat, cm in metrics["by_category"].items():
        print(
            f"    cat={cat:6s} (n={cm['samples']:3d}) | aAcc: {cm['aAcc']*100:6.2f}% | "
            f"fAcc: {cm['fAcc']*100:6.2f}% | qAcc: {cm['qAcc']*100:6.2f}% | Yes%: {cm['yes_ratio']*100:6.2f}%"
        )
    for vis, vm in metrics["by_visual_input"].items():
        print(
            f"    vis={vis:6s} (n={vm['samples']:3d}) | aAcc: {vm['aAcc']*100:6.2f}% | Yes%: {vm['yes_ratio']*100:6.2f}%"
        )
    return payload


def generate_comparison_report(
    models: List[Dict[str, Any]],
    output_dir: Path,
    names: Optional[List[str]] = None,
    drive_output_dir: Optional[Path] = None,
    extra_files_to_sync: Optional[List[Path]] = None,
) -> Path:
    """Build an N-model HallusionBench comparison Markdown + JSON report and sync to Drive."""
    if not models:
        raise ValueError("At least one model metrics dictionary is required for comparison.")
    if names is not None and len(names) != len(models):
        raise ValueError(f"Expected {len(models)} names, got {len(names)}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_names = [
        (names[i] if names is not None else models[i].get("label", f"Model {i+1}"))
        for i in range(len(models))
    ]
    ref_name = resolved_names[0]
    ref_overall = models[0]["overall"]

    md_lines = [
        "# HallusionBench Benchmark Comparison Report",
        "",
        "## Evaluated Models",
    ]
    for name, mdl in zip(resolved_names, models):
        md_lines.append(
            f"- **{name}**: `{mdl.get('model_path')}` (base=`{mdl.get('model_base')}`, precision=`{mdl.get('precision')}`)"
        )

    md_lines.extend(
        [
            "",
            f"## Summary (Deltas vs `{ref_name}`)",
            "",
            "| Model | aAcc (%) | fAcc (%) | qAcc (%) | VD aAcc (%) | VS aAcc (%) | Yes Ratio (%) | Δ aAcc (pp) | Δ fAcc (pp) | Δ qAcc (pp) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for idx, (name, mdl) in enumerate(zip(resolved_names, models)):
        ov = mdl["overall"]
        cats = mdl.get("by_category", {})
        vd_acc = cats.get("VD", {}).get("aAcc", 0.0) * 100.0
        vs_acc = cats.get("VS", {}).get("aAcc", 0.0) * 100.0
        if idx == 0:
            da = df = dq = "—"
        else:
            da = f"{(ov['aAcc'] - ref_overall['aAcc']) * 100.0:+.2f}"
            df = f"{(ov['fAcc'] - ref_overall['fAcc']) * 100.0:+.2f}"
            dq = f"{(ov['qAcc'] - ref_overall['qAcc']) * 100.0:+.2f}"
        md_lines.append(
            f"| {name} | {ov['aAcc']*100:.2f} | {ov['fAcc']*100:.2f} | {ov['qAcc']*100:.2f} | "
            f"{vd_acc:.2f} | {vs_acc:.2f} | {ov['yes_ratio']*100:.2f} | {da} | {df} | {dq} |"
        )

    md_text = "\n".join(md_lines) + "\n"

    table6_models: List[Tuple[str, Dict[str, Any]]] = []
    for name, mdl in zip(resolved_names, models):
        af = mdl.get("answers_file")
        if af and Path(af).is_file():
            table6_models.append((name, compute_visalign_table6_from_answers(Path(af))))
    if table6_models:
        md_text += "\n" + render_visalign_table6_markdown(table6_models, include_paper_refs=True)

    report_path = output_dir / "hallusionbench_comparison_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    combined_json = {
        "names": resolved_names,
        "models": [{"name": n, **m} for n, m in zip(resolved_names, models)],
        "visalign_table6": {n: t for n, t in table6_models},
    }
    json_path = output_dir / "hallusionbench_comparison_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(combined_json, f, indent=2)

    print("\n" + md_text)

    if drive_output_dir is not None:
        drive_root = Path("/content/drive/MyDrive")
        if drive_root.exists() or drive_output_dir.parent.exists():
            drive_output_dir.mkdir(parents=True, exist_ok=True)
            files_to_copy = [report_path, json_path]
            for path_item in extra_files_to_sync or []:
                if path_item and path_item.exists():
                    files_to_copy.append(path_item)
            for src in files_to_copy:
                shutil.copy2(src, drive_output_dir / src.name)
            print(f"[compare] Synced {len(files_to_copy)} files to Google Drive: {drive_output_dir}")

    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HallusionBench Evaluation & Comparison for Video-LLaVA / MuLER")
    parser.add_argument(
        "--action",
        required=True,
        choices=["prepare", "eval", "compare", "table6"],
        help="Pipeline stage to execute.",
    )
    parser.add_argument("--eval_dir", type=Path, default=Path("/content/eval/hallusionbench"))
    parser.add_argument("--force", action="store_true", help="Force re-download/re-export during prepare.")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--model_base", type=str, default=None)
    parser.add_argument("--zero_gate", action="store_true", help="Zero the early-fusion gate for no-fusion ablation.")
    parser.add_argument("--answers_file", type=Path, default=None)
    parser.add_argument("--answers_files", type=Path, nargs="+", default=None)
    parser.add_argument("--metrics_file", type=Path, default=None)
    parser.add_argument("--metrics_files", type=Path, nargs="+", default=None)
    parser.add_argument("--names", type=str, nargs="+", default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("/content/eval/stage2/hallusionbench/results"))
    parser.add_argument(
        "--drive_output_dir",
        type=Path,
        default=Path("/content/drive/MyDrive/Video-LLaVA/eval_results/stage2_stable/hallusionbench"),
    )
    parser.add_argument("--conv_mode", type=str, default="vicuna_v1")
    parser.add_argument("--precision", type=str, default="auto", choices=["auto", "fp16", "bf16", "4bit"])
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument(
        "--use_cache",
        action="store_true",
        help="Enable KV caching during generate() (disabled by default to avoid transformers 5.x cache bugs).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.action == "prepare":
        prepare_hallusionbench_data(args.eval_dir, force=args.force)
    elif args.action == "eval":
        if not args.model_path:
            raise ValueError("--model_path is required for --action eval.")
        safe_tag = (args.label or Path(args.model_path).name).replace("/", "_").replace(" ", "_")
        answers_file = args.answers_file or (args.eval_dir / "answers" / f"{safe_tag}.jsonl")
        metrics_file = args.metrics_file or (args.output_dir / f"{safe_tag}_metrics.json")
        run_hallusionbench_eval(
            model_path=args.model_path,
            model_base=args.model_base,
            eval_dir=args.eval_dir,
            answers_file=answers_file,
            metrics_file=metrics_file,
            conv_mode=args.conv_mode,
            precision=args.precision,
            max_samples=args.max_samples,
            max_new_tokens=args.max_new_tokens,
            save_every=args.save_every,
            label=args.label,
            zero_gate=args.zero_gate,
            use_cache=args.use_cache,
        )
        if args.drive_output_dir is not None:
            drive_root = Path("/content/drive/MyDrive")
            if drive_root.exists() or args.drive_output_dir.parent.exists():
                args.drive_output_dir.mkdir(parents=True, exist_ok=True)
                for src in (metrics_file, answers_file):
                    if src.exists():
                        shutil.copy2(src, args.drive_output_dir / src.name)
                print(f"[eval] Synced HallusionBench results to Google Drive: {args.drive_output_dir}")
    elif args.action == "compare":
        if not args.metrics_files or len(args.metrics_files) < 2:
            raise ValueError("--metrics_files with at least 2 metrics JSONs is required for --action compare.")
        loaded_models = []
        extra_sync: List[Path] = []
        for mf in args.metrics_files:
            with open(mf, "r", encoding="utf-8") as f:
                m_data = json.load(f)
            loaded_models.append(m_data)
            extra_sync.append(mf)
            if m_data.get("answers_file"):
                extra_sync.append(Path(m_data["answers_file"]))
        generate_comparison_report(
            models=loaded_models,
            output_dir=args.output_dir,
            names=args.names,
            drive_output_dir=args.drive_output_dir,
            extra_files_to_sync=extra_sync,
        )
    elif args.action == "table6":
        if not args.answers_files:
            raise ValueError("--answers_files is required for --action table6.")
        names = args.names or [p.stem for p in args.answers_files]
        if len(names) != len(args.answers_files):
            raise ValueError(f"Expected {len(args.answers_files)} names, got {len(names)}.")
        tables = [(n, compute_visalign_table6_from_answers(p)) for n, p in zip(names, args.answers_files)]
        md_text = render_visalign_table6_markdown(tables, include_paper_refs=True)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        md_path = args.output_dir / "hallusionbench_visalign_table6.md"
        json_path = args.output_dir / "hallusionbench_visalign_table6.json"
        md_path.write_text(md_text, encoding="utf-8")
        json_path.write_text(json.dumps({n: t for n, t in tables}, indent=2), encoding="utf-8")
        print("\n" + md_text)
        if args.drive_output_dir is not None:
            drive_root = Path("/content/drive/MyDrive")
            if drive_root.exists() or args.drive_output_dir.parent.exists():
                args.drive_output_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(md_path, args.drive_output_dir / md_path.name)
                shutil.copy2(json_path, args.drive_output_dir / json_path.name)
                print(f"[table6] Synced VisAlign Table 6 report to Google Drive: {args.drive_output_dir}")


if __name__ == "__main__":
    main()
