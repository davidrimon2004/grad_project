#!/usr/bin/env python3
"""
MME Evaluation & Comparison Suite for Video-LLaVA / MuLER (Google Colab).

Evaluates the 2,374 image-conditioned Yes/No questions of MME (`lmms-lab/MME`, split="test")
and computes the official MME metrics:
  - Per subtask: acc (question-level), acc+ (image-level: both questions of an image correct),
    score = (acc + acc+) * 100  (max 200 per subtask)
  - Perception score = sum of 10 perception subtasks (max 2000)
  - Cognition score  = sum of 4 cognition subtasks  (max 800)

Actions:
  prepare  Download `lmms-lab/MME`, save PNGs + JSONL manifest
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

PERCEPTION_TASKS: List[str] = [
    "existence", "count", "position", "color", "posters",
    "celebrity", "scene", "landmark", "artwork", "OCR",
]
COGNITION_TASKS: List[str] = [
    "commonsense_reasoning", "numerical_calculation", "text_translation", "code_reasoning",
]
ALL_TASKS: List[str] = PERCEPTION_TASKS + COGNITION_TASKS
EXPECTED_MME_SAMPLES = 2374

# LLaVA-1.5 style short-answer suffix (matches `llava_mme.jsonl` used by LLaVA-1.5 / Video-LLaVA evals)
LLAVA_SUFFIX = "\nAnswer the question using a single word or phrase."


def _canonical_task(name: str) -> str:
    low = str(name).strip().lower().replace(" ", "_")
    for t in ALL_TASKS:
        if t.lower() == low:
            return t
    return str(name).strip()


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


def prepare_mme_data(eval_dir: Path, force: bool = False) -> Path:
    """Download `lmms-lab/MME` (split='test') and cache PNGs + JSONL manifest."""
    from datasets import load_dataset
    from tqdm import tqdm

    eval_dir.mkdir(parents=True, exist_ok=True)
    images_dir = eval_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = eval_dir / "mme_test.jsonl"

    if manifest_path.exists() and not force:
        with open(manifest_path, "r", encoding="utf-8") as f:
            existing_lines = [line.strip() for line in f if line.strip()]
        if len(existing_lines) >= EXPECTED_MME_SAMPLES:
            existing_records = [json.loads(line) for line in existing_lines]
            if all(
                rec.get("image_file") and (eval_dir / rec["image_file"]).exists()
                for rec in existing_records
            ):
                print(f"[prepare] MME already prepared ({len(existing_records)} samples) at {manifest_path}")
                return manifest_path

    print("[prepare] Loading lmms-lab/MME (split='test') from Hugging Face...")
    ds = load_dataset("lmms-lab/MME", split="test")

    records: List[Dict[str, Any]] = []
    image_cache: Dict[Tuple[str, str], str] = {}
    for idx, row in enumerate(tqdm(ds, desc="Preparing MME")):
        task = _canonical_task(row.get("category", ""))
        raw_qid = row.get("question_id")
        image_key = str(raw_qid).strip() if raw_qid is not None and str(raw_qid).strip() else f"{idx}"  # e.g. "code_reasoning/0020.png"
        cache_key = (task, image_key)

        if cache_key not in image_cache:
            stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{task}__{image_key}")
            stem = re.sub(r"\.(png|jpg|jpeg|webp|bmp)$", "", stem, flags=re.IGNORECASE)
            img_rel = f"images/{stem}.png"
            img_path = eval_dir / img_rel
            if force or not img_path.exists():
                img = row["image"]
                if img.mode != "RGB":
                    img = img.convert("RGB")
                img.save(img_path, format="PNG")
            image_cache[cache_key] = img_rel

        raw_gt = row.get("answer")
        gt_norm = ("" if raw_gt is None else str(raw_gt)).strip().lower()
        if gt_norm.startswith("yes"):
            gt = "yes"
        elif gt_norm.startswith("no"):
            gt = "no"
        else:
            raise ValueError(f"Unexpected MME ground-truth answer at idx={idx}: {raw_gt!r}")
        records.append(
            {
                "uid": f"{idx:04d}",
                "index": idx,
                "category": task,
                "image_key": image_key,
                "question": str(row.get("question", "")).strip(),
                "gt_answer": gt,
                "image_file": image_cache[cache_key],
            }
        )

    with open(manifest_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    per_task = defaultdict(int)
    for r in records:
        per_task[r["category"]] += 1
    print(f"[prepare] Wrote {len(records)} MME records ({len(image_cache)} images) to {manifest_path}")
    for t in ALL_TASKS:
        print(f"    {t:24s}: {per_task.get(t, 0)}")
    return manifest_path


def parse_yes_no(text: str) -> str:
    """Parse model output into 'yes', 'no', or 'other' (official MME: 'other' counts as wrong)."""
    cleaned = (text or "").strip().lower()
    if not cleaned:
        return "other"
    first_sent = re.split(r"[.\n!?]", cleaned, maxsplit=1)[0]
    if re.search(r"\b(?:yes,?\s+or\s+no|no,?\s+or\s+yes)\b", first_sent):
        return "other"
    tokens = re.findall(r"[a-z]+", first_sent)
    if tokens:
        if tokens[0] in ("yes", "yeah", "yep", "true"):
            return "yes"
        if tokens[0] in ("no", "nope", "false"):
            return "no"
    has_yes = "yes" in tokens
    has_no = "no" in tokens or "not" in tokens
    if has_yes and not has_no:
        return "yes"
    if has_no and not has_yes:
        return "no"
    return "other"


def select_eval_questions(questions: List[Dict[str, Any]], max_per_category: int) -> List[Dict[str, Any]]:
    """Take up to N questions per subtask, keeping complete image groups intact for acc+."""
    if max_per_category <= 0:
        return questions
    cat_groups: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for q in questions:
        cat = q["category"]
        img_key = q["image_key"]
        if cat not in cat_groups:
            cat_groups[cat] = {}
        if img_key not in cat_groups[cat]:
            cat_groups[cat][img_key] = []
        cat_groups[cat][img_key].append(q)

    selected: List[Dict[str, Any]] = []
    for groups in cat_groups.values():
        cat_count = 0
        for group in groups.values():
            if cat_count + len(group) <= max_per_category:
                selected.extend(group)
                cat_count += len(group)
    if not selected:
        raise ValueError(
            f"max_per_category={max_per_category} yielded 0 selected questions "
            "(no complete image group fits within the limit)."
        )
    return selected


def compute_mme_metrics(
    questions: List[Dict[str, Any]],
    answers_by_uid: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute per-subtask acc / acc+ / score and Perception / Cognition totals."""
    if not questions:
        raise ValueError("Cannot compute MME metrics on 0 questions.")
    by_task: Dict[str, Dict[str, Any]] = {}
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for q in questions:
        if q["uid"] not in answers_by_uid:
            raise KeyError(f"Missing answer for uid={q['uid']}")
        grouped[q["category"]].append(q)

    total_yes = total_other = total_n = 0
    for task in ALL_TASKS + sorted(set(grouped) - set(ALL_TASKS)):
        items = grouped.get(task, [])
        if not items:
            continue
        img_groups: Dict[str, List[bool]] = defaultdict(list)
        correct = yes = other = 0
        for q in items:
            pred = parse_yes_no(answers_by_uid[q["uid"]]["text"])
            ok = pred == q["gt_answer"]
            correct += int(ok)
            yes += int(pred == "yes")
            other += int(pred == "other")
            img_groups[q["image_key"]].append(ok)
        n = len(items)
        acc = correct / n
        acc_plus = sum(1 for v in img_groups.values() if all(v)) / len(img_groups)
        by_task[task] = {
            "samples": n,
            "images": len(img_groups),
            "acc": acc,
            "acc_plus": acc_plus,
            "score": (acc + acc_plus) * 100.0,
            "yes_ratio": yes / n,
            "other_ratio": other / n,
        }
        total_yes += yes
        total_other += other
        total_n += n

    perception = sum(by_task[t]["score"] for t in PERCEPTION_TASKS if t in by_task)
    cognition = sum(by_task[t]["score"] for t in COGNITION_TASKS if t in by_task)
    return {
        "by_task": by_task,
        "perception": perception,
        "cognition": cognition,
        "total": perception + cognition,
        "perception_tasks_evaluated": sum(1 for t in PERCEPTION_TASKS if t in by_task),
        "cognition_tasks_evaluated": sum(1 for t in COGNITION_TASKS if t in by_task),
        "samples": total_n,
        "yes_ratio": (total_yes / total_n) if total_n else 0.0,
        "other_ratio": (total_other / total_n) if total_n else 0.0,
    }


def run_mme_eval(
    model_path: str,
    model_base: Optional[str],
    eval_dir: Path,
    answers_file: Path,
    metrics_file: Path,
    conv_mode: str = "vicuna_v1",
    precision: str = "auto",
    max_per_category: int = 0,
    max_new_tokens: int = 16,
    save_every: int = 50,
    label: Optional[str] = None,
    zero_gate: bool = False,
    use_cache: bool = False,
    prompt_style: str = "llava",
) -> Dict[str, Any]:
    """Run MME inference (with resume support) and compute official metrics."""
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

    if conv_mode not in conv_templates:
        raise ValueError(f"Unknown conv_mode '{conv_mode}'. Available: {sorted(conv_templates.keys())}")

    manifest_path = eval_dir / "mme_test.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}. Run --action prepare first.")

    with open(manifest_path, "r", encoding="utf-8") as f:
        all_questions = [json.loads(line) for line in f if line.strip()]
    questions = select_eval_questions(all_questions, max_per_category)

    answers_by_uid: Dict[str, Dict[str, Any]] = {}
    if answers_file.exists():
        with open(answers_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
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
            model.generation_config.do_sample = False
            model.generation_config.temperature = None
            model.generation_config.top_p = None
        model.eval()
        image_processor = processor["image"]
        embed_dtype = model.get_model().embed_tokens.weight.dtype
        input_dtype = embed_dtype if embed_dtype.is_floating_point else torch_dtype

        answers_file.parent.mkdir(parents=True, exist_ok=True)
        conv_template = conv_templates[conv_mode]
        stop_str = conv_template.sep if conv_template.sep_style != SeparatorStyle.TWO else conv_template.sep2

        t0 = time.time()
        with open(answers_file, "a", encoding="utf-8") as ans_f:
            for idx, item in enumerate(tqdm(pending, desc=f"MME ({run_label})"), start=1):
                qs = item["question"]
                if prompt_style == "llava" and "answer the question using a single word or phrase" not in qs.lower():
                    qs = qs.rstrip() + LLAVA_SUFFIX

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

                image = Image.open(eval_dir / item["image_file"]).convert("RGB")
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
                    "uid": item["uid"],
                    "category": item["category"],
                    "image_key": item["image_key"],
                    "prompt": qs,
                    "text": output_text,
                    "pred": parse_yes_no(output_text),
                    "gt_answer": item["gt_answer"],
                    "answer_id": shortuuid.uuid(),
                    "model_id": model_name,
                }
                answers_by_uid[item["uid"]] = record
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

    metrics = compute_mme_metrics(questions=questions, answers_by_uid=answers_by_uid)
    payload = {
        "label": run_label,
        "model_path": str(model_path),
        "model_base": model_base,
        "zero_gate": zero_gate,
        "use_cache": use_cache,
        "precision": prec_desc,
        "conv_mode": conv_mode,
        "prompt_style": prompt_style,
        "max_per_category": max_per_category,
        "max_new_tokens": max_new_tokens,
        "answers_file": str(answers_file),
        **metrics,
    }
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\n=== MME Results: {run_label} ===")
    for t, tm in metrics["by_task"].items():
        print(
            f"  {t:24s} (n={tm['samples']:3d}) | acc: {tm['acc']*100:6.2f}% | acc+: {tm['acc_plus']*100:6.2f}% | "
            f"score: {tm['score']:6.2f} | Yes%: {tm['yes_ratio']*100:5.1f} | Other%: {tm['other_ratio']*100:4.1f}"
        )
    print(
        f"  PERCEPTION: {metrics['perception']:.2f} / 2000 | COGNITION: {metrics['cognition']:.2f} / 800 | "
        f"TOTAL: {metrics['total']:.2f} / 2800"
    )
    return payload


def generate_comparison_report(
    models: List[Dict[str, Any]],
    output_dir: Path,
    names: Optional[List[str]] = None,
    drive_output_dir: Optional[Path] = None,
    extra_files_to_sync: Optional[List[Path]] = None,
) -> Path:
    """Build an N-model MME comparison Markdown + JSON report and sync to Drive."""
    if not models:
        raise ValueError("At least one model metrics dictionary is required for comparison.")
    if names is not None and len(names) != len(models):
        raise ValueError(f"Expected {len(models)} names, got {len(names)}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_names = [
        (names[i] if names is not None else models[i].get("label", f"Model {i+1}")) for i in range(len(models))
    ]
    ref_name, ref = resolved_names[0], models[0]

    md = [
        "# MME Benchmark Comparison Report",
        "",
        "## Evaluated Models",
    ]
    for name, mdl in zip(resolved_names, models):
        md.append(
            f"- **{name}**: `{mdl.get('model_path')}` (base=`{mdl.get('model_base')}`, precision=`{mdl.get('precision')}`, "
            f"prompt=`{mdl.get('prompt_style')}`, n={mdl.get('samples')})"
        )
    md.extend(
        [
            "",
            f"## Summary (Deltas vs `{ref_name}`)",
            "",
            "| Model | Perception (/2000) | Cognition (/800) | Total (/2800) | Yes Ratio (%) | Other (%) | Δ Perception | Δ Cognition |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for idx, (name, mdl) in enumerate(zip(resolved_names, models)):
        if idx == 0:
            dp = dc = "—"
        else:
            dp = f"{mdl['perception'] - ref['perception']:+.2f}"
            dc = f"{mdl['cognition'] - ref['cognition']:+.2f}"
        md.append(
            f"| {name} | {mdl['perception']:.2f} | {mdl['cognition']:.2f} | {mdl['total']:.2f} | "
            f"{mdl['yes_ratio']*100:.2f} | {mdl['other_ratio']*100:.2f} | {dp} | {dc} |"
        )

    for section, tasks in (("Perception Subtasks (score = acc + acc+, max 200)", PERCEPTION_TASKS),
                           ("Cognition Subtasks (score = acc + acc+, max 200)", COGNITION_TASKS)):
        md.extend(["", f"## {section}", "", "| Model | " + " | ".join(tasks) + " |",
                   "|---|" + "---:|" * len(tasks)])
        for name, mdl in zip(resolved_names, models):
            cells = []
            for t in tasks:
                tm = mdl.get("by_task", {}).get(t)
                cells.append("—" if tm is None else f"{tm['score']:.2f}")
            md.append(f"| {name} | " + " | ".join(cells) + " |")

    md_text = "\n".join(md) + "\n"
    report_path = output_dir / "mme_comparison_report.md"
    report_path.write_text(md_text, encoding="utf-8")

    json_path = output_dir / "mme_comparison_results.json"
    json_path.write_text(
        json.dumps({"names": resolved_names, "models": [{"name": n, **m} for n, m in zip(resolved_names, models)]}, indent=2),
        encoding="utf-8",
    )
    print("\n" + md_text)

    if drive_output_dir is not None:
        drive_root = Path("/content/drive/MyDrive")
        if drive_root.exists() or drive_output_dir.parent.exists():
            drive_output_dir.mkdir(parents=True, exist_ok=True)
            files_to_copy = [report_path, json_path]
            for p in extra_files_to_sync or []:
                if p and p.exists():
                    files_to_copy.append(p)
            copied = 0
            for src in files_to_copy:
                dst = drive_output_dir / src.name
                if src.resolve() != dst.resolve():
                    shutil.copy2(src, dst)
                    copied += 1
            print(f"[compare] Synced {copied} files to Google Drive: {drive_output_dir}")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MME Evaluation & Comparison for Video-LLaVA / MuLER")
    parser.add_argument("--action", required=True, choices=["prepare", "eval", "compare"])
    parser.add_argument("--eval_dir", type=Path, default=Path("/content/eval/mme"))
    parser.add_argument("--force", action="store_true", help="Force re-download/re-export during prepare.")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--model_base", type=str, default=None)
    parser.add_argument("--zero_gate", action="store_true", help="Zero the early-fusion gate for no-fusion ablation.")
    parser.add_argument("--answers_file", type=Path, default=None)
    parser.add_argument("--metrics_file", type=Path, default=None)
    parser.add_argument("--metrics_files", type=Path, nargs="+", default=None)
    parser.add_argument("--names", type=str, nargs="+", default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("/content/eval/stage2/mme/results"))
    parser.add_argument(
        "--drive_output_dir",
        type=Path,
        default=Path("/content/drive/MyDrive/Video-LLaVA/eval_results/stage2_stable/mme"),
    )
    parser.add_argument("--conv_mode", type=str, default="vicuna_v1")
    parser.add_argument("--precision", type=str, default="auto", choices=["auto", "fp16", "bf16", "4bit"])
    parser.add_argument("--max_per_category", type=int, default=0, help="Limit questions per subtask (smoke tests).")
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument(
        "--prompt_style",
        type=str,
        default="llava",
        choices=["llava", "raw"],
        help="'llava' appends the LLaVA-1.5 short-answer suffix; 'raw' uses the MME question verbatim.",
    )
    parser.add_argument(
        "--use_cache",
        action="store_true",
        help="Enable KV caching during generate() (disabled by default to avoid transformers 5.x cache bugs).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.action == "prepare":
        prepare_mme_data(args.eval_dir, force=args.force)
    elif args.action == "eval":
        if not args.model_path:
            raise ValueError("--model_path is required for --action eval.")
        safe_tag = (args.label or Path(args.model_path).name).replace("/", "_").replace(" ", "_")
        answers_file = args.answers_file or (args.eval_dir / "answers" / f"{safe_tag}.jsonl")
        metrics_file = args.metrics_file or (args.output_dir / f"{safe_tag}_metrics.json")
        run_mme_eval(
            model_path=args.model_path,
            model_base=args.model_base,
            eval_dir=args.eval_dir,
            answers_file=answers_file,
            metrics_file=metrics_file,
            conv_mode=args.conv_mode,
            precision=args.precision,
            max_per_category=args.max_per_category,
            max_new_tokens=args.max_new_tokens,
            save_every=args.save_every,
            label=args.label,
            zero_gate=args.zero_gate,
            use_cache=args.use_cache,
            prompt_style=args.prompt_style,
        )
        if args.drive_output_dir is not None:
            drive_root = Path("/content/drive/MyDrive")
            if drive_root.exists() or args.drive_output_dir.parent.exists():
                args.drive_output_dir.mkdir(parents=True, exist_ok=True)
                for src in (metrics_file, answers_file):
                    if src.exists():
                        dst = args.drive_output_dir / src.name
                        if src.resolve() != dst.resolve():
                            shutil.copy2(src, dst)
                print(f"[eval] Synced MME results to Google Drive: {args.drive_output_dir}")
    elif args.action == "compare":
        if not args.metrics_files or len(args.metrics_files) < 2:
            raise ValueError("--metrics_files with at least 2 metrics JSONs is required for --action compare.")
        loaded, extra = [], []
        for mf in args.metrics_files:
            with open(mf, "r", encoding="utf-8") as f:
                m = json.load(f)
            loaded.append(m)
            extra.append(mf)
            if m.get("answers_file"):
                extra.append(Path(m["answers_file"]))
        generate_comparison_report(
            models=loaded,
            output_dir=args.output_dir,
            names=args.names,
            drive_output_dir=args.drive_output_dir,
            extra_files_to_sync=extra,
        )


if __name__ == "__main__":
    main()
