"""Black-box acceptance & regression tests for scripts/eval_mme_colab.py and
Video_LLaVA_Colab_Stage2_Eval.ipynb.

Runs completely locally without `datasets`, `tabulate`, `nbformat`, `shortuuid`,
`IPython`, or CUDA GPUs.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import math
import py_compile
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List, Set

import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EVAL_MME_SCRIPT = REPO_ROOT / "scripts" / "eval_mme_colab.py"
NOTEBOOK_PATH = REPO_ROOT / "Video_LLaVA_Colab_Stage2_Eval.ipynb"

EVAL_SCRIPT_MAP: Dict[str, Path] = {
    "eval_mme_colab.py": REPO_ROOT / "scripts" / "eval_mme_colab.py",
    "eval_pope_colab.py": REPO_ROOT / "scripts" / "eval_pope_colab.py",
    "eval_caption_colab.py": REPO_ROOT / "scripts" / "eval_caption_colab.py",
    "eval_hallusionbench_colab.py": REPO_ROOT / "scripts" / "eval_hallusionbench_colab.py",
}


def _import_eval_mme():
    return importlib.import_module("scripts.eval_mme_colab")


def _extract_cli_options(script_module_name: str, monkeypatch: pytest.MonkeyPatch) -> Set[str]:
    """Capture all long/short option strings registered in a script's parse_args()."""
    mod = importlib.import_module(script_module_name)
    captured: Dict[str, argparse.ArgumentParser] = {}

    def fake_parse_args(self, args=None, namespace=None):
        captured["parser"] = self
        return argparse.Namespace()

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", fake_parse_args)
    mod.parse_args()
    parser = captured["parser"]
    opts: Set[str] = set()
    for action in parser._actions:
        opts.update(action.option_strings)
    return opts


def _make_manifest_row(
    uid: str,
    index: int,
    category: str,
    image_key: str,
    gt_answer: str,
    question: str = "Is there a cat?",
    image_file: str = "images/dummy.png",
) -> Dict[str, Any]:
    return {
        "uid": uid,
        "index": index,
        "category": category,
        "image_key": image_key,
        "question": question,
        "gt_answer": gt_answer,
        "image_file": image_file,
    }


def _install_fake_datasets(monkeypatch: pytest.MonkeyPatch, rows: List[Dict[str, Any]]) -> Dict[str, int]:
    calls = {"count": 0}
    fake_datasets = ModuleType("datasets")

    def load_dataset(name: str, split: str = "test"):
        assert name == "lmms-lab/MME"
        assert split == "test"
        calls["count"] += 1
        return list(rows)

    fake_datasets.load_dataset = load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    return calls


def _install_fake_shortuuid(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_su = ModuleType("shortuuid")
    counter = {"i": 0}

    def uuid() -> str:
        counter["i"] += 1
        return f"fake-uuid-{counter['i']}"

    fake_su.uuid = uuid  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "shortuuid", fake_su)


# ---------------------------------------------------------------------------
# 1. Syntax, import & CLI --help checks
# ---------------------------------------------------------------------------


def test_eval_mme_syntax_import_and_cli_help() -> None:
    py_compile.compile(str(EVAL_MME_SCRIPT), doraise=True)
    mod = _import_eval_mme()
    for attr in (
        "PERCEPTION_TASKS",
        "COGNITION_TASKS",
        "ALL_TASKS",
        "EXPECTED_MME_SAMPLES",
        "LLAVA_SUFFIX",
        "_canonical_task",
        "parse_yes_no",
        "select_eval_questions",
        "compute_mme_metrics",
        "prepare_mme_data",
        "run_mme_eval",
        "generate_comparison_report",
        "parse_args",
        "main",
    ):
        assert hasattr(mod, attr), f"Missing public symbol: {attr}"

    assert len(mod.PERCEPTION_TASKS) == 10
    assert len(mod.COGNITION_TASKS) == 4
    assert mod.EXPECTED_MME_SAMPLES == 2374

    res = subprocess.run(
        [sys.executable, str(EVAL_MME_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr
    for expected_flag in ("--action", "--zero_gate", "--use_cache", "--prompt_style", "--max_per_category"):
        assert expected_flag in res.stdout


# ---------------------------------------------------------------------------
# 2. parse_yes_no boundary cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        ("yes", "yes"),
        ("no", "no"),
        ("other", "other"),
        ("Well, yes.", "yes"),
        ("Actually, no.", "no"),
        ("Yes, there is no dog", "yes"),
        ("No, yes", "no"),
        ("Yes or no", "other"),
        ("Maybe", "other"),
        ("", "other"),
        ("YES!", "yes"),
        ("Nope.", "no"),
        ("Yeah, definitely.", "yes"),
        (None, "other"),
    ],
)
def test_parse_yes_no_boundaries(raw_text: Any, expected: str) -> None:
    mod = _import_eval_mme()
    assert mod.parse_yes_no(raw_text) == expected


# ---------------------------------------------------------------------------
# 3. _canonical_task normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_task", "expected"),
    [
        ("OCR", "OCR"),
        ("ocr", "OCR"),
        ("  ocr  ", "OCR"),
        ("Existence", "existence"),
        ("  existence ", "existence"),
        ("Code Reasoning", "code_reasoning"),
        ("code reasoning", "code_reasoning"),
        ("CODE_REASONING", "code_reasoning"),
        ("Commonsense Reasoning", "commonsense_reasoning"),
        ("  custom_task ", "custom_task"),
    ],
)
def test_canonical_task_normalization(raw_task: str, expected: str) -> None:
    mod = _import_eval_mme()
    assert mod._canonical_task(raw_task) == expected


# ---------------------------------------------------------------------------
# 4. select_eval_questions pair preservation & error handling
# ---------------------------------------------------------------------------


def test_select_eval_questions_adjacent_and_non_adjacent() -> None:
    mod = _import_eval_mme()

    adjacent = [
        _make_manifest_row("0", 0, "existence", "imgA", "yes"),
        _make_manifest_row("1", 1, "existence", "imgA", "no"),
        _make_manifest_row("2", 2, "existence", "imgB", "yes"),
        _make_manifest_row("3", 3, "existence", "imgB", "no"),
        _make_manifest_row("4", 4, "OCR", "imgC", "yes"),
        _make_manifest_row("5", 5, "OCR", "imgC", "no"),
    ]
    assert mod.select_eval_questions(adjacent, 0) == adjacent

    sel_adj = mod.select_eval_questions(adjacent, 2)
    assert [(q["category"], q["image_key"]) for q in sel_adj] == [
        ("existence", "imgA"),
        ("existence", "imgA"),
        ("OCR", "imgC"),
        ("OCR", "imgC"),
    ]

    # Odd budget (3) with 2 questions/image keeps 1 complete pair (2 questions), never dangling half-pair
    sel_odd = mod.select_eval_questions(adjacent, 3)
    assert [q["uid"] for q in sel_odd if q["category"] == "existence"] == ["0", "1"]

    # Non-adjacent / grouped-by-answer manifest: all 'yes' rows come before all 'no' rows
    non_adjacent = [
        _make_manifest_row("0", 0, "existence", "imgA", "yes"),
        _make_manifest_row("1", 1, "existence", "imgB", "yes"),
        _make_manifest_row("2", 2, "existence", "imgC", "yes"),
        _make_manifest_row("3", 3, "existence", "imgA", "no"),
        _make_manifest_row("4", 4, "existence", "imgB", "no"),
        _make_manifest_row("5", 5, "existence", "imgC", "no"),
    ]
    sel_non_adj = mod.select_eval_questions(non_adjacent, 2)
    assert len(sel_non_adj) == 2
    assert {q["image_key"] for q in sel_non_adj} == {"imgA"}
    assert {q["uid"] for q in sel_non_adj} == {"0", "3"}


def test_select_eval_questions_raises_when_zero_selected() -> None:
    mod = _import_eval_mme()
    pairs = [
        _make_manifest_row("0", 0, "existence", "imgA", "yes"),
        _make_manifest_row("1", 1, "existence", "imgA", "no"),
    ]
    with pytest.raises(ValueError):
        mod.select_eval_questions(pairs, 1)


# ---------------------------------------------------------------------------
# 5. compute_mme_metrics exact formulas & error cases
# ---------------------------------------------------------------------------


def test_compute_mme_metrics_exact_and_other_penalty() -> None:
    mod = _import_eval_mme()
    questions = [
        # existence: img1 both correct (yes/no), img2 one correct (yes) + one 'other' (wrong for gt='no')
        # -> 3/4 correct => acc=0.75; 1/2 images fully correct => acc_plus=0.5; score=125.0
        _make_manifest_row("e1", 0, "existence", "img1", "yes"),
        _make_manifest_row("e2", 1, "existence", "img1", "no"),
        _make_manifest_row("e3", 2, "existence", "img2", "yes"),
        _make_manifest_row("e4", 3, "existence", "img2", "no"),
        # code_reasoning: 1 image, both wrong -> acc=0.0, acc_plus=0.0, score=0.0
        _make_manifest_row("c1", 4, "code_reasoning", "img3", "yes"),
        _make_manifest_row("c2", 5, "code_reasoning", "img3", "no"),
    ]
    answers = {
        "e1": {"text": "Yes."},
        "e2": {"text": "No."},
        "e3": {"text": "Well, yes."},
        "e4": {"text": "Maybe"},  # 'other' -> counts as wrong & increments other_ratio
        "c1": {"text": "No"},
        "c2": {"text": "Yes"},
    }
    m = mod.compute_mme_metrics(questions, answers)

    ex = m["by_task"]["existence"]
    assert ex["acc"] == pytest.approx(0.75)
    assert ex["acc_plus"] == pytest.approx(0.5)
    assert ex["score"] == pytest.approx(125.0)
    assert ex["yes_ratio"] == pytest.approx(2 / 4)
    assert ex["other_ratio"] == pytest.approx(1 / 4)

    cr = m["by_task"]["code_reasoning"]
    assert cr["acc"] == pytest.approx(0.0)
    assert cr["acc_plus"] == pytest.approx(0.0)
    assert cr["score"] == pytest.approx(0.0)

    assert m["perception"] == pytest.approx(125.0)
    assert m["cognition"] == pytest.approx(0.0)
    assert m["total"] == pytest.approx(125.0)
    assert m["perception_tasks_evaluated"] == 1
    assert m["cognition_tasks_evaluated"] == 1
    assert m["samples"] == 6
    # Predicted yes: e1, e3, c2 -> 3/6 = 0.5; other: e4 -> 1/6
    assert m["yes_ratio"] == pytest.approx(3 / 6)
    assert m["other_ratio"] == pytest.approx(1 / 6)


def test_compute_mme_metrics_errors() -> None:
    mod = _import_eval_mme()
    with pytest.raises(ValueError):
        mod.compute_mme_metrics([], {})

    q = [_make_manifest_row("0000", 0, "existence", "img1", "yes")]
    with pytest.raises(KeyError):
        mod.compute_mme_metrics(q, {})


# ---------------------------------------------------------------------------
# 6. prepare_mme_data (mocked datasets.load_dataset)
# ---------------------------------------------------------------------------


def test_prepare_mme_data_exports_images_fallbacks_and_extensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _import_eval_mme()
    rgb_img = Image.new("RGB", (8, 8), color=(10, 20, 30))
    gray_img = Image.new("L", (8, 8), color=128)

    rows = [
        {
            "category": "ocr",
            "question_id": None,  # must fall back to "0"
            "question": "Is text visible?",
            "answer": "Yes",
            "image": gray_img,
        },
        {
            "category": "ocr",
            "question_id": "   ",  # blank must fall back to "1", not collide with "0"
            "question": "Is text blue?",
            "answer": "No",
            "image": rgb_img,
        },
        {
            "category": "existence",
            "question_id": "sample/photo.WEBP",
            "question": "Is there a car?",
            "answer": "YES",
            "image": rgb_img,
        },
        {
            "category": "existence",
            "question_id": "sample/photo2.bmp",
            "question": "Is there a bus?",
            "answer": "no",
            "image": rgb_img,
        },
    ]
    _install_fake_datasets(monkeypatch, rows)
    eval_dir = tmp_path / "mme_eval"
    manifest_path = mod.prepare_mme_data(eval_dir, force=False)
    assert manifest_path.is_file()

    recs = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(recs) == 4
    assert recs[0]["category"] == "OCR"
    assert recs[0]["image_key"] == "0"
    assert recs[1]["image_key"] == "1"
    assert recs[0]["image_file"] != recs[1]["image_file"]
    assert recs[2]["image_file"].endswith(".png")
    assert ".webp" not in recs[2]["image_file"].lower()
    assert recs[3]["image_file"].endswith(".png")
    assert ".bmp" not in recs[3]["image_file"].lower()
    for r in recs:
        img_path = eval_dir / r["image_file"]
        assert img_path.is_file()
        with Image.open(img_path) as saved:
            assert saved.mode == "RGB"


@pytest.mark.parametrize("bad_answer", ["", "   ", "maybe", None])
def test_prepare_mme_data_rejects_invalid_gt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_answer: Any
) -> None:
    mod = _import_eval_mme()
    rows = [
        {
            "category": "existence",
            "question_id": "001.jpg",
            "question": "Valid?",
            "answer": bad_answer,
            "image": Image.new("RGB", (4, 4)),
        }
    ]
    _install_fake_datasets(monkeypatch, rows)
    with pytest.raises(ValueError):
        mod.prepare_mme_data(tmp_path / "mme_bad", force=True)


def test_prepare_mme_data_cache_reuse_and_missing_image_regeneration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _import_eval_mme()
    eval_dir = tmp_path / "mme_cache"
    images_dir = eval_dir / "images"
    images_dir.mkdir(parents=True)
    cached_img = images_dir / "cached.png"
    Image.new("RGB", (4, 4)).save(cached_img, format="PNG")

    manifest_path = eval_dir / "mme_test.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for i in range(mod.EXPECTED_MME_SAMPLES):
            f.write(
                json.dumps(
                    _make_manifest_row(f"{i:04d}", i, "existence", f"k{i//2}", "yes" if i % 2 == 0 else "no", image_file="images/cached.png")
                )
                + "\n"
            )

    ds_rows = [
        {
            "category": "existence",
            "question_id": "regen.png",
            "question": "Regenerated?",
            "answer": "yes",
            "image": Image.new("RGB", (4, 4)),
        }
    ]
    calls = _install_fake_datasets(monkeypatch, ds_rows)

    # Cache hit when manifest has >= EXPECTED_MME_SAMPLES and referenced PNG exists
    mod.prepare_mme_data(eval_dir, force=False)
    assert calls["count"] == 0

    # Delete referenced PNG -> must NOT short-circuit; must regenerate
    cached_img.unlink()
    mod.prepare_mme_data(eval_dir, force=False)
    assert calls["count"] == 1
    recs = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(recs) == 1
    assert (eval_dir / recs[0]["image_file"]).is_file()


# ---------------------------------------------------------------------------
# 7. run_mme_eval (mocked load_pretrained_model + shortuuid)
# ---------------------------------------------------------------------------


def _setup_run_mme_eval_fixtures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    questions: List[Dict[str, Any]],
    generated_texts: List[str],
):
    eval_dir = tmp_path / "mme"
    (eval_dir / "images").mkdir(parents=True, exist_ok=True)
    for q in questions:
        img_p = eval_dir / q["image_file"]
        img_p.parent.mkdir(parents=True, exist_ok=True)
        if not img_p.exists():
            Image.new("RGB", (8, 8)).save(img_p, format="PNG")

    manifest_path = eval_dir / "mme_test.jsonl"
    manifest_path.write_text("\n".join(json.dumps(q) for q in questions) + "\n", encoding="utf-8")

    _install_fake_shortuuid(monkeypatch)

    load_calls: List[Dict[str, Any]] = []
    generate_calls: List[Dict[str, Any]] = []
    captured_prompts: List[str] = []
    gen_idx = {"i": 0}

    class FakeModel:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.config = SimpleNamespace(use_cache=True, mm_use_im_start_end=False)
            self.generation_config = SimpleNamespace(
                max_length=2048,
                do_sample=True,
                temperature=0.9,
                top_p=0.6,
            )

        def eval(self):
            return self

        def get_model(self):
            return SimpleNamespace(embed_tokens=SimpleNamespace(weight=torch.zeros((1,), dtype=torch.float32)))

        def generate(self, input_ids, **kwargs):
            generate_calls.append({"input_ids": input_ids, **kwargs})
            extra = torch.tensor([[101, 102]], dtype=input_ids.dtype)
            return torch.cat([input_ids, extra], dim=1)

    fake_model = FakeModel()

    class FakeTokenizer:
        eos_token_id = 2

        def batch_decode(self, gen_ids, skip_special_tokens=True):
            i = gen_idx["i"]
            gen_idx["i"] += 1
            return [generated_texts[i]]

    def fake_load_pretrained_model(**kwargs):
        load_calls.append(kwargs)
        return FakeTokenizer(), fake_model, {"image": object()}, None

    def fake_tokenizer_image_token(prompt, tokenizer, image_token_index, return_tensors="pt"):
        captured_prompts.append(prompt)
        return torch.tensor([1, 2, 3], dtype=torch.long)

    def fake_process_images(images, image_processor, cfg):
        return torch.zeros((len(images), 3, 4, 4), dtype=torch.float32)

    import videollava.mm_utils as mm_utils
    import videollava.model.builder as builder
    import videollava.utils as vl_utils

    monkeypatch.setattr(builder, "load_pretrained_model", fake_load_pretrained_model)
    monkeypatch.setattr(mm_utils, "tokenizer_image_token", fake_tokenizer_image_token)
    monkeypatch.setattr(mm_utils, "process_images", fake_process_images)
    monkeypatch.setattr(vl_utils, "disable_torch_init", lambda: None)

    return eval_dir, fake_model, load_calls, generate_calls, captured_prompts


def test_run_mme_eval_defaults_greedy_reset_suffix_dedup_and_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _import_eval_mme()
    import inspect

    sig = inspect.signature(mod.run_mme_eval)
    assert sig.parameters["use_cache"].default is False
    assert sig.parameters["zero_gate"].default is False
    assert sig.parameters["prompt_style"].default == "llava"

    questions = [
        _make_manifest_row(
            "0000",
            0,
            "existence",
            "img1",
            "yes",
            question="Is there a dog?",
            image_file="images/img1.png",
        ),
        _make_manifest_row(
            "0001",
            1,
            "existence",
            "img1",
            "no",
            question="Is there a cat? Answer the question using a single word or phrase.",
            image_file="images/img1.png",
        ),
    ]
    eval_dir, fake_model, load_calls, generate_calls, captured_prompts = _setup_run_mme_eval_fixtures(
        tmp_path, monkeypatch, questions, ["Yes.", "No."]
    )

    answers_file = tmp_path / "out" / "ans.jsonl"
    metrics_file = tmp_path / "out" / "metrics.json"
    payload = mod.run_mme_eval(
        model_path="fake/ckpt-600",
        model_base="lmsys/vicuna-7b-v1.5",
        eval_dir=eval_dir,
        answers_file=answers_file,
        metrics_file=metrics_file,
        precision="auto",
        max_new_tokens=16,
        label="ckpt-600 (Zero-Gate)",
        zero_gate=True,
    )

    assert len(load_calls) == 1
    assert load_calls[0]["zero_early_fusion_gate"] is True
    assert load_calls[0]["load_video_tower"] is False
    assert load_calls[0]["load_mm_projector"] is True

    # Greedy reset on generation_config + use_cache=False
    assert fake_model.config.use_cache is False
    assert fake_model.generation_config.max_length is None
    assert fake_model.generation_config.do_sample is False
    assert fake_model.generation_config.temperature is None
    assert fake_model.generation_config.top_p is None
    assert all(c["use_cache"] is False and c["do_sample"] is False and c["num_beams"] == 1 for c in generate_calls)

    # LLAVA_SUFFIX appended once for q0, deduplicated for q1
    assert captured_prompts[0].count("Answer the question using a single word or phrase.") == 1
    assert captured_prompts[1].count("Answer the question using a single word or phrase.") == 1

    # Saved metrics JSON schema
    saved = json.loads(metrics_file.read_text(encoding="utf-8"))
    expected_keys = {
        "label",
        "model_path",
        "model_base",
        "zero_gate",
        "use_cache",
        "precision",
        "conv_mode",
        "prompt_style",
        "max_per_category",
        "max_new_tokens",
        "answers_file",
        "by_task",
        "perception",
        "cognition",
        "total",
        "perception_tasks_evaluated",
        "cognition_tasks_evaluated",
        "samples",
        "yes_ratio",
        "other_ratio",
    }
    assert expected_keys.issubset(saved.keys())
    assert saved["zero_gate"] is True
    assert saved["use_cache"] is False
    assert saved["max_new_tokens"] == 16
    assert saved["perception"] == pytest.approx(200.0)
    assert payload == saved


def test_run_mme_eval_raw_prompt_resumability_and_fast_conv_mode_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _import_eval_mme()
    questions = [
        _make_manifest_row("0000", 0, "existence", "img1", "yes", question="Raw question 1?", image_file="images/img1.png"),
        _make_manifest_row("0001", 1, "existence", "img1", "no", question="Raw question 2?", image_file="images/img1.png"),
    ]
    eval_dir, _, load_calls, _, captured_prompts = _setup_run_mme_eval_fixtures(
        tmp_path, monkeypatch, questions, ["Yes.", "No."]
    )

    # 1) Invalid conv_mode fails BEFORE model load
    with pytest.raises(ValueError):
        mod.run_mme_eval(
            model_path="fake/ckpt",
            model_base=None,
            eval_dir=eval_dir,
            answers_file=tmp_path / "bad_ans.jsonl",
            metrics_file=tmp_path / "bad_metrics.json",
            conv_mode="nonexistent_conv_template_xyz",
        )
    assert len(load_calls) == 0

    # 2) Pre-seed 1 cached answer -> only remaining 1 question runs with raw prompt
    answers_file = tmp_path / "resumable" / "ans.jsonl"
    answers_file.parent.mkdir(parents=True)
    answers_file.write_text(
        json.dumps({"uid": "0000", "text": "Yes."}) + "\n",
        encoding="utf-8",
    )
    metrics_file = tmp_path / "resumable" / "metrics.json"
    mod.run_mme_eval(
        model_path="fake/ckpt",
        model_base=None,
        eval_dir=eval_dir,
        answers_file=answers_file,
        metrics_file=metrics_file,
        prompt_style="raw",
    )
    assert len(load_calls) == 1
    assert len(captured_prompts) == 1
    assert "Answer the question using a single word or phrase." not in captured_prompts[0]
    assert "Raw question 2?" in captured_prompts[0]

    # 3) Re-run when ALL UIDs are cached -> load_pretrained_model must NOT be called
    load_calls.clear()
    mod.run_mme_eval(
        model_path="fake/ckpt",
        model_base=None,
        eval_dir=eval_dir,
        answers_file=answers_file,
        metrics_file=metrics_file,
        prompt_style="raw",
    )
    assert len(load_calls) == 0


def test_cli_eval_drive_sync_samefile_safe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _import_eval_mme()
    questions = [
        _make_manifest_row("0000", 0, "existence", "img1", "yes", image_file="images/img1.png"),
        _make_manifest_row("0001", 1, "existence", "img1", "no", image_file="images/img1.png"),
    ]
    eval_dir, _, _, _, _ = _setup_run_mme_eval_fixtures(tmp_path, monkeypatch, questions, ["Yes.", "No."])
    same_dir = tmp_path / "shared_drive_and_local"
    same_dir.mkdir()
    answers_file = same_dir / "ans.jsonl"
    metrics_file = same_dir / "m_metrics.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_mme_colab.py",
            "--action",
            "eval",
            "--model_path",
            "fake/ckpt",
            "--eval_dir",
            str(eval_dir),
            "--answers_file",
            str(answers_file),
            "--metrics_file",
            str(metrics_file),
            "--output_dir",
            str(same_dir),
            "--drive_output_dir",
            str(same_dir),
        ],
    )
    mod.main()
    assert metrics_file.is_file()
    assert answers_file.is_file()


# ---------------------------------------------------------------------------
# 8. generate_comparison_report & CLI --action compare
# ---------------------------------------------------------------------------


def _synthetic_mme_payload(label: str, perception: float, cognition: float, answers_file: str = "") -> Dict[str, Any]:
    return {
        "label": label,
        "model_path": f"/ckpt/{label}",
        "model_base": "lmsys/vicuna-7b-v1.5",
        "zero_gate": "zero" in label.lower(),
        "use_cache": False,
        "precision": "bf16",
        "conv_mode": "vicuna_v1",
        "prompt_style": "llava",
        "max_per_category": 0,
        "max_new_tokens": 16,
        "answers_file": answers_file,
        "by_task": {
            "existence": {"samples": 2, "images": 1, "acc": 0.5, "acc_plus": 0.0, "score": perception, "yes_ratio": 0.5, "other_ratio": 0.0},
            "code_reasoning": {"samples": 2, "images": 1, "acc": 0.5, "acc_plus": 0.0, "score": cognition, "yes_ratio": 0.5, "other_ratio": 0.0},
        },
        "perception": perception,
        "cognition": cognition,
        "total": perception + cognition,
        "perception_tasks_evaluated": 1,
        "cognition_tasks_evaluated": 1,
        "samples": 4,
        "yes_ratio": 0.5,
        "other_ratio": 0.0,
    }


def test_generate_comparison_report_and_cli_compare_samefile_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _import_eval_mme()
    out_dir = tmp_path / "mme_compare"
    out_dir.mkdir()

    zg_ans = out_dir / "zg.jsonl"
    full_ans = out_dir / "full.jsonl"
    zg_ans.write_text('{"uid":"0","text":"yes"}\n', encoding="utf-8")
    full_ans.write_text('{"uid":"0","text":"yes"}\n', encoding="utf-8")

    m_zg = _synthetic_mme_payload("Zero-Gate", 1000.0, 300.0, answers_file=str(zg_ans))
    m_full = _synthetic_mme_payload("Full", 1120.5, 280.0, answers_file=str(full_ans))

    mf_zg = out_dir / "zg_metrics.json"
    mf_full = out_dir / "full_metrics.json"
    mf_zg.write_text(json.dumps(m_zg), encoding="utf-8")
    mf_full.write_text(json.dumps(m_full), encoding="utf-8")

    # Direct function call with drive_output_dir == out_dir (SameFileError guard)
    report_path = mod.generate_comparison_report(
        models=[m_zg, m_full],
        output_dir=out_dir,
        names=["Zero-Gate", "Full"],
        drive_output_dir=out_dir,
        extra_files_to_sync=[mf_zg, mf_full, zg_ans, full_ans],
    )
    assert report_path.is_file()
    md_text = report_path.read_text(encoding="utf-8")
    assert "+120.50" in md_text
    assert "-20.00" in md_text
    assert "| Zero-Gate |" in md_text
    assert "| Full |" in md_text

    res_json = json.loads((out_dir / "mme_comparison_results.json").read_text(encoding="utf-8"))
    assert res_json["names"] == ["Zero-Gate", "Full"]
    assert len(res_json["models"]) == 2

    # CLI --action compare with separate drive_dir and same drive_dir
    drive_dir = tmp_path / "drive_mme"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_mme_colab.py",
            "--action",
            "compare",
            "--metrics_files",
            str(mf_zg),
            str(mf_full),
            "--names",
            "Zero-Gate",
            "Full",
            "--output_dir",
            str(out_dir),
            "--drive_output_dir",
            str(drive_dir),
        ],
    )
    mod.main()
    assert (drive_dir / "mme_comparison_report.md").is_file()
    assert (drive_dir / "mme_comparison_results.json").is_file()
    assert (drive_dir / "zg_metrics.json").is_file()
    assert (drive_dir / "full.jsonl").is_file()


# ---------------------------------------------------------------------------
# 9. Video_LLaVA_Colab_Stage2_Eval.ipynb structural & consistency checks
# ---------------------------------------------------------------------------


def _load_notebook() -> Dict[str, Any]:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _strip_line_magics(src: str) -> str:
    """Filter Colab `!` shell and `%` line-magic statements (including `\\` continuations)."""
    kept: List[str] = []
    in_magic_cont = False
    for line in src.splitlines():
        stripped = line.lstrip()
        if in_magic_cont:
            in_magic_cont = line.rstrip().endswith("\\")
            continue
        if stripped.startswith(("!", "%")):
            in_magic_cont = line.rstrip().endswith("\\")
            continue
        kept.append(line)
    return "\n".join(kept)


def test_notebook_valid_json_and_ast_parse() -> None:
    nb = _load_notebook()
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 53

    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if src.lstrip().startswith("%%bash"):
            continue
        cleaned = _strip_line_magics(src)
        if cleaned.strip():
            ast.parse(cleaned, filename=f"notebook_cell_{idx}")


def test_notebook_cli_flags_match_scripts_parse_args(monkeypatch: pytest.MonkeyPatch) -> None:
    nb = _load_notebook()
    valid_flags = {
        script_name: _extract_cli_options(f"scripts.{Path(script_name).stem}", monkeypatch)
        for script_name in EVAL_SCRIPT_MAP
    }

    invocations_checked = 0
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])

        is_bash_cell = src.lstrip().startswith("%%bash")

        # 1) Check shell invocations (%%bash cells or `!python ...` magic lines)
        joined = src.replace("\\\n", " ")
        for line in joined.splitlines():
            stripped = line.lstrip()
            if not is_bash_cell and not stripped.startswith("!"):
                continue
            for script_name, allowed in valid_flags.items():
                if f"scripts/{script_name}" in line:
                    tokens = shlex.split(stripped.lstrip("!"), comments=True)
                    for tok in tokens:
                        if tok.startswith("--"):
                            flag = tok.split("=", 1)[0]
                            assert flag in allowed, (
                                f"Cell {idx} passes unknown flag {flag!r} to {script_name}"
                            )
                    invocations_checked += 1

        # 2) Check Python subprocess.run(['python', 'scripts/eval_*.py', ...])
        if not is_bash_cell:
            cleaned = _strip_line_magics(src)
            if cleaned.strip():
                tree = ast.parse(cleaned)
                for node in ast.walk(tree):
                    if isinstance(node, ast.List) and len(node.elts) >= 2:
                        elts_str = [
                            elt.value
                            for elt in node.elts
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                        ]
                        for script_name, allowed in valid_flags.items():
                            if f"scripts/{script_name}" in elts_str:
                                for s in elts_str:
                                    if s.startswith("--"):
                                        assert s in allowed, (
                                            f"Cell {idx} subprocess.run passes unknown flag {s!r} to {script_name}"
                                        )
                                invocations_checked += 1

    assert invocations_checked >= 15


def test_notebook_cell_contracts_smoke_hb_and_mme_markdown() -> None:
    nb = _load_notebook()
    cells = nb["cells"]

    # Cell 12: Quick Smoke Test must run --action compare for all 4 smoke benchmarks
    smoke_src = "".join(cells[12]["source"])
    assert "%%bash" in smoke_src
    joined_smoke = smoke_src.replace("\\\n", " ")
    for script_name, results_subpath in (
        ("eval_pope_colab.py", "/content/eval/stage2/pope/results"),
        ("eval_pope_colab.py", "/content/eval/stage2/pope_aokvqa/results"),
        ("eval_caption_colab.py", "/content/eval/stage2/coco_caption/results"),
        ("eval_mme_colab.py", "/content/eval/stage2/mme/results"),
    ):
        assert re.search(
            rf"{re.escape(script_name)}.*--action\s+compare.*{re.escape(results_subpath)}",
            joined_smoke,
        ), f"Cell 12 missing --action compare for {script_name} ({results_subpath})"

    # Cell 42: HallusionBench compare filters out smoke_* metrics JSONs
    hb_cmp_src = "".join(cells[42]["source"])
    assert "smoke_" in hb_cmp_src
    assert re.search(r"not\s+os\.path\.basename\([^)]+\)\.startswith\(['\"]smoke_['\"]\)", hb_cmp_src)

    # Cell 43: MME markdown states (acc + acc+) * 100
    mme_md = "".join(cells[43]["source"])
    assert re.search(r"\(acc\s*\+\s*acc\+\)\s*\*\s*100", mme_md)


@pytest.mark.parametrize("with_tabulate", [False, True])
def test_notebook_section17_summary_isolated_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_tabulate: bool
) -> None:
    nb = _load_notebook()
    cell52_src = "".join(nb["cells"][52]["source"])

    stage2_root = tmp_path / "stage2"
    drive_root = tmp_path / "drive_mydrive"
    drive_stage2 = drive_root / "Video-LLaVA" / "eval_results" / "stage2_stable"
    drive_root.mkdir(parents=True)

    def write_metric(sub: str, fname: str, payload: Dict[str, Any]) -> None:
        p = stage2_root / sub / "results" / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload), encoding="utf-8")

    # Populate ckpt250, ckpt600, ckpt1000 (to prove numeric sort: 250 < 600 < 1000, Zero-Gate < Full)
    # and official_ref (missing caption & mme to verify '—' rendering and no 'nan' in Markdown).
    # Also add a smoke_* file to verify it is ignored.
    write_metric(
        "pope",
        "smoke_ckpt999_full_metrics.json",
        {"macro_avg": {"f1": 0.1, "accuracy": 0.1, "yes_ratio": 0.5}},
    )
    for step, f1 in [(1000, 0.85), (250, 0.80), (600, 0.83)]:
        for mode, delta in [("full", 0.01), ("zero_gate", 0.0)]:
            write_metric(
                "pope",
                f"ckpt{step}_{mode}_metrics.json",
                {"macro_avg": {"f1": f1 + delta, "accuracy": f1 + delta, "yes_ratio": 0.50}},
            )
            write_metric(
                "pope_aokvqa",
                f"aokvqa_ckpt{step}_{mode}_metrics.json",
                {"macro_avg": {"f1": 0.75 + delta, "accuracy": 0.76 + delta, "yes_ratio": 0.49}},
            )
            write_metric(
                "coco_caption",
                f"cap_ckpt{step}_{mode}_metrics.json",
                {"metrics": {"cider": 95.0 + step * 0.01, "bleu_4": 30.0}},
            )
            write_metric(
                "hallusionbench",
                f"hb_ckpt{step}_{mode}_metrics.json",
                {"overall": {"aAcc": 0.55, "fAcc": 0.25, "qAcc": 0.30}},
            )
            write_metric(
                "mme",
                f"mme_ckpt{step}_{mode}_metrics.json",
                {"perception": 1200.0 + delta * 100, "cognition": 300.0, "total": 1500.0 + delta * 100},
            )

    write_metric(
        "pope",
        "official_videollava_7b_metrics.json",
        {"macro_avg": {"f1": 0.84, "accuracy": 0.84, "yes_ratio": 0.51}},
    )

    # Stub IPython.display
    fake_ipython = ModuleType("IPython")
    fake_display = ModuleType("IPython.display")
    displayed: List[Any] = []
    fake_display.display = lambda obj: displayed.append(obj)  # type: ignore[attr-defined]
    fake_display.Markdown = lambda text: text  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "IPython", fake_ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", fake_display)

    tabulate_obs: Dict[str, Any] = {"calls": 0, "saw_none": False, "saw_nan": False, "missingval": None}
    if with_tabulate:
        fake_tabulate = ModuleType("tabulate")
        fake_tabulate.__version__ = "0.9.0"  # type: ignore[attr-defined]

        def _fake_tabulate(tabular_data, **kwargs):
            tabulate_obs["calls"] += 1
            tabulate_obs["missingval"] = kwargs.get("missingval")
            lines = ["| Model | " + " | ".join(map(str, tabular_data.columns)) + " |"]
            lines.append("|---" * (len(tabular_data.columns) + 1) + "|")
            for idx_name, row in tabular_data.iterrows():
                rendered = []
                for val in row.tolist():
                    if val is None:
                        tabulate_obs["saw_none"] = True
                        rendered.append(str(kwargs.get("missingval", "")))
                    elif isinstance(val, float) and math.isnan(val):
                        tabulate_obs["saw_nan"] = True
                        rendered.append("nan")
                    elif isinstance(val, (int, float)):
                        rendered.append(f"{val:.2f}")
                    else:
                        rendered.append(str(val))
                lines.append("| " + " | ".join([str(idx_name)] + rendered) + " |")
            return "\n".join(lines)

        fake_tabulate.tabulate = _fake_tabulate  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "tabulate", fake_tabulate)
    else:
        monkeypatch.setitem(sys.modules, "tabulate", None)

    # Rewrite path constants in isolated copy of Cell 52 source
    isolated_src = (
        cell52_src.replace("'/content/eval/stage2'", repr(stage2_root.as_posix()))
        .replace("'/content/drive/MyDrive/Video-LLaVA/eval_results/stage2_stable'", repr(drive_stage2.as_posix()))
        .replace("'/content/drive/MyDrive'", repr(drive_root.as_posix()))
    )

    ns: Dict[str, Any] = {}
    exec(compile(isolated_src, "<cell_52_section_17>", "exec"), ns, ns)

    if with_tabulate:
        assert tabulate_obs["calls"] == 1
        assert tabulate_obs["missingval"] == "—"
        assert tabulate_obs["saw_none"] is True
        assert tabulate_obs["saw_nan"] is False, "Missing cells passed to tabulate must be None, never NaN"

    df = ns["df"]
    assert list(df.index) == [
        "ckpt-250 (Zero-Gate)",
        "ckpt-250 (Full)",
        "ckpt-600 (Zero-Gate)",
        "ckpt-600 (Full)",
        "ckpt-1000 (Zero-Gate)",
        "ckpt-1000 (Full)",
        "Official Video-LLaVA-7B",
    ]
    assert "MME Total" in df.columns
    assert df.loc["ckpt-600 (Full)", "MME Total"] == pytest.approx(1501.0)

    md_path = stage2_root / "summary" / "stage2_all_benchmarks_summary.md"
    csv_path = stage2_root / "summary" / "stage2_all_benchmarks_summary.csv"
    assert md_path.is_file()
    assert csv_path.is_file()

    md_text = md_path.read_text(encoding="utf-8")
    assert "MME Total" in md_text
    assert "—" in md_text
    assert not re.search(r"\bnan\b", md_text, flags=re.IGNORECASE), f"Unexpected 'nan' in Markdown:\n{md_text}"

    assert (drive_stage2 / "stage2_all_benchmarks_summary.md").is_file()
    assert (drive_stage2 / "stage2_all_benchmarks_summary.csv").is_file()
