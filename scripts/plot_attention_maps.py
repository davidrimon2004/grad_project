#!/usr/bin/env python3
"""
Attention-score heatmaps across the first N LLM layers, styled like VisAlign Fig. 3
(Agrawal et al., ACL Findings 2026): 2 rows x 6 layers, `seismic` colormap,
linear scale [0, 0.02], shared "Attention Score" colorbar, causal-masked region
rendered dark navy, "Attention Layer k" labels under the bottom row.

Each row = one model configuration. Same image(s) + question for both rows, so the
token layout ([text prefix | 256 visual tokens | text suffix]) is identical.

Row options:
  --row_X_model_path / --row_X_model_base   checkpoint to load (via videollava builder)
  --row_X_zero_gate                         zero early_fusion_gate_linear (exact no-op)
  --row_X_ef_weights                        load ONLY early_fusion_* tensors from a .bin
                                            (e.g. "Frozen Official VL-7B + ckpt-2600 EF-Only")

Also prints/saves Layer-wise "Visual Contribution (%)" (VisAlign Table 8 definition):
share of attention mass on visual keys, averaged over heads and over all queries
from the first visual token onward (the causal text prefix is skipped).

Examples
--------
# Zero-Gate vs. EF-Only on Official Video-LLaVA-7B (Colab, 1 GPU, loads models sequentially)
python scripts/plot_attention_maps.py \
  --images /content/eval/pope/val2014/COCO_val2014_000000000042.jpg \
  --question "Describe the image in detail." \
  --row_a_model_path LanguageBind/Video-LLaVA-7B --row_a_zero_gate \
  --row_a_title "Video-LLaVA (Zero-Gate) Attention-Score Distribution across first 6 Layers." \
  --row_b_model_path LanguageBind/Video-LLaVA-7B \
  --row_b_ef_weights /content/checkpoints/ef_only/checkpoint-2600/non_lora_trainables.bin \
  --row_b_title "Video-LLaVA + Early-Fusion Attention-Score Distribution across first 6 Layers." \
  --output /content/attn_layers_1_6.png --save_npz /content/attn_layers_1_6.npz

# Re-plot from cache (no GPU needed)
python scripts/plot_attention_maps.py --from_npz /content/attn_layers_1_6.npz --output fig.pdf
"""

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ----------------------------------------------------------------------------------------
# Model loading
# ----------------------------------------------------------------------------------------
def _force_eager_attention(model) -> None:
    """Attention weights are only returned by the eager implementation."""
    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation("eager")
        except Exception:
            pass
    seen = set()
    for mod in model.modules():
        cfg = getattr(mod, "config", None)
        if cfg is not None and id(cfg) not in seen and hasattr(cfg, "_attn_implementation"):
            seen.add(id(cfg))
            try:
                cfg._attn_implementation = "eager"
            except Exception:
                pass


def _ensure_fusion_modules(model, device, dtype) -> None:
    """Create early-fusion modules if the checkpoint does not have them (e.g. Official VL-7B)."""
    for getter in ("get_early_fusion_attn", "get_early_fusion_ln", "get_early_fusion_kv_ln", "get_early_fusion_gate_linear"):
        fn = getattr(model, getter, None)
        if fn is not None:
            fn().to(device=device, dtype=dtype)


def _load_ef_only_weights(model, ef_path: str, device, dtype) -> int:
    import torch

    _ensure_fusion_modules(model, device, dtype)
    state = torch.load(ef_path, map_location="cpu")
    ef_state = {}
    for k, v in state.items():
        if "early_fusion" in k:
            ef_state[k[k.index("early_fusion"):]] = v
    if not ef_state:
        raise ValueError(f"No early_fusion_* tensors found in {ef_path}")
    missing, unexpected = model.get_model().load_state_dict(ef_state, strict=False)
    loaded = len(ef_state) - len(unexpected)
    model.get_model().to(device=device)
    _ensure_fusion_modules(model, device, dtype)
    print(f"[attn] Loaded {loaded} early_fusion tensors from {ef_path} (unexpected={len(unexpected)})")
    return loaded


def _zero_gate(model) -> None:
    import torch

    gl = getattr(model.get_model(), "early_fusion_gate_linear", None)
    if gl is None:
        print("[attn] No early_fusion_gate_linear found; model already has no fusion path.")
        return
    with torch.no_grad():
        gl.weight.zero_()
        if gl.bias is not None:
            gl.bias.zero_()
    print("[attn] early_fusion_gate_linear zeroed (Zero-Gate).")


def load_row_model(model_path: str, model_base: Optional[str], zero_gate: bool, ef_weights: Optional[str]):
    import torch

    from videollava.mm_utils import get_model_name_from_path
    from videollava.model.builder import load_pretrained_model
    from videollava.utils import disable_torch_init

    disable_torch_init()
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    tokenizer, model, processor, _ = load_pretrained_model(
        model_path=model_path,
        model_base=model_base,
        model_name=get_model_name_from_path(model_path),
        load_4bit=False,
        load_video_tower=False,
        torch_dtype=dtype,
        zero_early_fusion_gate=False,
    )
    device = next(model.parameters()).device
    if ef_weights:
        _load_ef_only_weights(model, ef_weights, device, dtype)
    if zero_gate:
        _zero_gate(model)
    _force_eager_attention(model)
    model.eval()
    return tokenizer, model, processor["image"], dtype


# ----------------------------------------------------------------------------------------
# Attention extraction
# ----------------------------------------------------------------------------------------
def extract_attention(
    tokenizer,
    model,
    image_processor,
    dtype,
    image_paths: List[str],
    question: str,
    n_layers: int,
    conv_mode: str = "vicuna_v1",
) -> Tuple[np.ndarray, int, int]:
    """
    Returns (attn [n_layers, L, L] head-averaged and image-averaged, vis_start, vis_len).
    """
    import torch
    from PIL import Image

    from videollava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from videollava.conversation import conv_templates
    from videollava.mm_utils import process_images, tokenizer_image_token

    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + question)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(model.device)
    vis_start = int((input_ids[0] == IMAGE_TOKEN_INDEX).nonzero()[0].item())

    acc: Optional[np.ndarray] = None
    vis_len = 0
    for p in image_paths:
        image = Image.open(p).convert("RGB")
        image_tensor = process_images([image], image_processor, model.config).to(device=model.device, dtype=dtype)
        with torch.inference_mode():
            out = model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                images=image_tensor,
                output_attentions=True,
                use_cache=False,
                return_dict=True,
            )
        if out.attentions is None or out.attentions[0] is None:
            raise RuntimeError("Model returned no attention weights; eager attention could not be enabled.")
        layers = [a[0].float().mean(dim=0).cpu().numpy() for a in out.attentions[:n_layers]]  # [L, L] each
        stack = np.stack(layers, axis=0)
        vis_len = stack.shape[-1] - (input_ids.shape[1] - 1)
        acc = stack if acc is None else acc + stack
        del out
    return acc / len(image_paths), vis_start, vis_len


def visual_contribution(attn: np.ndarray, vis_start: int, vis_len: int) -> List[float]:
    """VisAlign Table 8: % attention mass on visual keys, queries from vis_start onward."""
    vis_end = vis_start + vis_len
    out = []
    for layer in attn:
        q = layer[vis_start:]  # skip causal text prefix
        out.append(float(q[:, vis_start:vis_end].sum(axis=1).mean() * 100.0))
    return out


# ----------------------------------------------------------------------------------------
# Plotting (VisAlign Fig. 3 style)
# ----------------------------------------------------------------------------------------
def plot_rows(
    rows: List[Dict[str, Any]],
    output: Path,
    vmax: float = 0.02,
    cmap: str = "seismic",
    dpi: int = 300,
    mark_regions: bool = False,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, MultipleLocator

    n_rows = len(rows)
    n_layers = rows[0]["attn"].shape[0]
    fig = plt.figure(figsize=(2.55 * n_layers + 1.6, 2.75 * n_rows + 0.5))
    gs = fig.add_gridspec(
        n_rows, n_layers, left=0.02, right=0.885, top=0.90, bottom=0.10, wspace=0.012, hspace=0.30
    )

    im = None
    axes_grid = []
    for r, row in enumerate(rows):
        axes_row = []
        for l in range(n_layers):
            ax = fig.add_subplot(gs[r, l])
            im = ax.imshow(row["attn"][l], cmap=cmap, vmin=0.0, vmax=vmax, interpolation="nearest", aspect="auto")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if mark_regions and row.get("vis_len"):
                vs, ve = row["vis_start"], row["vis_start"] + row["vis_len"]
                for b in (vs - 0.5, ve - 0.5):
                    ax.axvline(b, color="white", lw=0.5, ls="--", alpha=0.7)
                    ax.axhline(b, color="white", lw=0.5, ls="--", alpha=0.7)
            if r == n_rows - 1:
                ax.set_xlabel(f"Attention Layer {l + 1}", fontsize=13, labelpad=4)
            axes_row.append(ax)
        axes_grid.append(axes_row)

    # Row titles centered above each row
    for r, row in enumerate(rows):
        left = axes_grid[r][0].get_position()
        right = axes_grid[r][-1].get_position()
        fig.text((left.x0 + right.x1) / 2.0, left.y1 + 0.012, row["title"], ha="center", va="bottom", fontsize=13)

    # Shared colorbar on the right
    top = axes_grid[0][-1].get_position()
    bot = axes_grid[-1][-1].get_position()
    cax = fig.add_axes([top.x1 + 0.012, bot.y0 + 0.04, 0.011, (top.y1 - bot.y0) - 0.08])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Attention Score", fontsize=9)
    cb.ax.yaxis.set_major_locator(MultipleLocator(vmax / 8.0))
    cb.ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    cb.ax.tick_params(labelsize=7)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[attn] Saved figure -> {output}")


# ----------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VisAlign-style attention heatmaps (2 rows x N layers).")
    p.add_argument("--images", nargs="+", default=None, help="Image path(s); attention is averaged across images.")
    p.add_argument("--question", type=str, default="Describe the image in detail.")
    p.add_argument("--conv_mode", type=str, default="vicuna_v1")
    p.add_argument("--layers", type=int, default=6)
    for tag, default_title in (
        ("a", "Video-LLaVA Attention-Score Distribution across first 6 Layers."),
        ("b", "Video-LLaVA + Early-Fusion Attention-Score Distribution across first 6 Layers."),
    ):
        p.add_argument(f"--row_{tag}_model_path", type=str, default=None)
        p.add_argument(f"--row_{tag}_model_base", type=str, default=None)
        p.add_argument(f"--row_{tag}_zero_gate", action="store_true")
        p.add_argument(f"--row_{tag}_ef_weights", type=str, default=None)
        p.add_argument(f"--row_{tag}_title", type=str, default=default_title)
    p.add_argument("--vmax", type=float, default=0.02)
    p.add_argument("--cmap", type=str, default="seismic")
    p.add_argument("--mark_regions", action="store_true", help="Dashed lines at visual-token boundaries.")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--output", type=Path, default=Path("attention_layers.png"))
    p.add_argument("--save_npz", type=Path, default=None, help="Cache attention maps for re-plotting.")
    p.add_argument("--from_npz", type=Path, default=None, help="Re-plot from cache (no model loading).")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.from_npz:
        data = np.load(args.from_npz, allow_pickle=True)
        rows = list(data["rows"])
    else:
        import torch

        if not args.images:
            raise ValueError("--images is required unless --from_npz is given.")
        rows = []
        for tag in ("a", "b"):
            mp = getattr(args, f"row_{tag}_model_path")
            if not mp:
                continue
            print(f"[attn] Row {tag.upper()}: {mp}")
            tok, model, proc, dtype = load_row_model(
                mp,
                getattr(args, f"row_{tag}_model_base"),
                getattr(args, f"row_{tag}_zero_gate"),
                getattr(args, f"row_{tag}_ef_weights"),
            )
            attn, vs, vl = extract_attention(tok, model, proc, dtype, args.images, args.question, args.layers, args.conv_mode)
            contrib = visual_contribution(attn, vs, vl)
            rows.append(
                {
                    "title": getattr(args, f"row_{tag}_title"),
                    "attn": attn,
                    "vis_start": vs,
                    "vis_len": vl,
                    "visual_contribution": contrib,
                }
            )
            print(f"[attn] Row {tag.upper()} tokens: L={attn.shape[-1]} | text prefix={vs} | visual={vl}")
            del model, tok, proc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if not rows:
            raise ValueError("Provide at least --row_a_model_path.")
        if args.save_npz:
            args.save_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.save_npz, rows=np.array(rows, dtype=object))
            print(f"[attn] Saved attention cache -> {args.save_npz}")

    print("\n=== Visual Contribution (%) per layer (VisAlign Table 8 definition) ===")
    for row in rows:
        vc = row.get("visual_contribution") or visual_contribution(row["attn"], row["vis_start"], row["vis_len"])
        print(f"  {row['title'][:60]:60s} | " + " | ".join(f"L{i + 1}: {v:5.2f}" for i, v in enumerate(vc)))
    summary = {r["title"]: r.get("visual_contribution") for r in rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".visual_contribution.json").write_text(json.dumps(summary, indent=2))

    plot_rows(rows, args.output, vmax=args.vmax, cmap=args.cmap, dpi=args.dpi, mark_regions=args.mark_regions)


if __name__ == "__main__":
    main()
