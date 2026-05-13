#!/usr/bin/env python3
"""
Evaluate frozen CLIP token selection under cls_div sweeps.

This script does not train AbsorbZip. It loads a CLIP vision tower, runs the
original frozen model, and asks:

  If identify_layer=L and cls_div alpha=A are used to choose kept/pruned tokens,
  how do selection quality and later-layer attention-flow proxies change?

Example:
  /home/deokhyeon/miniconda3/envs/vz/bin/python \
    scripts/analysis/eval_cls_div_identify_sweep.py \
    --image-dir imgs \
    --layers 6,8,10,12,14,16,18 \
    --alphas 0.0,0.3,0.5,0.7,0.9,1.0 \
    --output /tmp/cls_div_sweep.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModel

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from visionzip.utils import identify_tokens


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_csv_ints(value: str) -> List[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_csv_floats(value: str) -> List[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def iter_images(image_dir: Path, limit: int | None) -> Iterable[Path]:
    paths = sorted(
        p for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if limit is not None:
        paths = paths[:limit]
    return paths


def mean_pairwise_cosine_distance(x: torch.Tensor) -> torch.Tensor:
    """x: (B, K, D), returns scalar mean over batch."""
    if x.size(1) <= 1:
        return x.new_tensor(0.0)
    x = F.normalize(x.float(), dim=-1, eps=1e-12)
    sim = torch.bmm(x, x.transpose(1, 2))
    k = x.size(1)
    off_diag = ~torch.eye(k, dtype=torch.bool, device=x.device)
    distance = 1.0 - sim[:, off_diag].view(x.size(0), k, k - 1)
    return distance.mean()


def max_pairwise_cosine_similarity(x: torch.Tensor) -> torch.Tensor:
    """x: (B, K, D), returns scalar mean over batch."""
    if x.size(1) <= 1:
        return x.new_tensor(1.0)
    x = F.normalize(x.float(), dim=-1, eps=1e-12)
    sim = torch.bmm(x, x.transpose(1, 2))
    k = x.size(1)
    sim = sim.masked_fill(torch.eye(k, dtype=torch.bool, device=x.device), -1.0)
    return sim.max(dim=-1).values.mean()


def spatial_coverage_metrics(kept_patch_mask: torch.Tensor, grid: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    kept_patch_mask: (B, 576) bool.
    Returns:
      mean_min_dist: lower is better coverage.
      max_min_dist: lower is better worst-case coverage.
    Distances are normalized by the grid diagonal.
    """
    device = kept_patch_mask.device
    coords = torch.stack(
        torch.meshgrid(
            torch.arange(grid, device=device),
            torch.arange(grid, device=device),
            indexing="ij",
        ),
        dim=-1,
    ).reshape(-1, 2).float()
    diag = math.sqrt(2.0) * float(grid - 1)

    mean_vals = []
    max_vals = []
    for b in range(kept_patch_mask.size(0)):
        kept_coords = coords[kept_patch_mask[b]]
        dist = torch.cdist(coords, kept_coords)
        min_dist = dist.min(dim=1).values / diag
        mean_vals.append(min_dist.mean())
        max_vals.append(min_dist.max())
    return torch.stack(mean_vals).mean(), torch.stack(max_vals).mean()


def attention_flow_metrics(
    attentions: Tuple[torch.Tensor, ...],
    kept_mask_with_cls: torch.Tensor,
    identify_layer: int,
    prune_layer: int,
) -> Dict[str, float]:
    """
    Estimate natural post-identify information flow in frozen CLIP.

    For each later layer, use the fixed kept/pruned partition from identify_layer
    and measure how much attention mass flows between token types.
    """
    later = range(identify_layer + 1, prune_layer + 1)
    if identify_layer >= prune_layer:
        return {
            "later_kept_to_pruned": 0.0,
            "later_pruned_to_kept": 0.0,
            "later_kept_to_kept": 0.0,
            "later_pruned_to_pruned": 0.0,
        }

    kept_patch = kept_mask_with_cls.clone()
    kept_patch[:, 0] = False
    pruned_patch = ~kept_mask_with_cls
    pruned_patch[:, 0] = False

    buckets = {
        "later_kept_to_pruned": [],
        "later_pruned_to_kept": [],
        "later_kept_to_kept": [],
        "later_pruned_to_pruned": [],
    }

    for layer_idx in later:
        attn = attentions[layer_idx].float()  # (B, H, S, S)
        for b in range(attn.size(0)):
            k = kept_patch[b]
            p = pruned_patch[b]
            if int(k.sum()) == 0 or int(p.sum()) == 0:
                continue
            # Sum over key type, then average over query tokens and heads.
            buckets["later_kept_to_pruned"].append(attn[b, :, k][:, :, p].sum(dim=-1).mean())
            buckets["later_pruned_to_kept"].append(attn[b, :, p][:, :, k].sum(dim=-1).mean())
            buckets["later_kept_to_kept"].append(attn[b, :, k][:, :, k].sum(dim=-1).mean())
            buckets["later_pruned_to_pruned"].append(attn[b, :, p][:, :, p].sum(dim=-1).mean())

    return {
        name: float(torch.stack(values).mean().item()) if values else 0.0
        for name, values in buckets.items()
    }


def evaluate_batch(
    outputs,
    layers: List[int],
    alphas: List[float],
    dominant: int,
    contextual: int,
    grid: int,
) -> Dict[Tuple[int, float], Dict[str, float]]:
    attentions = outputs.attentions
    hidden_states = outputs.hidden_states
    prune_layer = len(attentions) - 2
    results = {}

    final_cls_scores = attentions[prune_layer][:, :, 0, 1:].sum(dim=1).float()
    topk_final = final_cls_scores.topk(dominant + contextual, dim=1).indices

    for layer in layers:
        token_states = hidden_states[layer + 1]  # output after encoder layer `layer`
        cls_scores = attentions[layer][:, :, 0, 1:].sum(dim=1).float()
        topk_at_layer = cls_scores.topk(dominant + contextual, dim=1).indices

        for alpha in alphas:
            kept_mask, pruned_mask = identify_tokens(
                attentions[layer],
                dominant,
                contextual,
                token_states=token_states,
                dominant_selection="cls_div",
                mmr_alpha=alpha,
            )
            kept_patch_mask = kept_mask[:, 1:]
            kept_features = token_states[:, 1:, :][kept_patch_mask].view(
                token_states.size(0),
                int(kept_patch_mask[0].sum()),
                token_states.size(-1),
            )

            cls_mass = (cls_scores * kept_patch_mask.float()).sum(dim=1)
            cls_total = cls_scores.sum(dim=1).clamp_min(1e-12)
            cls_mass_ratio = (cls_mass / cls_total).mean()

            mean_spatial, max_spatial = spatial_coverage_metrics(kept_patch_mask, grid)
            diversity = mean_pairwise_cosine_distance(kept_features)
            redundancy = max_pairwise_cosine_similarity(kept_features)

            kept_idx = kept_patch_mask.nonzero()[:, 1].view(token_states.size(0), -1)
            overlap_layer_topk = []
            overlap_final_topk = []
            for b in range(token_states.size(0)):
                kept_set = set(kept_idx[b].tolist())
                layer_set = set(topk_at_layer[b].tolist())
                final_set = set(topk_final[b].tolist())
                denom = max(1, len(kept_set))
                overlap_layer_topk.append(len(kept_set & layer_set) / denom)
                overlap_final_topk.append(len(kept_set & final_set) / denom)

            flow = attention_flow_metrics(attentions, kept_mask, layer, prune_layer)

            results[(layer, alpha)] = {
                "cls_mass_ratio": float(cls_mass_ratio.item()),
                "feature_diversity": float(diversity.item()),
                "feature_redundancy": float(redundancy.item()),
                "spatial_mean_min_dist": float(mean_spatial.item()),
                "spatial_max_min_dist": float(max_spatial.item()),
                "overlap_with_layer_topk": float(sum(overlap_layer_topk) / len(overlap_layer_topk)),
                "overlap_with_final_topk": float(sum(overlap_final_topk) / len(overlap_final_topk)),
                **flow,
            }

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="openai/clip-vit-large-patch14-336")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--json-output", type=Path, default=None)
    parser.add_argument("--layers", default="6,8,10,12,14,16,18")
    parser.add_argument("--alphas", default="0.0,0.3,0.5,0.7,0.9,1.0")
    parser.add_argument("--dominant", type=int, default=54)
    parser.add_argument("--contextual", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.dtype]
    if args.device == "cpu":
        dtype = torch.float32

    layers = parse_csv_ints(args.layers)
    alphas = parse_csv_floats(args.alphas)
    image_paths = list(iter_images(args.image_dir, args.limit))
    if not image_paths:
        raise SystemExit(f"No images found under {args.image_dir}")

    processor = CLIPImageProcessor.from_pretrained(
        args.model_name,
        local_files_only=args.local_files_only,
    )
    model = CLIPVisionModel.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        local_files_only=args.local_files_only,
    ).to(args.device)
    model.eval()

    grid = model.config.image_size // model.config.patch_size
    accum: Dict[Tuple[int, float], Dict[str, float]] = {}
    counts: Dict[Tuple[int, float], int] = {}

    for start in range(0, len(image_paths), args.batch_size):
        batch_paths = image_paths[start:start + args.batch_size]
        images = [Image.open(path).convert("RGB") for path in batch_paths]
        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=args.device, dtype=dtype)

        with torch.no_grad():
            outputs = model(
                pixel_values,
                output_hidden_states=True,
                output_attentions=True,
                return_dict=True,
            )

        batch_metrics = evaluate_batch(
            outputs,
            layers=layers,
            alphas=alphas,
            dominant=args.dominant,
            contextual=args.contextual,
            grid=grid,
        )
        batch_n = len(batch_paths)
        for key, metrics in batch_metrics.items():
            accum.setdefault(key, {name: 0.0 for name in metrics})
            counts[key] = counts.get(key, 0) + batch_n
            for name, value in metrics.items():
                accum[key][name] += value * batch_n

        print(f"Processed {min(start + args.batch_size, len(image_paths))}/{len(image_paths)} images")

    rows = []
    for layer in layers:
        for alpha in alphas:
            key = (layer, alpha)
            metrics = {name: value / counts[key] for name, value in accum[key].items()}
            rows.append({
                "identify_layer": layer,
                "mmr_alpha": alpha,
                "dominant": args.dominant,
                "contextual": args.contextual,
                "num_images": counts[key],
                **metrics,
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print(f"Wrote {args.output}")
    if args.json_output is not None:
        print(f"Wrote {args.json_output}")


if __name__ == "__main__":
    main()
