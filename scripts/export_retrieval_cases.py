from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e5 import (  # noqa: E402
    build_fusion_score_bundle,
    default_checkpoint,
    fuse_residual_scores,
)

TEXT_PATH = PROJECT_ROOT / "datasets" / "Flickr30k-CN" / "processed" / "test_texts.jsonl"
IMAGE_PATH = PROJECT_ROOT / "datasets" / "Flickr30k-CN" / "processed" / "test_imgs.tsv"
DEFAULT_ERROR_PATH = PROJECT_ROOT / "results" / "data" / "E5_error_analysis.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "qualitative_cases"
DEFAULT_FONT = Path("C:/Windows/Fonts/msyh.ttc")
DEFAULT_BOLD_FONT = Path("C:/Windows/Fonts/msyhbd.ttc")

BACKGROUND = "#F5F7FA"
TEXT = "#18212F"
MUTED = "#5E6B7D"
BLUE = "#2563EB"
GREEN = "#138A4B"
RED = "#C2413B"
GOLD = "#D79B16"
BORDER = "#D4DAE3"


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_text_map() -> Dict[int, str]:
    return {
        int(item["text_id"]): str(item["text"])
        for item in (
            json.loads(line)
            for line in TEXT_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }


def _load_selected_cases(error_path: Path) -> List[Dict[str, Any]]:
    error_analysis = _read_json(error_path)
    examples = error_analysis["directions"]["text_to_image"]["examples"]
    corrected = examples["top1_corrected"][0]
    regressed = examples["top1_regressed"][0]
    return [
        {
            "kind": "success",
            "label": "重排成功",
            **corrected,
        },
        {
            "kind": "failure",
            "label": "重排误伤",
            **regressed,
        },
    ]


def _load_images(
    image_ids: Iterable[int],
) -> Dict[int, Image.Image]:
    remaining = {int(image_id) for image_id in image_ids}
    images: Dict[int, Image.Image] = {}
    with IMAGE_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            image_id_text, payload_text = line.rstrip("\n").split("\t", 1)
            image_id = int(image_id_text)
            if image_id not in remaining:
                continue
            payload = base64.b64decode(payload_text)
            with Image.open(io.BytesIO(payload)) as image:
                images[image_id] = image.convert("RGB")
            remaining.remove(image_id)
            if not remaining:
                break
    if remaining:
        raise FileNotFoundError(f"Missing test images: {sorted(remaining)}")
    return images


def _ranked_candidates(
    bundle: Any,
    query_id: int,
    scores: np.ndarray,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    t2i = bundle.t2i
    query_position = {
        int(value): index for index, value in enumerate(t2i.query_ids)
    }
    if query_id not in query_position:
        raise KeyError(f"Query id not found in T2I candidate cache: {query_id}")
    row = query_position[query_id]
    order = np.argsort(-scores, kind="stable")[:top_k]
    selected_positions = t2i.indices[row, order]
    return [
        {
            "image_id": int(t2i.candidate_ids[position]),
            "is_positive": bool(t2i.positive_mask[row, candidate_position]),
            "score": round(float(scores[candidate_position]), 6),
        }
        for candidate_position, position in zip(order.tolist(), selected_positions)
    ]


def _positive_rank(
    query_id: int,
    positive_image_id: int,
    scores: np.ndarray,
    bundle: Any,
) -> int:
    t2i = bundle.t2i
    query_position = {
        int(value): index for index, value in enumerate(t2i.query_ids)
    }
    row = query_position[query_id]
    ordered_ids = t2i.candidate_ids[t2i.indices[row, np.argsort(-scores)]]
    matches = np.flatnonzero(ordered_ids == positive_image_id)
    if not len(matches):
        raise ValueError(
            f"Positive image {positive_image_id} is outside Top-50 for query {query_id}"
        )
    return int(matches[0] + 1)


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> List[str]:
    lines: List[str] = []
    current = ""
    for character in text:
        candidate = current + character
        if current and draw.textlength(candidate, font=font) > max_width:
            lines.append(current)
            current = character
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    if not path.is_file():
        raise FileNotFoundError(f"Required Chinese font not found: {path}")
    return ImageFont.truetype(str(path), size=size)


def _tile(
    image: Image.Image,
    rank: int,
    is_positive: bool,
    score: float,
    width: int,
    height: int,
    font: ImageFont.FreeTypeFont,
    small_font: ImageFont.FreeTypeFont,
) -> Image.Image:
    canvas = Image.new("RGB", (width, height + 35), "white")
    fitted = image.copy()
    fitted.thumbnail((width, height), Image.Resampling.LANCZOS)
    x = (width - fitted.width) // 2
    y = (height - fitted.height) // 2
    canvas.paste(fitted, (x, y))
    draw = ImageDraw.Draw(canvas)
    border_color = GOLD if is_positive else BORDER
    draw.rectangle(
        (0, 0, width - 1, height - 1),
        outline=border_color,
        width=6 if is_positive else 2,
    )
    draw.rounded_rectangle((10, 10, 80, 44), radius=8, fill="#111827")
    draw.text((18, 14), f"Top {rank}", font=font, fill="white")
    if is_positive:
        draw.rounded_rectangle(
            (width - 90, 10, width - 10, 44),
            radius=8,
            fill=GOLD,
        )
        draw.text((width - 80, 14), "正例", font=small_font, fill="white")
    draw.text(
        (8, height + 8),
        f"score={score:.4f}",
        font=small_font,
        fill=MUTED,
    )
    return canvas


def _render_case(
    case: Dict[str, Any],
    images: Dict[int, Image.Image],
    output_path: Path,
    seed: int,
    residual_weight: float,
) -> None:
    margin = 34
    gap = 16
    image_width = 320
    image_height = 230
    board_width = margin * 2 + image_width * 3 + gap * 2
    title_font = _font(DEFAULT_BOLD_FONT, 30)
    body_font = _font(DEFAULT_FONT, 21)
    label_font = _font(DEFAULT_BOLD_FONT, 22)
    tile_font = _font(DEFAULT_BOLD_FONT, 17)
    small_font = _font(DEFAULT_FONT, 16)

    temporary = Image.new("RGB", (board_width, 100), BACKGROUND)
    measuring_draw = ImageDraw.Draw(temporary)
    query_lines = _wrap_text(
        measuring_draw,
        str(case["query_text"]),
        body_font,
        board_width - margin * 2 - 40,
    )
    footer_text = (
        "案例选择规则：按 E5_error_analysis.json 中查询 ID 顺序取第一条 Top-1 "
        "纠正和第一条 Top-1 回归，不按图片观感挑选。金色边框标记正确图像。"
        "E1 分数为余弦相似度，E5 分数为逐查询 z-score 融合分，二者只用于各自排序。"
    )
    footer_lines = _wrap_text(
        measuring_draw,
        footer_text,
        small_font,
        board_width - margin * 2 - 16,
    )
    header_height = 100 + len(query_lines) * 30
    row_height = image_height + 70
    footer_height = max(58, len(footer_lines) * 24 + 20)
    board_height = margin + header_height + row_height * 2 + footer_height + 18
    board = Image.new("RGB", (board_width, board_height), BACKGROUND)
    draw = ImageDraw.Draw(board)

    accent = GREEN if case["kind"] == "success" else RED
    draw.rounded_rectangle(
        (margin, margin, board_width - margin, margin + header_height),
        radius=14,
        fill="white",
        outline=BORDER,
        width=2,
    )
    draw.rounded_rectangle(
        (margin, margin, margin + 12, margin + header_height),
        radius=6,
        fill=accent,
    )
    title = (
        f"真实检索案例 {1 if case['kind'] == 'success' else 2}："
        f"{case['label']}（seed {seed}, λ = {residual_weight:.2f}）"
    )
    draw.text((margin + 28, margin + 18), title, font=title_font, fill=TEXT)
    query_y = margin + 62
    for line in query_lines:
        draw.text((margin + 28, query_y), line, font=body_font, fill=TEXT)
        query_y += 30

    row_labels = (
        (
            "E1 双塔排序（重排前）",
            f"正例排名：Top-{case['e1_rank']}",
            case["e1_top3"],
        ),
        (
            "E5 残差融合（重排后）",
            f"正例排名：Top-{case['e5_rank']}",
            case["e5_top3"],
        ),
    )
    row_top = margin + header_height + 14
    for row_index, (label, rank_text, candidates) in enumerate(row_labels):
        top = row_top + row_index * row_height
        draw.text((margin + 8, top), label, font=label_font, fill=TEXT)
        draw.text(
            (board_width - margin - 225, top + 2),
            rank_text,
            font=body_font,
            fill=accent,
        )
        for column, candidate in enumerate(candidates):
            x = margin + column * (image_width + gap)
            tile = _tile(
                images[candidate["image_id"]],
                rank=column + 1,
                is_positive=bool(candidate["is_positive"]),
                score=float(candidate["score"]),
                width=image_width,
                height=image_height,
                font=tile_font,
                small_font=small_font,
            )
            board.paste(tile, (x, top + 38))

    footer_y = board_height - footer_height - 8
    for line in footer_lines:
        draw.text(
            (margin + 8, footer_y),
            line,
            font=small_font,
            fill=MUTED,
        )
        footer_y += 24
    output_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(output_path, quality=95)


def export_cases(
    error_path: Path,
    output_dir: Path,
    seed: int,
    residual_weight: float,
) -> Dict[str, Any]:
    selected = _load_selected_cases(error_path)
    bundle = build_fusion_score_bundle(
        split="test",
        checkpoint=default_checkpoint(seed),
        batch_rows=8192,
    )
    query_position = {
        int(value): index for index, value in enumerate(bundle.t2i.query_ids)
    }
    enriched: List[Dict[str, Any]] = []
    all_image_ids = set()
    for case in selected:
        query_id = int(case["query_id"])
        positive_id = int(case["positive_candidate_id"])
        row = query_position[query_id]
        baseline = bundle.t2i.scores[row]
        fused = fuse_residual_scores(
            bundle.t2i_reranker_scores[row : row + 1],
            baseline[None, :],
            residual_weight,
        )[0]
        e1_rank = _positive_rank(query_id, positive_id, baseline, bundle)
        e5_rank = _positive_rank(query_id, positive_id, fused, bundle)
        if e1_rank != int(case["e1_rank"]) or e5_rank != int(case["e5_rank"]):
            raise ValueError(
                f"Case rank mismatch for query {query_id}: "
                f"recomputed {e1_rank}->{e5_rank}, "
                f"expected {case['e1_rank']}->{case['e5_rank']}"
            )
        item = {
            **case,
            "e1_top3": _ranked_candidates(bundle, query_id, baseline),
            "e5_top3": _ranked_candidates(bundle, query_id, fused),
        }
        all_image_ids.update(
            candidate["image_id"]
            for phase in (item["e1_top3"], item["e5_top3"])
            for candidate in phase
        )
        enriched.append(item)

    images = _load_images(all_image_ids)
    output_records = []
    for index, case in enumerate(enriched, start=1):
        filename = f"case_{index}_{case['kind']}_seed{seed}.png"
        output_path = output_dir / filename
        _render_case(
            case=case,
            images=images,
            output_path=output_path,
            seed=seed,
            residual_weight=residual_weight,
        )
        output_records.append(
            {
                "kind": case["kind"],
                "label": case["label"],
                "query_id": case["query_id"],
                "query_text": case["query_text"],
                "positive_image_id": case["positive_candidate_id"],
                "e1_rank": case["e1_rank"],
                "e5_rank": case["e5_rank"],
                "e1_top3": case["e1_top3"],
                "e5_top3": case["e5_top3"],
                "image": output_path.relative_to(PROJECT_ROOT).as_posix(),
            }
        )

    result = {
        "experiment": "E5-qualitative-text-to-image-cases",
        "seed": seed,
        "residual_weight": residual_weight,
        "selection_source": error_path.relative_to(PROJECT_ROOT).as_posix(),
        "selection_rule": (
            "Take the first Top-1 corrected and first Top-1 regressed T2I query "
            "from the fixed-seed E5 error analysis; do not rank by visual appeal."
        ),
        "positive_border": "gold",
        "cases": output_records,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "cases.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export deterministic E1/E5 text-to-image retrieval cases"
    )
    parser.add_argument("--error-analysis", type=Path, default=DEFAULT_ERROR_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight", type=float, default=0.20)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = export_cases(
        error_path=args.error_analysis,
        output_dir=args.output_dir,
        seed=args.seed,
        residual_weight=args.weight,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
