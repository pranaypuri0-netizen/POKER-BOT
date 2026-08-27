"""Gradio demo for mustafakemal0146/playing-cards-yolov8.

Upload (or webcam) a photo of playing cards; the model boxes every card it
finds and the demo reports them in the ``"AhKd"`` notation the poker engine in
this repository speaks.

Nothing about the model is hardcoded: the weights file is discovered by listing
the model repo, and the class labels come from the checkpoint itself, so the
demo keeps working if the upstream repo renames a file or reorders its classes.
"""

from __future__ import annotations

import functools
import os
from typing import Dict, List, Optional, Tuple

import gradio as gr
import numpy as np

MODEL_REPO = "mustafakemal0146/playing-cards-yolov8"
MODEL_URL = f"https://huggingface.co/{MODEL_REPO}"

# Fallbacks tried only if the repo listing is unavailable.
FALLBACK_WEIGHTS = ("best.pt", "playing-cards-yolov8.pt", "model.pt", "last.pt")

RANK_CHARS = "23456789TJQKA"
SUIT_CHARS = "cdhs"
SUIT_SYMBOLS = {"c": "♣", "d": "♦", "h": "♥", "s": "♠"}

# Spellings seen across playing-card datasets, mapped to the engine's notation.
_RANK_ALIASES: Dict[str, str] = {
    "10": "T", "T": "T", "TEN": "T",
    "J": "J", "JACK": "J",
    "Q": "Q", "QUEEN": "Q",
    "K": "K", "KING": "K",
    "A": "A", "1": "A", "ACE": "A",
    **{d: d for d in "23456789"},
    "TWO": "2", "THREE": "3", "FOUR": "4", "FIVE": "5",
    "SIX": "6", "SEVEN": "7", "EIGHT": "8", "NINE": "9",
}
_SUIT_ALIASES: Dict[str, str] = {
    "C": "c", "CLUB": "c", "CLUBS": "c",
    "D": "d", "DIAMOND": "d", "DIAMONDS": "d",
    "H": "h", "HEART": "h", "HEARTS": "h",
    "S": "s", "SPADE": "s", "SPADES": "s",
}


def normalize_label(label: str) -> Optional[str]:
    """``"10H"``/``"ten of hearts"``/``"Th"`` -> ``"Th"``.  ``None`` if unreadable."""
    text = str(label).strip()
    if not text:
        return None

    # "ace of spades", "ace_of_spades", "ace-spades"
    words = [w for w in text.replace("_", " ").replace("-", " ").split() if w.lower() != "of"]
    if len(words) == 2:
        rank = _RANK_ALIASES.get(words[0].upper())
        suit = _SUIT_ALIASES.get(words[1].upper())
        if rank and suit:
            return rank + suit

    # "10H", "Ah", "AS" -- suit is the last character, rank is everything before
    compact = "".join(text.split()).upper()
    if len(compact) >= 2:
        rank = _RANK_ALIASES.get(compact[:-1])
        suit = _SUIT_ALIASES.get(compact[-1])
        if rank and suit:
            return rank + suit

    return None


def pretty_card(card: str) -> str:
    """``"Th"`` -> ``"T♥"``.  Unrecognised strings pass through untouched."""
    if len(card) == 2 and card[0] in RANK_CHARS and card[1] in SUIT_CHARS:
        return card[0] + SUIT_SYMBOLS[card[1]]
    return card


def _sort_key(card: str) -> Tuple[int, int, str]:
    """High card first, then by suit; anything unparsed sorts last."""
    if len(card) == 2 and card[0] in RANK_CHARS and card[1] in SUIT_CHARS:
        return (0, -RANK_CHARS.index(card[0]) * 4 - SUIT_CHARS.index(card[1]), card)
    return (1, 0, card)


def _resolve_weights() -> str:
    """Download the checkpoint, discovering its filename from the model repo."""
    from huggingface_hub import hf_hub_download, list_repo_files

    token = os.environ.get("HF_TOKEN") or None

    candidates: List[str] = []
    try:
        files = list_repo_files(MODEL_REPO, token=token)
        pt_files = [f for f in files if f.endswith(".pt")]
        # Prefer a top-level "best.pt"-ish file over nested training artefacts.
        pt_files.sort(key=lambda f: (f.count("/"), 0 if "best" in f.lower() else 1, len(f)))
        candidates.extend(pt_files)
    except Exception as exc:  # listing is a convenience, not a requirement
        print(f"[app] could not list {MODEL_REPO}: {exc}")

    candidates.extend(f for f in FALLBACK_WEIGHTS if f not in candidates)

    errors = []
    for name in candidates:
        try:
            return hf_hub_download(MODEL_REPO, name, token=token)
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    raise RuntimeError(
        f"No YOLO checkpoint could be downloaded from {MODEL_REPO}.\n"
        + "\n".join(errors)
    )


@functools.lru_cache(maxsize=1)
def load_model():
    from ultralytics import YOLO

    return YOLO(_resolve_weights())


def detect(image: Optional[np.ndarray], conf: float, iou: float, max_det: int):
    """Run the detector and return (annotated image, table rows, summary markdown)."""
    if image is None:
        return None, [], "Upload a photo of some cards to get started."

    try:
        model = load_model()
    except Exception as exc:
        raise gr.Error(f"Could not load the model from {MODEL_REPO}: {exc}")

    results = model.predict(
        source=image, conf=conf, iou=iou, max_det=int(max_det), verbose=False
    )
    result = results[0]

    # results.plot() draws the boxes and labels; it hands back BGR.
    annotated = result.plot()[:, :, ::-1]

    names = result.names or {}
    rows: List[List[object]] = []
    best_conf: Dict[str, float] = {}

    for box in result.boxes:
        raw = names.get(int(box.cls), str(int(box.cls)))
        card = normalize_label(raw)
        score = float(box.conf)
        x1, y1, x2, y2 = (round(float(v)) for v in box.xyxy[0].tolist())
        rows.append(
            [pretty_card(card) if card else raw, raw, round(score, 3), f"{x1}, {y1}, {x2}, {y2}"]
        )
        key = card or raw
        # A card seen twice (two corners, a reflection) counts once, at its best score.
        best_conf[key] = max(best_conf.get(key, 0.0), score)

    rows.sort(key=lambda r: -r[2])

    if not best_conf:
        summary = (
            "**No cards found.** Try lowering the confidence threshold, or use a "
            "photo where the card corners are clearly visible."
        )
        return annotated, rows, summary

    cards = sorted(best_conf, key=_sort_key)
    notation = " ".join(cards)
    symbols = " ".join(pretty_card(c) for c in cards)
    plural = "card" if len(cards) == 1 else "cards"

    summary = "\n".join(
        [
            f"**{len(cards)} distinct {plural}:** {symbols}",
            "",
            "Engine notation (paste straight into `python3 -m poker`):",
            "",
            f"```\n{notation}\n```",
        ]
    )
    return annotated, rows, summary


with gr.Blocks(title="Playing Cards YOLOv8", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        f"""
        # \U0001F0CF Playing Cards YOLOv8

        Object detection for a standard 52-card deck, running
        [`{MODEL_REPO}`]({MODEL_URL}) — a YOLOv8 detector trained on the Roboflow
        playing-cards dataset at 640×640.

        Upload a photo or use your webcam. Every detected card is boxed, and the
        cards are also reported in `AhKd` notation.
        """
    )

    with gr.Row():
        with gr.Column():
            image_in = gr.Image(
                label="Input",
                type="numpy",
                sources=["upload", "webcam", "clipboard"],
                height=380,
            )
            with gr.Accordion("Detection settings", open=False):
                conf = gr.Slider(
                    0.05, 0.95, value=0.35, step=0.05,
                    label="Confidence threshold",
                    info="Lower finds more cards, and more false positives.",
                )
                iou = gr.Slider(
                    0.1, 0.95, value=0.45, step=0.05,
                    label="NMS IoU threshold",
                    info="Lower merges overlapping boxes more aggressively.",
                )
                max_det = gr.Slider(
                    1, 52, value=52, step=1, label="Maximum detections",
                )
            run = gr.Button("Detect cards", variant="primary")

        with gr.Column():
            image_out = gr.Image(label="Detections", height=380)
            summary = gr.Markdown()

    table = gr.Dataframe(
        headers=["Card", "Model label", "Confidence", "Box (x1, y1, x2, y2)"],
        datatype=["str", "str", "number", "str"],
        label="Every detection",
        wrap=True,
    )

    inputs = [image_in, conf, iou, max_det]
    outputs = [image_out, table, summary]
    run.click(detect, inputs=inputs, outputs=outputs)
    image_in.change(detect, inputs=inputs, outputs=outputs)

    gr.Markdown(
        f"""
        ---
        Model: [`{MODEL_REPO}`]({MODEL_URL}) · Inference:
        [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) ·
        Notation matches the [poker engine](https://github.com/pranaypuri0-netizen/poker-bot)
        this demo was built for.
        """
    )


if __name__ == "__main__":
    demo.launch()
