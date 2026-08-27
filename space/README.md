---
title: Playing Cards YOLOv8
emoji: 🃏
colorFrom: green
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
short_description: Detect all 52 playing cards in a photo with YOLOv8.
models:
  - mustafakemal0146/playing-cards-yolov8
tags:
  - object-detection
  - yolov8
  - ultralytics
  - playing-cards
  - poker
---

# 🃏 Playing Cards YOLOv8

A demo for [`mustafakemal0146/playing-cards-yolov8`](https://huggingface.co/mustafakemal0146/playing-cards-yolov8),
a YOLOv8 object detector trained on the Roboflow playing-cards dataset that
recognises every card in a standard 52-card deck.

Upload a photo or point your webcam at some cards. The demo returns:

- the image with a labelled box on every detected card,
- a table of every detection with its confidence and pixel box,
- the distinct cards in `AhKd` notation, ready to paste into a poker engine.

## How it works

`app.py` downloads the checkpoint from the model repo at startup and runs it
through [Ultralytics](https://github.com/ultralytics/ultralytics). Two details
are deliberately not hardcoded:

- **The weights filename** is discovered by listing the model repo and taking
  the shallowest `.pt` file (preferring a `best.pt`), so a rename upstream does
  not break the Space.
- **The class labels** come from the checkpoint's own `names` map, so the
  demo never assumes a class order. `normalize_label` translates whatever
  spelling the model uses — `10H`, `Ah`, `ace of spades` — into the canonical
  two-character form, and falls back to showing the raw label if it cannot.

The confidence and NMS IoU thresholds are exposed under **Detection settings**.
Because a single card can be detected more than once (both of its corner
indices, a reflection in a table), the summary line reports *distinct* cards,
each at its highest-scoring detection.

## Running it locally

```bash
pip install -r requirements.txt gradio
python app.py
```

The model is fetched from the Hub on first run and cached afterwards. A private
or gated model repo needs an `HF_TOKEN` in the environment (as a Space secret,
or exported locally).

## Hardware

Free `cpu-basic` is enough — YOLOv8 inference on a single image takes roughly a
second there. The first request also pays for the model download.
