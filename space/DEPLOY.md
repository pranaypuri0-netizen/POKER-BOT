# Deploying this Space

The files in this directory are a complete Hugging Face Space. They were built
in an environment with no network access to `huggingface.co`, so the Space has
not been created or pushed — these are the steps to do that.

## 1. Create the Space

Either at <https://huggingface.co/new-space> (SDK: **Gradio**, hardware:
**CPU basic**), or from the CLI:

```bash
pip install -U huggingface_hub
hf auth login
hf repo create <your-username>/playing-cards-yolov8-demo --repo-type space --space_sdk gradio
```

## 2. Push the files

```bash
git clone https://huggingface.co/spaces/<your-username>/playing-cards-yolov8-demo
cp space/README.md space/app.py space/requirements.txt space/packages.txt playing-cards-yolov8-demo/
cd playing-cards-yolov8-demo
git add -A && git commit -m "Playing cards YOLOv8 demo" && git push
```

Or without cloning:

```bash
hf upload <your-username>/playing-cards-yolov8-demo space/ . --repo-type space
```

The build starts on push and takes a few minutes, mostly installing `torch`.

## Things to check once it builds

- **`sdk_version` is deliberately absent** from `README.md`'s frontmatter, so
  the Hub pins the current Gradio release at build time and writes it back into
  the file. To pin it yourself instead, add e.g. `sdk_version: 5.49.1` — it must
  name a Gradio version the Hub actually supports, or the build fails.
- **No `license` field** is set, since the upstream model's license could not be
  read from here. Check the model card and add a matching `license:` line.
- **The weights filename was never verified.** `app.py` lists the model repo and
  picks the shallowest `.pt` file, so this should resolve on its own; if the
  repo turns out to hold no `.pt` at all (an ONNX-only or gated repo, say), the
  app raises with the names it tried. Add the correct filename to
  `FALLBACK_WEIGHTS` if you want to skip the listing call.
- **Class labels** are read from the checkpoint, and any label
  `normalize_label` cannot parse is still shown verbatim in the detections
  table — so an unexpected naming scheme degrades the `AhKd` summary line
  without breaking the demo.
- If the model repo is gated or private, add an `HF_TOKEN` secret to the Space.

## Faster builds

`ultralytics` pulls the default (CUDA) `torch` wheel, which is a large download
on a CPU Space. To use the CPU-only build, put this above `ultralytics` in
`requirements.txt`:

```
--extra-index-url https://download.pytorch.org/whl/cpu
torch
```
