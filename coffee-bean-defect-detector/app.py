"""
Gradio web UI for the coffee bean defect detector.

Usage:
    python app.py
    python app.py --model output/bean_model.pth --port 7860
"""

import argparse
import os

import gradio as gr
from PIL import Image

from predict import load_model, predict, DEFAULT_MODEL_PATH

# ── model cache ────────────────────────────────────────────────────────────────
_model = None
_classes = None
_loaded_model_path = None   # tracks which checkpoint is currently loaded


def _ensure_model(model_path: str):
    """Load (or reload) the model if it hasn't been loaded yet or the path changed."""
    global _model, _classes, _loaded_model_path
    if _model is None or model_path != _loaded_model_path:
        _model, _classes = load_model(model_path)
        _loaded_model_path = model_path


def run_inference(image: Image.Image, model_path: str) -> tuple[str, dict]:
    """Gradio handler — returns (result_text, confidences_dict)."""
    if image is None:
        return "No image provided.", {}

    try:
        _ensure_model(model_path)
    except FileNotFoundError as e:
        return str(e), {}

    result = predict(image, _model, _classes)

    label      = result["label"]
    confidence = result["confidence"] * 100
    is_defect  = result["is_defect"]
    description = result["description"]

    if is_defect:
        status_text = f"DEFECTIVE BEAN — {label.upper()}  ({confidence:.1f}% confidence)"
    else:
        status_text = f"GOOD BEAN  ({confidence:.1f}% confidence)"

    result_text = f"{status_text}\n\n{description}"

    bar_data = {cls: round(score, 4) for cls, score in result["scores"].items()}
    return result_text, bar_data


def build_ui(model_path: str) -> gr.Blocks:
    num_classes = 7  # normal + 6 defect types

    with gr.Blocks(title="Coffee Bean Defect Detector") as demo:
        gr.Markdown(
            """
            # Coffee Bean Defect Detector
            Upload a photo of a **roasted coffee bean** and the model will classify it
            as **good (normal)** or identify the specific **defect type**.

            Defect classes: `burnt` · `frag` · `quaker` · `insect` · `mold` · `under`
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="pil", label="Upload bean image")
                model_input = gr.Textbox(
                    value=model_path,
                    label="Model path",
                    placeholder="output/bean_model.pth",
                )
                submit_btn = gr.Button("Analyze", variant="primary")

            with gr.Column(scale=1):
                result_label = gr.Textbox(label="Result", interactive=False, lines=3)
                result_bars  = gr.Label(label="Confidence scores",
                                        num_top_classes=num_classes)

        submit_btn.click(
            fn=run_inference,
            inputs=[image_input, model_input],
            outputs=[result_label, result_bars],
        )

        image_input.change(
            fn=run_inference,
            inputs=[image_input, model_input],
            outputs=[result_label, result_bars],
        )

        gr.Markdown(
            """
            ---
            **How to train your own model:**
            ```bash
            # Option 1 — folder per class:
            #   data/normal/   data/burnt/   data/frag/
            #   data/quaker/   data/insect/  data/mold/   data/under/
            python train.py --data_dir data/

            # Option 2 — RoastedCoffeeDefectDataset (CSV + flat image dir):
            python train.py --csv beans.csv --img_dir data/images/
            ```
            """
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="Coffee bean defect detector web UI")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH,
                        help="Path to trained model checkpoint (.pth)")
    parser.add_argument("--port",  type=int, default=7860)
    parser.add_argument("--share", action="store_true",
                        help="Create a public Gradio share link")
    args = parser.parse_args()

    demo = build_ui(args.model)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
