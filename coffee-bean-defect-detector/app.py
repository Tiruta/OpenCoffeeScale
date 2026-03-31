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

# ── load model once at startup ─────────────────────────────────────────────────
_model = None
_classes = None


def _ensure_model(model_path: str):
    global _model, _classes
    if _model is None:
        _model, _classes = load_model(model_path)


def run_inference(image: Image.Image, model_path: str) -> tuple[str, dict]:
    """Gradio handler — returns (label_text, confidences_dict)."""
    if image is None:
        return "No image provided.", {}

    try:
        _ensure_model(model_path)
    except FileNotFoundError as e:
        return str(e), {}

    result = predict(image, _model, _classes)
    label      = result["label"]
    confidence = result["confidence"] * 100

    if label == "defect":
        label_text = f"DEFECTIVE BEAN  ({confidence:.1f}% confidence)"
    else:
        label_text = f"GOOD BEAN  ({confidence:.1f}% confidence)"

    bar_data = {cls: round(score, 4) for cls, score in result["scores"].items()}
    return label_text, bar_data


def build_ui(model_path: str) -> gr.Blocks:
    with gr.Blocks(title="Coffee Bean Defect Detector") as demo:
        gr.Markdown(
            """
            # Coffee Bean Defect Detector
            Upload a photo of a **green coffee bean** and the model will classify it
            as **good** or **defective**.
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
                result_label = gr.Textbox(label="Result", interactive=False)
                result_bars  = gr.Label(label="Confidence scores", num_top_classes=2)

        submit_btn.click(
            fn=run_inference,
            inputs=[image_input, model_input],
            outputs=[result_label, result_bars],
        )

        # Also run on image upload for convenience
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
            # 1. Place your images in:
            #      data/defect/   <- defective bean images
            #      data/good/     <- good bean images
            # 2. Install dependencies
            pip install -r requirements.txt
            # 3. Train
            python train.py
            # 4. Launch this app
            python app.py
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
