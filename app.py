"""
app.py — Gradio web UI for the LLM watermarking demo.

Launch with: python app.py
Opens at: http://localhost:7860
"""

import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import gradio as gr
from model import load_model, generate_with_logits
from detect import detect_gumbel, detect_green_red

# ---------------------------------------------------------------------------
# Load model once at startup
# ---------------------------------------------------------------------------
print("Initializing model …")
model, tokenizer, device = load_model()
print("Ready.\n")


# ---------------------------------------------------------------------------
# Generation callback
# ---------------------------------------------------------------------------

def generate(prompt: str, max_tokens: int, temperature: float, mode: str, key: str) -> str:
    """Run generation in the selected mode and return the text."""
    key_bytes = key.encode("utf-8") if key else b"default-key"

    watermark_fn = None
    if mode == "Gumbel (Aaronson)":
        from watermark_gumbel import gumbel_watermark_fn
        watermark_fn = lambda logits, prev_ids, temperature, top_k, top_p: gumbel_watermark_fn(logits, prev_ids, temperature=temperature, top_k=top_k, top_p=top_p, key=key_bytes)
    elif mode == "Green-Red (Kirchenbauer)":
        from watermark_greenred import green_red_watermark_fn
        watermark_fn = lambda logits, prev_ids, temperature, top_k, top_p: green_red_watermark_fn(logits, prev_ids, key=key_bytes)

    text, token_ids, logits = generate_with_logits(
        model, tokenizer, device,
        prompt=prompt,
        max_new_tokens=int(max_tokens),
        temperature=temperature,
        watermark_fn=watermark_fn,
    )
    return text


# ---------------------------------------------------------------------------
# Detection callback
# ---------------------------------------------------------------------------

def detect(key: str, prompt: str, text: str, scheme: str) -> str:
    """Run watermark detection on the given text."""
    key_bytes = key.encode("utf-8") if key else b"default-key"

    try:
        if scheme == "Gumbel (Aaronson)":
            result = detect_gumbel(text, tokenizer, key_bytes, prompt=prompt, model=model, device=device)
        else:
            result = detect_green_red(text, tokenizer, key_bytes, prompt=prompt)

        lines = []
        for k, v in result.items():
            lines.append(f"{k}: {v}")
        return "\n".join(lines)
    except NotImplementedError:
        return "Detection not yet implemented (coming in Phase 3)."


# ---------------------------------------------------------------------------
# Gradio interface
# ---------------------------------------------------------------------------

with gr.Blocks(title="LLM Watermarking Demo") as demo:
    gr.Markdown("# LLM Text Watermarking Demo")
    gr.Markdown("Generate text with or without a watermark, then detect it.")

    with gr.Accordion("About the Secret Key", open=True):
        gr.Markdown("""
**The secret key is the most important concept in this demo.**

It is a private string that seeds the watermark's randomness. The same key must be used for both generation and detection — a wrong or missing key will cause detection to fail. Using different keys produces different, incompatible watermarks. Think of it like a password that only you and the detector share.
        """)

    with gr.Accordion("How does watermarking work? (click to expand)", open=False):
        gr.Markdown("""
## What is LLM watermarking?
LLM watermarking embeds an invisible, statistical signal into AI-generated text at the time of generation.
Unlike visible watermarks, it doesn't change the meaning or readability of the text — but a detector
that knows the secret key can later verify whether a given piece of text was AI-generated.

---

## Generation parameters

**Prompt** — The instruction or starting text you give the model. The model continues from here.

**Generation Mode** — Which watermarking scheme to apply (or none):
- **Unwatermarked**: Normal sampling with no modifications. No signal is embedded.
- **Gumbel (Aaronson)**: At each token, uses the secret key + context to draw a deterministic random seed,
  then selects the token that maximizes a Gumbel-noise-perturbed score. Detection works by checking
  whether the selected tokens align with those Gumbel scores — a strong alignment suggests the text is watermarked.
- **Green-Red (Kirchenbauer)**: At each token, uses the secret key + context to pseudo-randomly split the
  vocabulary into a "green" list and a "red" list, then softly promotes green tokens. Detection works by
  counting what fraction of tokens are green — a significantly high fraction suggests the text is watermarked.

**Max New Tokens** — How many tokens (roughly ¾ of a word each) the model generates beyond your prompt.
More tokens → longer output and stronger watermark signal.

**Temperature** — Controls randomness in token selection. Lower (e.g. 0.5) → more focused, repetitive text.
Higher (e.g. 1.5) → more creative but less coherent text. 1.0 is the standard default.

---

## Detection parameters

**Prompt** — The original prompt used during generation. Required for Gumbel detection, which is context-dependent.

**Generated Text** — Paste the text you want to test. Works best with 100+ tokens.

**Watermark Scheme** — Must match the scheme used during generation.
        """)

    with gr.Tabs():
        # ---- Generate Tab ----
        with gr.TabItem("Generate"):
            with gr.Row():
                with gr.Column():
                    gen_prompt = gr.Textbox(
                        label="Prompt",
                        placeholder="Enter your prompt here …",
                        lines=4,
                    )
                    gen_mode = gr.Radio(
                        choices=["Unwatermarked", "Gumbel (Aaronson)", "Green-Red (Kirchenbauer)"],
                        value="Unwatermarked",
                        label="Generation Mode",
                    )
                    gen_key = gr.Textbox(
                        label="Secret Key",
                        type="password",
                        placeholder="Enter secret key (optional)",
                    )
                    gen_max_tokens = gr.Slider(
                        minimum=16, maximum=512, value=200, step=16,
                        label="Max New Tokens",
                    )
                    gen_temperature = gr.Slider(
                        minimum=0.1, maximum=2.0, value=1.0, step=0.1,
                        label="Temperature",
                    )
                    gen_btn = gr.Button("Generate", variant="primary")

                with gr.Column():
                    gen_output = gr.Textbox(label="Generated Text", lines=16, interactive=False)

            gen_btn.click(
                fn=generate,
                inputs=[gen_prompt, gen_max_tokens, gen_temperature, gen_mode, gen_key],
                outputs=gen_output,
            )

        # ---- Detect Tab ----
        with gr.TabItem("Detect"):
            with gr.Row():
                with gr.Column():
                    det_key = gr.Textbox(
                        label="Secret Key",
                        type="password",
                        placeholder="Enter the same key used during generation",
                    )
                    det_prompt = gr.Textbox(
                        label="Prompt",
                        placeholder="Original prompt used for generation",
                        lines=3,
                    )
                    det_text = gr.Textbox(
                        label="Generated Text",
                        placeholder="Paste the generated text to analyze …",
                        lines=8,
                    )
                    det_scheme = gr.Radio(
                        choices=["Gumbel (Aaronson)", "Green-Red (Kirchenbauer)"],
                        value="Gumbel (Aaronson)",
                        label="Watermark Scheme",
                    )
                    det_btn = gr.Button("Detect", variant="primary")

                with gr.Column():
                    det_output = gr.Textbox(label="Detection Result", lines=8, interactive=False)

            det_btn.click(
                fn=detect,
                inputs=[det_key, det_prompt, det_text, det_scheme],
                outputs=det_output,
            )

if __name__ == "__main__":
    demo.launch()
