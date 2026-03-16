# LLM-watermarking
A brief demo of LLM watermarking. Find attached blog posts with citations here: 
https://substack.com/home/post/p-189909697
https://substack.com/home/post/p-190747268
I'll add some more details here eventually. 

Technical Details: 

Model
All experiments were run on the Qwen2.5-0.5B-Instruct model, freely
available for download on HuggingFace. The code supports any larger
open-weights causal language model; for example, it can be run on
Llama-3-8B-Instruct with the appropriate HuggingFace token.
All experiments were run at temperature T = 1.

On CUDA hardware, the implementation first attempts to load the model with
4-bit NF4 quantization via bitsandbytes (with float16
compute dtype), falling back to plain float16 if quantization
is unavailable. This allows larger models to fit within typical VRAM budgets.
Logits are upcast to float32 before being passed to the watermark
function. All experiments reported here ran on CPU on an M4 MacBook.

Generation Loop

Rather than using HuggingFace's built-in generate() method, we
implement a manual token-by-token loop with explicit KV-cache management.
This is necessary to intercept the raw logit vector at each step and pass
it to the watermark function before a token is sampled. At each step, the
loop feeds only the single most recently generated token back into the model
(using the cached key-value states for the preceding context), extracts the
final-position logit vector, calls the watermark function (or the baseline
sampler), appends the chosen token, and terminates early if the end-of-sequence
token is produced.

Both the baseline sampler and the two watermark functions apply top-k
(k = 50) followed by top-p nucleus (p = 0.95) filtering to the logits
before sampling. This shrinks the effective vocabulary at each step and is
applied identically in all three modes so that the watermarked and
unwatermarked outputs are comparable.

Pseudorandom Seeding:
This procedure uses only the immediately preceding generated
token as context (not the full prompt or generation history). This is a
deliberate simplification relative to Aaronson's original proposal, which
conditions on the full token history. The single-token context is cheaper
to compute and sufficient for a proof-of-concept, but reduces security:
an adversary who knows the key and the previous token can predict the
entire u vector and selectively insert tokens that evade detection.

Hyperparameters: 
For the green-red scheme, we use a green-list fraction $\gamma = 0.5$ and a
logit bias $\delta = 2.0$ added to all green-list logits before softmax.

