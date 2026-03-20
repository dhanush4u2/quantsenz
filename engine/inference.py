# engine/inference.py
# Runs the model and generates tokens.
# This is our own generation loop — no HuggingFace generate() magic.
# We control every step: tokenize → forward pass → sample → decode

import torch
import time

class InferenceEngine:
    """
    Wraps a model + tokenizer and gives us:
    - generate(prompt) → text
    - benchmark(prompt) → speed stats
    We implement the generation loop ourselves so we understand every step.
    """

    def __init__(self, model, tokenizer, device="cpu"):
        self.model     = model
        self.tokenizer = tokenizer
        self.device    = device
        self.model.eval()  # disable dropout, set to inference mode

    def generate(self, prompt: str, max_new_tokens: int = 100,
                 temperature: float = 0.7, top_p: float = 0.9) -> dict:

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        inputs     = self.tokenizer(prompt, return_tensors="pt",
                                    truncation=True, max_length=512)
        input_ids  = inputs["input_ids"].to(self.device)
        prompt_len = input_ids.shape[1]
        start_time = time.time()
        generated  = input_ids.clone()

        with torch.no_grad():
            for step in range(max_new_tokens):
                if time.time() - start_time > 60:
                    print("  Warning: generation timeout")
                    break

                outputs = self.model(generated)
                logits = outputs.logits
                if logits.dim() == 3:
                    logits = logits[:, -1, :]
                elif logits.dim() == 2:
                    logits = logits[-1:, :]

                if temperature > 0:
                    logits = logits / temperature

                probs = torch.softmax(logits, dim=-1)

                probs = probs.view(1, -1)
                sorted_probs, sorted_ids = torch.sort(probs, descending=True)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                sorted_probs[cumulative - sorted_probs > top_p] = 0
                sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True) + 1e-8

                sampled    = torch.multinomial(sorted_probs[0], num_samples=1)
                next_token = sorted_ids[0][sampled]
                next_token = next_token.view(1, 1)
                generated  = torch.cat([generated, next_token], dim=1)

                if next_token.item() == self.tokenizer.eos_token_id:
                    break

                if generated.shape[1] > 512:
                    generated = torch.cat([
                        input_ids,
                        generated[:, -(512 - prompt_len):]
                    ], dim=1)

        elapsed    = time.time() - start_time
        new_tokens = generated.shape[1] - prompt_len
        tok_per_s  = new_tokens / max(elapsed, 0.001)
        output_ids = generated[0][prompt_len:].tolist()
        output_text = self.tokenizer.decode(output_ids, skip_special_tokens=True)

        return {
            "prompt":           prompt,
            "response":         output_text,
            "tokens_generated": new_tokens,
            "tokens_per_sec":   round(tok_per_s, 2),
            "elapsed_sec":      round(elapsed, 2),
        }

    def benchmark(self, prompts: list = None, runs: int = 2) -> dict:
        prompts = prompts or [
            "What is artificial intelligence?",
            "Explain gravity in one sentence.",
            "Write a haiku about computers.",
        ]
        speeds      = []
        ram_samples = []
        import psutil, os
        proc = psutil.Process(os.getpid())

        for run in range(runs):
            for prompt in prompts:
                result = self.generate(prompt, max_new_tokens=50)
                speeds.append(result["tokens_per_sec"])
                ram_samples.append(proc.memory_info().rss / 1e6)
                print(f"  run {run+1} | {result['tokens_per_sec']:.1f} tok/s")

        return {
            "avg_tok_per_sec": round(sum(speeds) / len(speeds), 2),
            "min_tok_per_sec": round(min(speeds), 2),
            "max_tok_per_sec": round(max(speeds), 2),
            "avg_peak_mb":     round(sum(ram_samples) / len(ram_samples), 1),
            "samples":         len(speeds),
        }