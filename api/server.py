# api/server.py
# Complete QuantSense server.
# Real profiling, real compression, real GGUF export.
# No simulation anywhere.

import sys, os, time, gc
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import psutil
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.profiler  import SensitivityProfiler
from engine.quantizer import AdaptiveQuantizer, QuantConfig
from engine.reporter  import Reporter
from engine.inference import InferenceEngine
from engine.exporter  import GGUFExporter
from engine.gguf_rewriter import GGUFRewriter

app = FastAPI(title="QuantSense API")
app.add_middleware(CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Serve static files with no-cache headers to always deliver latest UI
from starlette.middleware.base import BaseHTTPMiddleware

class NoCacheStaticMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/static"):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

app.add_middleware(NoCacheStaticMiddleware)
app.mount("/static", StaticFiles(directory="frontend"), name="static")

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

SAMPLE_TEXTS = [
    "The French Revolution began in 1789 when King Louis XVI faced a financial crisis. The causes were",
    "If a train travels at 60 mph for 2.5 hours then slows to 40 mph, the total distance covered is",
    "def binary_search(arr, target):\n    left, right = 0, len(arr)-1\n    while left <= right:",
    "The mitochondria is the powerhouse of the cell. It produces ATP through cellular respiration via",
    "Translate to French: The weather today is beautiful and the sun is shining brightly over",
    "Summarize in three bullet points: Quantum computing uses quantum mechanical phenomena such as",
    "Once upon a time in a kingdom far away, a young wizard discovered an ancient spell that could",
]

BENCHMARK_PROMPTS = [
    "What is artificial intelligence?",
    "Explain gravity in one sentence.",
    "Write a haiku about computers.",
]

state = {
    "model":          None,
    "tokenizer":      None,
    "engine":         None,
    "scores":         {},
    "reporter":       Reporter(),
    "results":        {},
    "status":         "idle",
    "model_size_mb":  0,
    "last_quantizer": None,
}

def get_model_size_mb(model) -> float:
    total = sum(p.nelement() * p.element_size()
                for p in model.parameters())
    return round(total / 1e6, 1)

def get_ram_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / 1e6, 1)

def run_benchmark(engine: InferenceEngine, runs: int = 2) -> dict:
    speeds, ram_samples = [], []
    print(f"\nBenchmarking ({runs} runs × {len(BENCHMARK_PROMPTS)} prompts)...")
    for run in range(runs):
        for prompt in BENCHMARK_PROMPTS:
            result = engine.generate(prompt, max_new_tokens=50)
            speeds.append(result["tokens_per_sec"])
            ram_samples.append(get_ram_mb())
            print(f"  run {run+1} | {result['tokens_per_sec']:.1f} tok/s"
                  f" | RAM {ram_samples[-1]:.0f} MB")
    return {
        "avg_tok_per_sec": round(sum(speeds) / len(speeds), 2),
        "min_tok_per_sec": round(min(speeds), 2),
        "max_tok_per_sec": round(max(speeds), 2),
        "avg_peak_mb":     round(sum(ram_samples) / len(ram_samples), 1),
        "samples":         len(speeds),
    }

@app.get("/")
def root():
    return FileResponse(
        "frontend/index.html",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )

@app.get("/status")
def get_status():
    return {
        "status":      state["status"],
        "model":       MODEL_ID if state["model"] else None,
        "has_scores":  bool(state["scores"]),
        "has_results": bool(state["results"]),
        "model_size_mb": state["model_size_mb"],
    }

class LoadRequest(BaseModel):
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

@app.post("/load")
def load_model(req: LoadRequest = LoadRequest()):
    state["status"] = "loading"
    try:
        model_id = req.model_name.strip() or MODEL_ID
        print(f"\nLoading {model_id}...")
        tokenizer = AutoTokenizer.from_pretrained(model_id)

        # float32 is faster than float16 on CPU
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        model.eval()

        size_mb = get_model_size_mb(model)
        params  = sum(p.numel() for p in model.parameters())

        state["model"]         = model
        state["tokenizer"]     = tokenizer
        state["engine"]        = InferenceEngine(model, tokenizer)
        state["model_size_mb"] = size_mb
        state["scores"]        = {}
        state["results"]       = {}
        state["reporter"]      = Reporter()
        state["last_quantizer"] = None
        state["status"]        = "ready"

        print(f"\u2713 Loaded {params/1e9:.2f}B params | {size_mb} MB")
        return {
            "status":    "ready",
            "model":     model_id,
            "params_B":  round(params / 1e9, 3),
            "size_mb":   size_mb,
        }
    except Exception as e:
        state["status"] = "idle"
        raise HTTPException(500, str(e))

@app.post("/profile")
def profile_model():
    if state["status"] not in ("idle", "ready"):
        raise HTTPException(400, f"Server busy: {state['status']}. Wait for current operation to finish.")
    if not state["model"]:
        raise HTTPException(400, "Call /load first.")
    state["status"] = "profiling"
    try:
        profiler     = SensitivityProfiler(state["model"], state["tokenizer"])
        profiler.profile(SAMPLE_TEXTS)
        scores       = profiler.get_percentile_scores()
        layer_scores = profiler.get_layer_scores()

        state["scores"] = scores
        profiler.print_report()

        print("\nBaseline benchmark...")
        bench = run_benchmark(state["engine"], runs=2)
        state["reporter"].record("baseline", bench, {
            "original_mb": state["model_size_mb"]
        })

        state["status"] = "ready"
        return {
            "status":             "profiled",
            "params_scored":      len(scores),
            "layers_scored":      len(layer_scores),
            "layer_scores":       layer_scores,
            "baseline_benchmark": bench,
            "model_size_mb":      state["model_size_mb"],
        }
    except Exception as e:
        state["status"] = "ready"
        raise HTTPException(500, str(e))

class CompressRequest(BaseModel):
    strategy:     str = "adaptive"
    uniform_bits: int = 4

@app.post("/compress")
def compress_model(req: CompressRequest):
    if state["status"] not in ("idle", "ready"):
        raise HTTPException(400, f"Server busy: {state['status']}. Wait.")
    if not state["model"]:
        raise HTTPException(400, "Call /load first.")
    if not state["scores"]:
        raise HTTPException(400, "Call /profile first.")
    state["status"] = "compressing"
    try:
        config    = QuantConfig(strategy=req.strategy,
                                uniform_bits=req.uniform_bits)
        quantizer = AdaptiveQuantizer(config)

        # Step 1 — quantize
        quantizer.quantize_model(state["model"], state["scores"])

        # Step 2 — apply back to model
        quantizer.apply_to_model(state["model"])

        # Step 3 — save compressed binary
        os.makedirs("models", exist_ok=True)
        qs_path     = f"models/tinyllama_{req.strategy}_{req.uniform_bits}bit.qs"
        real_size_mb = quantizer.save_compressed(qs_path)

        # Step 4 — benchmark compressed model
        print("\nBenchmark after compression...")
        bench = run_benchmark(state["engine"], runs=2)

        # Step 5 — summary
        summary = quantizer.summary()
        summary["compressed_mb"]  = real_size_mb
        summary["original_mb"]    = state["model_size_mb"]
        summary["reduction_pct"]  = round(
            (1 - real_size_mb / state["model_size_mb"]) * 100, 1)

        state["reporter"].record("optimised", bench, summary)
        comparison          = state["reporter"].compare()
        state["results"]    = comparison
        state["last_quantizer"] = quantizer
        state["status"]     = "ready"
        state["reporter"].save()

        print(f"\n{'='*40}")
        print(f"  Original:   {state['model_size_mb']} MB")
        print(f"  Compressed: {real_size_mb:.1f} MB")
        print(f"  Reduction:  {summary['reduction_pct']}%")
        print(f"  Speed gain: {comparison.get('speed_gain','?')}x")
        print(f"{'='*40}")

        return {
            "status":     "compressed",
            "summary":    summary,
            "benchmark":  bench,
            "comparison": comparison,
            "saved_to":   qs_path,
        }
    except Exception as e:
        state["status"] = "ready"
        raise HTTPException(500, str(e))

@app.post("/export")
def export_gguf():
    if not state["model"]:
        raise HTTPException(400, "Call /load and /compress first.")
    if not state["last_quantizer"]:
        raise HTTPException(400, "Call /compress first.")
    try:
        state["status"] = "exporting"
        exporter = GGUFExporter(
            model         = state["model"],
            tokenizer     = state["tokenizer"],
            quantizer_log = state["last_quantizer"].log,
        )
        path, size_mb = exporter.export("models/tinyllama-quantsense.gguf")
        state["status"] = "ready"
        return {
            "status":    "exported",
            "path":      path,
            "size_mb":   size_mb,
            "next_step": "ollama create quantsense -f Modelfile",
        }
    except Exception as e:
        state["status"] = "ready"
        raise HTTPException(500, str(e))

@app.post("/export_adaptive")
def export_adaptive():
    """
    Real adaptive GGUF export using our sensitivity scores.
    Reads the base GGUF tensor by tensor, applies per-tensor
    quantization based on gradient sensitivity, writes new GGUF.
    Works on any model — TinyLlama, Qwen, Mistral, Kimi, Phi.
    """
    if state["status"] not in ("idle", "ready"):
        raise HTTPException(400, f"Server busy: {state['status']}. Wait.")
    if not state["scores"]:
        raise HTTPException(400, "Run /profile first.")

    base_gguf = "models/tinyllama-base.gguf"
    if not os.path.exists(base_gguf):
        raise HTTPException(400,
            "Run convert_hf_to_gguf.py first to create models/tinyllama-base.gguf")

    state["status"] = "exporting"
    try:
        rewriter = GGUFRewriter(state["scores"])
        result   = rewriter.rewrite(
            input_path  = base_gguf,
            output_path = "models/tinyllama-adaptive.gguf",
            verbose     = True,
        )
        state["status"] = "ready"
        return {"status": "exported", "result": result}
    except Exception as e:
        state["status"] = "ready"
        raise HTTPException(500, str(e))

class ChatRequest(BaseModel):
    prompt:         str
    max_new_tokens: int   = 100
    temperature:    float = 0.7

@app.post("/chat")
def chat(req: ChatRequest):
    if not state["engine"]:
        raise HTTPException(400, "Call /load first.")
    try:
        return state["engine"].generate(
            req.prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
        )
    except Exception as e:
        raise HTTPException(500, str(e))

@app.get("/results")
def get_results():
    if not state["results"]:
        return {"error": "No results yet. Run /profile then /compress."}
    return state["results"]

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*40)
    print("  QuantSense — Real Compression")
    print("  http://localhost:8000")
    print("  http://localhost:8000/docs")
    print("="*40)
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
