# QuantSense Engine/API Audit Bug Report

Date: 2026-03-20
Scope: `engine/`, `api/`, shared helper imports, and dependency list

## Executive Summary

Audit completed against 8 requested checks. 

- Failed: 4 items
- Passed: 4 items

Core problems are in metric key consistency, static frontend asset serving, quantization application flow, and package export completeness.

## Detailed Findings

### 1) Reporter/Inference metric key mismatch (Functional bug)

- `engine/reporter.py` expects:
  - `avg_tok_per_sec` at lines 36-39
  - `avg_peak_mb` at lines 40-41
- `engine/inference.py` returns:
  - `avg_tokens_per_sec` at line 107
  - `min_tokens_per_sec` at line 108
  - `max_tokens_per_sec` at line 109
  - `total_samples` at line 110

Impact:
- `Reporter.compare()` pulls missing keys and falls back to defaults, producing incorrect speed and memory comparisons.

Affected references:
- `engine/reporter.py:36`
- `engine/reporter.py:37`
- `engine/reporter.py:38`
- `engine/reporter.py:39`
- `engine/reporter.py:40`
- `engine/reporter.py:41`
- `engine/inference.py:107`
- `engine/inference.py:108`
- `engine/inference.py:109`
- `engine/inference.py:110`

---

### 2) Frontend static files are not mounted (Routing bug)

- `api/server.py` imports `StaticFiles` but does not call `app.mount(...)`.
- Root route returns `frontend/index.html` directly.
- The HTML references `style.css` and `app.js` as relative paths.

Impact:
- CSS and JS may not be served correctly, causing broken or unstyled UI depending on route resolution.

Affected references:
- `api/server.py:17`
- `api/server.py:71`
- `frontend/index.html:7`
- `frontend/index.html:94`

---

### 3) Quantization output is not applied back to model parameters (Behavioral bug)

- Quantization computes compressed representations and logs stats.
- No write-back path updates model weights used by inference.

Impact:
- `/compress` reports reductions, but post-compression benchmark may run on effectively unchanged model weights.

Affected references:
- `engine/quantizer.py:122`
- `engine/quantizer.py:159`
- `engine/quantizer.py:174`

---

### 4) `engine/__init__.py` exports are incomplete for declared quantizer set (API/export gap)

Current exports include:
- `SensitivityProfiler`
- `AdaptiveQuantizer`, `QuantConfig`
- `Reporter`
- `InferenceEngine`

Missing package-level exports for quantizers defined in `engine/quantizer.py`:
- `AbsmaxQuantizer`
- `ZeroPointQuantizer`
- `NF4Quantizer`

Impact:
- Direct package imports (for example, `from engine import NF4Quantizer`) fail.

Affected references:
- `engine/__init__.py:2`

## Requirement-by-Requirement Status

1. **All imports resolve correctly within the project**: **Partial Fail**
- No unresolved import diagnostics in editor for `engine/` and `api/`.
- Logical contract mismatch still exists between reporter and inference metric keys.

2. **`engine/__init__.py` exports the right classes**: **Fail**
- Missing exports for `AbsmaxQuantizer`, `ZeroPointQuantizer`, `NF4Quantizer`.

3. **`server.py` uses HuggingFace, not Ollama**: **Pass**
- Uses `AutoTokenizer.from_pretrained` and `AutoModelForCausalLM.from_pretrained`.
- No Ollama usage in `api/server.py`.

4. **`server.py` calls profiler and quantizer correctly**: **Pass (with behavioral caveat)**
- Calls are present and wired.
- Caveat: quantizer currently does not apply transformed weights to runtime model.

5. **`inference.py` generation loop does not call `model.generate()`**: **Pass**
- No `model.generate(...)` usage detected.

6. **`reporter.py` imports from `utils.py` correctly (`save_json`, `timestamp`)**: **Pass**
- `from utils import save_json, timestamp` present.

7. **No file imports from `transformer/` folder**: **Pass**
- No references to `transformer` imports in `engine/` or `api/`.

8. **`requirements.txt` contains required deps**: **Pass**
- Present: `torch`, `transformers`, `accelerate`, `fastapi`, `uvicorn`, `python-multipart`, `psutil`, `tqdm`, `safetensors`, `requests`, `numpy`.

## Notes

- The prior shell command using `rg` failed in PowerShell because `rg` is not installed in that terminal environment.
- Workspace search/tooling was used to verify all required checks and line references.
