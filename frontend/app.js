// app.js — talks to FastAPI backend
// Minimal vanilla JS, no frameworks

const API = "http://localhost:8000"

// ── Helpers ──────────────────────────────────────────

function setStatus(s) {
  const b = document.getElementById("status-badge")
  b.textContent = s
  b.className = `badge ${s}`
}

function setMsg(id, text, color = "") {
  const el = document.getElementById(id)
  el.textContent = text
  el.style.color = color || "var(--muted)"
}

async function post(endpoint, body = {}) {
  const res = await fetch(`${API}${endpoint}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  })
  if (!res.ok) {
    const err = await res.json()
    throw new Error(err.detail || "Request failed")
  }
  return res.json()
}

async function get(endpoint) {
  const res = await fetch(`${API}${endpoint}`)
  return res.json()
}

// ── Poll status every 2 seconds ───────────────────────

setInterval(async () => {
  try {
    const s = await get("/status")
    setStatus(s.status)
    if (s.has_scores) document.getElementById("btn-compress").disabled = false
  } catch (_) {}
}, 2000)

// ── Load Model ────────────────────────────────────────

async function loadModel() {
  const name = document.getElementById("model-input").value.trim()
  if (!name) return

  document.getElementById("btn-load").disabled = true
  setMsg("load-msg", "Loading model — this may take a few minutes on first run...")
  setStatus("loading")

  try {
    const res = await post("/load", { model_name: name })
    const paramsB = res.param_billions ?? res.params_B
    setMsg("load-msg",
      `✓ Loaded ${res.model} — ${paramsB}B params`,
      "var(--green)")
    document.getElementById("btn-profile").disabled = false
  } catch (e) {
    setMsg("load-msg", `✗ ${e.message}`, "var(--red)")
    setStatus("error")
  } finally {
    document.getElementById("btn-load").disabled = false
  }
}

// ── Profile ───────────────────────────────────────────

async function profileModel() {
  ["btn-load","btn-profile","btn-compress","btn-export","btn-export-adaptive"]
    .forEach(id => {
      const el = document.getElementById(id)
      if (el) el.disabled = true
    })
  setMsg("compress-msg", "Profiling layers — measuring sensitivity...")
  setStatus("profiling")

  try {
    const res = await post("/profile")
    const baseTok = res.baseline_benchmark.avg_tok_per_sec ?? res.baseline_benchmark.avg_tokens_per_sec
    setMsg("compress-msg",
      `✓ Profiled ${res.layers_scored} layers. Baseline: ${baseTok} tok/s`,
      "var(--green)")
    const btnCompress = document.getElementById("btn-compress")
    if (btnCompress) btnCompress.disabled = false
  } catch (e) {
    setMsg("compress-msg", `✗ ${e.message}`, "var(--red)")
  } finally {
    const btnLoad = document.getElementById("btn-load")
    const btnProfile = document.getElementById("btn-profile")
    if (btnLoad) btnLoad.disabled = false
    if (btnProfile) btnProfile.disabled = false
    setStatus("ready")
  }
}

// ── Compress ──────────────────────────────────────────

async function compressModel() {
  const strategy = document.getElementById("strategy").value
  ["btn-load","btn-profile","btn-compress","btn-export","btn-export-adaptive"]
    .forEach(id => {
      const el = document.getElementById(id)
      if (el) el.disabled = true
    })
  setMsg("compress-msg", "Compressing — applying adaptive quantization...")
  setStatus("compressing")
  let ok = false

  try {
    const res = await post("/compress", { strategy })
    const c   = res.comparison

    // Show results section
    document.getElementById("results-section").style.display = "block"
    document.getElementById("speed-before").textContent = c.speed_before
    document.getElementById("speed-after").textContent  = c.speed_after
    document.getElementById("speed-gain").textContent   = `${c.speed_gain}×`
    document.getElementById("size-before").textContent  = c.size_before_mb
    document.getElementById("size-after").textContent   = c.size_after_mb
    document.getElementById("accuracy").textContent     = c.accuracy_retained
    const btnExport = document.getElementById("btn-export")
    const btnExportAdaptive = document.getElementById("btn-export-adaptive")
    if (btnExport) btnExport.disabled = false
    if (btnExportAdaptive) btnExportAdaptive.disabled = false
    document.getElementById("disk-size").textContent =
      res.summary.compressed_mb.toFixed(1)

    setMsg("compress-msg",
      `✓ Compressed ${res.summary.reduction_pct}% smaller. Report saved.`,
      "var(--green)")
    ok = true
  } catch (e) {
    setMsg("compress-msg", `✗ ${e.message}`, "var(--red)")
  } finally {
    const btnLoad = document.getElementById("btn-load")
    const btnProfile = document.getElementById("btn-profile")
    const btnCompress = document.getElementById("btn-compress")
    const btnExport = document.getElementById("btn-export")
    const btnExportAdaptive = document.getElementById("btn-export-adaptive")
    if (btnLoad) btnLoad.disabled = false
    if (btnProfile) btnProfile.disabled = false
    if (btnCompress) btnCompress.disabled = false
    if (btnExport) btnExport.disabled = !ok
    if (btnExportAdaptive) btnExportAdaptive.disabled = !ok
    setStatus("ready")
  }
}

// ── Chat ──────────────────────────────────────────────

async function sendChat() {
  const input = document.getElementById("chat-input")
  const prompt = input.value.trim()
  if (!prompt) return

  input.value = ""
  const box = document.getElementById("chat-box")

  // User message
  const userEl = document.createElement("div")
  userEl.className = "msg-user"
  userEl.textContent = prompt
  box.appendChild(userEl)

  // Thinking indicator
  const botEl = document.createElement("div")
  botEl.className = "msg-bot thinking"
  botEl.textContent = "thinking..."
  box.appendChild(botEl)
  box.scrollTop = box.scrollHeight

  try {
    const res = await post("/chat", { prompt, max_new_tokens: 200 })
    botEl.className = "msg-bot"
    botEl.textContent = res.response
    botEl.title = `${res.tokens_per_sec} tok/s — ${res.tokens_generated} tokens`
  } catch (e) {
    botEl.className = "msg-bot"
    botEl.textContent = `Error: ${e.message}`
    botEl.style.color = "var(--red)"
  }

  box.scrollTop = box.scrollHeight
}

async function exportGGUF() {
  document.getElementById("btn-export").disabled = true
  setMsg("compress-msg", "Exporting to GGUF — takes a few minutes...")
  try {
    const res = await post("/export")
    setMsg("compress-msg",
      `✓ GGUF exported ${res.size_mb.toFixed(1)}MB → ${res.path}. Now run: ollama create quantsense -f Modelfile`,
      "var(--green)")
  } catch(e) {
    setMsg("compress-msg", `✗ Export failed: ${e.message}`, "var(--red)")
  }
  document.getElementById("btn-export").disabled = false
}

async function exportAdaptive() {
  ["btn-load","btn-profile","btn-compress","btn-export","btn-export-adaptive"]
    .forEach(id => {
      const el = document.getElementById(id)
      if (el) el.disabled = true
    })
  setMsg("compress-msg", "Exporting adaptive GGUF — per-layer bit assignment running...")
  setStatus("exporting")
  try {
    const res = await post("/export_adaptive")
    const r   = res.result
    const dist = Object.entries(r.bit_distribution)
      .map(([k,v]) => `${k}:${v}layers`).join(", ")
    setMsg("compress-msg",
      `✓ Adaptive GGUF: ${r.size_mb}MB → ${dist}`,
      "var(--green)")
  } catch(e) {
    setMsg("compress-msg", `✗ ${e.message}`, "var(--red)")
  } finally {
    const btnLoad = document.getElementById("btn-load")
    const btnProfile = document.getElementById("btn-profile")
    const btnCompress = document.getElementById("btn-compress")
    const btnExport = document.getElementById("btn-export")
    const btnExportAdaptive = document.getElementById("btn-export-adaptive")
    if (btnLoad) btnLoad.disabled = false
    if (btnProfile) btnProfile.disabled = false
    if (btnCompress) btnCompress.disabled = false
    if (btnExport) btnExport.disabled = false
    if (btnExportAdaptive) btnExportAdaptive.disabled = false
    setStatus("ready")
  }
}