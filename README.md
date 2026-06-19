# ollama-cuda-windows-intel

Native Ollama (`:11434`) CUDA tuning and vision benchmarks for **hybrid Intel iGPU + NVIDIA dGPU** laptops on Windows.

Reference machine: RTX 5070 Ti laptop, Ollama **0.30.10**, `OLLAMA_LLM_LIBRARY=cuda_v13`.

Check runtime: `ollama --version` (reference logs: **0.30.10**).

## Layout

```
ollama-cuda-windows-intel/
├── setup_native_ollama.ps1   # User env + tray restart + CUDA probe + bench
├── bench_vision.py           # describe + timings + tokens → JSONL
├── assets/                   # fixed bench images
└── logs/                     # committed JSONL benchmark runs (reference results)
```

## CUDA setup (one shot)

```powershell
powershell -ExecutionPolicy Bypass -File setup_native_ollama.ps1
```

Sets persistent User env:

- `OLLAMA_LLM_LIBRARY=cuda_v13`
- `OLLAMA_VULKAN=0`
- `OLLAMA_FLASH_ATTENTION=1`
- `OLLAMA_CONTEXT_LENGTH=8192`

Restarts **`ollama app.exe`** (tray), not `ollama.exe` (TUI menu on 0.30.x).

## Assets (committed)

| File | Content |
|------|---------|
| `assets/portrait_dog.jpg` | portrait fixture |
| `assets/landscape_hills.jpg` | landscape fixture |

## Reference benchmark results

Two committed runs on the same machine (`logs/bench-vision-20260619-100610.jsonl`, `logs/bench-vision-20260619-104233.jsonl`). Identical setup: Ollama **0.30.10**, CUDA, `temperature=0`, 2 assets, models unloaded between each (`ollama_stop` + 2 s).

```
  COLD (warmup, landscape)          HOT (mean_wall, portrait only)
  ────────────────────────          ────────────────────────────────
  ministral  ████████░░  ~8 s       ministral  ████░░░░░░  ~0.75 s
  qwen       █████████░  ~9 s       qwen       ██████░░░░  ~1.05 s
  gemma3     ██████████  ~10 s      gemma3     ████████░░  ~1.39 s
```

**Warmup** = first image (`landscape_hills.jpg`), model cold-loaded into VRAM. **mean_wall** = steady-state on `portrait_dog.jpg` only (`timed_image_count: 1` with 2 assets). Descriptions were **byte-identical** across both runs.

### Run comparison (summary rows)

| Model | Run A `warmup_wall` | Run B `warmup_wall` | Run A `mean_wall` | Run B `mean_wall` | Run A `mean_process` | Run B `mean_process` |
|-------|--------------------:|--------------------:|------------------:|------------------:|---------------------:|---------------------:|
| `ministral-3:8b` | 7.97 s | 7.95 s | 0.77 s | 0.73 s | 0.53 s | 0.51 s |
| `qwen2.5vl:7b` | 9.81 s | 8.97 s | 1.06 s | 1.05 s | 0.90 s | 0.87 s |
| `gemma3:12b` | 10.28 s | 10.85 s | 1.38 s | 1.40 s | 1.05 s | 1.04 s |

Spread between runs: **&lt; 5 %** on hot path — stable enough to compare models, not to claim sub-10 ms precision.

### Tokens (steady-state portrait)

| Model | `prompt_tokens` | `eval_tokens` | VRAM hint (`ps_after`) |
|-------|----------------:|--------------:|------------------------|
| `ministral-3:8b` | 1206 | 17 | ~5.5 GB (unload before next model) |
| `qwen2.5vl:7b` | 1079 | 17 | ~5.5 GB |
| `gemma3:12b` | 302 | 17 | **~8.0 GB** |

Gemma3 encodes vision in fewer prompt tokens but the **12B** weights still make it the slowest at steady state.

### Description quality (same prompt, 2 images)

| Image | Agreement | Notable differences |
|-------|-----------|---------------------|
| `landscape_hills.jpg` | forest, water, rocks | qwen/ministral mention cloudy sky; gemma3 adds “scenic overlook” (not shared by others) |
| `portrait_dog.jpg` | black puppy, wood surface | qwen: *lies*, gazing upward; ministral: *sits attentively*; gemma3: *Labrador* + *camera* (breed not verified) |

### Mini recommendations

| Goal | Pick | Why |
|------|------|-----|
| **Lowest latency** (batch describe) | `ministral-3:8b` | ~0.75 s/img hot, fastest cold load (~8 s) |
| **Best factual one-liner** | `qwen2.5vl:7b` | Rich detail without inventing breed; ~1.05 s/img |
| **Larger model / more VRAM** | `gemma3:12b` | ~1.4 s/img, ~8 GB VRAM; watch extra assumptions (breed, background details) |
| **First request after model swap** | budget **+8–11 s** | ~87 % of warmup is `load_s` (weights → GPU) |
| **Production session** | keep model loaded | `keep_alive: 10m` in bench — no reload between images in a burst |

**Caveat:** 2 fixtures only; `mean_wall` is a single timed image. Re-run `python bench_vision.py` and commit new JSONL when hardware, Ollama version, or `BENCH_MODELS` change.

## Vision bench (generic describe)

Task: *"Describe this image in one short sentence."*

```powershell
python bench_vision.py                                                    # all BENCH_MODELS
$env:OLLAMA_BENCH_MODEL = "qwen2.5vl:7b"; python bench_vision.py          # one model only
$env:OLLAMA_BENCH_MODEL = "qwen2.5vl:7b,ministral-3:8b"; python bench_vision.py  # subset
```

| Env var | Effect |
|---------|--------|
| `OLLAMA_BENCH_MODEL` | Run only these models (`a,b,c`) — if unset, **all** `BENCH_MODELS` |
| `OLLAMA_BENCH_URL` | API base (default `http://127.0.0.1:11434`) |
| `OLLAMA_BENCH_ASSETS` | Image folder (default `./assets`) |
| `OLLAMA_BENCH_LOG` | JSONL output path |
| `OLLAMA_BENCH_LOG_DIR` | Auto-named JSONL directory |

### Models (`BENCH_MODELS` only)

One tuple — **all entries run by default**. Set `OLLAMA_BENCH_MODEL` to bench a subset or a single model.

```python
BENCH_MODELS = (
    "qwen2.5vl:7b",
    "ministral-3:8b",
    "gemma3:12b",
    # "llama3.2-vision:11b",  # mllama not on Ollama 0.30.x
)
```

### `NUM_PREDICT`

Ollama option **`num_predict`** = maximum tokens the model may **generate** in the reply (not prompt size). For a one-sentence description, ~30–50 tokens is enough; `128` is a safe cap so the bench does not waste time on long rambling output. Passed as `"options": {"num_predict": NUM_PREDICT}` in the API payload.

### JSONL logs

`logs/bench-vision-YYYYMMDD-HHMMSS.jsonl` — each line has `ts` + `record`:

| record | fields |
|--------|--------|
| `meta` | `ollama_version`, models, images, prompt, `num_predict` |
| `warmup` | first image only (cold load) — **excluded** from `summary` means |
| `image` | remaining images: `wall_s`, `process_s`, tokens, `description` |
| `summary` | means for wall, process, **prompt_tokens**, **eval_tokens** |
| `run_complete` | rollup + `ps_after` |

### Timing

| Metric | Meaning |
|--------|---------|
| **wall** | HTTP round-trip |
| **load** | model load into VRAM |
| **process** | `prompt_s + eval_s` (vision + text gen) |

`llama3.2-vision` is commented out: Ollama 0.30.x → `unknown model architecture: mllama`. See [v0.30.0 notes](https://github.com/ollama/ollama/releases/tag/v0.30.0).

## TUI vs tray

| Binary | Role |
|--------|------|
| `ollama app.exe` | Tray + API `:11434` |
| `ollama.exe` (no args) | Interactive launcher — not the server |

## Manual CUDA check

```powershell
ollama --version
ollama ps
Get-Content "$env:LOCALAPPDATA\Ollama\server.log" -Tail 40 | Select-String CUDA0
```
