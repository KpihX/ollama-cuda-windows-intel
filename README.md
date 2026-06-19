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
