# ollama-cuda

Native Ollama (`:11434`) CUDA tuning and vision smoke benchmarks for hybrid Intel + NVIDIA laptops.

Check runtime: `ollama --version` (reference logs: **0.30.10**).

## Layout

```
ollama-cuda/
├── setup_native_ollama.ps1   # User env + tray restart + CUDA probe + bench
├── bench_vision.py           # describe images + timings → JSONL
├── probe_tokens.py           # one-image token counts → JSONL
├── download_assets.py        # fetch 2 public bench images
├── assets/                   # small fixed fixtures (committed)
└── logs/                     # gitignored JSONL runs
```

## CUDA setup (one shot)

```powershell
powershell -ExecutionPolicy Bypass -File "$env:USERPROFILE\Labs\ollama-cuda\setup_native_ollama.ps1"
```

Sets persistent User env:

- `OLLAMA_LLM_LIBRARY=cuda_v13`
- `OLLAMA_VULKAN=0`
- `OLLAMA_FLASH_ATTENTION=1`
- `OLLAMA_CONTEXT_LENGTH=8192`

Restarts **`ollama app.exe`** (tray), not `ollama.exe` (TUI menu on 0.30.x).

## Assets

```powershell
python "$env:USERPROFILE\Labs\ollama-cuda\download_assets.py"
```

Downloads into `assets/`:

| File | Source |
|------|--------|
| `portrait_dog.jpg` | [picsum #237](https://picsum.photos/id/237/800/600) |
| `landscape_hills.jpg` | [picsum #28](https://picsum.photos/id/28/800/600) |

## Vision bench (generic describe)

Task: *"Describe this image in one short sentence."* — no labels, no JSON schema.

```powershell
$py = python   # or Culling .venv python — stdlib only, no extra deps

# Default model (qwen2.5vl:7b)
& $py "$env:USERPROFILE\Labs\ollama-cuda\bench_vision.py"

$env:OLLAMA_BENCH_MODEL = "ministral-3:8b"
& $py "$env:USERPROFILE\Labs\ollama-cuda\bench_vision.py"

$env:OLLAMA_BENCH_ALL = "1"
& $py "$env:USERPROFILE\Labs\ollama-cuda\bench_vision.py"
```

| Env var | Effect |
|---------|--------|
| `OLLAMA_BENCH_MODEL` | Override default model (`a,b,c` allowed) |
| `OLLAMA_BENCH_ALL` | `1` → all entries in `BENCH_MODELS` |
| `OLLAMA_BENCH_URL` | API base (default `http://127.0.0.1:11434`) |
| `OLLAMA_BENCH_ASSETS` | Image folder (default `./assets`) |
| `OLLAMA_BENCH_LOG` | JSONL output path |
| `OLLAMA_BENCH_LOG_DIR` | Auto-named JSONL directory |

### Models in script

```python
DEFAULT_MODEL = "qwen2.5vl:7b"
# DEFAULT_MODEL = "ministral-3:8b"
# DEFAULT_MODEL = "gemma3:12b"
# DEFAULT_MODEL = "llama3.2-vision:11b"  # disabled: mllama not on Ollama 0.30.x
```

`llama3.2-vision` is **commented out**: Ollama 0.30.x returns `unknown model architecture: mllama`. Supported again on older 0.24.x or a future 0.30 release — see [v0.30.0 notes](https://github.com/ollama/ollama/releases/tag/v0.30.0).

### JSONL logs

`logs/bench-vision-YYYYMMDD-HHMMSS.jsonl` — each line has `ts` + `record`:

| record | fields |
|--------|--------|
| `meta` | `ollama_version`, models, images, prompt |
| `warmup` | first image, includes `load_s` |
| `image` | per image: `wall_s`, `process_s`, `description` |
| `summary` | `mean_wall_s`, `mean_process_s` |
| `run_complete` | rollup + `ps_after` |

### Timing

| Metric | Meaning |
|--------|---------|
| **wall** | HTTP round-trip |
| **load** | model load into VRAM |
| **process** | `prompt_s + eval_s` (vision + text gen) |

## Token probe

```powershell
python "$env:USERPROFILE\Labs\ollama-cuda\probe_tokens.py"
```

→ `logs/probe-tokens-YYYYMMDD-HHMMSS.jsonl`

## TUI vs tray

| Binary | Role |
|--------|------|
| `ollama app.exe` | Tray + API `:11434` — use this |
| `ollama.exe` (no args) | Interactive launcher menu — not the server |

## Manual CUDA check

```powershell
ollama --version
ollama ps
Get-Content "$env:LOCALAPPDATA\Ollama\server.log" -Tail 40 | Select-String CUDA0
```
