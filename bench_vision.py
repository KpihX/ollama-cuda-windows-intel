"""Generic local vision bench on Ollama (:11434) — image description + timings."""

from __future__ import annotations

import base64
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
LOG_DIR = Path(os.environ.get("OLLAMA_BENCH_LOG_DIR", SCRIPT_DIR / "logs"))
ASSETS_DIR = Path(os.environ.get("OLLAMA_BENCH_ASSETS", SCRIPT_DIR / "assets"))

BASE_URL = os.environ.get("OLLAMA_BENCH_URL", "http://127.0.0.1:11434")
# Local vision models (edit list as needed):
# ministral-3:8b
# qwen2.5vl:7b
# gemma3:12b
# llama3.2-vision:11b  # disabled: mllama not supported on Ollama 0.30.x (see README)
DEFAULT_MODEL = "qwen2.5vl:7b"
# DEFAULT_MODEL = "ministral-3:8b"
# DEFAULT_MODEL = "gemma3:12b"
# DEFAULT_MODEL = "llama3.2-vision:11b"  # disabled: mllama not supported on Ollama 0.30.x

BENCH_MODELS = (
    "ministral-3:8b",
    "qwen2.5vl:7b",
    "gemma3:12b",
    # "llama3.2-vision:11b",  # disabled: mllama not supported on Ollama 0.30.x
)

PROMPT = (
    "Describe this image in one short factual sentence (max 25 words). Plain text only, no markdown."
)
NUM_PREDICT = 128


def list_images() -> list[Path]:
    paths = sorted(ASSETS_DIR.glob("*.jpg")) + sorted(ASSETS_DIR.glob("*.png"))
    if not paths:
        msg = f"No images in {ASSETS_DIR} — run: python download_assets.py"
        raise FileNotFoundError(msg)
    return paths


def resolve_models() -> list[str]:
    if os.environ.get("OLLAMA_BENCH_ALL", "").strip().lower() in {"1", "true", "yes"}:
        return list(BENCH_MODELS)
    override = os.environ.get("OLLAMA_BENCH_MODEL", "").strip()
    if override:
        return [part.strip() for part in override.split(",") if part.strip()]
    return [DEFAULT_MODEL]


def default_log_path() -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return LOG_DIR / f"bench-vision-{stamp}.jsonl"


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"ts": datetime.now(timezone.utc).isoformat(), **record}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def fetch_ollama_version() -> dict:
    with urllib.request.urlopen(f"{BASE_URL.rstrip('/')}/api/version", timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def api_ps() -> list[dict]:
    with urllib.request.urlopen(f"{BASE_URL.rstrip('/')}/api/ps", timeout=15) as response:
        return json.loads(response.read().decode("utf-8")).get("models", [])


def ollama_stop(model: str) -> None:
    payload = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
    request = urllib.request.Request(
        f"{BASE_URL.rstrip('/')}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        urllib.request.urlopen(request, timeout=30)
    except urllib.error.HTTPError:
        pass


def run_one(model: str, image_path: Path) -> dict:
    image_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": PROMPT,
                "images": [image_b64],
            }
        ],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": NUM_PREDICT},
        "keep_alive": "10m",
    }
    request = urllib.request.Request(
        f"{BASE_URL.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as response:
        body = json.loads(response.read().decode("utf-8"))
    wall_s = time.perf_counter() - started
    content = str(body.get("message", {}).get("content", "")).strip()
    prompt_s = float(body.get("prompt_eval_duration", 0.0)) / 1e9
    eval_s = float(body.get("eval_duration", 0.0)) / 1e9
    return {
        "wall_s": round(wall_s, 3),
        "load_s": round(float(body.get("load_duration", 0.0)) / 1e9, 3),
        "prompt_s": round(prompt_s, 3),
        "eval_s": round(eval_s, 3),
        "process_s": round(prompt_s + eval_s, 3),
        "ollama_total_s": round(float(body.get("total_duration", 0.0)) / 1e9, 3),
        "prompt_tokens": int(body.get("prompt_eval_count", 0)),
        "eval_tokens": int(body.get("eval_count", 0)),
        "description": content[:500],
    }


def bench_model(model: str, images: list[Path], *, log_path: Path) -> dict:
    print(f"\n=== {model} ===")
    warm_path = images[0]
    warm = run_one(model, warm_path)
    append_jsonl(
        log_path,
        {"record": "warmup", "model": model, "image": warm_path.name, **warm},
    )
    print(
        f"WARMUP {warm_path.name:28} wall={warm['wall_s']:6.2f}s "
        f"load={warm['load_s']:6.2f}s process={warm['process_s']:6.2f}s"
    )
    print(f"         desc: {warm['description'][:80]}")

    results: list[dict] = []
    for image_path in images:
        out = run_one(model, image_path)
        row = {"image": image_path.name, **out}
        results.append(row)
        append_jsonl(log_path, {"record": "image", "model": model, **row})
        print(
            f"{image_path.name:28} wall={out['wall_s']:6.2f}s "
            f"load={out['load_s']:6.2f}s process={out['process_s']:6.2f}s"
        )
        print(f"         desc: {out['description'][:80]}")

    walls = [row["wall_s"] for row in results]
    processes = [row["process_s"] for row in results]
    summary = {
        "record": "summary",
        "model": model,
        "warmup_wall_s": warm["wall_s"],
        "warmup_load_s": warm["load_s"],
        "warmup_process_s": warm["process_s"],
        "mean_wall_s": round(statistics.mean(walls), 2),
        "mean_process_s": round(statistics.mean(processes), 2),
        "total_wall_s": round(sum(walls), 2),
        "image_count": len(results),
    }
    append_jsonl(log_path, summary)
    print(
        f"SUMMARY {model} warmup={summary['warmup_wall_s']:.2f}s "
        f"mean_wall={summary['mean_wall_s']:.2f}s "
        f"mean_process={summary['mean_process_s']:.2f}s"
    )
    return summary


def main() -> int:
    images = list_images()
    log_path = Path(os.environ.get("OLLAMA_BENCH_LOG", default_log_path()))
    models = resolve_models()
    version = fetch_ollama_version()
    ollama_version = str(version.get("version", "unknown"))

    append_jsonl(
        log_path,
        {
            "record": "meta",
            "ollama_version": ollama_version,
            "ollama_version_api": version,
            "base_url": BASE_URL,
            "models": models,
            "assets_dir": str(ASSETS_DIR),
            "images": [path.name for path in images],
            "prompt": PROMPT,
            "num_predict": NUM_PREDICT,
            "log_path": str(log_path),
        },
    )

    print(f"bench url={BASE_URL} ollama={ollama_version} models={models}")
    print(f"assets={ASSETS_DIR} images={[p.name for p in images]}")
    print(f"jsonl log={log_path}")

    summaries: list[dict] = []
    failures: list[dict] = []
    for index, model in enumerate(models):
        try:
            summaries.append(bench_model(model, images, log_path=log_path))
        except Exception as exc:
            failure = {"record": "failure", "model": model, "error": str(exc)}
            failures.append(failure)
            append_jsonl(log_path, failure)
            print(f"FAIL {model}: {exc}")
        if index + 1 < len(models):
            ollama_stop(model)
            time.sleep(2)

    if len(summaries) > 1:
        print("\n=== ALL MODELS ===")
        for row in summaries:
            print(
                f"{row['model']:18} warm={row['warmup_wall_s']:6.2f}s "
                f"mean={row['mean_wall_s']:5.2f}s process={row['mean_process_s']:5.2f}s"
            )

    ps_after = api_ps() if summaries else []
    if summaries:
        print(f"PS after: {ps_after}")

    append_jsonl(
        log_path,
        {
            "record": "run_complete",
            "ollama_version": ollama_version,
            "summaries": summaries,
            "failures": failures,
            "ps_after": ps_after,
        },
    )
    return 0 if summaries else 1


if __name__ == "__main__":
    sys.exit(main())
