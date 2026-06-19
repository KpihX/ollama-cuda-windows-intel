"""Token probe for generic vision describe task (native :11434)."""

from __future__ import annotations

import base64
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
LOG_DIR = SCRIPT_DIR / "logs"
ASSETS_DIR = SCRIPT_DIR / "assets"
BASE_URL = "http://127.0.0.1:11434"

# Local vision models:
# ministral-3:8b
# qwen2.5vl:7b
# gemma3:12b
# llama3.2-vision:11b  # disabled: mllama not supported on Ollama 0.30.x
MODELS = (
    "ministral-3:8b",
    "qwen2.5vl:7b",
    "gemma3:12b",
    # "llama3.2-vision:11b",
)

PROMPT = "Describe this image in one short sentence. Plain text only."
NUM_PREDICT = 64


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"ts": datetime.now(timezone.utc).isoformat(), **record}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def fetch_ollama_version() -> dict:
    with urllib.request.urlopen(f"{BASE_URL}/api/version", timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def pick_image() -> Path:
    for pattern in ("*.jpg", "*.png"):
        matches = sorted(ASSETS_DIR.glob(pattern))
        if matches:
            return matches[0]
    msg = f"No images in {ASSETS_DIR} — run: python download_assets.py"
    raise FileNotFoundError(msg)


def run(model: str, image_b64: str) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT, "images": [image_b64]}],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": NUM_PREDICT},
        "keep_alive": "10m",
    }
    request = urllib.request.Request(
        f"{BASE_URL}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as response:
        body = json.loads(response.read().decode("utf-8"))
    body["_wall_s"] = round(time.perf_counter() - started, 2)
    return body


def main() -> int:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = LOG_DIR / f"probe-tokens-{stamp}.jsonl"
    version = fetch_ollama_version()
    ollama_version = str(version.get("version", "unknown"))
    image = pick_image()
    image_b64 = base64.b64encode(image.read_bytes()).decode("ascii")

    append_jsonl(
        log_path,
        {
            "record": "meta",
            "ollama_version": ollama_version,
            "image": str(image),
            "image_bytes": image.stat().st_size,
            "models": list(MODELS),
            "prompt": PROMPT,
            "num_predict": NUM_PREDICT,
        },
    )

    print(f"ollama={ollama_version} image={image.name}")
    print(f"jsonl log={log_path}\n")

    for model in MODELS:
        try:
            body = run(model, image_b64)
            prompt_n = int(body.get("prompt_eval_count", 0))
            eval_n = int(body.get("eval_count", 0))
            row = {
                "record": "tokens",
                "model": model,
                "prompt_eval_count": prompt_n,
                "eval_count": eval_n,
                "total_tokens": prompt_n + eval_n,
                "wall_s": body["_wall_s"],
                "load_s": round(float(body.get("load_duration", 0.0)) / 1e9, 3),
            }
            append_jsonl(log_path, row)
            print(
                f"{model:18} prompt={prompt_n:5} output={eval_n:3} "
                f"total={prompt_n + eval_n:5} wall={body['_wall_s']}s"
            )
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            append_jsonl(log_path, {"record": "failure", "model": model, "error": detail[:800]})
            print(f"{model:18} FAIL HTTP {exc.code}")

    append_jsonl(log_path, {"record": "run_complete", "ollama_version": ollama_version})
    return 0


if __name__ == "__main__":
    sys.exit(main())
