"""Download fixed bench images into assets/ (picsum.photos)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

USER_AGENT = "ollama-cuda-assets/1.0 (local bench fixture downloader)"

ASSETS = Path(__file__).resolve().parent / "assets"
IMAGES = (
    (
        "portrait_dog.jpg",
        "https://picsum.photos/id/237/800/600",
    ),
    (
        "landscape_hills.jpg",
        "https://picsum.photos/id/28/800/600",
    ),
)


def fetch_url(url: str, target: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        target.write_bytes(response.read())


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, url in IMAGES:
        target = ASSETS / name
        print(f"fetch {url}")
        fetch_url(url, target)
        print(f"  -> {target} ({target.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
