"""Download data only. Validate LFS digests and ordinary Git blobs before atomic rename."""

import argparse
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

IDS = {
    "mdlm": (
        "dllm-hub/Qwen2.5-Coder-0.5B-Instruct-diffusion-mdlm-v0.1",
        "a284e895a6248256baf2f60502e54aba61b24c1a",
    ),
    "bd3lm": (
        "dllm-hub/Qwen2.5-Coder-0.5B-Instruct-diffusion-bd3lm-v0.1",
        "4bcf3a00ba6ec28d9cf9c3ebc4a5a5dc01c6023c",
    ),
    "ar": (
        "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "ea3f2471cf1b1f0db85067f1ef93848e38e88c25",
    ),
}


def fetch(key):
    model, rev = IDS[key]
    root = Path(".weights", rev)
    root.mkdir(exist_ok=True, parents=True)
    listing = requests.get(
        f"https://huggingface.co/api/models/{model}/tree/{rev}", timeout=30
    )
    listing.raise_for_status()

    def download(entry):
        f = entry["path"]
        if "/" in f or not (
            f.endswith((".json", ".jinja", ".txt")) or f == "model.safetensors"
        ):
            return
        path = root / f
        expected = entry.get("lfs", entry)["oid"]

        def valid(p):
            digest = (
                hashlib.sha256()
                if "lfs" in entry
                else hashlib.sha1(
                    f"blob {entry['size']}\\0".replace("\\0", chr(0)).encode()
                )
            )
            with p.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1048576), b""):
                    digest.update(chunk)
            return digest.hexdigest() == expected

        if path.exists() and valid(path):
            return
        tmp = path.with_suffix(path.suffix + ".partial")
        for attempt in range(5):
            offset = tmp.stat().st_size if tmp.exists() else 0
            if offset >= entry["size"]:
                offset = 0
            try:
                with requests.get(
                    f"https://huggingface.co/{model}/resolve/{rev}/{f}?download=true&attempt={attempt}",
                    headers={"Range": f"bytes={offset}-"} if offset else {},
                    stream=True,
                    timeout=90,
                ) as res:
                    res.raise_for_status()
                    with tmp.open(
                        "ab" if offset and res.status_code == 206 else "wb"
                    ) as handle:
                        for chunk in res.iter_content(1048576):
                            handle.write(chunk)
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
        if not valid(tmp):
            raise ValueError(f"checksum mismatch {f}")
        os.replace(tmp, path)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download, listing.json()))
    print(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=IDS)
    fetch(parser.parse_args().key)
