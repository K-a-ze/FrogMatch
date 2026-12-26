"""Fetch pinned runtime files and verify Hub SHA-256 or Git blob IDs."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def valid(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = (hashlib.sha256() if len(expected) == 64 else
              hashlib.sha1(f"blob {size}\0".encode()))
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def main():
    manifest = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))
    for folder, model in manifest.items():
        for name, (size, expected) in model["files"].items():
            path = ROOT / folder / name
            if valid(path, size, expected):
                continue
            if path.exists():
                sys.exit(f"文件校验失败，请移走该文件后重新安装：{path}")
            if "--check" in sys.argv:
                sys.exit(f"缺少模型文件：{path}")
            from huggingface_hub import hf_hub_download
            print(f"正在获取 {folder}/{name}", flush=True)
            hf_hub_download(repo_id=model["repo"], revision=model["revision"],
                            filename=name, local_dir=path.parent, token=False)
            if not valid(path, size, expected):
                sys.exit(f"下载校验失败，请移走该文件后重新安装：{path}")
    print("模型文件已全部通过校验。")


if __name__ == "__main__":
    main()
