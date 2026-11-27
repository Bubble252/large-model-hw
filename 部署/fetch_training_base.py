"""Download and verify the official ModelScope training checkpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode


API = "https://www.modelscope.cn/api/v1/models/Qwen/Qwen3.8-27B"
REVISION = "1098534ab5d7220ea0f4a6b9f07bb03729a79c1d"


def fetch(directory):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "upstream-manifest.json"
    query = urlencode(dict(Revision=REVISION, Recursive="true"))
    subprocess.run(["curl", "-fsSL", "--retry", "3", f"{API}/repo/files?{query}", "-o", str(manifest)], check=True)
    entries = json.loads(manifest.read_text())["Data"]["Files"]
    files = [row for row in entries if row["Type"] == "blob" and "/" not in row["Path"]
             and row["Name"].endswith((".safetensors", ".json", ".txt", ".jinja"))]
    if sum(row["Name"].endswith(".safetensors") for row in files) != 18:
        raise ValueError("unexpected checkpoint shard count")

    def verify(path, entry):
        if not path.is_file() or path.stat().st_size != entry["Size"]:
            return False
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(2**20), b""):
                digest.update(block)
        return digest.hexdigest() == entry["Sha256"]

    def download(entry):
        filename = entry["Name"]
        path = directory / filename
        if not verify(path, entry):
            partial = path.with_name(filename + ".part")
            if partial.exists() and partial.stat().st_size >= entry["Size"] and not verify(partial, entry):
                partial.unlink()
            if not verify(partial, entry):
                query = urlencode(dict(Revision=REVISION, FilePath=entry["Path"]))
                subprocess.run(["curl", "-fsSL", "--retry", "4", "--retry-delay", "3", "--connect-timeout", "15",
                                "-C", "-", f"{API}/repo?{query}", "-o", str(partial)], check=True)
            if not verify(partial, entry):
                raise ValueError(f"checksum mismatch: {filename}")
            partial.replace(path)
        print(f"verified {filename}", flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(download, files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    fetch(parser.parse_args().directory)
