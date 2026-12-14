"""Random-access readers: local file and Hugging Face (Range requests)."""

from __future__ import annotations

import os
import urllib.error
import urllib.request

USER_AGENT = "gguf-guard/0.1 (+https://github.com/millerak911/gguf-guard)"
# Hard cap on bytes fetched from a remote file: header/metadata only.
MAX_REMOTE_FETCH = 64 * 1024 * 1024


class ReaderError(Exception):
    pass


class LocalReader:
    def __init__(self, path: str):
        self.path = path
        self.size = os.path.getsize(path)
        self._fh = open(path, "rb")

    def read_at(self, offset: int, n: int) -> bytes:
        if offset >= self.size:
            return b""
        self._fh.seek(offset)
        return self._fh.read(min(n, self.size - offset))

    def close(self):
        self._fh.close()


class HFReader:
    """Reads a Hugging Face file via HTTP Range requests.

    Only the header/metadata region (and a small tail window for the
    appended-bytes check) is ever downloaded, so a multi-GB model can be
    vetted before committing to the full download.
    """

    def __init__(self, repo: str, filename: str, revision: str = "main"):
        self.repo = repo
        self.filename = filename
        self.url = (
            f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
        )
        self.bytes_fetched = 0
        self.size = self._head_size()

    def _request(self, method: str, headers: dict):
        req = urllib.request.Request(self.url, method=method, headers=headers)
        req.add_header("User-Agent", USER_AGENT)
        token = os.environ.get("HF_TOKEN")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        try:
            return urllib.request.urlopen(req, timeout=60)
        except urllib.error.HTTPError as e:
            raise ReaderError(f"Hugging Face returned HTTP {e.code} for {self.url}")
        except urllib.error.URLError as e:
            raise ReaderError(f"network error fetching {self.url}: {e.reason}")

    def _head_size(self) -> int:
        with self._request("HEAD", {}) as resp:
            # After redirects, Content-Length is the file size. Some CDNs
            # also send X-Linked-Size for LFS files; prefer that if present.
            linked = resp.headers.get("X-Linked-Size")
            length = resp.headers.get("Content-Length")
            size = int(linked or length or 0)
        if size <= 0:
            raise ReaderError(f"could not determine size of {self.url}")
        return size

    def read_at(self, offset: int, n: int) -> bytes:
        if offset >= self.size:
            return b""
        n = min(n, self.size - offset)
        if self.bytes_fetched + n > MAX_REMOTE_FETCH:
            raise ReaderError(
                f"remote header exceeds {MAX_REMOTE_FETCH // (1024*1024)} MiB cap; "
                "refusing to fetch more (this itself is suspicious)"
            )
        end = offset + n - 1
        with self._request("GET", {"Range": f"bytes={offset}-{end}"}) as resp:
            if resp.status == 200 and offset > 0:
                raise ReaderError("server ignored Range request; aborting")
            data = resp.read(n)
        self.bytes_fetched += len(data)
        return data

    def close(self):
        pass


def parse_hf_ref(ref: str):
    """Parse 'hf:<user>/<repo>/<path/to/file.gguf>' -> (repo, filename)."""
    body = ref[3:] if ref.startswith("hf:") else ref
    parts = body.split("/")
    if len(parts) < 3 or not body.endswith(".gguf"):
        raise ReaderError(
            "expected hf:<user>/<repo>/<file.gguf>, e.g. "
            "hf:unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"
        )
    return "/".join(parts[:2]), "/".join(parts[2:])
