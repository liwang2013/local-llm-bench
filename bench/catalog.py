"""Map pinned weight files to LM Studio entries without fuzzy selection."""

import hashlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Model:
    label: str
    repo: str
    revision: str
    filename: str
    quantization: str
    bytes: int
    sha256: str

    @property
    def relative_path(self):
        return f"{self.repo}/{self.filename}"

    def verify(self, root: Path) -> Path:
        path = root / self.relative_path
        if not path.is_file():
            if (path.parent / f"downloading_{path.name}.part").exists():
                raise ValueError("Download in progress")
            raise ValueError(f"Missing {self.filename}")
        if path.stat().st_size != self.bytes:
            raise ValueError(f"Wrong file size for {self.filename}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != self.sha256:
            raise ValueError(f"SHA-256 mismatch for {self.filename}")
        return path

    def key(self, inventory: list[dict]) -> str:
        matches = [row for row in inventory if row.get("path") == self.relative_path]
        if len(matches) != 1:
            raise ValueError("Expected exactly one matching GGUF path in lms ls")
        row = matches[0]
        if (row.get("format") != "gguf" or
                (row.get("quantization") or {}).get("name") != self.quantization):
            raise ValueError("LM Studio format or quantization mismatch")
        key = row.get("modelKey")
        if not key or sum(m.get("modelKey") == key for m in inventory) != 1:
            raise ValueError("Missing or ambiguous LM Studio model key")
        return key


def catalog() -> dict[str, Model]:
    path = Path(__file__).resolve().parents[1] / "configs/models.yaml"
    if not path.is_file():
        path = Path(sys.prefix) / "share/local-llm-bench/models.yaml"
    rows = yaml.safe_load(path.read_text(encoding="utf-8"))
    models = {k: Model(k, **v) for k, v in rows.items()}
    if set(models) != set("ABCD") or len({(models[k].repo, models[k].revision)
                                          for k in "ABC"}) != 1:
        raise ValueError("Expected A-D with one shared 12B revision")
    for m in models.values():
        if not (re.fullmatch("[0-9a-f]{40}", m.revision)
                and re.fullmatch("[0-9a-f]{64}", m.sha256)
                and m.filename.endswith(f"-{m.quantization}.gguf")):
            raise ValueError(f"Invalid model pin for {m.label}")
    return models
