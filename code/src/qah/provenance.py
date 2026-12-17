"""Content-based provenance for reproducible evaluations."""
import hashlib
import importlib.metadata
import subprocess
from pathlib import Path


def file_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hash() -> str:
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def provenance() -> dict:
    try:
        revision = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = 'unknown'
    return {'schema_version': 2, 'source_hash': source_hash(), 'git_revision': revision,
            'versions': {p: importlib.metadata.version(p) for p in ('torch', 'numpy', 'pennylane')}}
