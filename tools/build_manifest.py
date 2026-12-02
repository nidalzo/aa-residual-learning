"""Record the size and SHA-256 of every repository file except this manifest.

Paths that .gitignore excludes (reference caches, virtual environments, .env, caches)
are not part of the repository and are skipped.
"""

from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent.parent
DESTINATION = ROOT / "verification/distribution_manifest.json"
SKIPPED_FOLDERS = {".git", "__pycache__", "reference_cache", ".venv", "learningenv"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


files = sorted(
    path
    for path in ROOT.rglob("*")
    if path.is_file()
    and path != DESTINATION
    and not SKIPPED_FOLDERS.intersection(path.relative_to(ROOT).parts)
    and path.name != ".env"
    and path.suffix not in {".pyc", ".pyo", ".pyd", ".tmp"}
)
manifest = {
    "complete_study": json.loads((ROOT / "verification/full_run_checks.json").read_text()),
    "files": [
        {
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in files
    ],
}
DESTINATION.write_text(json.dumps(manifest, indent=2) + "\n")
print(f"{DESTINATION.relative_to(ROOT)}: {len(files)} files")
