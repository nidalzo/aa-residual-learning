"""Verify all archived source/result hashes without modifying the archive."""

from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent.parent
manifest = json.loads((root / "legacy/SHA256.json").read_text())
failed = []
for relative, expected in manifest.items():
    path = root / relative
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        failed.append(relative)
if failed:
    raise SystemExit("Preservation check failed: " + ", ".join(failed))
print(f"Preserved source/results: {len(manifest)} SHA-256 checks passed.")
