"""Record the size and SHA-256 of every distributed file except this manifest."""

from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent.parent
DESTINATION = ROOT / "verification/distribution_manifest.json"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


files = sorted(
    path
    for path in ROOT.rglob("*")
    if path.is_file()
    and path != DESTINATION
    and "__pycache__" not in path.parts
    and ".git" not in path.parts
)
manifest = {
    "complete_study": json.loads((ROOT / "verification/full_run_checks.json").read_text()),
    "previous_project_sha256": sha256(ROOT / "archive/previous_project.zip"),
    "superseded_accuracy_only_study_sha256": sha256(
        ROOT / "archive/superseded_accuracy_only_study.zip"
    ),
    "original_github_repository_sha256": sha256(ROOT / "archive/original_github_repository.zip"),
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
