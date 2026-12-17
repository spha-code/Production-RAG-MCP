"""Upload every supported file in a folder to the running backend.

    uv run python -m scripts.bulk_upload test_docs/eval-corpus
    uv run python -m scripts.bulk_upload docs/ --backend http://localhost/api

Duplicates (same text as a document already uploaded) are skipped by the
backend with 409 and reported here, so re-running on the same folder is safe.
"""
import argparse
from pathlib import Path

import requests

from backend.routes.upload import SUPPORTED_EXTENSIONS


def upload_folder(folder: Path, post, recursive: bool = False) -> dict[str, list[str]]:
    """Upload each supported file with `post(path, files=...)`.
    Returns file names grouped by outcome: uploaded, duplicate, failed."""
    pattern = "**/*" if recursive else "*"
    files = sorted(p for p in folder.glob(pattern)
                   if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    report = {"uploaded": [], "duplicate": [], "failed": []}

    for path in files:
        with path.open("rb") as f:
            res = post("/upload/", files={"file": (path.name, f)})
        if res.status_code == 200:
            body = res.json()
            if body.get("job_id") and body.get("total_chunks") is None:
                print(f"  uploaded   {path.name} (queued for indexing, job {body['job_id']})")
            else:
                print(f"  uploaded   {path.name} ({body.get('total_chunks')} chunks)")
            report["uploaded"].append(path.name)
        elif res.status_code == 409:
            print(f"  duplicate  {path.name}: {res.json()['detail']['message']}")
            report["duplicate"].append(path.name)
        else:
            print(f"  failed     {path.name}: {res.status_code} {res.text[:150]}")
            report["failed"].append(path.name)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--backend", default="http://127.0.0.1:8000")
    parser.add_argument("--recursive", action="store_true", help="include subfolders")
    args = parser.parse_args()

    if not args.folder.is_dir():
        parser.error(f"not a folder: {args.folder}")

    base = args.backend.rstrip("/")
    def post(path, **kwargs):
        return requests.post(base + path, timeout=600, **kwargs)

    report = upload_folder(args.folder, post, args.recursive)
    print(f"\n{len(report['uploaded'])} uploaded, {len(report['duplicate'])} duplicates skipped, "
          f"{len(report['failed'])} failed")
    raise SystemExit(1 if report["failed"] else 0)


if __name__ == "__main__":
    main()
