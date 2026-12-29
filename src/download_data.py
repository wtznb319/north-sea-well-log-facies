"""Download and extract the official FORCE 2020 dataset from Zenodo.

Source record: https://zenodo.org/records/4351156 (DOI: 10.5281/zenodo.4351156)
License: CC-BY 4.0 (original Norwegian well logs under NOLD 2.0).

Usage:
    .venv\\Scripts\\python.exe src\\download_data.py
    .venv\\Scripts\\python.exe src\\download_data.py --metadata-only
    .venv\\Scripts\\python.exe src\\download_data.py --extract-only
    .venv\\Scripts\\python.exe src\\download_data.py --force
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
from urllib.parse import quote

import requests
from tqdm import tqdm

ZENODO_RECORD_ID = "4351156"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
ZIP_FILENAME = "LAS_files_Force_2020_all_wells_train_test_blind_hidden_final.zip"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
LAS_DIR = RAW_DIR / "las"


def fetch_record_metadata(timeout: int = 30) -> dict:
    """Query the Zenodo REST API for the FORCE 2020 record metadata."""
    resp = requests.get(ZENODO_API_URL, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def build_candidate_urls(file_entry: dict) -> list[str]:
    """Build ordered candidate download URLs for a Zenodo file entry."""
    key = file_entry["key"]
    links = file_entry.get("links", {})
    candidates: list[str] = []
    for link_key in ("content", "self"):
        url = links.get(link_key)
        if url and url not in candidates:
            candidates.append(url)
    fallback = f"https://zenodo.org/records/{ZENODO_RECORD_ID}/files/{quote(key)}?download=1"
    if fallback not in candidates:
        candidates.append(fallback)
    return candidates


def download_file(
    file_entry: dict,
    dest_dir: Path,
    force: bool = False,
    chunk_size: int = 1024 * 256,
) -> Path:
    """Download a single Zenodo file with resume-safe .part temp naming."""
    key = file_entry["key"]
    expected_size = int(file_entry.get("size") or 0)
    dest_path = dest_dir / key

    if not force and dest_path.exists():
        actual_size = dest_path.stat().st_size
        if expected_size == 0 or actual_size == expected_size:
            print(f"[SKIP] {key} ({actual_size / (1024 * 1024):.2f} MB) already matches expected size.")
            return dest_path

    candidate_urls = build_candidate_urls(file_entry)
    part_path = dest_dir / f"{key}.part"
    last_error: Exception | None = None

    for url in candidate_urls:
        try:
            with requests.get(url, stream=True, timeout=(30, 120)) as resp:
                resp.raise_for_status()
                content_type = resp.headers.get("Content-Type", "").lower()
                # If an API link unexpectedly returns JSON metadata instead of file bytes, try next URL.
                if "application/json" in content_type and not key.lower().endswith(".json"):
                    print(f"[WARN] URL returned JSON metadata instead of binary content: {url}")
                    continue

                total = int(resp.headers.get("Content-Length") or expected_size or 0)
                with open(part_path, "wb") as f, tqdm(
                    total=total if total > 0 else None,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=key[:42],
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

            downloaded_size = part_path.stat().st_size
            if expected_size and downloaded_size != expected_size:
                raise IOError(
                    f"Size mismatch for {key}: got {downloaded_size} bytes, expected {expected_size} bytes."
                )

            if key.lower().endswith(".zip") and not zipfile.is_zipfile(part_path):
                raise zipfile.BadZipFile(f"Downloaded file {key} is not a valid zip archive.")

            part_path.replace(dest_path)
            print(f"[DONE] Saved {key} ({downloaded_size / (1024 * 1024):.2f} MB).")
            return dest_path

        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if part_path.exists():
                part_path.unlink(missing_ok=True)
            print(f"[WARN] Failed downloading {key} from {url}: {exc}")

    raise RuntimeError(f"Could not download {key} from any candidate URL.") from last_error


def extract_las_archive(zip_path: Path, extract_dir: Path, force: bool = False) -> int:
    """Extract .las files from the FORCE 2020 zip archive."""
    if not zipfile.is_zipfile(zip_path):
        raise zipfile.BadZipFile(f"Not a valid zip file: {zip_path}")

    existing_las = list(extract_dir.rglob("*.las")) + list(extract_dir.rglob("*.LAS"))
    if existing_las and not force:
        print(f"[SKIP] Found {len(existing_las)} existing .las files in {extract_dir}. Use --force to re-extract.")
        return len(existing_las)

    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Extracting {zip_path.name} into {extract_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    extracted_las = list(extract_dir.rglob("*.las")) + list(extract_dir.rglob("*.LAS"))
    # Deduplicate on case-insensitive Windows filesystem
    unique_las = {p.resolve() for p in extracted_las}
    print(f"[DONE] Extracted {len(unique_las)} unique .las files.")
    return len(unique_las)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download FORCE 2020 dataset from Zenodo.")
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Only fetch and print Zenodo record file list without downloading.",
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Skip Zenodo download and only extract an already-downloaded zip in data/raw/.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files and re-extract archives even if they already exist.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    las_zip = RAW_DIR / ZIP_FILENAME

    if args.extract_only:
        if not las_zip.exists():
            print(
                f"[ERROR] Archive not found: {las_zip}\n"
                f"Please download the FORCE 2020 files manually in your browser from:\n"
                f"  https://zenodo.org/records/{ZENODO_RECORD_ID}\n"
                f"and place them into: {RAW_DIR}"
            )
            return 1
        count = extract_las_archive(las_zip, LAS_DIR, force=args.force)
        print(f"\n[SUMMARY] Extracted {count} .las files into {LAS_DIR}.")
        return 0

    print(f"[INFO] Querying Zenodo record {ZENODO_RECORD_ID} ...")
    try:
        record = fetch_record_metadata()
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 403:
            print(
                f"[ERROR] Zenodo returned HTTP 403 (rate limit or anti-bot verification).\n"
                f"Please open https://zenodo.org/records/{ZENODO_RECORD_ID} in your browser,\n"
                f"download the files into {RAW_DIR}, then run:\n"
                f"  .venv\\Scripts\\python.exe src\\download_data.py --extract-only"
            )
            return 1
        raise

    files = record.get("files", [])
    title = record.get("metadata", {}).get("title", "Unknown")
    license_id = record.get("metadata", {}).get("license", {}).get("id", "Unknown")
    print(f"[INFO] Title: {title}")
    print(f"[INFO] License: {license_id}")
    print(f"[INFO] Found {len(files)} files:")
    for entry in files:
        size_mb = int(entry.get("size") or 0) / (1024 * 1024)
        print(f"  - {entry['key']} ({size_mb:.2f} MB)")

    if args.metadata_only:
        return 0

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_paths: dict[str, Path] = {}
    for entry in files:
        downloaded_paths[entry["key"]] = download_file(entry, RAW_DIR, force=args.force)

    las_zip = downloaded_paths.get(ZIP_FILENAME) or las_zip
    if las_zip.exists():
        count = extract_las_archive(las_zip, LAS_DIR, force=args.force)
        print(f"\n[SUMMARY] All {len(downloaded_paths)} files ready in {RAW_DIR}; {count} .las files in {LAS_DIR}.")
    else:
        print(f"\n[WARN] Expected archive {ZIP_FILENAME} not found in Zenodo record.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
