"""Verify/package real OCR benchmark data; never connect to a DB or load a model."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath

SCHEMA = "real-ocr-benchmark-v1"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def relative_path(value: str) -> str:
    if not isinstance(value, str) or "\\" in value or ":" in value:
        raise ValueError("Bundle paths must be relative POSIX paths")
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or path.as_posix() != value:
        raise ValueError(f"Unsafe bundle path: {value!r}")
    return value


def resolve(root: Path, value: str) -> Path:
    path = (root / relative_path(value)).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Path escapes dataset root")
    return path


def identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", value):
        raise ValueError("Invalid source identifier")
    return value


def box(value, width: int, height: int) -> list[int]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("bbox must contain four coordinates")
    if any(not isinstance(v, int) or isinstance(v, bool) for v in value):
        raise ValueError("bbox coordinates must be integers")
    x1, y1, x2, y2 = value
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("bbox lies outside the reviewed image")
    return list(value)


def validate_manifest(data: dict) -> dict[str, dict]:
    if data.get("schema") != SCHEMA or data.get("source_kind") != "human-reviewed-db":
        raise ValueError("Expected an exported human-reviewed benchmark bundle")
    files = {}
    for item in data["files"]:
        name = relative_path(item["path"])
        if name in files or PurePosixPath(name).parts[0] not in {"images", "documents"}:
            raise ValueError("Duplicate or unexpected asset path")
        if not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
            raise ValueError("Invalid asset SHA-256")
        if not isinstance(item["size"], int) or item["size"] < 1:
            raise ValueError("Invalid asset size")
        files[name] = item
    documents = {}
    for doc in data["documents"]:
        key = identifier(doc["id"])
        if key in documents or doc["pdf"] not in files or doc["page_count"] < 1:
            raise ValueError("Invalid or duplicate document")
        if not doc["pdf"].startswith("documents/"):
            raise ValueError("Unexpected PDF path")
        documents[key] = doc
    seen_pages = set()
    seen_numbers = set()
    referenced = {doc["pdf"] for doc in documents.values()}
    for page in data["pages"]:
        key = identifier(page["id"])
        doc = documents[page["document_id"]]
        page_key = (doc["id"], page["page_number"])
        if key in seen_pages or page_key in seen_numbers:
            raise ValueError("Multiple active reviews for the same page")
        seen_pages.add(key)
        seen_numbers.add(page_key)
        if not 1 <= page["page_number"] <= doc["page_count"]:
            raise ValueError("Invalid source page number")
        if page["review_status"] != "REVIEWED" or not page["review_id"]:
            raise ValueError("Page lacks an approved OCR review")
        width, height = page["width"], page["height"]
        if width < 1 or height < 1 or page["image"] not in files:
            raise ValueError("Invalid reviewed image")
        if not page["image"].startswith("images/") or not page["tokens"]:
            raise ValueError("Missing reviewed tokens/image")
        referenced.add(page["image"])
        for token in page["tokens"]:
            box(token["bbox"], width, height)
            if not isinstance(token["text"], str) or not token["text"].strip():
                raise ValueError("Blank reviewed token")
        for region in page.get("ignore_boxes", []):
            box(region, width, height)
    if not documents or not seen_pages or referenced != set(files):
        raise ValueError("Empty bundle or unreferenced assets")
    if set(documents) != {page["document_id"] for page in data["pages"]}:
        raise ValueError("Every document must have a reviewed page")
    return files


def verify(root: Path) -> dict:
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    files = validate_manifest(data)
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != set(files) | {"manifest.json"}:
        raise ValueError("Unexpected or missing dataset files; do not include .env or models")
    for name, item in files.items():
        path = resolve(root, name)
        if path.stat().st_size != item["size"] or digest(path) != item["sha256"]:
            raise ValueError(f"Asset checksum mismatch: {name}")
    from PIL import Image

    for page in data["pages"]:
        with Image.open(resolve(root, page["image"])) as image:
            if image.size != (page["width"], page["height"]):
                raise ValueError(f"Reviewed image dimensions changed: {page['id']}")
    return data


def pack(root: Path, archive: Path) -> None:
    if archive.resolve().is_relative_to(root.resolve()):
        raise ValueError("Place the archive outside the dataset directory")
    data = verify(root)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as output:
        for name in ["manifest.json", *(item["path"] for item in data["files"])]:
            output.write(resolve(root, name), name)
    archive.with_suffix(archive.suffix + ".sha256").write_text(
        digest(archive) + "  " + archive.name + "\n"
    )


def unpack(archive: Path, root: Path, max_bytes: int = 10 * 1024**3) -> None:
    if root.exists():
        raise ValueError("Extraction destination must not exist")
    sidecar = archive.with_suffix(archive.suffix + ".sha256")
    if sidecar.exists() and sidecar.read_text().split()[0] != digest(archive):
        raise ValueError("Archive SHA-256 differs from transfer checksum")
    with zipfile.ZipFile(archive) as source:
        entries = source.infolist()
        names = [relative_path(info.filename) for info in entries]
        if len(names) != len(set(names)) or len(names) > 20000:
            raise ValueError("Duplicate or excessive ZIP members")
        if sum(info.file_size for info in entries) > max_bytes:
            raise ValueError("ZIP exceeds extraction size limit")
        if source.getinfo("manifest.json").file_size > 64 * 1024**2:
            raise ValueError("Manifest exceeds size limit")
        for info in entries:
            if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Only regular asset files are allowed")
        data = json.loads(source.read("manifest.json"))
        files = validate_manifest(data)
        if set(names) != set(files) | {"manifest.json"}:
            raise ValueError("ZIP contains unexpected files")
        # Validate all checksums before writing anything to the destination.
        for name, item in files.items():
            value = hashlib.sha256()
            with source.open(name) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    value.update(block)
            if (
                source.getinfo(name).file_size != item["size"]
                or value.hexdigest() != item["sha256"]
            ):
                raise ValueError(f"ZIP checksum mismatch: {name}")
        root.mkdir(parents=True)
        for name in names:
            target = resolve(root, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(name) as stream, target.open("xb") as output:
                shutil.copyfileobj(stream, output)
    verify(root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "pack", "unpack"])
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.action != "verify" and args.archive is None:
        parser.error("--archive is required for pack/unpack")
    if args.action == "pack":
        pack(args.dataset_dir, args.archive)
    elif args.action == "unpack":
        unpack(args.archive, args.dataset_dir)
    data = verify(args.dataset_dir)
    print(
        json.dumps(
            {
                "verified": True,
                "documents": len(data["documents"]),
                "reviewed_pages": len(data["pages"]),
                "files": len(data["files"]),
            }
        )
    )


if __name__ == "__main__":
    main()
