"""Export real PDFs and approved OCR snapshots using a read-only SQL connection."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from dotenv import dotenv_values

from tools.ocr_benchmark_bundle import SCHEMA, box, digest, identifier, validate_manifest, verify

# No ORM/table creation and no UPDATE/INSERT/DELETE statements are used here.
PAGES_SQL = """
SELECT d.id AS document_id, d.original_filename, d.pdf_relative_path, d.sha256,
       d.page_count, p.id AS page_id, p.page_number, p.label AS page_type,
       p.image_relative_path, p.width, p.height, r.id AS run_id, r.model_name,
       r.model_version, r.processed_image_relative_path, r.processed_width,
       r.processed_height, r.orientation_angle, v.id AS review_id,
       CONVERT(varchar(40), v.reviewed_at, 127) AS reviewed_at
FROM annotation_documents d
JOIN annotation_pages p ON p.document_id = d.id
JOIN ocr_runs r ON r.page_id = p.id
JOIN ocr_reviews v ON v.ocr_run_id = r.id
WHERE r.status = 'COMPLETED' AND v.status = 'REVIEWED'
  AND v.is_active = 1 AND v.include_in_llm = 1
  AND EXISTS (SELECT 1 FROM ocr_review_tokens t
              WHERE t.review_id = v.id AND t.include_in_extraction = 1)
ORDER BY v.reviewed_at DESC, v.id DESC
"""
TOKENS_SQL = """
SELECT token_order, reviewed_text, x1, y1, x2, y2, include_in_extraction
FROM ocr_review_tokens WHERE review_id = ? ORDER BY token_order
"""
REGIONS_SQL = """
SELECT x1, y1, x2, y2 FROM ocr_review_regions
WHERE review_id = ? ORDER BY region_order
"""


def odbc_value(value) -> str:
    return "{" + str(value).replace("}", "}}") + "}"


def connection_string(env: dict) -> str:
    if not env.get("DB_SERVER") or not env.get("DB_NAME"):
        raise ValueError("Source .env must specify DB_SERVER and DB_NAME")

    def yes(key, default):
        return str(env.get(key, default)).lower() in {"true", "1", "yes"}

    server = env["DB_SERVER"]
    if env.get("DB_PORT"):
        server += "," + str(int(env["DB_PORT"]))
    parts = {
        "DRIVER": env.get("DB_DRIVER") or "ODBC Driver 18 for SQL Server",
        "SERVER": server,
        "DATABASE": env["DB_NAME"],
        "Encrypt": "yes" if yes("DB_ENCRYPT", "true") else "no",
        "TrustServerCertificate": "yes" if yes("DB_TRUST_SERVER_CERTIFICATE", "true") else "no",
    }
    if yes("DB_TRUSTED_CONNECTION", "false"):
        parts["Trusted_Connection"] = "yes"
    else:
        if not env.get("DB_USER") or env.get("DB_PASSWORD") is None:
            raise ValueError("Source .env must specify DB_USER and DB_PASSWORD")
        parts.update(UID=env["DB_USER"], PWD=env["DB_PASSWORD"])
    return ";".join(f"{key}={odbc_value(value)}" for key, value in parts.items())


def rows(cursor, sql: str, *parameters) -> list[dict]:
    cursor.execute(sql, *parameters)
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


def sql_error(exc: Exception, env: dict, stage: str) -> str:
    """Keep useful SQLSTATE/schema errors, never print connection credentials."""
    arguments = [str(value) for value in exc.args]
    state = next((value for value in arguments if re.fullmatch(r"[A-Z0-9]{5}", value)), "unknown")
    detail = " | ".join(arguments)
    values = {
        value
        for key, value in env.items()
        if value and re.search(r"PASSWORD|SECRET|API_KEY|ACCESS_TOKEN|AUTH_TOKEN", key)
    }
    for value in sorted(values, key=len, reverse=True):
        for form in [odbc_value(value), value.replace("}", "}}"), value]:
            detail = detail.replace(form, "<redacted>")
    user = env.get("DB_USER")
    if user:
        detail = detail.replace(odbc_value(user), "<redacted-user>")
        detail = re.sub(r"(['\"])" + re.escape(user) + r"\1", "'<redacted-user>'", detail)
    detail = re.sub(
        r"(?i)\b(PWD|PASSWORD|UID|USER ID)\s*=[^\r\n]*", "<connection credentials redacted>", detail
    )
    return f"Read-only SQL export failed during {stage} (SQLSTATE={state}): {detail[:1500]}"


def choose_pages(
    pages: list[dict],
    limit: int,
    seed: int,
    document_ids: list[str],
    page_types: list[str],
    complete_only: bool,
) -> list[dict]:
    # SQL orders by review timestamp descending. Old active reviews from older
    # OCR runs may exist; keep the latest human-reviewed snapshot per page.
    latest = {}
    for page in pages:
        latest.setdefault(page["page_id"], page)
    grouped = {}
    for page in latest.values():
        if document_ids and page["document_id"] not in document_ids:
            continue
        if page_types and page["page_type"] not in page_types:
            continue
        grouped.setdefault(page["document_id"], []).append(page)
    if complete_only:
        grouped = {
            key: items for key, items in grouped.items() if len(items) == items[0]["page_count"]
        }
    if document_ids and set(document_ids) - set(grouped):
        raise ValueError("Some requested documents have no eligible reviewed pages")
    keys = sorted(grouped, key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).hexdigest())[
        :limit
    ]
    return [
        page for key in keys for page in sorted(grouped[key], key=lambda row: row["page_number"])
    ]


def read_source(env: dict, args) -> list[dict]:
    try:
        import pyodbc
    except ImportError:
        raise RuntimeError(
            "Export needs pyodbc and the SQL Server ODBC driver; use the annotation venv"
        ) from None
    connection = None
    stage = "connect"
    try:
        connection = pyodbc.connect(
            connection_string(env), readonly=True, autocommit=False, timeout=15
        )
        connection.timeout = 60
        cursor = connection.cursor()
        stage = "read reviewed pages"
        pages = choose_pages(
            rows(cursor, PAGES_SQL),
            args.limit,
            args.seed,
            args.document_id,
            args.page_types,
            args.complete_only,
        )
        for page in pages:
            stage = "read reviewed tokens"
            page["source_tokens"] = rows(cursor, TOKENS_SQL, page["review_id"])
            stage = "read reviewed exclusion regions"
            page["source_regions"] = rows(cursor, REGIONS_SQL, page["review_id"])
        # All queries finish before large files are copied. Immutable review IDs
        # remain in the manifest; even a subsequent new review cannot mix tokens.
        return pages
    except pyodbc.Error as exc:
        raise RuntimeError(sql_error(exc, env, stage)) from None
    finally:
        if connection is not None:
            for cleanup in (connection.rollback, connection.close):
                try:
                    cleanup()
                except pyodbc.Error:
                    pass


def source_path(root: Path, value: str) -> Path:
    normalized = str(value).replace("\\", "/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts or ":" in normalized or not path.parts:
        raise ValueError("Source DB asset path must be relative to annotation storage")
    result = (root / Path(*path.parts)).resolve()
    if not result.is_relative_to(root.resolve()) or not result.is_file():
        raise ValueError(f"Source asset is missing or outside storage: {normalized}")
    return result


def build_export(pages: list[dict], storage: Path, database_name: str, seed: int):
    import pymupdf
    from PIL import Image

    if not pages:
        raise ValueError("No eligible human-reviewed pages found")
    data = {
        "schema": SCHEMA,
        "source_kind": "human-reviewed-db",
        "exported_at": datetime.now(UTC).isoformat(),
        "selection_seed": seed,
        "source_database": database_name,
        "review_policy": "latest active REVIEWED snapshot per page; completed OCR run",
        "evaluation_scope": "included reviewed tokens; explicitly excluded token boxes ignored",
        "documents": [],
        "pages": [],
        "files": [],
    }
    sources = {}
    documents = {}
    for row in pages:
        doc_id, page_id = identifier(row["document_id"]), identifier(row["page_id"])
        if doc_id not in documents:
            pdf = source_path(storage, row["pdf_relative_path"])
            if digest(pdf) != row["sha256"].lower():
                raise ValueError(f"Original PDF differs from DB checksum: document {doc_id}")
            with pymupdf.open(pdf) as document:
                if document.needs_pass or document.page_count != row["page_count"]:
                    raise ValueError(f"Invalid PDF/password/page count: document {doc_id}")
            path = f"documents/{doc_id}.pdf"
            documents[doc_id] = {
                "id": doc_id,
                "original_filename": row["original_filename"],
                "pdf": path,
                "page_count": row["page_count"],
            }
            sources[path] = pdf
        image = source_path(
            storage, row["processed_image_relative_path"] or row["image_relative_path"]
        )
        width = row["processed_width"] or row["width"]
        height = row["processed_height"] or row["height"]
        with Image.open(image) as opened:
            if opened.size != (width, height):
                raise ValueError(f"Image differs from reviewed coordinate system: page {page_id}")
            opened.verify()
        path = f"images/{page_id}{image.suffix.lower()}"
        if path in sources:
            raise ValueError("Duplicate reviewed page")
        sources[path] = image
        tokens, ignored = [], []
        for token in row["source_tokens"]:
            bounds = box([token[key] for key in ["x1", "y1", "x2", "y2"]], width, height)
            if token["include_in_extraction"]:
                tokens.append(
                    {"order": token["token_order"], "text": token["reviewed_text"], "bbox": bounds}
                )
            else:
                ignored.append(bounds)
        for region in row.get("source_regions", []):
            ignored.append(box([region[k] for k in ["x1", "y1", "x2", "y2"]], width, height))
        data["pages"].append(
            {
                "id": page_id,
                "document_id": doc_id,
                "page_number": row["page_number"],
                "page_type": row["page_type"],
                "image": path,
                "width": width,
                "height": height,
                "review_status": "REVIEWED",
                "review_id": row["review_id"],
                "reviewed_at": str(row["reviewed_at"]),
                "run_id": row["run_id"],
                "source_ocr_model": row["model_name"],
                "source_ocr_version": row["model_version"],
                "orientation_angle": row["orientation_angle"],
                "tokens": tokens,
                "ignore_boxes": ignored,
            }
        )
    for doc in documents.values():
        count = sum(page["document_id"] == doc["id"] for page in data["pages"])
        doc.update(reviewed_page_count=count, fully_reviewed=count == doc["page_count"])
    data["documents"] = list(documents.values())
    data["files"] = [
        {"path": name, "size": path.stat().st_size, "sha256": digest(path)}
        for name, path in sorted(sources.items())
    ]
    validate_manifest(data)
    return data, sources


def write_export(data: dict, sources: dict[str, Path], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    for name, source in sources.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    (output / "manifest.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    verify(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-env", type=Path, required=True, help="Annotation project's .env; never copied"
    )
    parser.add_argument("--storage-root", type=Path, help="Override source ANNOTATION_STORAGE_DIR")
    parser.add_argument("--output-dir", type=Path, default=Path("data/benchmark_ocr_real_v1"))
    parser.add_argument("--limit", type=int, default=10, help="Maximum distinct real documents")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--document-id", action="append", default=[])
    parser.add_argument("--page-types", nargs="*", default=[])
    parser.add_argument(
        "--complete-only",
        action="store_true",
        help="Require all PDF pages to have eligible reviews",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument(
        "--check-db",
        action="store_true",
        help="Check SELECT queries only; no PDF/image access or export",
    )
    args = parser.parse_args()
    if args.limit < 1 or not args.source_env.is_file():
        parser.error("Positive --limit and an existing --source-env are required")
    if args.execute and args.output_dir.exists():
        parser.error("Output already exists; choose a new directory")
    env = dict(dotenv_values(args.source_env))
    if args.check_db:
        pages = read_source(env, args)
        print(
            json.dumps(
                {
                    "db_queries_ok": True,
                    "documents": len({p["document_id"] for p in pages}),
                    "reviewed_pages": len(pages),
                    "reviewed_tokens": sum(len(p["source_tokens"]) for p in pages),
                },
                indent=2,
            )
        )
        print("DB CHECK ONLY: no files exported and no DB rows changed.")
        return
    storage = args.storage_root or Path(
        env.get("ANNOTATION_STORAGE_DIR") or "data/annotation_storage"
    )
    if not storage.is_absolute():
        storage = args.source_env.resolve().parent / storage
    data, sources = build_export(
        read_source(env, args), storage.resolve(), env["DB_NAME"], args.seed
    )
    print(
        json.dumps(
            {
                "mode": "EXECUTE" if args.execute else "DRY RUN",
                "documents": len(data["documents"]),
                "reviewed_pages": len(data["pages"]),
                "tokens": sum(len(p["tokens"]) for p in data["pages"]),
                "fully_reviewed_documents": sum(d["fully_reviewed"] for d in data["documents"]),
                "asset_bytes": sum(item["size"] for item in data["files"]),
            },
            indent=2,
        )
    )
    if args.execute:
        write_export(data, sources, args.output_dir)
        print(f"Verified real-data bundle: {args.output_dir}. Transfer privately, not through Git.")
    else:
        print("DRY RUN: reviewed data and assets validated; no files or DB rows changed.")


if __name__ == "__main__":
    main()
