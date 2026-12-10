from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

from app.domain.types import RenderedPage
from app.services.exceptions import DocumentValidationError


def _render_chunk_worker(
    args: tuple[str, list[int], float, int, bool],
) -> list[tuple[int, int, int, bytes, bytes]]:
    """Top-level picklable worker for ProcessPoolExecutor (avoids PyMuPDF C-lock contention)."""
    import pymupdf

    pdf_path_str, indices, zoom, max_render_pixels, include_png_bytes = args
    matrix = pymupdf.Matrix(zoom, zoom)
    document = pymupdf.open(pdf_path_str)
    out: list[tuple[int, int, int, bytes, bytes]] = []
    try:
        for page_index in indices:
            page = document.load_page(page_index)
            expected_width = max(1, round(page.rect.width * zoom))
            expected_height = max(1, round(page.rect.height * zoom))
            expected_pixels = expected_width * expected_height
            if expected_pixels > max_render_pixels:
                raise DocumentValidationError(
                    f"Page {page_index + 1} would render to {expected_pixels} pixels; "
                    f"maximum is {max_render_pixels}."
                )
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            png_data = (
                pixmap.pil_tobytes(format="PNG", compress_level=1)
                if include_png_bytes
                else b""
            )
            out.append(
                (page_index, pixmap.width, pixmap.height, bytes(pixmap.samples), png_data)
            )
        return out
    finally:
        document.close()


class PdfRenderer:
    def __init__(
        self,
        *,
        dpi: int,
        max_pages: int,
        max_render_pixels: int,
        render_workers: int = 1,
    ) -> None:
        self._dpi = dpi
        self._max_pages = max_pages
        self._max_render_pixels = max_render_pixels
        self._render_workers = max(1, int(render_workers))
        self._pool: ProcessPoolExecutor | None = None

    def _get_pool(self) -> ProcessPoolExecutor:
        if self._pool is None:
            # Always use 'spawn' so worker processes never inherit OpenVINO/ONNX/Paddle threads
            ctx = multiprocessing.get_context("spawn")
            self._pool = ProcessPoolExecutor(
                max_workers=self._render_workers,
                mp_context=ctx,
            )
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def get_page_count(self, pdf_path: Path) -> int:
        try:
            import pymupdf
        except ImportError as exc:  # pragma: no cover - packaging failure
            raise RuntimeError("PyMuPDF is required to render PDF files.") from exc
        try:
            document = pymupdf.open(pdf_path)
        except Exception as exc:
            raise DocumentValidationError("The uploaded file is not a readable PDF.") from exc
        try:
            if document.needs_pass:
                raise DocumentValidationError("Password-protected PDFs are not supported.")
            return int(document.page_count)
        finally:
            document.close()

    def _render_chunk(
        self,
        pdf_path: Path,
        indices: list[int],
        *,
        zoom: float,
        include_png_bytes: bool,
    ) -> list[RenderedPage]:
        import pymupdf
        from PIL import Image

        matrix = pymupdf.Matrix(zoom, zoom)
        document = pymupdf.open(pdf_path)
        pages: list[RenderedPage] = []
        try:
            for page_index in indices:
                page = document.load_page(page_index)
                expected_width = max(1, round(page.rect.width * zoom))
                expected_height = max(1, round(page.rect.height * zoom))
                expected_pixels = expected_width * expected_height
                if expected_pixels > self._max_render_pixels:
                    raise DocumentValidationError(
                        f"Page {page_index + 1} would render to {expected_pixels} pixels; "
                        f"maximum is {self._max_render_pixels}."
                    )
                pixmap = page.get_pixmap(matrix=matrix, alpha=False)
                pil_img = Image.frombytes(
                    "RGB", (pixmap.width, pixmap.height), pixmap.samples
                )
                png_data = (
                    pixmap.pil_tobytes(format="PNG", compress_level=1)
                    if include_png_bytes
                    else b""
                )
                pages.append(
                    RenderedPage(
                        page_index=page_index,
                        page_number=page_index + 1,
                        width=pixmap.width,
                        height=pixmap.height,
                        image_bytes=png_data,
                        pil_image=pil_img,
                    )
                )
            return pages
        finally:
            document.close()

    def render(
        self,
        pdf_path: Path,
        *,
        include_png_bytes: bool = True,
        dpi_override: int | None = None,
        page_numbers: list[int] | None = None,
    ) -> list[RenderedPage]:
        try:
            import pymupdf
            from PIL import Image
        except ImportError as exc:  # pragma: no cover - packaging failure
            raise RuntimeError("PyMuPDF is required to render PDF files.") from exc

        try:
            document = pymupdf.open(pdf_path)
        except Exception as exc:
            raise DocumentValidationError("The uploaded file is not a readable PDF.") from exc

        try:
            if document.needs_pass:
                raise DocumentValidationError("Password-protected PDFs are not supported.")
            if document.page_count == 0:
                raise DocumentValidationError("The PDF contains no pages.")
            if document.page_count > self._max_pages:
                raise DocumentValidationError(
                    f"PDF has {document.page_count} pages; maximum is {self._max_pages}."
                )
            page_count = int(document.page_count)
        finally:
            document.close()

        effective_dpi = dpi_override if dpi_override is not None else self._dpi
        zoom = effective_dpi / 72.0
        if page_numbers is None:
            indices = list(range(page_count))
        else:
            indices = [
                pno - 1
                for pno in page_numbers
                if 1 <= pno <= page_count
            ]

        if not indices:
            return []

        workers = min(self._render_workers, len(indices))
        # Use single-process fast path for small page batches (<= 3 pages) or workers == 1
        if workers <= 1 or len(indices) <= 3:
            return self._render_chunk(
                pdf_path,
                indices,
                zoom=zoom,
                include_png_bytes=include_png_bytes,
            )

        # Distribute pages round-robin across persistent worker processes
        buckets: list[list[int]] = [[] for _ in range(workers)]
        for pos, page_index in enumerate(indices):
            buckets[pos % workers].append(page_index)

        pool = self._get_pool()
        tasks = [
            (str(pdf_path), bucket, zoom, self._max_render_pixels, include_png_bytes)
            for bucket in buckets
            if bucket
        ]
        by_index: dict[int, RenderedPage] = {}
        for chunk_out in pool.map(_render_chunk_worker, tasks):
            for page_index, width, height, samples, png_data in chunk_out:
                pil_img = Image.frombytes("RGB", (width, height), samples)
                by_index[page_index] = RenderedPage(
                    page_index=page_index,
                    page_number=page_index + 1,
                    width=width,
                    height=height,
                    image_bytes=png_data,
                    pil_image=pil_img,
                )
        return [by_index[idx] for idx in indices]
