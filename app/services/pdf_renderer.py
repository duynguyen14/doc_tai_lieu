from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.domain.types import RenderedPage
from app.services.exceptions import DocumentValidationError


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
        if workers <= 1:
            return self._render_chunk(
                pdf_path,
                indices,
                zoom=zoom,
                include_png_bytes=include_png_bytes,
            )

        # Distribute pages round-robin so heavy pages balance evenly across workers
        buckets: list[list[int]] = [[] for _ in range(workers)]
        for pos, page_index in enumerate(indices):
            buckets[pos % workers].append(page_index)

        by_index: dict[int, RenderedPage] = {}
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pdf-render") as pool:
            futures = [
                pool.submit(
                    self._render_chunk,
                    pdf_path,
                    bucket,
                    zoom=zoom,
                    include_png_bytes=include_png_bytes,
                )
                for bucket in buckets
                if bucket
            ]
            for future in futures:
                for rendered_page in future.result():
                    by_index[rendered_page.page_index] = rendered_page
        return [by_index[idx] for idx in indices]
