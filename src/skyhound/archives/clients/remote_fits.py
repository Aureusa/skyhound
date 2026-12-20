"""Read parts of a remote FITS file with HTTP range requests.

Some survey products are single huge files (the Euclid MER PSF grid of one tile is a
19200 x 19200 image, 1.5 GB) of which only a small piece is needed. If the server
supports ``Range`` requests (HTTP 206), this reads the HDU headers and an image section
without downloading the rest. Plain HTTP; knows nothing about archives or provenance.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import requests
from astropy.io import fits

BLOCK = 2880
HEADER_CHUNK = BLOCK * 4
BITPIX_DTYPE = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}
RETRY_STATUS = (429, 500, 502, 503, 504)
TRANSIENT_ERRORS = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
)


class RangeNotSupportedError(RuntimeError):
    """The server ignored the Range header (answered 200 with the whole file)."""


@dataclass(frozen=True)
class HDUInfo:
    index: int
    header: fits.Header
    header_offset: int
    data_offset: int
    data_size: int  # bytes, without padding


def _padded(n: int) -> int:
    return ((n + BLOCK - 1) // BLOCK) * BLOCK


def _data_size(header: fits.Header) -> int:
    naxis = int(header.get("NAXIS", 0))
    if naxis == 0:
        return 0
    n = 1
    for i in range(1, naxis + 1):
        n *= int(header[f"NAXIS{i}"])
    bits = abs(int(header["BITPIX"]))
    gcount, pcount = int(header.get("GCOUNT", 1)), int(header.get("PCOUNT", 0))
    return (bits * gcount * (pcount + n)) // 8


class RemoteFITS:
    """Lazy reader for a FITS file at ``url`` (headers and sections, via Range)."""

    def __init__(
        self,
        url: str,
        *,
        session: requests.Session | None = None,
        timeout: float = 120.0,
        attempts: int = 3,
        retry_wait_s: float = 2.0,
    ) -> None:
        self.url = url
        self.session = session or requests.Session()
        self.timeout = timeout
        self.attempts = max(1, attempts)
        self.retry_wait_s = retry_wait_s
        self._hdus: list[HDUInfo] = []
        self.total_size: int | None = None
        self.bytes_read = 0

    def _get(self, start: int, stop: int) -> bytes:
        """Bytes [start, stop) of the file. Dropped connections, timeouts and HTTP 429/5xx
        are retried (``attempts`` in all, waiting ``retry_wait_s`` x 1, 2, 4, ...)."""
        for attempt in range(self.attempts):
            try:
                return self._get_once(start, stop)
            except TRANSIENT_ERRORS:
                if attempt == self.attempts - 1:
                    raise
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else None
                if status not in RETRY_STATUS or attempt == self.attempts - 1:
                    raise
            time.sleep(self.retry_wait_s * 2**attempt)
        raise AssertionError("unreachable")

    def _get_once(self, start: int, stop: int) -> bytes:
        resp = self.session.get(
            self.url,
            headers={"Range": f"bytes={start}-{stop - 1}"},
            timeout=self.timeout,
            stream=True,
        )
        try:
            resp.raise_for_status()
            if resp.status_code != 206:
                raise RangeNotSupportedError(
                    f"{self.url} does not support range requests (HTTP {resp.status_code})."
                )
            content_range = resp.headers.get("Content-Range", "")
            if "/" in content_range and content_range.rsplit("/", 1)[1].isdigit():
                self.total_size = int(content_range.rsplit("/", 1)[1])
            data = resp.content
        finally:
            resp.close()
        self.bytes_read += len(data)
        return data

    def _read_header(self, offset: int) -> tuple[fits.Header, int]:
        """Header starting at ``offset``; returns it and its padded length."""
        raw = b""
        while True:
            chunk = self._get(offset + len(raw), offset + len(raw) + HEADER_CHUNK)
            if not chunk:
                raise ValueError(f"Unexpected end of file while reading a header in {self.url}")
            raw += chunk
            for start in range(0, len(raw), 80):
                if raw[start : start + 8] == b"END     ":
                    length = _padded(start + 80)
                    text = raw[:length].decode("ascii", errors="replace")
                    return fits.Header.fromstring(text), length
            if len(chunk) < HEADER_CHUNK:
                raise ValueError(f"No END card found in a header of {self.url}")

    def hdu(self, index: int) -> HDUInfo:
        """Header and data location of HDU ``index`` (reads earlier headers as needed)."""
        while len(self._hdus) <= index:
            offset = 0
            if self._hdus:
                last = self._hdus[-1]
                offset = last.data_offset + _padded(last.data_size)
                if self.total_size is not None and offset >= self.total_size:
                    raise IndexError(f"{self.url} has only {len(self._hdus)} HDUs")
            header, length = self._read_header(offset)
            self._hdus.append(
                HDUInfo(len(self._hdus), header, offset, offset + length, _data_size(header))
            )
        return self._hdus[index]

    def image_section(self, index: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Pixels [y0:y1, x0:x1] (0-based, numpy order) of 2-D image HDU ``index``."""
        info = self.hdu(index)
        h = info.header
        if int(h.get("NAXIS", 0)) != 2:
            raise ValueError(f"HDU {index} of {self.url} is not a 2-D image")
        nx, ny = int(h["NAXIS1"]), int(h["NAXIS2"])
        if not (0 <= y0 < y1 <= ny and 0 <= x0 < x1 <= nx):
            raise ValueError(f"Section [{y0}:{y1}, {x0}:{x1}] is outside the {ny}x{nx} image")
        dtype = np.dtype(BITPIX_DTYPE[int(h["BITPIX"])])
        row_bytes = nx * dtype.itemsize
        start = info.data_offset + y0 * row_bytes
        raw = self._get(start, start + (y1 - y0) * row_bytes)
        rows = np.frombuffer(raw, dtype=dtype).reshape(y1 - y0, nx)[:, x0:x1]
        data = rows.astype(np.float64)
        bscale, bzero = float(h.get("BSCALE", 1.0)), float(h.get("BZERO", 0.0))
        return data * bscale + bzero if (bscale, bzero) != (1.0, 0.0) else data

    def table(self, index: int) -> Any:
        """A (small) binary-table HDU, read whole, as an astropy FITS_rec."""
        info = self.hdu(index)
        raw = self._get(info.header_offset, info.data_offset + _padded(info.data_size))
        primary = fits.PrimaryHDU().header.tostring().encode("ascii")
        with fits.open(io.BytesIO(primary + raw)) as hdul:
            return hdul[1].data.copy()
