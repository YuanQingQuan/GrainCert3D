"""Bounded random access to repository HDF5 objects that honor HTTP ranges."""
from __future__ import annotations

from collections import OrderedDict
import io
import os

import requests


class HTTPHDF(io.RawIOBase):
    def __init__(self, url, *, budget, page_size=65_536, cache_pages=64):
        super().__init__()
        self.session = requests.Session()
        self.url = url
        self.budget = budget
        self.transferred = 0
        self.requests = 0
        self.position = 0
        self.page_size = page_size
        self.cache_pages = cache_pages
        self.cache = OrderedDict()
        with self.session.get(url, headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"},
                              stream=True, timeout=30) as response:
            if response.status_code != 206:
                raise OSError("Archived HDF5 file does not support byte ranges")
            part, total = response.headers["Content-Range"].split("/")
            if part != "bytes 0-0":
                raise OSError(f"Unexpected first response range: {part}")
            self.size = int(total)
            self.url = response.url
            self.validator = response.headers.get("ETag")
            response.raw.read(1)
            self.transferred = 1
            self.requests = 1

    def get_range(self, start, stop):
        """Return bytes in [start, stop), rejecting unbounded responses."""
        count = stop - start
        if not (0 <= start < stop <= self.size):
            raise ValueError(f"Invalid range {start}:{stop} / {self.size}")
        if self.transferred + count > self.budget:
            raise OSError(f"Transfer budget of {self.budget} bytes would be exceeded")
        headers = {"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"}
        if self.validator:
            headers["If-Match"] = self.validator
        expected = f"bytes {start}-{stop - 1}/{self.size}"
        with self.session.get(self.url, headers=headers, stream=True, timeout=30) as response:
            if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                raise OSError(f"Object did not return requested range {expected}")
            if self.validator and response.headers.get("ETag") != self.validator:
                raise OSError("Repository object changed during extraction")
            # Count the requested body against the cap even if it is interrupted.
            self.transferred += count
            self.requests += 1
            data = response.raw.read(count)
        if len(data) != count:
            raise OSError(f"Incomplete byte range {expected}")
        return data

    def readinto(self, buffer):
        out = memoryview(buffer).cast("B")
        count = min(len(out), self.size - self.position)
        cursor = 0
        while cursor < count:
            start = self.position - self.position % self.page_size
            if start not in self.cache:
                self.cache[start] = self.get_range(start, min(start + self.page_size, self.size))
                if len(self.cache) > self.cache_pages:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(start)
            page = self.cache[start]
            offset = self.position - start
            step = min(count - cursor, len(page) - offset)
            out[cursor:cursor + step] = page[offset:offset + step]
            cursor += step
            self.position += step
        return max(0, count)

    def seek(self, offset, whence=os.SEEK_SET):
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise ValueError("Cannot seek before the object")
        self.position = base + offset
        return self.position

    def tell(self):
        return self.position

    def readable(self):
        return True

    def seekable(self):
        return True

    def close(self):
        self.session.close()
        super().close()
