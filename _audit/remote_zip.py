"""List members of a remote ZIP via HTTP range requests, without downloading the archive.

Usage:
  python remote_zip.py list <url> <out.json>
  python remote_zip.py fetch <url> <name_substring> <out_path>
"""
import json
import struct
import sys
import io
import zipfile

import requests

CHUNK = 1 << 20  # 1 MiB


def content_length(url, session):
    with session.get(url, headers={"Range": "bytes=0-0"}, timeout=30, stream=True) as r:
        r.raise_for_status()
        if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith("bytes 0-0/"):
            raise RuntimeError("Archive server did not confirm a one-byte range")
        return int(r.headers["Content-Range"].split("/")[-1])


def get_range(url, start, end, session):
    with session.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=60, stream=True) as r:
        r.raise_for_status()
        expected = f"bytes {start}-{end}/"
        if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith(expected):
            raise RuntimeError(f"Archive server did not confirm range {start}-{end}")
        data = r.raw.read(end - start + 1)
        if len(data) != end - start + 1:
            raise RuntimeError(f"Incomplete archive range {start}-{end}")
        return data


def read_central_directory(url, session):
    total = content_length(url, session)
    tail_len = min(total, 2 * CHUNK)
    tail = get_range(url, total - tail_len, total - 1, session)
    pos = tail.rfind(b"PK\x05\x06")
    if pos < 0:
        raise RuntimeError("EOCD not found in tail")
    eocd = tail[pos:pos + 22]
    (sig, disk, cd_disk, n_disk, n_total, cd_size, cd_off, comment_len) = struct.unpack("<IHHHHIIH", eocd)
    # For zip64, fields may be 0xFFFFFFFF; read zip64 locator in that case.
    if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        loc_pos = tail.rfind(b"PK\x06\x07")
        if loc_pos < 0:
            raise RuntimeError("ZIP64 locator not found")
        _, z64_disk, z64_off, z64_total = struct.unpack("<IIQI", tail[loc_pos:loc_pos + 20])
        z64 = get_range(url, z64_off, z64_off + 55, session)
        n = struct.unpack("<Q", z64[32:40])[0]
        cd_size, cd_off = struct.unpack("<QQ", z64[40:56])
    cd = get_range(url, cd_off, cd_off + cd_size - 1, session)
    entries = []
    p = 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        (_, _, _, flags, method, mtime, mdate, crc, csize, usize,
         nlen, elen, clen, dstart, iattr, eattr, lho) = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        # parse zip64 extra for sizes/offset
        q = 0
        while q + 4 <= len(extra):
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            if hid == 0x0001:
                vals = extra[q + 4:q + 4 + hlen]
                k = 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                if lho == 0xFFFFFFFF:
                    lho = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
            q += 4 + hlen
        entries.append({"name": name, "method": method, "csize": csize, "usize": usize,
                        "offset": lho, "crc": crc})
        p += 46 + nlen + elen + clen
    return entries, total


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]
    url = sys.argv[2]
    with requests.Session() as s:
        entries, total = read_central_directory(url, s)
        if cmd == "list":
            out = sys.argv[3] if len(sys.argv) > 3 else "zip_listing.json"
            entries.sort(key=lambda e: -e["usize"])
            with open(out, "w", encoding="utf-8") as f:
                json.dump({"total_bytes": total, "entries": entries}, f, indent=1)
            print(f"archive_bytes={total} members={len(entries)} -> {out}")
            for e in entries[:40]:
                print(f"{e['usize']/1e6:10.2f} MB  {e['name']}")
        elif cmd == "fetch":
            pat = sys.argv[3]
            dest = sys.argv[4]
            match = [e for e in entries if pat in e["name"]]
            if not match:
                print("no member matches", pat)
                return
            e = match[0]
            start = e["offset"]
            # local header length
            hdr = get_range(url, start, start + 29, s)
            nlen, elen = struct.unpack("<HH", hdr[26:30])
            data_start = start + 30 + nlen + elen
            blob = get_range(url, data_start, data_start + e["csize"] - 1, s)
            if e["method"] == 0:
                raw = blob
            else:
                raw = zlib_decompress_raw(blob)
            with open(dest, "wb") as f:
                f.write(raw)
            print(f"fetched {e['name']} usize={e['usize']} -> {dest}")


def zlib_decompress_raw(blob):
    import zlib
    return zlib.decompress(blob, -zlib.MAX_WBITS)


if __name__ == "__main__":
    main()
