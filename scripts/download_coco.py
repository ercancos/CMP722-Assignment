"""Download and validate only official COCO 2014 train/val image and instance bundles."""

import argparse
import json
import re
import shutil
import stat
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import requests
from tqdm import tqdm

GIB = 1024 ** 3
SOURCES = {
    "train2014": ("https://images.cocodataset.org/zips/train2014.zip", 13_510_573_713),
    "val2014": ("https://images.cocodataset.org/zips/val2014.zip", 6_645_013_297),
    "annotations": ("https://images.cocodataset.org/annotations/annotations_trainval2014.zip", 252_872_794),
}
INSTANCE_MEMBERS = {"annotations/instances_train2014.json", "annotations/instances_val2014.json"}


def _json_write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _fingerprint(path):
    info = path.stat()
    return {"size": info.st_size, "mtime_ns": info.st_mtime_ns}


def validated(path):
    marker = path.with_suffix(path.suffix + ".validated.json")
    try:
        return json.loads(marker.read_text(encoding="utf-8"))["archive"] == _fingerprint(path)
    except (FileNotFoundError, KeyError, ValueError):
        return False


def validate_archive(path):
    """Read every member and check ZIP CRCs before any extraction."""
    if validated(path):
        print(f"Previously CRC-validated, unchanged archive: {path.name}")
        return
    print(f"Checking complete archive CRCs: {path.name}", flush=True)
    with zipfile.ZipFile(path) as archive:
        for member in tqdm(archive.infolist(), desc="CRC validation", unit="file"):
            with archive.open(member) as source:
                while source.read(1024 * 1024):
                    pass
    _json_write(path.with_suffix(path.suffix + ".validated.json"), {"archive": _fingerprint(path), "validation": "all ZIP member CRCs"})


def safe_destination(root, name):
    """Reject absolute paths, Windows drive/UNC names, and traversal on all OSes."""
    normalized = name.replace("\\", "/")
    parsed = PurePosixPath(normalized)
    if parsed.is_absolute() or ".." in parsed.parts or ":" in normalized or "\x00" in normalized:
        raise ValueError(f"Unsafe ZIP member: {name}")
    target = (root / Path(*parsed.parts)).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"ZIP member escapes destination: {name}")
    return target


def selected_members(archive, kind):
    members = []
    for info in archive.infolist():
        safe_destination(Path.cwd(), info.filename)
        if stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError(f"ZIP symlink is not allowed: {info.filename}")
        if info.is_dir():
            continue
        name = info.filename.replace("\\", "/")
        if kind == "annotations":
            if name in INSTANCE_MEMBERS:
                members.append(info)
        elif name.startswith(f"{kind}/") and name.lower().endswith(".jpg"):
            members.append(info)
    if kind == "annotations" and {info.filename for info in members} != INSTANCE_MEMBERS:
        raise ValueError("Official annotation archive does not contain both required instance JSON files")
    if not members:
        raise ValueError(f"No required files in {kind} archive")
    return members


def extract_archive(path, root, kind):
    validate_archive(path)
    root.mkdir(parents=True, exist_ok=True)
    marker = root / f".{kind}_extracted.json"
    with zipfile.ZipFile(path) as archive:
        members = selected_members(archive, kind)
        try:
            saved = json.loads(marker.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            saved = {}
        if saved.get("archive") == _fingerprint(path) and all(
                (root / info.filename).is_file() and (root / info.filename).stat().st_size == info.file_size
                for info in members):
            print(f"Skipping validated extraction: {kind} ({len(members):,} files)")
            return len(members)
        needed = sum(info.file_size for info in members)
        if shutil.disk_usage(root).free < needed + GIB:
            raise OSError(f"Insufficient space for {kind} extraction; need {needed / GIB + 1:.1f} GiB free")
        for info in tqdm(members, desc=f"Extract {kind}", unit="file"):
            destination = safe_destination(root, info.filename)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".extracting")
            with archive.open(info) as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            temporary.replace(destination)
        _json_write(marker, {"archive": _fingerprint(path), "files": len(members),
                             "bytes": needed, "validation": "ZIP CRC during extraction; subsequent size/existence checks"})
        return len(members)


def remote_size(session, url, estimate):
    try:
        response = session.head(url, allow_redirects=True, timeout=(15, 45))
        response.raise_for_status()
        if urlparse(response.url).hostname != "images.cocodataset.org":
            raise RuntimeError(f"Unexpected official-server redirect: {response.url}")
        return int(response.headers.get("Content-Length", estimate))
    except requests.RequestException as error:
        raise RuntimeError(f"Official COCO server is inaccessible: {url}: {error}. No alternative dataset was used.") from error


def download(session, url, destination, expected, retries=5):
    if retries < 1 or expected < 1:
        raise ValueError("retries and expected size must be positive")
    if destination.exists():
        if destination.stat().st_size != expected:
            raise RuntimeError(f"Existing {destination} has unexpected size. Preserve/rename it before retrying; archives are never deleted automatically.")
        validate_archive(destination)
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(retries):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > expected:
            raise RuntimeError(f"Partial download exceeds expected size: {partial}")
        if offset == expected:
            break
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with session.get(url, headers=headers, stream=True, timeout=(15, 60), allow_redirects=True) as response:
                response.raise_for_status()
                if urlparse(response.url).hostname != "images.cocodataset.org":
                    raise RuntimeError(f"Unexpected official-server redirect: {response.url}")
                if offset and response.status_code == 206:
                    content_range = response.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    if not match or int(match[1]) != offset or int(match[3]) != expected:
                        raise RuntimeError(f"Invalid resume Content-Range: {content_range}")
                    mode = "ab"
                else:
                    mode, offset = "wb", 0
                with partial.open(mode) as target, tqdm(total=expected, initial=offset, unit="B", unit_scale=True,
                                                       desc=destination.name) as progress:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            target.write(chunk)
                            progress.update(len(chunk))
                            if target.tell() > expected:
                                raise RuntimeError("Server returned more bytes than expected")
            if partial.stat().st_size != expected:
                raise requests.ConnectionError(f"Incomplete transfer ({partial.stat().st_size}/{expected} bytes)")
            break
        except requests.RequestException as error:
            print(f"Official download attempt {attempt + 1}/{retries} failed: {error}", flush=True)
            if attempt + 1 == retries:
                raise RuntimeError(f"Official COCO download failed; partial data retained at {partial}. No mirror used.") from error
            time.sleep(min(2 ** attempt, 15))
    validate_archive(partial)
    partial.replace(destination)
    partial_marker = partial.with_suffix(partial.suffix + ".validated.json")
    partial_marker.replace(destination.with_suffix(destination.suffix + ".validated.json"))


def download_parallel(url, destination, expected, connections=8, retries=5):
    """Resume independent HTTP byte ranges, then merge and CRC-validate the full ZIP."""
    if retries < 1 or expected < 1 or not 1 <= connections <= 32:
        raise ValueError("retries/expected size must be positive and connections must be between 1 and 32")
    # A .part file with range metadata is an interrupted merge: reuse the complete
    # chunks and rebuild it. A .part file without metadata is a sequential transfer.
    sequential_partial = destination.with_suffix(destination.suffix + ".part")
    metadata_path = destination.with_suffix(destination.suffix + ".ranges.json")
    if destination.exists() or (sequential_partial.exists() and not metadata_path.exists()):
        with requests.Session() as session:
            session.headers["Accept-Encoding"] = "identity"
            return download(session, url, destination, expected, retries)
    chunk_size = (expected + connections - 1) // connections
    ranges = [[start, min(start + chunk_size, expected) - 1] for start in range(0, expected, chunk_size)]
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("url") != url or metadata.get("size") != expected:
            raise RuntimeError("Existing range download metadata differs from the official URL/size")
        ranges = metadata["ranges"]
    else:
        _json_write(metadata_path, {"url": url, "size": expected, "ranges": ranges})
    cursor = 0
    for bounds in ranges:
        if (not isinstance(bounds, list) or len(bounds) != 2 or
                not all(isinstance(value, int) for value in bounds) or
                bounds[0] != cursor or not bounds[0] <= bounds[1] < expected):
            raise RuntimeError("Invalid saved byte-range metadata; expected contiguous ranges")
        cursor = bounds[1] + 1
    if cursor != expected:
        raise RuntimeError("Saved byte ranges do not cover the complete archive")
    paths = [destination.with_suffix(destination.suffix + f".range{index:04d}.part")
             for index in range(len(ranges))]
    already = sum(path.stat().st_size for path in paths if path.exists())
    with tqdm(total=expected, initial=already, desc=destination.name, unit="B", unit_scale=True) as progress:
        def worker(index):
            start, end = ranges[index]
            path = paths[index]
            size = end - start + 1
            with requests.Session() as local:
                local.headers.update({"Accept-Encoding": "identity", "User-Agent": "CMP722-COCO2014-research/1.0"})
                for attempt in range(retries):
                    offset = path.stat().st_size if path.exists() else 0
                    if offset == size:
                        return
                    if offset > size:
                        raise RuntimeError(f"Range partial exceeds expected size: {path}")
                    try:
                        requested_start = start + offset
                        with local.get(url, headers={"Range": f"bytes={requested_start}-{end}"}, stream=True,
                                       timeout=(15, 60)) as response:
                            response.raise_for_status()
                            if urlparse(response.url).hostname != "images.cocodataset.org":
                                raise RuntimeError(f"Unexpected official-server redirect: {response.url}")
                            expected_range = f"bytes {requested_start}-{end}/{expected}"
                            if response.status_code != 206 or response.headers.get("Content-Range") != expected_range:
                                raise RuntimeError("Official server did not honor byte ranges; rerun with --connections 1")
                            with path.open("ab") as target:
                                for chunk in response.iter_content(chunk_size=1024 * 1024):
                                    if chunk:
                                        if target.tell() + len(chunk) > size:
                                            raise RuntimeError("Server exceeded requested byte range")
                                        target.write(chunk)
                                        progress.update(len(chunk))
                        if path.stat().st_size != size:
                            raise requests.ConnectionError("Incomplete range transfer")
                        return
                    except requests.RequestException as error:
                        if attempt + 1 == retries:
                            raise RuntimeError(f"Official range download failed; resumable parts retained: {error}") from error
                        time.sleep(min(2 ** attempt, 15))
        with ThreadPoolExecutor(max_workers=connections) as pool:
            futures = [pool.submit(worker, index) for index in range(len(ranges))]
            for future in as_completed(futures):
                future.result()
    if shutil.disk_usage(destination.parent).free < expected + GIB:
        raise OSError("Not enough space to merge downloaded ranges; range parts are retained")
    with sequential_partial.open("wb") as merged:
        for path in tqdm(paths, desc="Merge validated-size ranges", unit="range"):
            with path.open("rb") as source:
                shutil.copyfileobj(source, merged, length=1024 * 1024)
    validate_archive(sequential_partial)
    sequential_partial.replace(destination)
    sequential_partial.with_suffix(sequential_partial.suffix + ".validated.json").replace(
        destination.with_suffix(destination.suffix + ".validated.json"))
    for path in paths:
        path.unlink()
    metadata_path.unlink()


def estimate_storage(selected, download_dir, raw_root, connections):
    """Conservative additional bytes, including repair of incomplete extractions."""
    download_bytes, extract_bytes, merge_bytes = 0, 0, 0
    for kind, (url, size) in selected.items():
        destination = download_dir / Path(url).name
        partial = destination.with_suffix(destination.suffix + ".part")
        if not destination.exists():
            partial_bytes = partial.stat().st_size if partial.exists() else 0
            range_metadata = destination.with_suffix(destination.suffix + ".ranges.json")
            if connections > 1 and (range_metadata.exists() or not partial.exists()):
                # Range chunks and the merged archive coexist briefly. Counting range
                # progress again is conservative and avoids trusting unvalidated chunks.
                download_bytes += size
                merge_bytes = max(merge_bytes, max(0, size - partial_bytes))
            else:
                download_bytes += max(0, size - partial_bytes)
        extraction_estimate = int(size * (1.1 if kind != "annotations" else 4))
        if destination.is_file() and validated(destination):
            with zipfile.ZipFile(destination) as archive:
                members = selected_members(archive, kind)
                marker_path = raw_root / f".{kind}_extracted.json"
                try:
                    marker = json.loads(marker_path.read_text(encoding="utf-8"))
                except (FileNotFoundError, ValueError):
                    marker = {}
                complete = marker.get("archive") == _fingerprint(destination) and all(
                    safe_destination(raw_root, member.filename).is_file() and
                    safe_destination(raw_root, member.filename).stat().st_size == member.file_size
                    for member in members)
                extraction_estimate = 0 if complete else sum(member.file_size for member in members)
        extract_bytes += extraction_estimate
    return download_bytes, extract_bytes, merge_bytes


def check_storage(download_dir, raw_root, download_bytes, extract_bytes, merge_bytes):
    reserve = 2 * GIB
    download_free = shutil.disk_usage(download_dir).free
    extract_free = shutil.disk_usage(raw_root).free
    same_volume = download_dir.stat().st_dev == raw_root.stat().st_dev
    if same_volume:
        required = download_bytes + extract_bytes + merge_bytes + reserve
        print(f"Additional required including reserve: {required / GIB:.2f} GiB; "
              f"free: {download_free / GIB:.2f} GiB.", flush=True)
        enough = download_free >= required
    else:
        download_required = download_bytes + merge_bytes + reserve
        extract_required = extract_bytes + reserve
        print(f"Download volume requires {download_required / GIB:.2f} GiB / has {download_free / GIB:.2f} GiB; "
              f"extraction volume requires {extract_required / GIB:.2f} GiB / has {extract_free / GIB:.2f} GiB.", flush=True)
        enough = download_free >= download_required and extract_free >= extract_required
    if not enough:
        raise SystemExit("Insufficient disk space: stopped safely before downloading anything.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-dir", type=Path, default=Path("data/downloads"))
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/coco2014"))
    parser.add_argument("--only", choices=["all", *SOURCES], default="all")
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--connections", type=int, default=1, help="Parallel resumable byte ranges per archive")
    parser.add_argument("--transport", choices=["https", "http"], default="https",
                        help="Use documented official HTTP endpoints explicitly if HTTPS certificate validation fails")
    parser.add_argument("--dry-run", action="store_true", help="Report storage requirements without network or downloads")
    args = parser.parse_args()
    if not 1 <= args.connections <= 32:
        parser.error("--connections must be between 1 and 32")
    if args.retries < 1:
        parser.error("--retries must be positive")
    args.download_dir.mkdir(parents=True, exist_ok=True)
    args.raw_root.mkdir(parents=True, exist_ok=True)
    selected = SOURCES if args.only == "all" else {args.only: SOURCES[args.only]}
    selected = {kind: (url.replace("https://", f"{args.transport}://", 1), size)
                for kind, (url, size) in selected.items()}
    if args.transport == "http":
        print("Using explicitly selected official HTTP transport; TLS is unavailable. ZIP CRC validation remains enabled.", flush=True)
    estimated_download, estimated_extract, merge_reserve = estimate_storage(
        selected, args.download_dir, args.raw_root, args.connections)
    print(f"Official COCO archives: {sum(item[1] for item in selected.values()) / GIB:.2f} GiB total; "
          f"remaining download estimate {estimated_download / GIB:.2f} GiB.", flush=True)
    print(f"Extraction estimate: {estimated_extract / GIB:.2f} GiB; "
          f"range-merge reserve: {merge_reserve / GIB:.2f} GiB.", flush=True)
    print("Archives are retained. Annotation bundle includes other annotation types; only two instance JSON files are extracted.", flush=True)
    check_storage(args.download_dir, args.raw_root, estimated_download, estimated_extract, merge_reserve)
    if args.dry_run:
        return
    session = requests.Session()
    session.headers.update({"User-Agent": "CMP722-COCO2014-research/1.0", "Accept-Encoding": "identity"})
    actual_sizes = {kind: remote_size(session, url, estimate) for kind, (url, estimate) in selected.items()}
    actual_selected = {kind: (selected[kind][0], actual_sizes[kind]) for kind in selected}
    check_storage(args.download_dir, args.raw_root,
                  *estimate_storage(actual_selected, args.download_dir, args.raw_root, args.connections))
    for kind, (url, _) in selected.items():
        destination = args.download_dir / Path(url).name
        print(f"{url}: expected {actual_sizes[kind]:,} bytes", flush=True)
        if args.connections > 1:
            download_parallel(url, destination, actual_sizes[kind], args.connections, args.retries)
        else:
            download(session, url, destination, actual_sizes[kind], args.retries)
        count = extract_archive(destination, args.raw_root, kind)
        print(f"Validated {kind}: {count:,} extracted files", flush=True)


if __name__ == "__main__":
    main()
