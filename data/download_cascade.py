"""Download the pinned CASCADE release snapshot and install its Ground_truth tree."""

import argparse
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import shutil
import stat
from tempfile import TemporaryDirectory
import time
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile


CASCADE_COMMIT = "5c5ccef3e45e1bf8b9bf0ae62a23a0f5d1550299"
REPOSITORY = "HelmchenLabSoftware/Cascade"
ARCHIVE_URL = f"https://codeload.github.com/{REPOSITORY}/zip/{CASCADE_COMMIT}"
SOURCE_MANIFEST = ".cascade-source.json"
LFS_SIGNATURE = b"version https://git-lfs.github.com/spec/v1"


def fetch(url, path):
    request = Request(url, headers={"User-Agent": "cascade-model-bench/1"})
    for attempt in range(1, 4):
        try:
            with urlopen(request, timeout=60) as response, path.open("wb") as target:
                shutil.copyfileobj(response, target, length=1024 * 1024)
                size = response.headers.get("Content-Length")
                if size is not None and target.tell() != int(size):
                    raise HTTPException("incomplete response")
            return
        except (URLError, TimeoutError, HTTPException) as error:
            if attempt == 3:
                raise RuntimeError(f"download failed after {attempt} attempts: {url}: {error}") from error
            print(f"Download attempt {attempt} failed, retrying: {error}", flush=True)
            time.sleep(2 * attempt)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def restore_lfs(path, relative, pointer):
    """GitHub archives can contain pointers for files stored in Git LFS."""
    attributes = dict(line.split(" ", 1) for line in pointer.decode("ascii").splitlines())
    kind, digest = attributes["oid"].split(":", 1)
    if kind != "sha256":
        raise ValueError(f"unsupported Git LFS hash: {relative}")
    source = quote(f"Ground_truth/{relative}", safe="/")
    fetch(f"https://media.githubusercontent.com/media/{REPOSITORY}/{CASCADE_COMMIT}/{source}", path)
    if path.stat().st_size != int(attributes["size"]) or sha256(path) != digest:
        raise ValueError(f"Git LFS checksum or size mismatch: {relative}")


def extract(archive, target):
    """Extract only Ground_truth, checking member paths and CRCs as files are read."""
    archive_root = f"Cascade-{CASCADE_COMMIT}"
    target = target.resolve()
    files = mats = 0
    datasets = set()
    with ZipFile(archive) as zipped:
        for member in zipped.infolist():
            parts = member.filename.rstrip("/").split("/")
            if parts[:2] != [archive_root, "Ground_truth"] or member.is_dir():
                continue
            relative = parts[2:]
            if not relative or any(not part or part != part.rstrip(" .") or "\\" in part or ":" in part
                                   for part in relative):
                raise ValueError(f"invalid Ground_truth archive member: {member.filename}")
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"unsupported symbolic link: {member.filename}")

            destination = target.joinpath(*relative).resolve()
            if not destination.is_relative_to(target):
                raise ValueError(f"Ground_truth member resolves outside the staging directory: {member.filename}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(member) as source, destination.open("xb") as output:
                beginning = source.read(len(LFS_SIGNATURE))
                output.write(beginning)
                shutil.copyfileobj(source, output)
            if beginning == LFS_SIGNATURE and member.file_size <= 1024:
                restore_lfs(destination, "/".join(relative), destination.read_bytes())
            files += 1
            if destination.suffix.lower() == ".mat" and len(relative) >= 2:
                mats += 1
                datasets.add(relative[0])
    if not mats:
        raise ValueError(f"no dataset .mat files were found in {archive_root}/Ground_truth")
    return files, mats, sorted(datasets)


def download(output):
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "Ground_truth"
    if destination.exists():
        raise FileExistsError(f"{destination} already exists. Use it for preparation or choose another --out.")

    with TemporaryDirectory(prefix=".cascade-", dir=output) as temp:
        stage = Path(temp)
        archive = stage / "cascade.zip"
        print(f"Downloading CASCADE commit {CASCADE_COMMIT}", flush=True)
        fetch(ARCHIVE_URL, archive)
        print("Extracting Ground_truth from the downloaded archive", flush=True)
        extracted = stage / "Ground_truth"
        extracted.mkdir()
        files, mats, datasets = extract(archive, extracted)
        metadata = {
            "source_url": f"https://github.com/{REPOSITORY}",
            "archive_url": ARCHIVE_URL,
            "commit": CASCADE_COMMIT,
            "archive_sha256": sha256(archive),
            "ground_truth_files": files,
            "mat_files": mats,
            "datasets": datasets,
        }
        with (extracted / SOURCE_MANIFEST).open("x", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2)
            file.write("\n")
        extracted.rename(destination)
    print(f"Downloaded {mats} MATLAB files across {len(datasets)} dataset folders to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "raw" / "Cascade-pinned",
                        help="parent directory for the downloaded Ground_truth folder")
    args = parser.parse_args()
    try:
        download(args.out)
    except (OSError, RuntimeError, ValueError, KeyError, BadZipFile) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
