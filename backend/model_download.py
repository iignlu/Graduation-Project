"""Fetch the model checkpoint and prove it is the right file before it is used."""

import hashlib
import os

import requests

FILE_ID = "1h-DvV6gZIrxFMMnMM_UNLkBV00K5sBE-"
# confirm=t skips the HTML "can't scan for viruses" page Drive serves for large files.
DEFAULT_URL = (
    "https://drive.usercontent.google.com/download"
    f"?id={FILE_ID}&export=download&confirm=t"
)
DEFAULT_SHA256 = "3cb1f53cde99912d46b3b5b28fc8fec147fcab0009e03e4707dddcf6995283ba"


class CheckpointError(RuntimeError):
    """The checkpoint could not be downloaded or failed verification."""


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_checkpoint(path, url=DEFAULT_URL, sha256=DEFAULT_SHA256):
    """Return `path`, downloading it if missing. An existing file is never overwritten."""
    if os.path.exists(path):
        actual = sha256_of(path)
        if actual != sha256:
            raise CheckpointError(
                f"{path} is not the expected checkpoint.\n"
                f"  size: {os.path.getsize(path)} bytes\n"
                f"  sha256: {actual}\n  expected: {sha256}\n"
                "Delete it to download a fresh copy, or set MODEL_SHA256 if you "
                "are using a different checkpoint on purpose."
            )
        return path

    print(f"Downloading model checkpoint (~196 MB) to {path} ...", flush=True)
    part = f"{path}.{os.getpid()}.part"
    try:
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            if "text/html" in response.headers.get("Content-Type", ""):
                raise CheckpointError(
                    f"{url} returned a web page instead of the checkpoint. "
                    "The link may have expired or hit its download quota."
                )
            with open(part, "wb") as f:
                for chunk in response.iter_content(1 << 20):
                    f.write(chunk)
        actual = sha256_of(part)
        if actual != sha256:
            raise CheckpointError(
                f"Downloaded file failed verification ({os.path.getsize(part)} bytes, "
                f"sha256 {actual}, expected {sha256})."
            )
        os.replace(part, path)
    except requests.RequestException as exc:
        raise CheckpointError(
            f"Could not download the checkpoint: {exc}\n"
            f"Download it manually and save it as {path}."
        ) from exc
    finally:
        if os.path.exists(part):
            os.remove(part)
    print("Model checkpoint downloaded and verified.", flush=True)
    return path
