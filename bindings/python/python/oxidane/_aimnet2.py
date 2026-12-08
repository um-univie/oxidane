"""Finding the AIMNet2 weights, and downloading the ones that are missing.

The file names, sizes and SHA-256 digests come from the compiled module, so
Python and Rust agree on what the published files are. Only the standard
library is used.
"""

import contextlib
import hashlib
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

# Bytes read per chunk while downloading.
_CHUNK = 1 << 20
# Seconds a stalled connection is given before the download fails.
_TIMEOUT = 60


def weights_dir():
    """``$OXIDANE_AIMNET2_DIR``, or ``~/.cache/oxidane/aimnet2``."""
    configured = os.environ.get("OXIDANE_AIMNET2_DIR")
    if configured:
        return Path(configured)
    return Path.home() / ".cache" / "oxidane" / "aimnet2"


def base_url():
    """``$OXIDANE_AIMNET2_URL``, or the oxidane release the weights are published in."""
    from ._oxidane import Aimnet2

    return os.environ.get("OXIDANE_AIMNET2_URL") or Aimnet2.weights_url()


def weight_paths(name, download=True):
    """The paths of a model's weights and of the D3 tables, as strings.

    Missing files are downloaded when ``download`` is true and raise
    ``FileNotFoundError`` otherwise.
    """
    from ._oxidane import Aimnet2

    directory = weights_dir()
    paths = []
    for file, sha256, size in Aimnet2.weight_files(name):
        path = directory / file
        if not path.is_file():
            if not download:
                raise FileNotFoundError(
                    f"{path} is missing; Aimnet2({name!r}) fetches it from "
                    f"{base_url()} unless download=False"
                )
            _download(file, sha256, size, directory)
        paths.append(str(path))
    return tuple(paths)


def _download(file, sha256, size, directory):
    """Fetches one file beside its target, checks it, and renames it into place."""
    url = f"{base_url().rstrip('/')}/{file}"
    directory.mkdir(parents=True, exist_ok=True)
    handle, partial = tempfile.mkstemp(prefix=f"{file}.partial-", dir=directory)
    try:
        digest = hashlib.sha256()
        received = 0
        with os.fdopen(handle, "wb") as out:
            try:
                with urllib.request.urlopen(url, timeout=_TIMEOUT) as response:
                    while True:
                        chunk = response.read(_CHUNK)
                        if not chunk:
                            break
                        out.write(chunk)
                        digest.update(chunk)
                        received += len(chunk)
            except (urllib.error.URLError, OSError) as error:
                raise OSError(f"could not download {url}: {error}") from error
        if received != size or digest.hexdigest() != sha256:
            raise OSError(
                f"{url} gave {received} bytes with SHA-256 {digest.hexdigest()}, "
                f"but the published file has {size} bytes and SHA-256 {sha256}"
            )
        os.replace(partial, directory / file)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.remove(partial)
        raise
