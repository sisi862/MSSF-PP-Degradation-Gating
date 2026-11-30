"""Explicit artifact paths, including the project's server write constraint."""

import os
import sys
from pathlib import Path


SERVER_ROOT = Path("/data/yangxihao")


def absolute_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("需要绝对路径: {}".format(value))
    return path.resolve()


def is_within(path, parent):
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def artifact_path(value, server=False):
    path = absolute_path(value)
    # Check both explicit server mode and the known server account. Symlinks are
    # resolved before checking, so /data/.../link cannot escape the allowed root.
    on_server = sys.platform == "linux" and (
        Path.home() == Path("/home/yangxihao")
        or os.environ.get("USER") == "yangxihao"
    )
    if (server or on_server) and not is_within(path, SERVER_ROOT):
        raise ValueError("服务器产物必须位于 /data/yangxihao/: {}".format(path))
    return path


def configure_caches(output, server=False):
    """Call before importing libraries; also configures inherited child env."""
    output = artifact_path(output, server)
    for name, suffix in {
        "TMPDIR": "tmp", "TEMP": "tmp", "TMP": "tmp",
        "PYTHONPYCACHEPREFIX": "pycache", "XDG_CACHE_HOME": "xdg",
        "MPLCONFIGDIR": "matplotlib", "NUMBA_CACHE_DIR": "numba",
        "TORCH_HOME": "torch", "TORCH_EXTENSIONS_DIR": "extensions",
        "CUDA_CACHE_PATH": "cuda", "PIP_CACHE_DIR": "pip",
    }.items():
        target = output / "cache" / suffix
        if suffix == "tmp" and sys.platform == "linux" and is_within(output, Path(__file__).resolve().parents[1]):
            # Linux AF_UNIX socket paths are limited to 107 bytes. Deep run
            # names otherwise break multiprocessing resource_sharer silently.
            import hashlib
            token = hashlib.sha256(str(output).encode()).hexdigest()[:12]
            target = Path(__file__).resolve().parents[1] / "cache" / "t" / token
        target.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(target)
    # PYTHONPYCACHEPREFIX alone only affects newly started Python processes.
    # Updating this property covers imports in the current process as well.
    sys.pycache_prefix = os.environ["PYTHONPYCACHEPREFIX"]
    import tempfile
    tempfile.tempdir = os.environ["TMPDIR"]
    os.environ['SPCONV_DEBUG_SAVE_PATH'] = str(output/'cache/spconv-debug.pt')
    return output
