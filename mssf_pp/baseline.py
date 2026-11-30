"""Export the actual baseline, without guessing versions or loading a checkpoint."""

import hashlib
import json
import os
import platform
import stat
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from .paths import absolute_path, artifact_path, configure_caches, is_within


SOURCE_SUFFIXES = {
    ".py", ".pyi", ".pyx", ".pxd", ".cpp", ".cc", ".c", ".cu",
    ".cuh", ".h", ".hpp", ".sh", ".toml", ".ini", ".cfg", ".yaml",
    ".yml", ".json", ".txt", ".md", ".rst", ".in",
}
EXCLUDED_DIRS = {
    ".git", ".venv", "__pycache__", "node_modules", "work_dirs", "wandb",
    "data", "outputs", "runs", "build", "dist", ".mypy_cache", ".pytest_cache",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command, cwd, required=True):
    result = subprocess.run(command, cwd=str(cwd), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, check=False)
    if required and result.returncode:
        raise RuntimeError("{} 失败: {}".format(command[0], result.stderr.decode("utf-8", "replace")))
    return result


def source_files(source):
    """Select code, build metadata and attribution; never follow symlinks."""
    for directory, dirs, names in os.walk(str(source), followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDED_DIRS
                         and not d.endswith(".egg-info")
                         and not (Path(directory) / d).is_symlink())
        for name in sorted(names):
            path = Path(directory) / name
            if path.is_symlink() or not path.is_file():
                continue
            if path.suffix.lower() in SOURCE_SUFFIXES or name.upper().startswith(
                ("LICENSE", "NOTICE", "COPYING", "CITATION", "MANIFEST")
            ):
                yield path


def write_entry(archive, entries, name, content):
    archive.writestr(name, content)
    entries[name] = {"sha256": hashlib.sha256(content).hexdigest(), "size": len(content)}


def export_baseline(source, config, checkpoint, out_dir, server=False, include_checkpoint=False):
    source, config, checkpoint = map(absolute_path, (source, config, checkpoint))
    output = artifact_path(out_dir, server)
    if is_within(output, source):
        raise ValueError("导出目录不能位于原代码仓库内")
    if not (source / "mmdet3d").is_dir():
        raise ValueError("源码根目录中没有 mmdet3d 包")
    for path in (config, checkpoint):
        if not path.is_file():
            raise ValueError("文件不存在: {}".format(path))
    if output.exists():
        raise ValueError("使用尚不存在的导出目录，避免覆盖已有基线: {}".format(output))
    # Verify git before making output directories.
    commit = run(["git", "rev-parse", "HEAD"], source).stdout.decode().strip()
    status_before = run(["git", "status", "--porcelain=v1", "--untracked-files=all"], source).stdout
    output.mkdir(parents=True)
    configure_caches(output, server)
    patch = run(["git", "diff", "--binary", "HEAD"], source).stdout
    (output / "working-tree.patch").write_bytes(patch)
    freeze = run([sys.executable, "-m", "pip", "freeze", "--all"], output, required=False)
    (output / "pip-freeze.txt").write_bytes(freeze.stdout)
    metadata = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_path": str(source), "source_commit": commit,
        "branch": run(["git", "branch", "--show-current"], source).stdout.decode().strip(),
        "git_status": status_before.decode("utf-8", "replace"),
        "patch_sha256": sha256(output / "working-tree.patch"),
        "python": sys.version, "python_executable": sys.executable,
        "platform": platform.platform(),
        "config_path": str(config), "config_sha256": sha256(config),
        "checkpoint_path": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_size": checkpoint.stat().st_size,
        "checkpoint_included": include_checkpoint,
        "pip_freeze_ok": freeze.returncode == 0,
        "warnings": [],
    }
    for executable, args, filename in (
        ("nvidia-smi", [], "nvidia-smi.txt"),
        ("nvcc", ["--version"], "nvcc.txt"),
        ("conda", ["list", "--json"], "conda-packages.json"),
    ):
        import shutil
        command = shutil.which(executable)
        if command:
            result = run([command] + args, output, required=False)
            (output / filename).write_bytes(result.stdout + result.stderr)
    # Use the installed MMEngine to resolve _base_ references, including configs
    # outside the repository. The original config is also preserved verbatim.
    resolve_code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from mmengine.config import Config; "
        "c=Config.fromfile(sys.argv[2]); c.dump(sys.argv[3])"
    )
    resolved = output / "resolved_config.py"
    result = run([sys.executable, "-c", resolve_code, str(source), str(config), str(resolved)],
                 output, required=False)
    (output / "config-resolution.log").write_bytes(result.stdout + result.stderr)
    metadata["config_resolved"] = result.returncode == 0 and resolved.is_file()
    if not metadata["config_resolved"]:
        metadata["warnings"].append("配置展开失败；需在原 MSSF 环境中重新导出，见 config-resolution.log")
    if not metadata["pip_freeze_ok"]:
        metadata["warnings"].append("pip freeze 失败，环境尚未锁定")
    entries = {}
    archive_path = output / "baseline.zip"
    try:
        with zipfile.ZipFile(str(archive_path), "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in source_files(source):
                write_entry(archive, entries, "source/" + path.relative_to(source).as_posix(), path.read_bytes())
            write_entry(archive, entries, "config/original.py", config.read_bytes())
            if metadata["config_resolved"]:
                write_entry(archive, entries, "config/resolved.py", resolved.read_bytes())
            for path in sorted(output.iterdir()):
                if path.is_file() and path != archive_path:
                    write_entry(archive, entries, "provenance/" + path.name, path.read_bytes())
            if include_checkpoint:
                # Stream large weights rather than reading them into RAM.
                archive.write(str(checkpoint), "weights/baseline.pth")
                entries["weights/baseline.pth"] = {
                    "sha256": metadata["checkpoint_sha256"], "size": metadata["checkpoint_size"]}
            status_after = run(["git", "status", "--porcelain=v1", "--untracked-files=all"], source).stdout
            commit_after = run(["git", "rev-parse", "HEAD"], source).stdout.decode().strip()
            if status_before != status_after or commit != commit_after:
                raise RuntimeError("导出期间原仓库状态改变；请停止编辑后重新导出")
            if sha256(config) != metadata["config_sha256"] or sha256(checkpoint) != metadata["checkpoint_sha256"]:
                raise RuntimeError("导出期间配置或权重改变；请重新导出")
            metadata["files"] = entries
            archive.writestr("manifest.json", json.dumps(metadata, ensure_ascii=False, indent=2))
    except BaseException:
        # Keep the failed export for diagnosis; never present it as importable.
        archive_path.rename(output / "baseline.incomplete.zip")
        raise
    (output / "manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"archive": str(archive_path), "source_commit": commit,
            "config_resolved": metadata["config_resolved"], "warnings": metadata["warnings"]}


def verify_archive(path):
    """Validate all members before extraction, including names and symlink flags."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("基线归档包含重复路径")
        for info in archive.infolist():
            name = info.filename
            p = PurePosixPath(name)
            if (not name or "\\" in name or ":" in name or p.is_absolute()
                    or ".." in p.parts or name != p.as_posix()
                    or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError("基线归档包含不安全路径: {}".format(name))
        manifest = json.loads(archive.read("manifest.json"))
        if manifest.get("schema_version") != 1:
            raise ValueError("不支持的基线版本")
        expected = manifest["files"]
        if set(names) != set(expected) | {"manifest.json"}:
            raise ValueError("基线文件清单不完整")
        for name, details in expected.items():
            digest = hashlib.sha256()
            size = 0
            with archive.open(name) as stream:
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    digest.update(block)
                    size += len(block)
            if size != details["size"] or digest.hexdigest() != details["sha256"]:
                raise ValueError("基线文件哈希不符: {}".format(name))
        return manifest


def import_baseline(archive_path, destination, server=False):
    archive_path = absolute_path(archive_path)
    destination = artifact_path(destination, server)
    if destination.exists():
        raise ValueError("目标目录已存在，拒绝覆盖: {}".format(destination))
    manifest = verify_archive(archive_path)
    if not manifest.get("config_resolved") or not manifest.get("pip_freeze_ok"):
        raise ValueError("基线配置或环境导出不完整，请检查导出日志后重新导出")
    destination.mkdir(parents=True)
    with zipfile.ZipFile(str(archive_path)) as archive:
        archive.extractall(str(destination))
    return {"destination": str(destination), "source_commit": manifest["source_commit"],
            "status": "imported_for_audit", "note": "尚未安装依赖或验证模型，不代表迁移已完成"}
