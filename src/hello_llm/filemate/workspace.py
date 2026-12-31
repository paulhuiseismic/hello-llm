"""File operations confined to one directory. Every path from the model goes through `resolve`.

Errors never contain absolute paths: they are sent to the model and written to the log.
"""

import os
import shutil
import tempfile
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

MAX_LIST_ENTRIES = 500
MAX_READ_CHARS = 32000
MAX_SEARCH_RESULTS = 50
MAX_SEARCH_FILE_BYTES = 1024 * 1024
EXCERPT_CHARS = 200

FILE = "file"
FOLDER = "folder"
LINK = "link"

# Windows opens devices for these names, whatever the extension.
RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} | {
    f"{device}{n}" for device in ("COM", "LPT") for n in "123456789¹²³"
}


class WorkspaceError(Exception):
    """The operation was refused or is impossible; the message says why."""


# ---------- paths ----------

def resolve(root: Path, path: str) -> Path:
    """Turn a path from the model into a real path inside `root` (already resolved), or refuse.

    The rules are the same on every platform. Links are refused wherever they point: for a
    link inside the workspace it would be unclear whether the link or its target is meant.
    """
    if not path.strip():
        raise WorkspaceError("路径不能为空，workspace 根目录请用 .")
    if path[0] in "/\\" or ":" in path or "\0" in path:
        raise WorkspaceError("只接受 workspace 内的相对路径")
    parts = [p for p in path.replace("\\", "/").split("/") if p not in ("", ".")]
    for part in parts:
        if part == "..":
            raise WorkspaceError("路径超出允许范围：不能包含 ..")
        # Windows drops trailing dots and spaces, so "a.txt." would silently open "a.txt".
        if part[-1] in ". " or part.split(".")[0].rstrip().upper() in RESERVED_NAMES:
            raise WorkspaceError(f"不允许的名称：{part}")

    target = root
    for part in parts:
        target = target / part
        if is_link(target):
            raise WorkspaceError("路径中包含链接，不允许操作")
    if not target.resolve().is_relative_to(root):
        raise WorkspaceError("路径超出允许范围")
    return target


def is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def relative(root: Path, target: Path) -> str:
    return target.relative_to(root).as_posix()


def kind_of(path: Path) -> str:
    if is_link(path):
        return LINK
    return FOLDER if path.is_dir() else FILE


def walk(top: Path, *, skip_unreadable: bool = False) -> Iterator[tuple[Path, str]]:
    """Everything below `top` as (path, kind), never entering links.

    Not os.walk or Path.rglob: both follow Windows junctions, even with followlinks=False.
    """
    try:
        children = sorted(top.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        if skip_unreadable:
            return
        raise
    for child in children:
        kind = kind_of(child)
        yield child, kind
        if kind == FOLDER:
            yield from walk(child, skip_unreadable=skip_unreadable)


def folder_size(folder: Path) -> tuple[int, int]:
    """(number of files, total bytes) below `folder`."""
    sizes = [path.stat().st_size for path, kind in walk(folder) if kind == FILE]
    return len(sizes), sum(sizes)


def _existing(root: Path, path: str) -> Path:
    target = resolve(root, path)
    if not target.exists():
        raise WorkspaceError("不存在")
    return target


def _folder(root: Path, path: str) -> Path:
    target = _existing(root, path)
    if not target.is_dir():
        raise WorkspaceError("不是文件夹")
    return target


# ---------- operations ----------

def list_files(root: Path, path: str) -> dict:
    entries = []
    for child in _folder(root, path).iterdir():
        kind = kind_of(child)
        entry = {"name": child.name, "type": kind}
        if kind == FILE:
            entry["size"] = child.stat().st_size
        entries.append(entry)
    entries.sort(key=lambda e: (e["type"] != FOLDER, e["name"].lower()))
    return {
        "entries": entries[:MAX_LIST_ENTRIES],
        "total": len(entries),
        "truncated": len(entries) > MAX_LIST_ENTRIES,
    }


def read_file(root: Path, path: str) -> dict:
    target = _existing(root, path)
    if target.is_dir():
        raise WorkspaceError("是文件夹，不是文件")
    try:
        with target.open(encoding="utf-8", newline="") as f:
            text = f.read(MAX_READ_CHARS + 1)
    except UnicodeDecodeError:
        raise WorkspaceError("不是 UTF-8 文本文件") from None
    return {"content": text[:MAX_READ_CHARS], "truncated": len(text) > MAX_READ_CHARS}


def get_file_stats(root: Path, path: str) -> dict:
    target = _existing(root, path)
    info = target.stat()
    result = {
        "type": kind_of(target),
        # Windows has a real creation time; elsewhere the closest value is ctime.
        "created": _local_time(getattr(info, "st_birthtime", info.st_ctime)),
        "modified": _local_time(info.st_mtime),
    }
    if target.is_dir():
        result["files"], result["size"] = folder_size(target)
    else:
        result["size"] = info.st_size
    return result


def search_files(root: Path, keyword: str, path: str) -> dict:
    needle = keyword.strip().lower()
    if not needle:
        raise WorkspaceError("关键词不能为空")
    results = []
    for match in _matches(root, _folder(root, path), needle):
        if len(results) == MAX_SEARCH_RESULTS:
            return {"results": results, "truncated": True}
        results.append(match)
    return {"results": results, "truncated": False}


def _matches(root: Path, top: Path, needle: str) -> Iterator[dict]:
    for target, kind in walk(top, skip_unreadable=True):
        name = relative(root, target)
        if needle in target.name.lower():
            yield {"path": name, "type": kind, "match": "name"}
        if kind != FILE:
            continue
        try:
            if target.stat().st_size > MAX_SEARCH_FILE_BYTES:
                continue
            lines = target.read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError):
            continue  # binary or unreadable: only its name can match
        for number, line in enumerate(lines, start=1):
            found = line.lower().find(needle)
            if found >= 0:
                start = max(found - EXCERPT_CHARS // 2, 0)
                yield {
                    "path": name, "type": kind, "match": "content",
                    "line": number, "text": line[start:start + EXCERPT_CHARS].strip(),
                }


def write_file(root: Path, path: str, content: str, *, overwrite: bool) -> dict:
    """Create a file, or replace one when `overwrite` is set. Without it an existing file is
    never touched, even one that appears between the caller's check and this call."""
    target = resolve(root, path)
    if target.is_dir():
        raise WorkspaceError("是文件夹，不能写入")
    data = content.encode("utf-8")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except FileExistsError:
        raise WorkspaceError("上级路径中有同名文件，无法创建文件夹") from None
    if overwrite:
        _replace(target, data)
    else:
        _create(target, data)
    return {"action": "overwritten" if overwrite else "created", "size": len(data)}


def _create(target: Path, data: bytes) -> None:
    try:
        f = target.open("xb")
    except FileExistsError:
        raise WorkspaceError("文件已存在，没有覆盖") from None
    try:
        with f:
            f.write(data)
    except BaseException:
        target.unlink(missing_ok=True)  # we created it: do not leave half a file
        raise


def _replace(target: Path, data: bytes) -> None:
    # Write next to the target, then swap: a failure leaves the original untouched.
    fd, name = tempfile.mkstemp(dir=target.parent, prefix=".filemate-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        if target.exists():
            shutil.copymode(target, name)
        os.replace(name, target)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def delete_file(root: Path, path: str) -> dict:
    target = deletable(root, path)
    if not target.is_dir():
        target.unlink()
        return {"action": "deleted", "type": FILE}
    try:
        shutil.rmtree(target)  # removes links inside the folder, not what they point to
    except OSError as e:
        raise WorkspaceError(f"{reason(e)}；文件夹可能只删除了一部分") from None
    return {"action": "deleted", "type": FOLDER}


def deletable(root: Path, path: str) -> Path:
    target = _existing(root, path)
    if target == root:
        raise WorkspaceError("不能删除 workspace 根目录")
    return target


def reason(e: OSError) -> str:
    """Why the system refused. Never str(e): it contains the absolute path."""
    if isinstance(e, PermissionError):
        return "没有权限，或文件正被其他程序占用"
    return e.strerror or type(e).__name__


def _local_time(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec="seconds")
