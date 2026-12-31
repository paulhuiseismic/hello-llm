"""The tools offered to the model: definitions, argument checks, approval rules and dispatch.

Whether the user must approve is decided here from the tool and the real state of its target.
No argument can influence it.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from hello_llm.filemate import workspace
from hello_llm.filemate.workspace import WorkspaceError

DELETE = "delete"
OVERWRITE = "overwrite"

_PATH = "相对于 workspace 的路径，例如 notes/todo.md"
_FOLDER = "相对于 workspace 的文件夹路径，根目录用 ."


def _tool(name: str, description: str, **parameters: str) -> dict:
    # Every parameter is a required string, as strict mode demands.
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {key: {"type": "string", "description": text} for key, text in parameters.items()},
            "required": list(parameters),
            "additionalProperties": False,
        },
    }


TOOLS = [
    _tool("list_files", "列出一个文件夹下一层的所有文件和文件夹。", path=_FOLDER),
    _tool("read_file", f"读取一个 UTF-8 文本文件的内容，最多 {workspace.MAX_READ_CHARS} 个字符。", path=_PATH),
    _tool(
        "write_file",
        "新建文件，或用给定内容整体覆盖已有文件。缺少的上级文件夹会自动创建。覆盖前程序会询问用户。",
        path=_PATH,
        content="文件的完整内容",
    ),
    _tool("delete_file", "永久删除一个文件，或一个文件夹及其全部内容。程序会先询问用户。", path=_PATH),
    _tool(
        "search_files",
        "在文件夹及其子文件夹中，按关键词搜索文件名、文件夹名和文本文件内容，不区分大小写。",
        keyword="要搜索的关键词",
        path=_FOLDER,
    ),
    _tool("get_file_stats", "查看文件或文件夹的类型、大小、创建时间和修改时间，不读取内容。", path=_PATH),
]
PARAMETERS = {tool["name"]: tool["parameters"]["required"] for tool in TOOLS}


@dataclass(frozen=True)
class Approval:
    """What the user is asked to agree to."""

    action: str  # DELETE or OVERWRITE
    kind: str  # workspace.FILE or workspace.FOLDER
    path: str
    size: int
    files: int = 1
    new_size: int = 0


def parse_arguments(name: str, raw: str) -> dict[str, str]:
    """Check a call against its definition; the service's own checks are not relied on."""
    if name not in PARAMETERS:
        raise WorkspaceError(f"未知工具：{name}。可用的工具：{', '.join(PARAMETERS)}")
    try:
        args = json.loads(raw)
    except ValueError:
        raise WorkspaceError("参数错误：不是有效的 JSON") from None
    if not isinstance(args, dict):
        raise WorkspaceError("参数错误：必须是一个 JSON 对象")
    expected = PARAMETERS[name]
    if missing := [key for key in expected if key not in args]:
        raise WorkspaceError(f"参数错误：缺少 {', '.join(missing)}")
    if unknown := [key for key in args if key not in expected]:
        raise WorkspaceError(f"参数错误：多余的参数 {', '.join(unknown)}")
    for key, value in args.items():
        if not isinstance(value, str):
            raise WorkspaceError(f"参数错误：{key} 必须是字符串")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:  # e.g. "\ud800": valid JSON, but not storable text
            raise WorkspaceError(f"参数错误：{key} 包含无效字符") from None
    return args


def needed_approval(root: Path, name: str, args: dict[str, str]) -> Approval | None:
    """The approval this call needs, or None. Raises if the call cannot work anyway, so the
    user is not asked about it."""
    if name == "delete_file":
        target = workspace.deletable(root, args["path"])
        path = workspace.relative(root, target)
        if target.is_dir():
            files, size = workspace.folder_size(target)
            return Approval(DELETE, workspace.FOLDER, path, size, files=files)
        return Approval(DELETE, workspace.FILE, path, target.stat().st_size)
    if name == "write_file":
        target = workspace.resolve(root, args["path"])
        if target.is_dir():
            raise WorkspaceError("是文件夹，不能写入")
        if target.exists():
            return Approval(
                OVERWRITE, workspace.FILE, workspace.relative(root, target), target.stat().st_size,
                new_size=len(args["content"].encode("utf-8")),
            )
    return None


def execute(root: Path, name: str, args: dict[str, str], *, approved: bool) -> dict:
    if name == "list_files":
        return workspace.list_files(root, args["path"])
    if name == "read_file":
        return workspace.read_file(root, args["path"])
    if name == "search_files":
        return workspace.search_files(root, args["keyword"], args["path"])
    if name == "get_file_stats":
        return workspace.get_file_stats(root, args["path"])
    if name == "write_file":
        return workspace.write_file(root, args["path"], args["content"], overwrite=approved)
    if name == "delete_file":
        if not approved:
            raise WorkspaceError("没有得到用户同意")
        return workspace.delete_file(root, args["path"])
    raise WorkspaceError(f"未知工具：{name}")


def error_text(e: WorkspaceError | OSError) -> str:
    return workspace.reason(e) if isinstance(e, OSError) else str(e)
