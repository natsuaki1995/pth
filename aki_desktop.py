"""可选的桌面交付。六份输出共用一个编号，已有文件保持不变。"""

import os
import shutil
from contextlib import ExitStack
from itertools import count
from pathlib import Path

_SUFFIXES = {
    "png": ".png",
    "jpg100": ".jpg",
    "jpg499": "_499kb.jpg",
    "jpg1mb": "_1mb.jpg",
    "jpg2mb": "_2mb.jpg",
    "jpg5mb": "_5mb.jpg",
}


def _windows_desktop() -> Path:
    import ctypes
    from uuid import UUID

    # FOLDERID_Desktop，使用当前用户的已知文件夹，支持 OneDrive 等重定向。
    folder_id = UUID("B4BFCC3A-DB2C-424C-B029-7FE99A87C641").bytes_le
    get_path = ctypes.OleDLL("shell32").SHGetKnownFolderPath
    get_path.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_wchar_p),
    ]
    free = ctypes.WinDLL("ole32").CoTaskMemFree
    free.argtypes = [ctypes.c_void_p]
    free.restype = None
    raw = ctypes.c_wchar_p()
    try:
        get_path(folder_id, 0, None, ctypes.byref(raw))  # OleDLL 检查 HRESULT
        return Path(raw.value)
    finally:
        free(raw)


def desktop_directory() -> Path:
    """获取当前用户已有的桌面目录，不创建或猜测替代路径。"""
    desktop = _windows_desktop() if os.name == "nt" else Path.home() / "Desktop"
    if not desktop.is_dir():
        raise NotADirectoryError(desktop)
    return desktop


def _undo(path: Path, created: os.stat_result) -> None:
    # 同名文件若已被其他程序替换，保留新文件。
    try:
        if os.path.samestat(created, path.lstat()):
            path.unlink()
    except FileNotFoundError:
        pass


def _verify(source: Path, target: Path) -> None:
    with source.open("rb") as src, target.open("rb") as dst:
        while True:
            block = src.read(1024 * 1024)
            if dst.read(1024 * 1024) != block:
                raise OSError(f"桌面文件校验失败：{target}")
            if not block:
                return


def deliver(files: dict[str, str], desktop: Path) -> dict[str, str]:
    """逐份独占创建并校验，重名则整组换号，写入失败则回滚本次交付。"""
    if files.keys() != _SUFFIXES.keys():
        raise ValueError(f"桌面交付需要六份输出：{', '.join(_SUFFIXES)}")
    if not desktop.is_dir():
        raise NotADirectoryError(desktop)

    for number in count(1):
        stem = "aki" if number == 1 else f"aki-{number:02d}"
        targets = {k: desktop / (stem + suffix) for k, suffix in _SUFFIXES.items()}
        if any(os.path.lexists(p) for p in targets.values()):
            continue
        with ExitStack() as rollback:
            for key, target in targets.items():
                source = Path(files[key])
                try:
                    out = target.open("xb")
                except FileExistsError:
                    break  # 预检后发生并发占用，先回滚再试下一组。
                with out:
                    rollback.callback(_undo, target, os.fstat(out.fileno()))
                    with source.open("rb") as src:
                        shutil.copyfileobj(src, out)
                _verify(source, target)
            else:
                rollback.pop_all()
                return {k: str(p) for k, p in targets.items()}
