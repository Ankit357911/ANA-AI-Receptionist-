"""Launch entrypoint for ANA AI Receptionist."""

import ctypes
import os
import uvicorn

from src.config import settings


def _disable_windows_quick_edit() -> None:
    """Prevent Windows Console QuickEdit Mode from freezing uvicorn stdout when clicked."""
    if os.name != "nt":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        std_input_handle = -10
        enable_quick_edit = 0x0040
        enable_extended_flags = 0x0080
        handle = kernel32.GetStdHandle(std_input_handle)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            new_mode = (mode.value & ~enable_quick_edit) | enable_extended_flags
            kernel32.SetConsoleMode(handle, new_mode)
    except Exception:
        pass


def main() -> None:
    _disable_windows_quick_edit()
    uvicorn.run(
        "src.server:app",
        host=settings.host,
        port=settings.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
