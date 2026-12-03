"""GUI 启动入口（源码与 exe 共用）。"""
from __future__ import annotations

import sys
from pathlib import Path

if not getattr(sys, "frozen", False):
    src = Path(__file__).resolve().parent / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))

from plate_rec.gui import main

if __name__ == "__main__":
    main()
