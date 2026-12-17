"""Where Trawler keeps its data: the store, the saved pages, the screenshots, the models.

The default is the folder `data` in the current directory. The config (`data_dir`) or the
environment variable TRAWLER_DATA changes it. Read `paths.DATA` when you need it, not at import
time, so that a change by the config takes effect.
"""

from __future__ import annotations

import os
from pathlib import Path

DATA = Path(os.environ.get("TRAWLER_DATA", "data")).resolve()


def set_data(path: str | Path) -> Path:
    global DATA
    DATA = Path(path).resolve()
    return DATA


def data(*parts: str) -> Path:
    return DATA.joinpath(*parts)
