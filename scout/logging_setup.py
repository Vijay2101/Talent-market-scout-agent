"""Logging: console (INFO) and a file logs/scout.log (DEBUG)."""
import logging
import sys
from pathlib import Path

_configured = False


def setup_logging(console_level: int = logging.INFO) -> None:
    global _configured
    if _configured:
        return
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")

    try:
        Path("logs").mkdir(exist_ok=True)
        file_handler = logging.FileHandler("logs/scout.log", mode="a", encoding="utf-8")
    except OSError:  # read-only filesystem (e.g. some hosts): console logging only
        file_handler = logging.NullHandler()
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(console_level)
    console.setFormatter(fmt)

    root = logging.getLogger("scout")
    root.setLevel(logging.DEBUG)
    root.addHandler(file_handler)
    root.addHandler(console)
    root.propagate = False

    # keep third-party chatter in the file only
    for noisy in ("httpx", "httpcore", "urllib3", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _configured = True
