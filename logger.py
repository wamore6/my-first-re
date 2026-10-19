"""统一日志：控制台 + 滚动文件，格式：时间 | 级别 | 模块 | 消息。"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-14s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# 第三方库日志降噪（这些库的 INFO 输出很吵，且可能包含请求细节）
NOISY_LOGGERS = ("urllib3", "httpx", "httpcore", "openai", "alpaca", "websockets", "asyncio")

_configured = False


def setup_logging(
    level: str = "INFO",
    log_file: str | Path | None = "logs/agent.log",
    to_console: bool = True,
) -> logging.Logger:
    """初始化根 logger（幂等：重复调用只更新级别）。"""
    global _configured

    root = logging.getLogger()
    resolved_level = getattr(logging, str(level or "INFO").upper(), logging.INFO)
    root.setLevel(resolved_level)

    if _configured:
        return root

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    if log_file:
        path = Path(log_file)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    if to_console:
        stream = sys.stdout
        # Windows 控制台默认编码可能不是 UTF-8，中文会乱码，这里尽量修正
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass
        console_handler = logging.StreamHandler(stream)
        console_handler.setFormatter(formatter)
        root.addHandler(console_handler)

    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    _configured = True
    return root


def get_logger(name: str) -> logging.Logger:
    """获取模块 logger。"""
    return logging.getLogger(name)
