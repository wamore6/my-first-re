"""标的(symbol)工具：识别加密 / 美股，并统一规范符号写法。

Alpaca 的加密标的写作 ``BTC/USD``，股票写作 ``GOOG``。
本模块让用户可以用 ``btc-usd`` / ``BTCUSD`` / ``btc/usd`` 等写法，统一转成 Alpaca 认可的格式。
"""

from __future__ import annotations

# 常见加密计价货币（用于把 BTCUSD 这类无分隔符写法拆成 BTC/USD）
CRYPTO_QUOTES = ("USDT", "USDC", "USD", "BTC", "ETH", "EUR")


class SymbolError(ValueError):
    """非法标的。"""


def normalize_symbol(symbol: str) -> str:
    """把任意写法的标的规范化为 Alpaca 格式（大写；加密加 ``/`` 分隔）。"""
    text = str(symbol or "").strip().upper().replace(" ", "")
    if not text:
        raise SymbolError("symbol 不能为空")
    if "/" in text:
        base, quote = text.split("/", 1)
        if not base or not quote:
            raise SymbolError(f"非法标的：{symbol!r}")
        return f"{base}/{quote}"
    if "-" in text:
        base, quote = text.split("-", 1)
        if base and quote:
            return f"{base}/{quote}"
    if "." in text:  # 常见于部分交易所写法 BTC.USD
        base, quote = text.split(".", 1)
        if base and quote:
            return f"{base}/{quote}"
    for quote in CRYPTO_QUOTES:
        if text.endswith(quote) and len(text) > len(quote):
            return f"{text[: -len(quote)]}/{quote}"
    return text


def is_crypto(symbol: str) -> bool:
    """是否为加密标的（含 ``/`` 即视为加密）。"""
    return "/" in normalize_symbol(symbol)


def asset_class(symbol: str) -> str:
    """返回 ``"crypto"`` 或 ``"stock"``。"""
    return "crypto" if is_crypto(symbol) else "stock"


def display_symbol(symbol: str) -> str:
    """日志展示用（与 normalize_symbol 目前等价，便于后续调整）。"""
    return normalize_symbol(symbol)
