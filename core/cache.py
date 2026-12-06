import time


def round_price(val: float) -> float:
    """動態價格精度工具（支援 BTC 高價幣至 PEPE/DOGE 低價幣）"""
    val = float(val)
    a = abs(val)
    if a == 0:
        return 0.0
    if a >= 1000:
        return round(val, 2)
    if a >= 10:
        return round(val, 3)
    if a >= 1:
        return round(val, 4)
    if a >= 0.01:
        return round(val, 5)
    if a >= 0.0001:
        return round(val, 6)
    return round(val, 8)


class SimpleTTLCache:
    """高效記憶體 TTL 快取（含上限防記憶體洩漏）"""

    def __init__(self, ttl_seconds: int = 20, max_size: int = 256):
        self.ttl = ttl_seconds
        self.max_size = max_size
        self.cache = {}

    def get(self, key: str):
        if key in self.cache:
            val, expire = self.cache[key]
            if time.time() < expire:
                return val
            del self.cache[key]
        return None

    def set(self, key: str, val, custom_ttl: float = None):
        now = time.time()
        if len(self.cache) >= self.max_size:
            expired = [k for k, (_, exp) in self.cache.items() if now >= exp]
            for k in expired:
                del self.cache[k]
            if len(self.cache) >= self.max_size:
                oldest_key = min(self.cache, key=lambda k: self.cache[k][1])
                del self.cache[oldest_key]
        ttl = custom_ttl if custom_ttl is not None else self.ttl
        self.cache[key] = (val, now + ttl)


CACHE = SimpleTTLCache(ttl_seconds=20, max_size=256)
