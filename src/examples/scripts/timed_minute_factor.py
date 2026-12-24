"""Standard Example 3: Timed Minute Factor (1m base + 5m Consolidator, publish <= 10:30)."""
from datetime import time, timedelta
from factorpool import PythonIndicator, TradeBarConsolidator

config = {
    "settings": {
        "instrument_type": "EQUITY",
        "region": "CHN",
        "universe": "ALL_A",
        "frequency": "1m",
        "start_date": "2024-01-01",
        "end_date": "2024-03-31",
        "delay": 1,
        "decay": 2,
        "neutralization": "MARKET",
        "truncation": 0.08,
        "pasteurization": "ON",
        "nan_handling": "OFF",
        "test_period": "P0Y0M",
    },
    "data": {
        "fields": {
            "open": "cn/stock/base/1m/open",
            "high": "cn/stock/base/1m/high",
            "low": "cn/stock/base/1m/low",
            "close": "cn/stock/base/1m/close",
            "volume": "cn/stock/base/1m/volume",
        }
    },
    "factor": {
        "period": 6,
    },
}


class MorningSessionMinuteFactor(PythonIndicator):
    def __init__(self, period=6):
        super().__init__()
        self.period = period
        self.consolidator = TradeBarConsolidator(timedelta(minutes=5))
        self.register_consolidator(self.consolidator, self.update)

    def update(self, input):
        # Rolling window keeps updating on every 5m bar across the entire trading day
        ma_close = self.ts.mean(input.close, self.period)
        self.value = -self.cs.rank_unit(input.close / ma_close - 1.0)
        if not self.is_ready:
            return False
        # Publish only during morning window <= 10:30; returning False holds prior weights without resetting is_ready
        return input.time.time() <= time(10, 30)


if __name__ == "__main__":
    MorningSessionMinuteFactor.run(config)
