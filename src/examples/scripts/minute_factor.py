"""Standard Example 2: Minute Factor (1m base + 5m TradeBarConsolidator)."""
from datetime import timedelta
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
        "decay": 0,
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
        "period": 12,
    },
}


class MinuteFiveMinReversalFactor(PythonIndicator):
    def __init__(self, period=12):
        super().__init__()
        self.period = period
        self.consolidator = TradeBarConsolidator(timedelta(minutes=5))
        self.register_consolidator(self.consolidator, self.update)

    def update(self, input):
        ma_close = self.ts.mean(input.close, self.period)
        self.value = -self.cs.rank_unit(input.close / ma_close - 1.0)
        return self.is_ready


if __name__ == "__main__":
    MinuteFiveMinReversalFactor.run(config)
