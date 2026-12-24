"""Standard Example 1: Daily Factor (1d) using unified 3-group config."""
from factorpool import PythonIndicator

config = {
    "settings": {
        "instrument_type": "EQUITY",
        "region": "CHN",
        "universe": "ALL_A",
        "frequency": "1d",
        "start_date": "2020-01-01",
        "end_date": "2024-12-31",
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
            "close": "cn/stock/base/1d/close",
            "volume": "cn/stock/base/1d/volume",
        }
    },
    "factor": {
        "period": 20,
    },
}


class DailyReversalVolumeFactor(PythonIndicator):
    def __init__(self, period=20):
        super().__init__()
        self.period = period

    def update(self, input):
        avg_vol = self.ts.mean(input.volume, self.period)
        avg_close = self.ts.mean(input.close, self.period)
        self.value = -self.cs.rank_unit(input.close / avg_close - 1.0) - 0.5 * self.cs.rank_unit(input.volume / avg_vol)
        return self.is_ready


if __name__ == "__main__":
    DailyReversalVolumeFactor.run(config)
