"""Partial Override Example: inherits Frontend Workspace Settings, overrides only decay & period."""
from factorpool import PythonIndicator

config = {
    "settings": {
        "decay": 3,
    },
    "data": {
        "fields": {
            "close": "cn/stock/base/1d/close",
        }
    },
    "factor": {
        "period": 10,
    },
}


class PartialOverrideMomentumFactor(PythonIndicator):
    def __init__(self, period=10):
        super().__init__()
        self.period = period

    def update(self, input):
        prev = self.ts.delay(input.close, self.period)
        ret = input.close / prev - 1.0
        self.value = self.cs.rank_unit(ret)
        return self.is_ready


if __name__ == "__main__":
    PartialOverrideMomentumFactor.run(config)
