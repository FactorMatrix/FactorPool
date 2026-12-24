"""Unified 3-group config (settings / data / factor) validation and override tests."""
from copy import deepcopy
import unittest

from factorpool.config import (
    DEFAULT_CONFIG,
    effective_config,
    merge_config,
    merge_config_with_sources,
    normalize_config,
)
from factorpool.script import bind_request, parse_source
from factorpool.settings import DEFAULT_SETTINGS, normalize_settings


def make_script(config=None):
    if config is None:
        cfg_line = ""
        run_call = "    Factor.run()"
    else:
        cfg_line = "config = " + repr(config) + "\n\n"
        run_call = "    Factor.run(config)"
    return (
        "from factorpool import PythonIndicator\n\n"
        + cfg_line
        + "class Factor(PythonIndicator):\n"
        "    def __init__(self, period=20):\n"
        "        super().__init__()\n"
        "        self.period = period\n\n"
        "    def update(self, input):\n"
        "        return True\n\n"
        'if __name__ == "__main__":\n'
        + run_call
        + "\n"
    )


class UnifiedSettingsTests(unittest.TestCase):
    def test_defaults_are_complete_snake_case_and_immutable(self):
        supplied = {}
        settings = normalize_settings(supplied)
        self.assertEqual(settings, DEFAULT_SETTINGS)
        self.assertEqual(
            set(settings.keys()),
            {
                "instrument_type", "region", "universe", "frequency",
                "start_date", "end_date", "delay", "decay",
                "neutralization", "truncation", "pasteurization",
                "nan_handling", "test_period",
            },
        )
        self.assertEqual(supplied, {})
        custom_u = normalize_settings({"universe": ["000001.XSHE", "000002.XSHE"]})
        custom_u["universe"].append("600000.XSHG")
        self.assertEqual(DEFAULT_SETTINGS["universe"], "ALL_A")

    def test_supported_controls_including_multifrequency_and_delay_zero(self):
        supplied = {
            "instrument_type": "EQUITY",
            "region": "CHN",
            "universe": ["000001.XSHE", "600000.XSHG"],
            "frequency": "1m",
            "start_date": "2024-01-01",
            "end_date": "2024-06-30",
            "delay": 0,
            "decay": 5,
            "neutralization": "NONE",
            "truncation": 0.08,
            "pasteurization": "OFF",
            "nan_handling": "OFF",
            "test_period": "P6M",
        }
        before = deepcopy(supplied)
        normalized = normalize_settings(supplied)
        self.assertEqual(normalized, supplied)
        self.assertEqual(supplied, before)
        for freq in ("1d", "1m", "5m", "15m", "30m", "60m"):
            self.assertEqual(normalize_settings({"frequency": freq})["frequency"], freq)
        for duration in ("P0Y0M", "P1Y6M", "P30D", "P2W"):
            self.assertEqual(normalize_settings({"test_period": duration})["test_period"], duration)

    def test_legacy_camel_case_and_prohibited_settings_are_rejected(self):
        legacy = [
            ("instrumentType", "EQUITY"),
            ("nanHandling", "OFF"),
            ("testPeriod", "P0Y0M"),
            ("unitHandling", "OFF"),
            ("maxTrade", "OFF"),
            ("maxPosition", "OFF"),
            ("simulationMode", "FULL"),
        ]
        for key, value in legacy:
            with self.subTest(legacy_key=key):
                with self.assertRaisesRegex(ValueError, key):
                    normalize_settings({key: value})

        prohibited = [
            "consolidator_frequency", "rebalance_frequency", "rebalance_time",
            "daily_rebalance_limit", "t_plus_1", "order_matching", "margin",
            "lookback", "selection_handling", "model", "epoch_count",
        ]
        for key in prohibited:
            with self.subTest(prohibited_key=key):
                with self.assertRaisesRegex(ValueError, key):
                    normalize_settings({key: 1})

    def test_invalid_values_never_fallback_to_defaults(self):
        invalid = [
            ("instrument_type", "FUTURE"),
            ("region", "USA"),
            ("universe", "TOP3000"),
            ("universe", []),
            ("universe", ["A", "A"]),
            ("frequency", "1s"),
            ("start_date", "not-a-date"),
            ("end_date", "2010-01-01"),
            ("delay", -1),
            ("delay", True),
            ("delay", 1.5),
            ("decay", -1),
            ("decay", False),
            ("decay", 513),
            ("truncation", True),
            ("truncation", -0.1),
            ("truncation", 1.1),
            ("truncation", float("nan")),
            ("truncation", float("inf")),
            ("neutralization", "SECTOR"),
            ("pasteurization", "MAYBE"),
            ("nan_handling", "ON"),
            ("test_period", "PT1H"),
            ("test_period", "P-1Y"),
        ]
        for key, value in invalid:
            with self.subTest(key=key, value=value):
                with self.assertRaises(ValueError):
                    normalize_settings({key: value})

    def test_legacy_top_level_config_groups_and_data_conflicts_rejected(self):
        for legacy_group in ("type", "base", "analysis", "selection", "combo"):
            with self.subTest(group=legacy_group):
                with self.assertRaisesRegex(ValueError, legacy_group):
                    normalize_config({legacy_group: {}})
        for moved in ("start_date", "end_date", "frequency", "universe"):
            with self.subTest(moved=moved):
                with self.assertRaisesRegex(ValueError, moved):
                    normalize_config({"data": {moved: "1d"}})

    def test_data_fields_mapping_validation(self):
        cfg = normalize_config({
            "data": {
                "fields": {
                    "close": "cn/stock/base/1d/close",
                    "volume": "cn/stock/base/1d/volume",
                    "pe": "cn/stock/financial/1d/pe_ttm",
                }
            }
        })
        self.assertEqual(cfg["user_data"]["fields"]["close"], "cn/stock/base/1d/close")
        self.assertEqual(cfg["data"]["fields"]["pe"], "cn/stock/financial/1d/pe_ttm")
        for bad_fields in (
            {"123bad": "ds/close"},
            {"time": "ds/close"},
            {"close": "no_slash"},
            {"close": "/close"},
            {"close": "ds/"},
        ):
            with self.subTest(bad_fields=bad_fields):
                with self.assertRaises(ValueError):
                    normalize_config({"data": {"fields": bad_fields}})

    def test_override_precedence_falsy_values_and_source_attribution(self):
        workspace = {
            "settings": {
                "frequency": "1d",
                "delay": 2,
                "decay": 5,
                "truncation": 0.1,
                "neutralization": "MARKET",
            },
            "data": {
                "fields": {
                    "close": "cn/stock/base/1d/close",
                    "volume": "cn/stock/base/1d/volume",
                }
            },
            "factor": {"period": 20, "flag": True},
        }
        python_cfg = {
            "settings": {
                "delay": 0,       # falsy override!
                "decay": 0,       # falsy override!
                "truncation": 0,  # falsy override!
                "neutralization": "NONE",
            },
            "data": {
                "fields": {
                    "close": "cn/stock/base/1m/close",
                }
            },
            "factor": {
                "period": 10,
                "flag": False,    # falsy override!
            },
        }
        merged, sources, overridden = merge_config_with_sources(workspace, python_cfg)
        self.assertEqual(merged["settings"]["delay"], 0)
        self.assertEqual(merged["settings"]["decay"], 0)
        self.assertEqual(merged["settings"]["truncation"], 0)
        self.assertEqual(merged["settings"]["frequency"], "1d")
        self.assertEqual(merged["settings"]["region"], "CHN")
        self.assertEqual(merged["data"]["fields"]["close"], "cn/stock/base/1m/close")
        self.assertEqual(merged["data"]["fields"]["volume"], "cn/stock/base/1d/volume")
        self.assertEqual(merged["factor"]["period"], 10)
        self.assertIs(merged["factor"]["flag"], False)

        self.assertEqual(sources["settings"]["delay"], "python")
        self.assertEqual(sources["settings"]["frequency"], "workspace")
        self.assertEqual(sources["settings"]["region"], "default")
        self.assertEqual(sources["data"]["fields"]["close"], "python")
        self.assertEqual(sources["data"]["fields"]["volume"], "workspace")
        self.assertEqual(sources["factor"]["flag"], "python")
        self.assertIn("settings.delay", overridden)
        self.assertIn("settings.decay", overridden)
        self.assertIn("data.fields.close", overridden)
        self.assertIn("factor.flag", overridden)
        self.assertNotIn("settings.frequency", overridden)

    def test_script_parse_and_bind_request_preserve_sources_and_effective_config(self):
        workspace = {
            "settings": {
                "frequency": "1d",
                "start_date": "2024-01-01",
                "end_date": "2024-06-30",
                "delay": 1,
                "decay": 3,
            },
            "data": {"fields": {"close": "cn/stock/base/1d/close"}},
            "factor": {"period": 20},
        }
        source_cfg = {
            "settings": {"decay": 0, "truncation": 0.08},
            "factor": {"period": 5},
        }
        source = make_script(source_cfg)
        parsed = parse_source(source, workspace)
        self.assertEqual(parsed["source_config"], source_cfg)
        self.assertEqual(parsed["settings"]["decay"], 0)
        self.assertEqual(parsed["settings"]["truncation"], 0.08)
        self.assertEqual(parsed["settings"]["start_date"], "2024-01-01")
        self.assertEqual(parsed["factor_params"], {"period": 5})
        self.assertEqual(parsed["config_sources"]["settings"]["decay"], "python")
        self.assertEqual(parsed["config_sources"]["settings"]["start_date"], "workspace")
        self.assertEqual(parsed["config_sources"]["settings"]["region"], "default")
        self.assertEqual(
            set(parsed["effective_config"].keys()),
            {"settings", "data", "factor"},
        )
        # Re-bind succeeds when consistent and fails when tampered
        req = dict(name="test", source_code=source, **parsed)
        self.assertEqual(bind_request(req)["effective_config"], parsed["effective_config"])
        tampered = deepcopy(req)
        tampered["settings"]["decay"] = 9
        with self.assertRaisesRegex(ValueError, "settings"):
            bind_request(tampered)

    def test_empty_or_absent_config_falls_back_to_workspace_and_defaults(self):
        workspace = {"settings": {"frequency": "5m", "delay": 2}}
        for src in (make_script({}), make_script(None)):
            parsed = parse_source(src, workspace)
            self.assertEqual(parsed["source_config"], {})
            self.assertEqual(parsed["settings"]["frequency"], "5m")
            self.assertEqual(parsed["settings"]["delay"], 2)
            self.assertEqual(parsed["overridden_fields"], [])


if __name__ == "__main__":
    unittest.main()
