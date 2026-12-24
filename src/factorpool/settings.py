"""Unified snake_case BRAIN-style simulation settings for FactorPool.

All user-facing settings use snake_case and only expose capabilities that are
implemented and verified in the execution engine. Unsupported, legacy camelCase,
or prohibited execution controls are rejected explicitly rather than ignored.
"""
from copy import deepcopy
import math
import re


SUPPORTED_INSTRUMENT_TYPES = ("EQUITY",)
SUPPORTED_REGIONS = ("CHN",)
SUPPORTED_FREQUENCIES = ("1d", "1m", "5m", "15m", "30m", "60m")
SUPPORTED_UNIVERSES = ("ALL_A", "all_a_dynamic", "fixture")
SUPPORTED_NEUTRALIZATIONS = ("MARKET", "NONE")
SUPPORTED_PASTEURIZATIONS = ("ON", "OFF")
SUPPORTED_NAN_HANDLINGS = ("OFF",)

DEFAULT_SETTINGS = {
    "instrument_type": "EQUITY",
    "region": "CHN",
    "universe": "ALL_A",
    "frequency": "1d",
    "start_date": "2016-01-01",
    "end_date": "2026-01-01",
    "delay": 0,
    "decay": 0,
    "neutralization": "MARKET",
    "truncation": 0,
    "pasteurization": "ON",
    "nan_handling": "OFF",
    "test_period": "P0Y0M",
}

SUPPORTED_SETTING_FIELDS = frozenset(DEFAULT_SETTINGS.keys())

_LEGACY_CAMEL_MAP = {
    "instrumentType": "instrument_type",
    "nanHandling": "nan_handling",
    "testPeriod": "test_period",
    "unitHandling": "unit_handling",
    "maxTrade": "max_trade",
    "maxPosition": "max_position",
    "simulationMode": "simulation_mode",
}

_PROHIBITED_EXECUTION_FIELDS = frozenset((
    "consolidator_frequency",
    "consolidator",
    "rebalance_frequency",
    "rebalance_time",
    "daily_rebalance_limit",
    "t_plus_1",
    "t_plus_one",
    "order_matching",
    "margin",
    "lookback",
    "language",
    "visualization",
    "unit_handling",
    "max_trade",
    "max_position",
    "simulation_mode",
))

_UNSUPPORTED_NEUTRALIZATIONS = frozenset((
    "COUNTRY", "SECTOR", "INDUSTRY", "SUBINDUSTRY",
    "STATISTICAL", "RAM", "CROWDING", "FAST", "SLOW", "SLOW_AND_FAST",
))

_SUPER_AND_ML_FIELDS = frozenset((
    "selectionHandling", "selectionLimit", "componentActivation", "universeOverride",
    "selection_handling", "selection_limit", "component_activation", "universe_override",
    "model", "lossFunction", "epochCount", "earlyStop", "trainingPeriod", "randomSeed",
    "loss_function", "epoch_count", "early_stop", "training_period", "random_seed",
))

_DATE_DURATION = re.compile(r"P(?:(\d+)Y)?(?:(\d+)M)?(?:(\d+)D)?\Z")
_WEEK_DURATION = re.compile(r"P\d+W\Z")


def _finite_json(value):
    if value is None or type(value) in (str, int, bool):
        return
    if type(value) is float and math.isfinite(value):
        return
    if isinstance(value, list):
        for item in value:
            _finite_json(item)
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for item in value.values():
            _finite_json(item)
        return
    raise ValueError("settings must contain finite JSON values only")


def _choice(settings, key, allowed):
    value = settings[key]
    if type(value) is not str or value not in allowed:
        raise ValueError(f"settings.{key} must be one of {', '.join(allowed)}")
    return value


def _validate_iso_date(value, key):
    from datetime import date
    if type(value) is not str or not value.strip():
        raise ValueError(f"settings.{key} must be an ISO date string (YYYY-MM-DD)")
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        raise ValueError(f"settings.{key} must be an ISO date string (YYYY-MM-DD)") from None


def normalize_settings(supplied, data=None):
    """Validate and normalize unified snake_case settings without mutating inputs."""
    if not isinstance(supplied, dict) or any(not isinstance(key, str) for key in supplied):
        raise ValueError("settings must be an object with string keys")
    if data is not None and not isinstance(data, dict):
        raise ValueError("data must be an object")
    _finite_json(supplied)

    for key in sorted(supplied):
        if key in _LEGACY_CAMEL_MAP:
            raise ValueError(
                f"Legacy camelCase settings.{key} is unsupported; use snake_case settings.{_LEGACY_CAMEL_MAP[key]}"
            )
        if key in _PROHIBITED_EXECUTION_FIELDS:
            raise ValueError(
                f"settings.{key} is not a supported global setting in FactorPool"
            )
        if key in _SUPER_AND_ML_FIELDS:
            raise ValueError(
                f"settings.{key} belongs to an unsupported simulation mode"
            )
        if key not in SUPPORTED_SETTING_FIELDS:
            raise ValueError(f"Unsupported settings option: {key}")

    result = deepcopy(DEFAULT_SETTINGS)
    result.update(deepcopy(supplied))

    _choice(result, "instrument_type", SUPPORTED_INSTRUMENT_TYPES)
    _choice(result, "region", SUPPORTED_REGIONS)
    _choice(result, "frequency", SUPPORTED_FREQUENCIES)

    universe = result["universe"]
    if isinstance(universe, list):
        if (
            not universe
            or any(type(symbol) is not str or not symbol.strip() for symbol in universe)
            or len(set(universe)) != len(universe)
        ):
            raise ValueError("settings.universe symbol list must contain unique non-empty strings")
    elif type(universe) is not str or universe not in SUPPORTED_UNIVERSES:
        raise ValueError(
            f"settings.universe must be one of {', '.join(SUPPORTED_UNIVERSES)} or a non-empty list of unique symbols"
        )

    result["start_date"] = _validate_iso_date(result["start_date"], "start_date")
    result["end_date"] = _validate_iso_date(result["end_date"], "end_date")
    if result["end_date"] < result["start_date"]:
        raise ValueError("settings.end_date precedes settings.start_date")

    delay = result["delay"]
    if type(delay) is not int or not 0 <= delay <= 512:
        raise ValueError("settings.delay must be a non-negative integer in 0..512")

    decay = result["decay"]
    if type(decay) is not int or not 0 <= decay <= 512:
        raise ValueError("settings.decay must be a non-negative integer in 0..512")

    cap = result["truncation"]
    if type(cap) not in (int, float) or not 0 <= cap <= 1 or not math.isfinite(cap):
        raise ValueError("settings.truncation must be a finite number in 0..1")

    neutralization = result["neutralization"]
    if type(neutralization) is not str:
        raise ValueError(f"settings.neutralization must be one of {', '.join(SUPPORTED_NEUTRALIZATIONS)}")
    if neutralization in _UNSUPPORTED_NEUTRALIZATIONS:
        raise ValueError(
            f"settings.neutralization={neutralization} is unavailable; supported values: {', '.join(SUPPORTED_NEUTRALIZATIONS)}"
        )
    if neutralization not in SUPPORTED_NEUTRALIZATIONS:
        raise ValueError(f"settings.neutralization must be one of {', '.join(SUPPORTED_NEUTRALIZATIONS)}")

    _choice(result, "pasteurization", SUPPORTED_PASTEURIZATIONS)

    nan_handling = result["nan_handling"]
    if nan_handling == "ON":
        raise ValueError(
            "settings.nan_handling=ON requires verified operator-level NaN semantics; only OFF is currently supported"
        )
    _choice(result, "nan_handling", SUPPORTED_NAN_HANDLINGS)

    period = result["test_period"]
    duration = _DATE_DURATION.fullmatch(period) if type(period) is str else None
    if not (
        (duration and any(part is not None for part in duration.groups()))
        or (type(period) is str and _WEEK_DURATION.fullmatch(period))
    ):
        raise ValueError(
            "settings.test_period must be an ISO daily duration such as P0Y0M, P1Y6M, P30D or P2W"
        )

    return result
