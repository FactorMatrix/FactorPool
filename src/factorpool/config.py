"""Unified 3-group research configuration: settings, data, factor.

Precedence (field-by-field):
    Python script config > Frontend Workspace Settings > System Defaults.
Falsy values (0, False, "", [], {}) always override lower-priority defaults.
"""
from copy import deepcopy
from datetime import date, timedelta
import calendar
import math
import re

from .reporting_options import monetary_options, trace_dates
from .settings import DEFAULT_SETTINGS, normalize_settings


_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")
_RESERVED_FIELD_ALIASES = frozenset((
    "time", "end_time", "period", "symbol", "symbols", "is_ready", "value",
))
_ALLOWED_PROVIDERS = frozenset(("catalog", "fqdb", "parquet", "market_matrix", "fixture"))
_ALLOWED_DATA_KEYS = frozenset(("fields", "provider", "snapshot_id", "data_root", "datasets"))
_LEGACY_TOP_LEVEL_KEYS = frozenset(("type", "base", "analysis", "selection", "combo"))


def default_analysis_config(start_date, end_date):
    """Internal evaluation defaults; preserved unchanged from prior evaluation contract."""
    analysis = dict(
        entry="signal_close",
        exit="next_close",
        groups=3,
        group_weight="equal",
        min_ic_pairs=3,
        icir_ddof=1,
        annualize_icir=False,
        horizons=[1],
        annual_days=252,
        decay_steps=10,
        book_size=1,
        pnl_unit="BOOK",
        trace_dates=[],
    )
    monetary_options(analysis)
    analysis["trace_dates"] = trace_dates(analysis, start_date, end_date)
    return analysis


def test_period_start(end, period):
    """Inclusive first validation date; zero duration leaves the full period."""
    last = date.fromisoformat(end)
    if not isinstance(period, str):
        raise ValueError("test_period must be an ISO calendar duration")
    try:
        if re.fullmatch(r"P\d+W", period):
            days = int(period[1:-1]) * 7
            return (last - timedelta(days=days - 1)).isoformat() if days else None
        match = re.fullmatch(r"P(?:(\d+)Y)?(?:(\d+)M)?(?:(\d+)D)?", period)
        if match is None or all(part is None for part in match.groups()):
            raise ValueError("test_period must be an ISO calendar duration")
        years, months, days = (int(part or 0) for part in match.groups())
        if not (years or months or days):
            return None
        total = last.year * 12 + last.month - 1 - years * 12 - months
        year, month = divmod(total, 12)
        month += 1
        if not 1 <= year <= 9999:
            raise ValueError("test_period exceeds the supported calendar")
        boundary = date(year, month, min(last.day, calendar.monthrange(year, month)[1]))
        return (boundary - timedelta(days=days - 1)).isoformat()
    except OverflowError:
        raise ValueError("test_period exceeds the supported calendar") from None


def _object(value, label):
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be an object with string keys")
    return value


def _keys(value, allowed, label):
    unknown = set(value) - set(allowed)
    if unknown:
        first = sorted(unknown)[0]
        if label == "config" and first in _LEGACY_TOP_LEVEL_KEYS:
            raise ValueError(
                f"Legacy config.{first} is no longer supported; use unified config with settings, data, factor"
            )
        raise ValueError(f"Unsupported {label} option: {first}")


def _json(value):
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if isinstance(value, list):
        for item in value:
            _json(item)
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for item in value.values():
            _json(item)
        return
    raise ValueError("Configuration must contain finite JSON values only")


DEFAULT_CONFIG = {
    "settings": deepcopy(DEFAULT_SETTINGS),
    "data": {"fields": {}},
    "factor": {},
}


def merge_config_with_sources(workspace_config, source_config):
    """Merge default -> workspace -> source field-by-field and track per-field sources.

    Returns (merged_config, config_sources, overridden_fields).
    """
    workspace = deepcopy(_object(workspace_config, "workspace_config"))
    source = deepcopy(_object(source_config, "config"))
    _json(workspace)
    _json(source)

    merged = deepcopy(DEFAULT_CONFIG)
    sources = {
        "settings": {key: "default" for key in DEFAULT_SETTINGS},
        "data": {},
        "factor": {},
    }
    overridden = []

    def overlay(target, src_map, supplied, origin, prefix=""):
        for key, value in supplied.items():
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                child_src = src_map.setdefault(key, {})
                if not isinstance(child_src, dict):
                    child_src = {}
                    src_map[key] = child_src
                overlay(target[key], child_src, value, origin, path)
            else:
                target[key] = deepcopy(value)
                src_map[key] = origin
                if origin == "python":
                    overridden.append(path)

    overlay(merged, sources, workspace, "workspace")
    overlay(merged, sources, source, "python")
    return merged, sources, sorted(set(overridden))


def merge_config(workspace_config, source_config):
    """Source keys override workspace values recursively, including false/zero/empty."""
    merged, _, _ = merge_config_with_sources(workspace_config, source_config)
    return merged


def _normalize_data_fields(fields):
    fields = _object(fields, "config.data.fields")
    normalized = {}
    for alias, ref in fields.items():
        if not _IDENTIFIER_RE.fullmatch(alias):
            raise ValueError(f"config.data.fields alias '{alias}' must be a valid Python identifier")
        if alias in _RESERVED_FIELD_ALIASES:
            raise ValueError(f"config.data.fields alias '{alias}' is reserved on input objects")
        if type(ref) is not str or not ref.strip() or "/" not in ref:
            raise ValueError(
                f"config.data.fields['{alias}'] must be a 'dataset_id/field_name' reference"
            )
        dataset_id, field_name = ref.rsplit("/", 1)
        if not dataset_id.strip() or not field_name.strip():
            raise ValueError(
                f"config.data.fields['{alias}'] must specify both dataset_id and field_name"
            )
        normalized[alias] = f"{dataset_id.strip()}/{field_name.strip()}"
    return normalized


def _normalize_data(raw_data, settings):
    data = deepcopy(_object(raw_data, "config.data"))
    for moved_key in ("start_date", "end_date", "frequency", "universe"):
        if moved_key in data:
            raise ValueError(
                f"config.data.{moved_key} conflicts with unified config; place {moved_key} in config.settings"
            )
    _keys(data, _ALLOWED_DATA_KEYS, "data")

    fields = _normalize_data_fields(data.get("fields", {}))
    provider = data.get("provider")
    if provider is not None:
        if type(provider) is not str or provider not in _ALLOWED_PROVIDERS:
            raise ValueError(
                f"config.data.provider must be one of {', '.join(sorted(_ALLOWED_PROVIDERS))}"
            )
    else:
        if settings["universe"] == "fixture":
            provider = "fixture"
        elif fields:
            provider = "catalog"
        else:
            provider = "catalog"

    if "snapshot_id" in data and (type(data["snapshot_id"]) is not str or not data["snapshot_id"].strip()):
        raise ValueError("config.data.snapshot_id must be a non-empty string")
    if "data_root" in data and (type(data["data_root"]) is not str or not data["data_root"].strip()):
        raise ValueError("config.data.data_root must be a non-empty string")
    if "datasets" in data and not isinstance(data["datasets"], list):
        raise ValueError("config.data.datasets must be a list of dataset definitions")

    # Clean user-facing data section
    user_data = {"fields": fields}
    for extra in ("provider", "snapshot_id", "data_root", "datasets"):
        if extra in data:
            user_data[extra] = deepcopy(data[extra])

    # Internal execution data descriptor (bridges settings + data cleanly)
    runtime_data = deepcopy(user_data)
    runtime_data.update(
        provider=provider,
        universe=deepcopy(settings["universe"]),
        factor_start=settings["start_date"],
        factor_end=settings["end_date"],
        frequency=settings["frequency"],
        adjustment="raw",
        factor_price="quote_adjusted",
    )
    return user_data, runtime_data


def normalize_config(config):
    """Validate and normalize unified 3-group config: settings, data, factor."""
    config = deepcopy(_object(config, "config"))
    _json(config)
    _keys(config, ("settings", "data", "factor"), "config")

    settings = normalize_settings(config.get("settings", {}))
    test_period_start(settings["end_date"], settings["test_period"])

    user_data, runtime_data = _normalize_data(config.get("data", {}), settings)
    params = deepcopy(_object(config.get("factor", {}), "config.factor"))
    analysis = default_analysis_config(settings["start_date"], settings["end_date"])

    return dict(
        settings=settings,
        data=runtime_data,
        user_data=user_data,
        factor_params=params,
        analysis=analysis,
        source_config=config,
    )


def effective_config(request):
    """Build the clean persisted 3-group effective config."""
    settings = deepcopy(request["settings"])
    user_data = deepcopy(request.get("user_data", {}))
    if not user_data:
        raw = request.get("data", {})
        user_data = {"fields": deepcopy(raw.get("fields", {}))}
        for extra in ("provider", "snapshot_id", "data_root", "datasets"):
            if extra in raw and raw[extra] is not None:
                user_data[extra] = deepcopy(raw[extra])
    elif "snapshot_id" in request.get("data", {}) and "snapshot_id" not in user_data:
        user_data["snapshot_id"] = deepcopy(request["data"]["snapshot_id"])
    return {
        "settings": settings,
        "data": user_data,
        "factor": deepcopy(request["factor_params"]),
    }
