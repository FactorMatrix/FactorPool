"""Publish in-memory test quotes using the four-table field contract."""
import hashlib
import re
import numpy as np

from factorpool.data_client.contract import BOOLEAN_FIELDS, FIELDS, SERVED_FIELDS, json_bytes, market_field
from factorpool.market_adjustment import adjustment_policy, derive_adjustment
from factorpool.market_returns import return_policy

STORAGE_FORMAT = "field-blocks-v1"
_BAR_TABLE = "cn_stock_daily_bar"
_RETURN_TABLE = "cn_stock_daily_return"
_ADJUSTMENT_TABLE = "cn_stock_daily_adj_factor"
_INPUT_TABLE = "cn_stock_factor_input"
_ADJUSTMENT_DTYPES = {
    "__adj_factor__": "<f8",
    "__q__": "<f8",
    "__segment__": "<i8",
    "__adj_known__": "|u1",
}
_BASE_DTYPES = {field: "<f8" for field in FIELDS}
_BASE_DTYPES.update({field: "|u1" for field in BOOLEAN_FIELDS})
_BASE_DTYPES.update(_ADJUSTMENT_DTYPES)
_EXTRA_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}\Z")


def _field_table(field):
    if field == "return":
        return _RETURN_TABLE
    if field in _ADJUSTMENT_DTYPES:
        return _ADJUSTMENT_TABLE
    if field in FIELDS or field in BOOLEAN_FIELDS:
        return _BAR_TABLE
    if isinstance(field, str) and _EXTRA_NAME.fullmatch(field):
        return _INPUT_TABLE
    raise ValueError("Invalid supplied factor-input field name")


def field_catalog(extra_fields=()):
    catalog = {field: dict(table=_field_table(field), dtype=dtype)
               for field, dtype in _BASE_DTYPES.items()}
    for field in extra_fields:
        if field in catalog or _field_table(field) != _INPUT_TABLE:
            raise ValueError("Supplied factor-input field shadows a market field")
        catalog[field] = dict(table=_INPUT_TABLE, dtype="<f8")
    return catalog


def block_digest(start, count, fields):
    return hashlib.sha256(
        json_bytes(dict(start_index=start, row_count=count, fields=fields))
    ).hexdigest()


def field_snapshot(metadata, matrix):
    columns = {field: np.ascontiguousarray(market_field(matrix, field),
               dtype='|u1' if field.startswith('__') else '<f8') for field in SERVED_FIELDS}
    adjusted = derive_adjustment(*(columns[field] for field in
        ('close', 'prev_close', 'volume', 'total_turnover', 'member', 'is_suspended')),
        dates=np.array([int(day.replace('-', '')) for day in metadata['dates']], dtype='<i8'))
    columns.update(__q__=adjusted.q, __segment__=adjusted.segment,
                   __adj_factor__=adjusted.factor, __adj_known__=adjusted.known)
    catalog = field_catalog()
    columns = {field: np.ascontiguousarray(value, dtype=catalog[field]['dtype'])
               for field, value in columns.items()}
    indexed = []
    for block in metadata['blocks']:
        start, count = block['start_index'], block['row_count']
        descriptors = {field: dict(dtype=value.dtype.str,
            sha256=hashlib.sha256(value[start:start+count].tobytes()).hexdigest())
            for field, value in columns.items()}
        indexed.append(dict(start_index=start, row_count=count, fields=descriptors,
                            sha256=block_digest(start, count, descriptors)))
    metadata['manifest'].update(storage_format=STORAGE_FORMAT, field_catalog=catalog,
        field_blocks=indexed, return_policy=return_policy(), adjustment_policy=adjustment_policy())
    metadata.update(field_catalog=catalog, field_blocks=indexed,
        blocks=[{key: block[key] for key in ('start_index', 'row_count', 'sha256')} for block in indexed])
    return columns


def matrix_blocks(source, metadata, initial, stop, columns, *, fields=FIELDS):
    """Stack typed columns only for tests comparing the independent matrix oracle."""
    for start, count, values in source.selected_columns(metadata, initial, stop, columns, fields=fields):
        yield start, count, np.stack([values[field] for field in fields])
