"""Explicit little-endian overview/detail payload for a single named view."""
import json
import struct
import numpy as np

MAGIC = b'BMAPV1\x00\x00'
ROW = np.dtype([('stable_id', '<u8'), ('overview', '<f4', (2,)),
                ('detail', '<f4', (2,)), ('chart', '<i2')], align=False)


def encode(metadata, ids, overview, detail, chart):
    ids = np.asarray(ids)
    overview, detail = np.asarray(overview), np.asarray(detail)
    if overview.shape != (len(ids), 2) or detail.shape != overview.shape:
        raise ValueError('Matching2D overview/detail rows required')
    if ids.dtype.kind not in 'iu' or np.any(ids < 0) or not np.isfinite(overview).all() or not np.isfinite(detail).all():
        raise ValueError('Finite coordinates and nonnegative stable IDs required')
    if not -32768 <= int(chart) < 32768:
        raise ValueError('Named chart outside signed16-bit field')
    header = dict(metadata, schema='basemap-named-view-payload-v1', rows=len(ids),
                  row_bytes=ROW.itemsize, byte_order='little', fields=['stable_id:u64', 'overview:2xf32', 'detail:2xf32', 'chart:i16'],
                  overview_frame='frozen-root', detail_frame='named-map-chart', chart=int(chart))
    encoded = json.dumps(header, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf8')
    rows = np.empty(len(ids), ROW)
    rows['stable_id'], rows['overview'], rows['detail'], rows['chart'] = ids, overview, detail, chart
    return MAGIC+struct.pack('<I', len(encoded))+encoded+rows.tobytes()


def decode(blob):
    if blob[:8] != MAGIC:
        raise ValueError('Unknown payload version')
    length = struct.unpack('<I', blob[8:12])[0]
    header = json.loads(blob[12:12+length])
    if len(blob) != 12+length+int(header['rows'])*ROW.itemsize:
        raise ValueError('Truncated or padded payload')
    rows = np.frombuffer(blob, dtype=ROW, offset=12+length, count=header['rows'])
    return header, rows
