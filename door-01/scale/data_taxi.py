"""Prepare NYC taxi duration data using features available before departure.

Train: the last 10M clean trips before May 2025. Test: 50k May trips.
"""

from __future__ import annotations

import json
import zipfile

import duckdb

from .common import POOL_ROWS, PROCESSED, RAW, download, log

TRIP_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{month}.parquet"
ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"
POOL_MONTHS = ["2025-02", "2025-03", "2025-04"]
TEST_MONTH = "2025-05"
TEST_ROWS = 50_000
FT_TO_KM = 0.0003048

FEATURES = [
    "pu_zone", "do_zone", "pu_borough", "do_borough",
    "pu_x_km", "pu_y_km", "do_x_km", "do_y_km", "crow_km",
    "hour_of_day", "day_of_week", "passenger_count", "vendor",
]
CATEGORICAL = ["pu_zone", "do_zone", "pu_borough", "do_borough", "vendor"]


def _zone_centroids(zip_path) -> list[tuple[int, str, float, float]]:
    """Area-weighted centroid (km, NY State Plane) and borough of every taxi zone."""
    import shapefile

    out_dir = zip_path.parent / "taxi_zones"
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    shp = next(out_dir.rglob("taxi_zones.shp"))
    acc: dict[int, list] = {}
    with shapefile.Reader(str(shp)) as r:
        fields = [f[0] for f in r.fields[1:]]
        for sr in r.iterShapeRecords():
            rec = dict(zip(fields, sr.record))
            pts, parts = sr.shape.points, list(sr.shape.parts) + [len(sr.shape.points)]
            a_sum = cx = cy = 0.0
            for i in range(len(parts) - 1):
                ring = pts[parts[i]:parts[i + 1]]
                for (x0, y0), (x1, y1) in zip(ring, ring[1:]):
                    c = x0 * y1 - x1 * y0
                    a_sum += c
                    cx += (x0 + x1) * c
                    cy += (y0 + y1) * c
            entry = acc.setdefault(int(rec["LocationID"]), [rec["borough"], 0.0, 0.0, 0.0])
            entry[1] += a_sum
            entry[2] += cx
            entry[3] += cy
    return [
        (zid, borough, cx / (3 * a) * FT_TO_KM, cy / (3 * a) * FT_TO_KM)
        for zid, (borough, a, cx, cy) in sorted(acc.items())
    ]


def _month_query(path, month: str) -> str:
    y, m = map(int, month.split("-"))
    return f"""
        SELECT tpep_pickup_datetime AS ts,
               date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) / 60.0 AS duration_min,
               PULocationID AS pu_zone, DOLocationID AS do_zone,
               VendorID AS vendor, passenger_count
        FROM read_parquet('{path}')
        WHERE year(tpep_pickup_datetime) = {y} AND month(tpep_pickup_datetime) = {m}
          AND PULocationID BETWEEN 1 AND 263 AND DOLocationID BETWEEN 1 AND 263
          AND date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) BETWEEN 60 AND 3 * 3600
    """


def prepare() -> None:
    raw = RAW / "taxi"
    files = {m: download(TRIP_URL.format(month=m), raw / f"yellow_tripdata_{m}.parquet")
             for m in POOL_MONTHS + [TEST_MONTH]}
    zones = _zone_centroids(download(ZONES_URL, raw / "taxi_zones.zip"))
    boroughs = sorted({b for _, b, _, _ in zones})

    PROCESSED.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("CREATE TABLE zones (zone INT, borough INT, x DOUBLE, y DOUBLE)")
    con.executemany("INSERT INTO zones VALUES (?, ?, ?, ?)",
                    [(z, boroughs.index(b), x, y) for z, b, x, y in zones])

    def features(src: str) -> str:
        return f"""
            SELECT t.ts, t.duration_min,
                   t.pu_zone, t.do_zone, pz.borough AS pu_borough, dz.borough AS do_borough,
                   pz.x AS pu_x_km, pz.y AS pu_y_km, dz.x AS do_x_km, dz.y AS do_y_km,
                   sqrt((pz.x - dz.x) ** 2 + (pz.y - dz.y) ** 2) AS crow_km,
                   hour(t.ts) + minute(t.ts) / 60.0 AS hour_of_day,
                   isodow(t.ts) AS day_of_week,
                   t.passenger_count, t.vendor
            FROM ({src}) t
            JOIN zones pz ON pz.zone = t.pu_zone
            JOIN zones dz ON dz.zone = t.do_zone
        """

    log(f"building training pool (the last {POOL_ROWS:,} trips before {TEST_MONTH})")
    pool_src = " UNION ALL ".join(_month_query(files[m], m) for m in POOL_MONTHS)
    order = "ts, pu_zone, do_zone, duration_min, vendor, passenger_count"
    desc = ", ".join(c + " DESC" for c in order.split(", "))
    con.execute(f"""
        CREATE TABLE pool AS
        SELECT * FROM (SELECT * FROM ({features(pool_src)}) ORDER BY {desc} LIMIT {POOL_ROWS})
        ORDER BY {order}
    """)
    con.execute(f"COPY (SELECT * FROM pool ORDER BY {order}) TO '{PROCESSED / 'taxi_pool.parquet'}' (FORMAT parquet)")

    log(f"building test set ({TEST_ROWS:,} trips from {TEST_MONTH})")
    con.execute(f"""
        CREATE TABLE test AS
        SELECT * FROM ({features(_month_query(files[TEST_MONTH], TEST_MONTH))})
        USING SAMPLE reservoir({TEST_ROWS} ROWS) REPEATABLE (42)
    """)
    con.execute(f"""
        COPY (
            SELECT t.*, coalesce(p.n, 0) AS pair_n_pool
            FROM test t
            LEFT JOIN (SELECT pu_zone, do_zone, count(*) AS n FROM pool GROUP BY ALL) p
              USING (pu_zone, do_zone)
            ORDER BY ts
        ) TO '{PROCESSED / 'taxi_test.parquet'}' (FORMAT parquet)
    """)
    n_pool, t0, t1 = con.execute("SELECT count(*), min(ts), max(ts) FROM pool").fetchone()
    n_pairs = con.execute("SELECT count(*) FROM (SELECT DISTINCT pu_zone, do_zone FROM pool)").fetchone()[0]
    meta = {
        "name": "taxi",
        "title": "NYC taxi trip duration (ETA at booking)",
        "task": "regression",
        "target": "duration_min",
        "features": FEATURES,
        "categorical": CATEGORICAL,
        "weight_col": None,
        "segment_col": "pair_n_pool",
        "pool_rows": n_pool,
        "pool_from": str(t0), "pool_to": str(t1),
        "test_rows": TEST_ROWS,
        "notes": f"pool = the last {n_pool:,} yellow-taxi trips before {TEST_MONTH} ({t0:%b %d} to {t1:%b %d %Y}, "
                 f"{n_pairs:,} distinct zone pairs); test = {TEST_ROWS:,} trips from {TEST_MONTH}",
        "source": "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page",
    }
    (PROCESSED / "taxi_meta.json").write_text(json.dumps(meta, indent=2))
    log(f"taxi ready: {n_pool:,} pool rows, {n_pairs:,} zone pairs")