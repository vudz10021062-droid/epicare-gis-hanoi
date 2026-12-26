import json
import math
import os
import sqlite3
import time
import urllib.error
import urllib.request

import networkx as nx
import numpy as np
import pandas as pd
from pyproj import Transformer

WGS84 = "EPSG:4326"
UTM48N = "EPSG:32648"

DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "epicare_gis.db"
)
OSRM_ROUTE_URL = (
    "https://router.project-osrm.org/route/v1/driving/"
    "{lon1:.6f},{lat1:.6f};{lon2:.6f},{lat2:.6f}"
    "?overview=full&geometries=geojson"
)
HTTP_HEADERS = {"User-Agent": "EpiCare-GIS-Hanoi/1.0 (academic project)"}

_TRANS_TO_UTM = Transformer.from_crs(WGS84, UTM48N, always_xy=True)
_MEM_EDGE_CACHE = {}
_ACTIVE_DB_PATH = None

TRAFFIC_PROFILES = {
    "Giờ bình thường": 1.0,
    "Giờ cao điểm Hà Nội": 1.75,
    "Ưu tiên cứu thương / Ban đêm": 0.72,
}

# Các điểm nóng tắc đường / ngập úng điển hình tại Hà Nội (ánh xạ tới tên tuyến trong SQLite)
DISRUPTION_ZONES = {
    "Ngập lụt / Cấm cầu Chương Dương": ["Cầu Chương Dương"],
    "Ùn tắc nặng Ngã Tư Sở - Tây Sơn": [
        "Tây Sơn - Đường Láng",
        "Khương Trung - Nguyễn Trãi",
        "Nguyễn Trãi",
    ],
    "Sửa đường trục Giải Phóng": ["Giải Phóng", "Giải Phóng (đoạn Lê Duẩn)"],
    "Tắc cứng Minh Khai - Vành đai 2": [
        "Minh Khai (Vành đai 2)",
        "Kim Ngưu - Minh Khai",
    ],
    "Phong tỏa cầu Vĩnh Tuy": ["Cầu Vĩnh Tuy"],
    "Ngập sâu Khuất Duy Tiến - Tố Hữu": [
        "Tố Hữu - Khuất Duy Tiến",
        "Khuất Duy Tiến (Vành đai 3)",
    ],
}


def _approx_dist_m(lat1, lon1, lat2, lon2):
    # Xấp xỉ khoảng cách mét quanh vĩ độ Hà Nội (~21°N)
    return math.hypot((lat1 - lat2) * 111320.0, (lon1 - lon2) * 103900.0)


def _hits_blocked_road(pts, blocked_mids, radius_m=80.0):
    if not blocked_mids or len(pts) < 2:
        return False
    start_pt, end_pt = pts[0], pts[-1]
    for b_lat, b_lon in blocked_mids:
        # Bỏ qua nếu điểm chặn nằm ngay sát đầu/cuối của cạnh đang xét
        if (
            _approx_dist_m(start_pt[0], start_pt[1], b_lat, b_lon) < radius_m
            or _approx_dist_m(end_pt[0], end_pt[1], b_lat, b_lon) < radius_m
        ):
            continue
        for p_lat, p_lon in pts:
            if _approx_dist_m(p_lat, p_lon, b_lat, b_lon) < radius_m:
                return True
    return False


def _make_edge_key(u, v, lat1, lon1, lat2, lon2):
    return f"{u}->{v}|{lat1:.5f},{lon1:.5f}|{lat2:.5f},{lon2:.5f}"


def _init_cache_table(db_path):
    if not db_path:
        return
    try:
        conn = sqlite3.connect(db_path, timeout=5.0)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS edge_geometries (
                edge_key TEXT PRIMARY KEY,
                coords_json TEXT NOT NULL,
                dist_m REAL,
                source TEXT
            )
            """
        )
        conn.commit()
        conn.close()
    except sqlite3.Error:
        pass


def _read_edge_cache(db_path, edge_key):
    if edge_key in _MEM_EDGE_CACHE:
        return _MEM_EDGE_CACHE[edge_key]
    if not db_path or not os.path.exists(db_path):
        return None
    try:
        conn = sqlite3.connect(db_path, timeout=5.0)
        cur = conn.execute(
            "SELECT coords_json FROM edge_geometries WHERE edge_key = ?",
            (edge_key,),
        )
        row = cur.fetchone()
        conn.close()
        if row:
            pts = [(float(p[0]), float(p[1])) for p in json.loads(row[0])]
            if len(pts) >= 2:
                _MEM_EDGE_CACHE[edge_key] = pts
                return pts
    except (sqlite3.Error, ValueError, TypeError):
        pass
    return None


def _write_edge_cache(db_path, edge_key, coords, dist_m=None, source="osrm"):
    _MEM_EDGE_CACHE[edge_key] = coords
    if not db_path:
        return
    try:
        _init_cache_table(db_path)
        payload = json.dumps([[round(lat, 6), round(lon, 6)] for lat, lon in coords])
        conn = sqlite3.connect(db_path, timeout=5.0)
        conn.execute(
            """
            INSERT OR REPLACE INTO edge_geometries (edge_key, coords_json, dist_m, source)
            VALUES (?, ?, ?, ?)
            """,
            (edge_key, payload, dist_m, source),
        )
        conn.commit()
        conn.close()
    except sqlite3.Error:
        pass


def fetch_osrm_segment(lat1, lon1, lat2, lon2, timeout=4.0):
    """Lấy polyline thực tế từ OSRM. Trả về ([(lat, lon), ...], distance_m) hoặc (None, None)."""
    url = OSRM_ROUTE_URL.format(lon1=lon1, lat1=lat1, lon2=lon2, lat2=lat2)
    req = urllib.request.Request(url, headers=HTTP_HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None, None
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("code") != "Ok" or not data.get("routes"):
            return None, None
        route = data["routes"][0]
        raw_coords = route.get("geometry", {}).get("coordinates", [])
        if len(raw_coords) < 2:
            return None, None
        # GeoJSON trả về [lon, lat] -> đổi lại (lat, lon) cho Leaflet/Folium
        pts = [(float(lat), float(lon)) for lon, lat in raw_coords]
        dist_m = float(route.get("distance", 0.0))
        return pts, dist_m
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError):
        return None, None


def get_osrm_polyline(lat1, lon1, lat2, lon2, timeout=4.0):
    """Hàm tiện ích nếu sau này muốn vẽ đường cong trực tiếp giữa 2 tọa độ bất kỳ."""
    pts, _ = fetch_osrm_segment(lat1, lon1, lat2, lon2, timeout=timeout)
    return pts if pts else [(lat1, lon1), (lat2, lon2)]


def _get_edge_coords(g, u, v, use_real_roads=True):
    n1 = g.nodes[u]
    n2 = g.nodes[v]
    lat1, lon1 = float(n1["lat"]), float(n1["lon"])
    lat2, lon2 = float(n2["lat"]), float(n2["lon"])

    if not use_real_roads:
        return [(lat1, lon1), (lat2, lon2)]

    db_path = g.graph.get("db_path") or _ACTIVE_DB_PATH
    edge_key = _make_edge_key(u, v, lat1, lon1, lat2, lon2)
    blocked_mids = g.graph.get("blocked_mids")

    cached = _read_edge_cache(db_path, edge_key)
    if cached:
        if _hits_blocked_road(cached, blocked_mids):
            return [(lat1, lon1), (lat2, lon2)]
        return cached

    osrm_pts, osrm_dist = fetch_osrm_segment(lat1, lon1, lat2, lon2)
    if osrm_pts:
        # Nối sát vào tâm marker nếu điểm snap đường hơi lệch
        if _approx_dist_m(lat1, lon1, osrm_pts[0][0], osrm_pts[0][1]) > 8.0:
            osrm_pts = [(lat1, lon1)] + osrm_pts
        if _approx_dist_m(lat2, lon2, osrm_pts[-1][0], osrm_pts[-1][1]) > 8.0:
            osrm_pts = osrm_pts + [(lat2, lon2)]
        _write_edge_cache(db_path, edge_key, osrm_pts, dist_m=osrm_dist, source="osrm")
        if _hits_blocked_road(osrm_pts, blocked_mids):
            return [(lat1, lon1), (lat2, lon2)]
        return osrm_pts

    # Fallback về đường thẳng nếu mất mạng (không lưu vào SQLite để lần sau tự thử lại)
    return [(lat1, lon1), (lat2, lon2)]


def load_network(db_path):
    global _ACTIVE_DB_PATH
    abs_db_path = os.path.abspath(db_path)
    _ACTIVE_DB_PATH = abs_db_path
    _init_cache_table(abs_db_path)

    conn = sqlite3.connect(abs_db_path)
    nodes_df = pd.read_sql("SELECT * FROM road_nodes", conn)
    edges_df = pd.read_sql("SELECT * FROM road_edges", conn)
    conn.close()

    g = nx.Graph(db_path=abs_db_path)
    for _, r in nodes_df.iterrows():
        g.add_node(r["node_id"], name=r["name"], lat=float(r["lat"]), lon=float(r["lon"]))

    for _, e in edges_df.iterrows():
        g.add_edge(
            e["source"],
            e["target"],
            edge_id=e["edge_id"],
            road_name=e["road_name"],
            road_class=e["road_class"],
            length_m=float(e["length_m"]),
            base_speed_kmh=float(e["base_speed_kmh"]),
        )
    return g, nodes_df, edges_df


def snap_point_to_nearest_node(lat, lon, nodes_df):
    px, py = _TRANS_TO_UTM.transform(lon, lat)
    nx_m, ny_m = _TRANS_TO_UTM.transform(
        nodes_df["lon"].to_numpy(), nodes_df["lat"].to_numpy()
    )
    dists = np.hypot(nx_m - px, ny_m - py)
    idx = int(np.argmin(dists))
    row = nodes_df.iloc[idx]
    return str(row["node_id"]), str(row["name"]), float(dists[idx])


def build_weighted_graph(
    base_g,
    traffic_mode="Giờ bình thường",
    blocked_zones=None,
    disrupt_mode="Chặn hoàn toàn",
):
    mult = TRAFFIC_PROFILES.get(traffic_mode, 1.0)
    affected_roads = set()
    for z in (blocked_zones or []):
        affected_roads.update(DISRUPTION_ZONES.get(z, []))

    g_mod = nx.Graph(**base_g.graph)
    for nid, data in base_g.nodes(data=True):
        g_mod.add_node(nid, **data)

    db_path = base_g.graph.get("db_path") or _ACTIVE_DB_PATH
    blocked_mids = []

    for u, v, data in base_g.edges(data=True):
        rname = data["road_name"]
        is_hit = rname in affected_roads
        if is_hit and disrupt_mode == "Chặn hoàn toàn":
            n1, n2 = base_g.nodes[u], base_g.nodes[v]
            lat1, lon1 = float(n1["lat"]), float(n1["lon"])
            lat2, lon2 = float(n2["lat"]), float(n2["lon"])
            b_pts = _read_edge_cache(db_path, _make_edge_key(u, v, lat1, lon1, lat2, lon2))
            if not b_pts:
                b_pts = _read_edge_cache(db_path, _make_edge_key(v, u, lat2, lon2, lat1, lon1))
            if b_pts and len(b_pts) >= 3:
                blocked_mids.append(b_pts[len(b_pts) // 2])
            else:
                blocked_mids.append(((lat1 + lat2) / 2.0, (lon1 + lon2) / 2.0))
            continue
        speed = max(data["base_speed_kmh"] / mult, 5.0)
        if is_hit and disrupt_mode == "Tắc nặng (chậm x4)":
            speed = speed / 4.0
        travel_min = (data["length_m"] / 1000.0) / speed * 60.0
        g_mod.add_edge(u, v, **data, travel_min=travel_min, is_disrupted=is_hit)

    g_mod.graph["blocked_mids"] = blocked_mids
    return g_mod


def _path_summary(g, path_nodes, use_real_roads=True):
    coords = []
    roads = []
    total_m = 0.0
    total_min = 0.0

    if not path_nodes:
        return {"nodes": [], "coords": [], "roads": [], "dist_km": 0.0, "eta_min": 0.0}

    if len(path_nodes) == 1:
        nd = g.nodes[path_nodes[0]]
        return {
            "nodes": path_nodes,
            "coords": [(float(nd["lat"]), float(nd["lon"]))],
            "roads": [],
            "dist_km": 0.0,
            "eta_min": 0.0,
        }

    for i in range(1, len(path_nodes)):
        u = path_nodes[i - 1]
        v = path_nodes[i]
        ed = g.edges[u, v]
        total_m += ed["length_m"]
        total_min += ed["travel_min"]
        roads.append(ed["road_name"])

        seg = _get_edge_coords(g, u, v, use_real_roads=use_real_roads)
        if coords and seg and _approx_dist_m(coords[-1][0], coords[-1][1], seg[0][0], seg[0][1]) < 1.0:
            coords.extend(seg[1:])
        else:
            coords.extend(seg)

    return {
        "nodes": path_nodes,
        "coords": coords,
        "roads": roads,
        "dist_km": round(total_m / 1000.0, 2),
        "eta_min": round(total_min, 1),
    }


def dispatch_nearest_hospitals(
    g_mod, start_node, hospitals_df, optimize_by="time", top_k=5, use_real_roads=True
):
    weight_attr = "travel_min" if optimize_by == "time" else "length_m"
    if start_node not in g_mod:
        return pd.DataFrame(), []

    # Bước 1: Chạy Dijkstra siêu nhanh trên đồ thị toán học để lọc top_k
    candidates = []
    for _, h in hospitals_df.iterrows():
        target = str(h["node_id"])
        if target not in g_mod or not nx.has_path(g_mod, start_node, target):
            continue
        path_nodes = nx.dijkstra_path(g_mod, start_node, target, weight=weight_attr)
        summ_fast = _path_summary(g_mod, path_nodes, use_real_roads=False)
        candidates.append({
            "hospital_id": h["hospital_id"],
            "name": h["name"],
            "tier": h["tier"],
            "node_id": target,
            "icu_beds": int(h["icu_beds"]),
            "ambulances": int(h["ambulances"]),
            "dist_km": summ_fast["dist_km"],
            "eta_min": summ_fast["eta_min"],
            "path_nodes": summ_fast["nodes"],
            "roads": summ_fast["roads"],
        })

    if not candidates:
        return pd.DataFrame(), []

    sort_col = "eta_min" if optimize_by == "time" else "dist_km"
    candidates.sort(key=lambda x: x[sort_col])
    selected = candidates[:top_k]

    # Bước 2: Chỉ tải/đọc đường cong OSRM cho top_k lộ trình hiển thị
    final_rows = []
    path_details = []
    for item in selected:
        if use_real_roads:
            summ_real = _path_summary(g_mod, item["path_nodes"], use_real_roads=True)
            coords = summ_real["coords"]
        else:
            summ_fast = _path_summary(g_mod, item["path_nodes"], use_real_roads=False)
            coords = summ_fast["coords"]
        row = dict(item)
        row["coords"] = coords
        final_rows.append(row)
        path_details.append(coords)

    return pd.DataFrame(final_rows), path_details


def get_route_between(g, src, dst, optimize_by="time", use_real_roads=True):
    weight_attr = "travel_min" if optimize_by == "time" else "length_m"
    if src not in g or dst not in g or not nx.has_path(g, src, dst):
        return None
    path_nodes = nx.dijkstra_path(g, src, dst, weight=weight_attr)
    return _path_summary(g, path_nodes, use_real_roads=use_real_roads)


def prewarm_osrm_cache(base_g, db_path=None, delay_s=0.15):
    """Chạy 1 lần để tải sẵn toàn bộ đường cong OSRM (cả 2 chiều) vào SQLite dùng offline."""
    db_path = os.path.abspath(db_path or base_g.graph.get("db_path") or DEFAULT_DB_PATH)
    _init_cache_table(db_path)

    directed_pairs = []
    for u, v in base_g.edges():
        directed_pairs.append((u, v))
        directed_pairs.append((v, u))

    total = len(directed_pairs)
    ok_count = 0
    cached_count = 0
    fail_count = 0

    for i, (u, v) in enumerate(directed_pairs, 1):
        n1, n2 = base_g.nodes[u], base_g.nodes[v]
        lat1, lon1 = float(n1["lat"]), float(n1["lon"])
        lat2, lon2 = float(n2["lat"]), float(n2["lon"])
        edge_key = _make_edge_key(u, v, lat1, lon1, lat2, lon2)
        if _read_edge_cache(db_path, edge_key):
            cached_count += 1
            continue
        pts, dist_m = fetch_osrm_segment(lat1, lon1, lat2, lon2)
        if pts:
            if _approx_dist_m(lat1, lon1, pts[0][0], pts[0][1]) > 8.0:
                pts = [(lat1, lon1)] + pts
            if _approx_dist_m(lat2, lon2, pts[-1][0], pts[-1][1]) > 8.0:
                pts = pts + [(lat2, lon2)]
            _write_edge_cache(db_path, edge_key, pts, dist_m=dist_m, source="osrm")
            ok_count += 1
            print(f"[{i}/{total}] Đã lưu {u} -> {v} ({len(pts)} điểm)")
        else:
            fail_count += 1
            print(f"[{i}/{total}] Lỗi tải {u} -> {v}")
        time.sleep(delay_s)

    print(
        f"Hoàn tất: tải mới {ok_count}, có sẵn {cached_count}, lỗi {fail_count} / {total} chiều cạnh."
    )


if __name__ == "__main__":
    g_base, _, _ = load_network(DEFAULT_DB_PATH)
    print(f"Đang nạp cache đường cong OSRM vào: {DEFAULT_DB_PATH}")
    prewarm_osrm_cache(g_base, DEFAULT_DB_PATH)