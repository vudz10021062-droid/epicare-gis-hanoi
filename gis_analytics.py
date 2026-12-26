import io
import time
import base64
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
from PIL import Image
from pyproj import Geod, Transformer
from scipy.spatial.distance import cdist
from shapely import STRtree, contains_xy
from shapely.ops import unary_union

WGS84 = "EPSG:4326"
UTM48N = "EPSG:32648"
RI_TABLE = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12}


def build_distance_weights(xy, threshold_m=2200.0, include_self=False, row_standardize=True):
    """Xây dựng ma trận trọng số không gian W theo ngưỡng khoảng cách (mét)."""
    dmat = cdist(xy, xy)
    w = (dmat <= float(threshold_m)).astype(float)
    if not include_self:
        np.fill_diagonal(w, 0.0)
    if row_standardize:
        row_sums = w.sum(axis=1, keepdims=True)
        w = np.divide(w, np.maximum(row_sums, 1e-12), out=np.zeros_like(w), where=row_sums > 0)
    return w


def compute_moran_i(values, w_mat, n_perm=299, seed=42):
    """
    Tính chỉ số tự tương quan không gian toàn cục Moran's I & kiểm định hoán vị Monte Carlo.
    Trả về dict gồm I, kỳ vọng E[I], z_score, p_value, spatial_lag_z, z_vals.
    """
    x = np.asarray(values, dtype=float)
    n = len(x)
    x_dev = x - np.mean(x)
    ss = float(np.sum(x_dev ** 2))
    s0 = float(np.sum(w_mat))

    if n < 4 or ss <= 1e-12 or s0 <= 1e-12:
        zeros = np.zeros(n)
        return {
            "I": 0.0,
            "expected_I": round(-1.0 / max(n - 1, 1), 4),
            "z_score": 0.0,
            "p_value": 1.0,
            "pattern": "Chưa đủ biến thiên",
            "z_vals": zeros,
            "lag_z": zeros,
        }

    # Moran's I
    i_obs = (n / s0) * float(x_dev @ w_mat @ x_dev) / ss

    # Hoán vị Monte Carlo
    rng = np.random.default_rng(seed)
    perm_is = np.empty(n_perm, dtype=float)
    for k in range(n_perm):
        xp = rng.permutation(x_dev)
        perm_is[k] = (n / s0) * float(xp @ w_mat @ xp) / ss

    mu = float(np.mean(perm_is))
    sigma = float(np.std(perm_is))
    z_score = (i_obs - mu) / sigma if sigma > 1e-12 else 0.0
    p_val = float((np.sum(np.abs(perm_is - mu) >= np.abs(i_obs - mu)) + 1) / (n_perm + 1))

    if p_val < 0.05 and i_obs > 0:
        pattern = "Tụ cụm không gian (Có ý nghĩa)"
    elif p_val < 0.05 and i_obs < 0:
        pattern = "Phân tán không gian (Có ý nghĩa)"
    else:
        pattern = "Phân bố ngẫu nhiên"

    z_vals = x_dev / np.sqrt(ss / n)
    lag_z = w_mat @ z_vals

    return {
        "I": round(i_obs, 4),
        "expected_I": round(-1.0 / (n - 1), 4),
        "z_score": round(z_score, 3),
        "p_value": round(p_val, 4),
        "pattern": pattern,
        "z_vals": z_vals,
        "lag_z": lag_z,
    }


def compute_getis_ord_gi_star(hex_utm, value_col, threshold_m=2200.0):
    """Tính chỉ số điểm nóng cục bộ Getis-Ord Gi* (Ord & Getis, 1995)."""
    out = hex_utm.copy()
    centroids = out.geometry.centroid
    xy = np.column_stack((centroids.x.to_numpy(), centroids.y.to_numpy()))
    x = out[value_col].to_numpy(dtype=float)
    n = len(x)

    # Gi* bắt buộc dùng trọng số nhị phân có cả chính bản thân ô (w_ii = 1)
    w = build_distance_weights(xy, threshold_m=threshold_m, include_self=True, row_standardize=False)

    x_bar = float(np.mean(x))
    s = float(np.sqrt(np.mean((x - x_bar) ** 2)))

    if n < 3 or s <= 1e-12:
        out["gi_z"] = 0.0
        out["gi_class"] = "Không có ý nghĩa"
        return out

    w_sum = w.sum(axis=1)
    w2_sum = (w ** 2).sum(axis=1)
    num = w @ x - x_bar * w_sum
    denom = s * np.sqrt(np.maximum((n * w2_sum - w_sum ** 2) / (n - 1), 1e-12))
    z = np.where(denom > 1e-12, num / denom, 0.0)

    def _classify(val):
        if val >= 2.576:
            return "Hot Spot (99%)"
        if val >= 1.960:
            return "Hot Spot (95%)"
        if val >= 1.645:
            return "Hot Spot (90%)"
        if val <= -2.576:
            return "Cold Spot (99%)"
        if val <= -1.960:
            return "Cold Spot (95%)"
        if val <= -1.645:
            return "Cold Spot (90%)"
        return "Không có ý nghĩa"

    out["gi_z"] = np.round(z, 3)
    out["gi_class"] = [_classify(v) for v in z]
    return out


def classify_moran_quadrants(z_vals, lag_z):
    quads = []
    for z, lz in zip(z_vals, lag_z):
        if z >= 0 and lz >= 0:
            quads.append("HH (Điểm nóng - Cụm cao)")
        elif z < 0 and lz >= 0:
            quads.append("LH (Thấp cạnh vùng cao)")
        elif z < 0 and lz < 0:
            quads.append("LL (Điểm lạnh - Cụm thấp)")
        else:
            quads.append("HL (Cao đơn lẻ)")
    return quads


def build_idw_raster_overlay(hex_4326, hex_utm, value_col, power=2.0, grid_size=90, cmap_name="YlOrRd"):
    """Nội suy bề mặt Raster IDW (Inverse Distance Weighting) trên hệ mét UTM 48N."""
    cents = hex_utm.geometry.centroid
    pts_xy = np.column_stack((cents.x.to_numpy(), cents.y.to_numpy()))
    vals = hex_utm[value_col].to_numpy(dtype=float)

    if len(vals) < 3 or np.max(vals) <= np.min(vals):
        return None, None

    union_4326 = unary_union(hex_4326.geometry.tolist())
    min_lon, min_lat, max_lon, max_lat = union_4326.bounds
    lons = np.linspace(min_lon, max_lon, grid_size)
    lats = np.linspace(min_lat, max_lat, grid_size)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    trans = Transformer.from_crs(WGS84, UTM48N, always_xy=True)
    gx, gy = trans.transform(lon_grid.ravel(), lat_grid.ravel())
    grid_xy = np.column_stack((gx, gy))

    # Ma trận khoảng cách có làm mượt 50m tránh chia cho 0
    dmat = cdist(grid_xy, pts_xy) + 50.0
    w = 1.0 / (dmat ** float(power))
    z_pred = ((w @ vals) / w.sum(axis=1)).reshape(grid_size, grid_size)

    mask_in = contains_xy(union_4326, lon_grid, lat_grid)
    z_min, z_max = float(z_pred[mask_in].min()), float(z_pred[mask_in].max())
    z_norm = np.clip((z_pred - z_min) / max(z_max - z_min, 1e-12), 0.0, 1.0)

    cmap = matplotlib.colormaps[cmap_name]
    rgba = cmap(z_norm)
    rgba[..., 3] = np.where(mask_in, np.clip(z_norm * 0.78 + 0.14, 0.0, 0.76), 0.0)
    rgba_u8 = (np.flipud(rgba) * 255).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(rgba_u8, mode="RGBA").save(buf, format="PNG")
    data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return data_uri, [[min_lat, min_lon], [max_lat, max_lon]]


def compute_ahp_matrix(a12, a13, a14, a23, a24, a34):
    """
    Tính trọng số AHP & tỷ số nhất quán CR cho 4 tiêu chí quy hoạch trạm y tế:
    C1: Gần điểm nóng dịch (Gi*) | C2: Xa BV hiện hữu | C3: Dân cư dễ tổn thương | C4: Gần nút giao thông
    """
    mat = np.array([
        [1.0,       float(a12), float(a13), float(a14)],
        [1.0 / a12, 1.0,        float(a23), float(a24)],
        [1.0 / a13, 1.0 / a23,  1.0,        float(a34)],
        [1.0 / a14, 1.0 / a24,  1.0 / a34,  1.0],
    ], dtype=float)

    n = 4
    eigvals, eigvecs = np.linalg.eig(mat)
    max_idx = int(np.argmax(np.real(eigvals)))
    lam_max = float(np.real(eigvals[max_idx]))
    vec = np.abs(np.real(eigvecs[:, max_idx]))
    weights = vec / np.sum(vec)

    ci = max(0.0, (lam_max - n) / (n - 1))
    cr = ci / RI_TABLE[n]
    return mat, weights, round(lam_max, 4), round(ci, 4), round(cr, 4)


def _minmax(arr):
    a = np.asarray(arr, dtype=float)
    lo, hi = float(np.min(a)), float(np.max(a))
    if hi - lo <= 1e-12:
        return np.zeros_like(a)
    return (a - lo) / (hi - lo)


def compute_ahp_suitability(hex_utm, hosp_utm, nodes_utm, weights):
    """Tính điểm thích hợp tổng hợp (0..100) cho từng ô lục giác để đặt Trạm cấp cứu dã chiến."""
    out = hex_utm.copy()
    cents = out.geometry.centroid
    hex_xy = np.column_stack((cents.x.to_numpy(), cents.y.to_numpy()))
    hosp_xy = np.column_stack((hosp_utm.geometry.x.to_numpy(), hosp_utm.geometry.y.to_numpy()))
    node_xy = np.column_stack((nodes_utm.geometry.x.to_numpy(), nodes_utm.geometry.y.to_numpy()))

    dist_hosp = cdist(hex_xy, hosp_xy).min(axis=1)
    dist_node = cdist(hex_xy, node_xy).min(axis=1)

    c1_hot = _minmax(out["gi_z"].to_numpy())                          # Càng nóng càng ưu tiên
    c2_gap = _minmax(dist_hosp)                                        # Càng xa BV càng cần bổ sung
    c3_vul = _minmax(out["population"].to_numpy() * out["vuln_index"].to_numpy())
    c4_trn = 1.0 - _minmax(dist_node)                                  # Càng gần nút giao càng thuận tiện

    score = 100.0 * (
        weights[0] * c1_hot
        + weights[1] * c2_gap
        + weights[2] * c3_vul
        + weights[3] * c4_trn
    )
    out["dist_hosp_m"] = np.round(dist_hosp, 0)
    out["dist_node_m"] = np.round(dist_node, 0)
    out["ahp_score"] = np.round(score, 2)
    return out


def benchmark_strtree(cases_utm, hex_utm, sample_n=450):
    """So sánh thời gian truy vấn không gian Point-in-Polygon: Quét tuần tự vs STRtree (R-Tree)."""
    pts = cases_utm.geometry.head(min(sample_n, len(cases_utm))).tolist()
    polys = hex_utm.geometry.tolist()

    # 1) Quét tuần tự O(N * M)
    t0 = time.perf_counter()
    hits_brute = 0
    for p in pts:
        for poly in polys:
            if poly.contains(p):
                hits_brute += 1
                break
    ms_brute = (time.perf_counter() - t0) * 1000.0

    # 2) Chỉ mục không gian STRtree (R-Tree)
    t1 = time.perf_counter()
    tree = STRtree(polys)
    res = tree.query(pts, predicate="intersects")
    hits_tree = len(np.unique(res[0])) if res.shape[1] > 0 else 0
    ms_tree = (time.perf_counter() - t1) * 1000.0

    speedup = ms_brute / max(ms_tree, 0.001)
    return {
        "n_points": len(pts),
        "n_polygons": len(polys),
        "hits_brute": hits_brute,
        "hits_tree": hits_tree,
        "ms_brute": round(ms_brute, 2),
        "ms_tree": round(ms_tree, 2),
        "speedup": round(speedup, 1),
    }


def compare_crs_distance_error(hosp_df):
    """Đối chiếu khoảng cách thực Trắc địa cầu (Geod) vs UTM 48N vs tính sai trên WGS84 độ."""
    h_a = hosp_df[hosp_df["hospital_id"] == "H12"].iloc[0]  # BV Hà Đông
    h_b = hosp_df[hosp_df["hospital_id"] == "H11"].iloc[0]  # BV Đức Giang

    geod = Geod(ellps="WGS84")
    _, _, dist_geod_m = geod.inv(h_a["lon"], h_a["lat"], h_b["lon"], h_b["lat"])

    trans = Transformer.from_crs(WGS84, UTM48N, always_xy=True)
    xa, ya = trans.transform(h_a["lon"], h_a["lat"])
    xb, yb = trans.transform(h_b["lon"], h_b["lat"])
    dist_utm_m = float(np.hypot(xb - xa, yb - ya))

    # Sai lầm thường gặp: nhân thẳng khoảng cách độ với 111.320 m
    dist_naive_m = float(np.hypot(h_b["lon"] - h_a["lon"], h_b["lat"] - h_a["lat"]) * 111320.0)

    return {
        "pair": f"{h_a['name']} ↔ {h_b['name']}",
        "geod_km": round(dist_geod_m / 1000.0, 3),
        "utm_km": round(dist_utm_m / 1000.0, 3),
        "utm_err_m": round(abs(dist_utm_m - dist_geod_m), 2),
        "naive_km": round(dist_naive_m / 1000.0, 3),
        "naive_err_m": round(abs(dist_naive_m - dist_geod_m), 1),
        "naive_err_pct": round(abs(dist_naive_m - dist_geod_m) * 100.0 / dist_geod_m, 2),
    }