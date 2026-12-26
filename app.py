import os
import re
import html
import json
import time
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import streamlit as st
import folium
from folium.plugins import AntPath, Fullscreen, HeatMap, MeasureControl, MiniMap
import plotly.express as px
import plotly.graph_objects as go
from shapely import STRtree, set_precision
from shapely.ops import unary_union
from shapely.geometry import Point
from pyproj import Transformer
from streamlit_folium import st_folium

from db_setup import DB_PATH, UTM48N, WGS84, build_database
from osm_vector_pipeline import (
    GPKG_PATH,
    QGIS_SCRIPT_PATH,
    REPORT_PATH,
    run_osm_pipeline,
)
from carto_layout import render_qgis_print_layout
from gis_analytics import (
    benchmark_strtree,
    build_distance_weights,
    build_idw_raster_overlay,
    classify_moran_quadrants,
    compare_crs_distance_error,
    compute_ahp_matrix,
    compute_ahp_suitability,
    compute_getis_ord_gi_star,
    compute_moran_i,
)
from routing_engine import (
    DISRUPTION_ZONES,
    TRAFFIC_PROFILES,
    build_weighted_graph,
    dispatch_nearest_hospitals,
    load_network,
    snap_point_to_nearest_node,
)

# ================= CẤU HÌNH TRANG & CSS KIỂU QGIS =================
st.set_page_config(
    page_title="EpiCare-GIS Hà Nội — QGIS Vector Studio",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 0.9rem;
        padding-bottom: 1.2rem;
        max-width: 100%;
    }
    .qgis-topbar {
        background: linear-gradient(90deg, #1e293b 0%, #0f4c5c 55%, #1d4ed8 100%);
        color: #ffffff;
        padding: 12px 18px;
        border-radius: 8px;
        margin-bottom: 10px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
    }
    .qgis-topbar h2 {
        margin: 0;
        font-size: 1.25rem;
        font-weight: 700;
        color: #ffffff;
    }
    .qgis-topbar .meta {
        font-size: 0.80rem;
        color: #e2e8f0;
        font-family: Consolas, monospace;
        background: rgba(255,255,255,0.12);
        padding: 4px 10px;
        border-radius: 6px;
    }
    .qgis-statusbar {
        background: #f1f5f9;
        color: #0f172a;
        border: 1px solid #cbd5e1;
        border-top: none;
        border-radius: 0 0 6px 6px;
        padding: 5px 12px;
        font-family: Consolas, monospace;
        font-size: 0.78rem;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: -12px;
        margin-bottom: 10px;
    }
    .layer-row {
        display: flex;
        align-items: center;
        gap: 7px;
        font-size: 0.83rem;
        padding: 2px 0;
    }
    .swatch {
        display: inline-block;
        width: 13px;
        height: 13px;
        border-radius: 2px;
        border: 1px solid #334155;
        flex-shrink: 0;
    }
    div[data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(100,116,139,0.25);
        border-left: 4px solid #0284c7;
        border-radius: 8px;
        padding: 8px 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASEMAPS = {
    "Google Maps Style (Vector thuần — offline, nét nhất)": None,
    "CartoDB Voyager (Giống Google Maps — có tên đường)": {
        "tiles": "https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png",
        "attr": "© OpenStreetMap contributors © CARTO",
        "max_zoom": 20,
    },
    "OpenStreetMap (Đường phố chi tiết VN)": {
        "tiles": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        "attr": "© OpenStreetMap contributors",
        "max_zoom": 19,
    },
    "Esri World Street (ArcGIS)": {
        "tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        "attr": "Tiles © Esri",
        "max_zoom": 18,
    },
    "Esri Satellite (Ảnh vệ tinh)": {
        "tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "attr": "Tiles © Esri, Maxar",
        "max_zoom": 18,
    },
    "Nền trắng QGIS (Vector thuần)": None,
}

GI_COLORS = {
    "Hot Spot (99%)": "#b91c1c",
    "Hot Spot (95%)": "#ef4444",
    "Hot Spot (90%)": "#fdba74",
    "Không có ý nghĩa": "#e2e8f0",
    "Cold Spot (90%)": "#93c5fd",
    "Cold Spot (95%)": "#3b82f6",
    "Cold Spot (99%)": "#1d4ed8",
}

QUAD_COLORS = {
    "HH (Điểm nóng - Cụm cao)": "#dc2626",
    "LH (Thấp cạnh vùng cao)": "#f59e0b",
    "LL (Điểm lạnh - Cụm thấp)": "#2563eb",
    "HL (Cao đơn lẻ)": "#7c3aed",
}


def make_pin_icon(pin_style="hospital", height=32, color="#ea4335"):
    """Tạo DivIcon ghim địa chỉ Google Maps có mũi nhọn neo đúng tọa độ."""
    width = max(16, int(round(height * 32 / 42)))
    if pin_style == "hospital":
        inner = (
            '<circle cx="16" cy="14.5" r="7.2" fill="#ffffff"/>'
            f'<rect x="14.4" y="10.2" width="3.2" height="8.6" rx="0.6" fill="{color}"/>'
            f'<rect x="11.7" y="12.9" width="8.6" height="3.2" rx="0.6" fill="{color}"/>'
        )
    else:
        inner = (
            '<circle cx="16" cy="14.5" r="5.4" fill="#ffffff"/>'
            '<circle cx="16" cy="14.5" r="2.6" fill="#b31412"/>'
        )
    svg = (
        f'<svg viewBox="0 0 32 42" width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">'
        '<ellipse cx="16" cy="39.5" rx="6.2" ry="2.1" fill="rgba(0,0,0,0.26)"/>'
        '<path d="M16 1.5C8.5 1.5 2.5 7.5 2.5 15c0 9.6 11.7 21.8 12.8 23.1.4.4 1 .4 1.4 0 '
        'C17.8 36.8 29.5 24.6 29.5 15 29.5 7.5 23.5 1.5 16 1.5z" '
        f'fill="{color}" stroke="#ffffff" stroke-width="1.8"/>'
        f'{inner}</svg>'
    )
    anchor_x = int(round(width * 0.5))
    anchor_y = int(round(height * (38.5 / 42.0)))
    return folium.DivIcon(html=svg, icon_size=(width, height), icon_anchor=(anchor_x, anchor_y))


# ================= NẠP DỮ LIỆU SQLITE & GEOPACKAGE =================
@st.cache_resource
def load_epi_sqlite():
    build_database(DB_PATH, force_rebuild=False)
    conn = sqlite3.connect(DB_PATH)
    try:
        hex_df = pd.read_sql("SELECT * FROM hex_cells", conn)
        hosp_df = pd.read_sql("SELECT * FROM hospitals", conn)
        cases_df = pd.read_sql("SELECT * FROM epidemic_cases", conn)
        nodes_df = pd.read_sql("SELECT * FROM road_nodes", conn)
        edges_df = pd.read_sql("SELECT * FROM road_edges", conn)
    finally:
        conn.close()

    hex_gdf = gpd.GeoDataFrame(hex_df, geometry=gpd.GeoSeries.from_wkt(hex_df["geom_wkt"]), crs=WGS84)
    hosp_gdf = gpd.GeoDataFrame(hosp_df, geometry=gpd.GeoSeries.from_wkt(hosp_df["geom_wkt"]), crs=WGS84)
    cases_gdf = gpd.GeoDataFrame(cases_df, geometry=gpd.GeoSeries.from_wkt(cases_df["geom_wkt"]), crs=WGS84)
    nodes_gdf = gpd.GeoDataFrame(nodes_df, geometry=gpd.GeoSeries.from_wkt(nodes_df["geom_wkt"]), crs=WGS84)
    edges_gdf = gpd.GeoDataFrame(edges_df, geometry=gpd.GeoSeries.from_wkt(edges_df["geom_wkt"]), crs=WGS84)
    base_g, _, _ = load_network(DB_PATH)
    return hex_gdf, hosp_gdf, cases_gdf, nodes_gdf, edges_gdf, base_g


@st.cache_data
def load_osm_gpkg(mtime_key):
    if not os.path.exists(GPKG_PATH):
        return None
    try:
        layers_available = set(gpd.list_layers(GPKG_PATH)["name"].tolist())
    except Exception:
        layers_available = {"boundary", "roads", "urban_blocks", "healthcare_pts", "buildings"}

    def _safe_read(name):
        if name not in layers_available:
            return gpd.GeoDataFrame(geometry=[], crs=UTM48N)
        try:
            gdf = gpd.read_file(GPKG_PATH, layer=name)
            if gdf.crs is None:
                gdf = gdf.set_crs(UTM48N)
            return gdf.to_crs(UTM48N)
        except Exception:
            return gpd.GeoDataFrame(geometry=[], crs=UTM48N)

    report = {}
    if os.path.exists(REPORT_PATH):
        try:
            with open(REPORT_PATH, "r", encoding="utf-8") as f:
                report = json.load(f)
        except Exception:
            report = {}

    return {
        "boundary": _safe_read("boundary"),
        "roads": _safe_read("roads"),
        "urban_blocks": _safe_read("urban_blocks"),
        "healthcare_pts": _safe_read("healthcare_pts"),
        "buildings": _safe_read("buildings"),
        "report": report,
    }


def _add_folium_basemap(fmap, basemap_label, bg_color="#f1f3f4", fallback_tiles=False):
    if BASEMAPS[basemap_label] is None:
        if fallback_tiles:
            cfg = BASEMAPS["CartoDB Voyager (Giống Google Maps — có tên đường)"]
            folium.TileLayer(
                tiles=cfg["tiles"],
                attr=cfg["attr"],
                name="CartoDB Voyager (nền phụ)",
                max_zoom=cfg["max_zoom"],
                show=True,
            ).add_to(fmap)
            return
        fill_bg = "#f1f3f4" if "Google Maps" in basemap_label else bg_color
        fmap.get_root().header.add_child(
            folium.Element(f"<style>.leaflet-container {{ background: {fill_bg} !important; }}</style>")
        )
        return
    cfg = BASEMAPS[basemap_label]
    folium.TileLayer(
        tiles=cfg["tiles"],
        attr=cfg["attr"],
        name=basemap_label,
        max_zoom=cfg["max_zoom"],
        show=True,
    ).add_to(fmap)


def _compact_4326_json(gdf_utm, cols, simplify_m=0.0):
    if gdf_utm is None or gdf_utm.empty:
        return None
    sub = gdf_utm[cols + ["geometry"]].copy()
    sub = sub[~sub.geometry.is_empty]
    sub = sub[sub.geometry.notna()]
    if sub.empty:
        return None
    if simplify_m > 0:
        sub["geometry"] = sub.geometry.simplify(simplify_m, preserve_topology=True)
        sub = sub[~sub.geometry.is_empty]
        sub = sub[sub.geometry.notna()]
        if sub.empty:
            return None
    sub = sub.to_crs(WGS84)
    sub["geometry"] = set_precision(sub.geometry.to_numpy(), grid_size=1e-5)
    sub = sub[~sub.geometry.is_empty]
    sub = sub[sub.geometry.notna()]
    if sub.empty:
        return None
    return json.loads(sub.to_json())


def _run_spatial_query(mode, bld_utm, hc_utm, hex_gi_utm, target_hosp_name, radius_m, clicked_ll=None):
    t0 = time.perf_counter()
    if bld_utm is None or bld_utm.empty:
        return gpd.GeoDataFrame(geometry=[], crs=UTM48N), None, 0.0

    hosp_only = hc_utm[hc_utm["amenity"] == "hospital"] if not hc_utm.empty else hc_utm
    q_geom = None
    if mode == "Quanh 1 Bệnh viện cụ thể (Buffer)" and not hosp_only.empty:
        hit = hosp_only[hosp_only["name"].fillna("").astype(str) == str(target_hosp_name)]
        if not hit.empty:
            q_geom = hit.geometry.iloc[0].buffer(radius_m)
    elif mode == "Quanh TẤT CẢ Bệnh viện cấp cứu (Buffer)" and not hosp_only.empty:
        q_geom = unary_union(hosp_only.geometry.buffer(radius_m).tolist())
    elif mode == "Trong Điểm nóng dịch Gi* (≥ 95%)":
        hot = hex_gi_utm[hex_gi_utm["gi_class"].isin(["Hot Spot (99%)", "Hot Spot (95%)"])]
        if not hot.empty:
            q_geom = unary_union(hot.geometry.tolist())
    elif mode == "Click điểm bất kỳ trên bản đồ" and clicked_ll is not None:
        trans = Transformer.from_crs(WGS84, UTM48N, always_xy=True)
        px, py = trans.transform(clicked_ll[1], clicked_ll[0])
        q_geom = Point(px, py).buffer(radius_m)

    if q_geom is None or q_geom.is_empty:
        return gpd.GeoDataFrame(geometry=[], crs=UTM48N), None, 0.0

    tree = STRtree(bld_utm.geometry.to_numpy())
    idxs = tree.query(q_geom, predicate="intersects")
    matched = bld_utm.iloc[sorted(set(int(i) for i in idxs))].copy()
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return matched, q_geom, ms

@st.cache_data
def _read_file_bytes(path_str, mtime_key):
    with open(path_str, "rb") as f:
        return f.read()


@st.cache_data
def _cached_tab5_metrics(db_mtime_key, _hosp_gdf, _cases_gdf, _hex_utm_gdf):
    crs_r = compare_crs_distance_error(_hosp_gdf)
    bm_r = benchmark_strtree(_cases_gdf.to_crs(UTM48N), _hex_utm_gdf, sample_n=450)
    return crs_r, bm_r
# ================= KHỞI TẠO DỮ LIỆU =================
hex_base, hosp_sql_gdf, cases_all, nodes_gdf, edges_sql_gdf, base_graph = load_epi_sqlite()
gpkg_mtime = os.path.getmtime(GPKG_PATH) if os.path.exists(GPKG_PATH) else 0.0
osm_data = load_osm_gpkg(gpkg_mtime)
has_osm = (
    osm_data is not None
    and not osm_data["roads"].empty
    and not osm_data["boundary"].empty
)

feat_badge = (
    f"OSM Vector: {osm_data['report'].get('total_features', 0):,} đối tượng"
    if has_osm
    else "Chưa nạp GPKG OpenStreetMap — nhấn tải ở thanh bên"
)
st.markdown(
    f"""
    <div class="qgis-topbar">
        <h2>🏥 EpiCare-GIS Hà Nội — QGIS Vector Studio Edition</h2>
        <div class="meta">CRS: EPSG:32648 (UTM 48N)  |  {feat_badge}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ================= SIDEBAR: QUẢN LÝ LỚP KIỂU QGIS =================
with st.sidebar:
    st.header("📦 Nguồn Vector OpenStreetMap")
    if has_osm:
        rep = osm_data.get("report", {})
        lyr_meta = rep.get("layers", {})
        st.success(
            f"**Đã nạp GeoPackage thật** (`{rep.get('gpkg_size_mb', 0)} MB`)\n\n"
            f"• Đường/ngõ: `{lyr_meta.get('roads', 0):,}`\n"
            f"• Khối đô thị/BV/CV/Hồ: `{lyr_meta.get('urban_blocks', 0):,}`\n"
            f"• Khối nhà (`KhoiNhaVaNha`): `{lyr_meta.get('buildings', 0):,}`\n"
            f"• Cơ sở y tế: `{lyr_meta.get('healthcare_pts', 0):,}` (`{lyr_meta.get('hospitals_only', 0)}` BV)"
        )
    else:
        st.warning("Chưa có `data/epicare_hanoi_osm.gpkg`. Nhấn nút dưới để tải toàn bộ đường phố, khối nhà & bệnh viện thật của Hà Nội!")

    dl_zone = st.selectbox(
        "Phạm vi tải OSM",
        ["core (Đống Đa-Ba Đình-Hoàn Kiếm, ~26 km²)", "wide (Mở rộng Cầu Giấy-Thanh Xuân, ~57 km²)"],
    )
    zone_key = "core" if dl_zone.startswith("core") else "wide"
    if st.button("🚀 Tải dữ liệu Vector thực từ OpenStreetMap", width="stretch"):
        with st.status("Đang chạy ETL OpenStreetMap → GeoPackage EPSG:32648...", expanded=True) as status:
            try:
                rep = run_osm_pipeline(zone=zone_key, include_buildings=True, log_fn=lambda m: st.write(m))
                status.update(label=f"Hoàn tất! Đã lưu {rep['total_features']:,} đối tượng vector.", state="complete")
                st.cache_data.clear()
                st.rerun()
            except Exception as exc:
                status.update(label=f"Lỗi tải Overpass: {exc}", state="error")

    st.divider()
    st.header("🗂️ Layers Panel (Kiểu QGIS)")
    basemap_label = st.selectbox("Nền bản đồ", list(BASEMAPS.keys()), index=0)
    visual_theme = st.radio(
        "Bảng màu hiển thị Vector",
        [
            "Google Maps — Hiện đại (Xám kem / Vàng cam)",
            "Hình 3.2 — Đô thị (Xanh lá / Tím / Hồng)",
            "Ảnh QGIS 2 — Khối nhà Xanh & Ghim đỏ",
        ],
        index=0,
    )
    is_gmaps_theme = "Google Maps" in visual_theme
    is_cad_theme = "Hình 3.2" in visual_theme
    active_style_mode = "google_maps" if is_gmaps_theme else ("urban_cad" if is_cad_theme else "building_query")

    pin_choice = st.radio(
        "Kiểu icon địa chỉ bệnh viện",
        ["Ghim đỏ + Chữ thập y tế", "Ghim địa chỉ tròn Google Maps"],
        horizontal=True,
    )
    pin_style_key = "hospital" if "Chữ thập" in pin_choice else "pin"
    show_hosp_labels = st.checkbox("Hiện tên bệnh viện lớn trên bản đồ", value=True)

    st.markdown('<div class="layer-row"><span class="swatch" style="background:#ea4335;border-radius:50%;"></span><b>CoSoYTe_CapCuu</b> (Ghim địa chỉ)</div>', unsafe_allow_html=True)
    lyr_pts = st.checkbox("Hiển thị CoSoYTe_CapCuu", value=True)
    st.markdown('<div class="layer-row"><span class="swatch" style="background:#facc15;"></span><b>KetQua_SpatialQuery</b> (Tô vàng)</div>', unsafe_allow_html=True)
    lyr_query = st.checkbox("Hiển thị KetQua_SpatialQuery", value=True)

    hosp_sw = "#fde2e4" if is_gmaps_theme else "#f49cb8"
    blk_sw = "#e8eaed" if is_gmaps_theme else "#8b4e9e"
    rd_sw = "#fdd663" if is_gmaps_theme else "#5b9a68"
    bld_col_sw = "#dfe3e8" if is_gmaps_theme else ("#374151" if is_cad_theme else "#2c7fb8")

    st.markdown(f'<div class="layer-row"><span class="swatch" style="background:{hosp_sw};"></span><b>BenhVien_YTe</b></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="layer-row"><span class="swatch" style="background:{blk_sw};"></span><b>KhuChucNang_DoThi</b></div>', unsafe_allow_html=True)
    lyr_blocks = st.checkbox("Hiển thị Khối đô thị / BV / CV / Hồ", value=True)
    st.markdown(f'<div class="layer-row"><span class="swatch" style="background:{rd_sw};"></span><b>MangLuoiGiaoThong</b></div>', unsafe_allow_html=True)
    lyr_roads = st.checkbox("Hiển thị Mạng đường & ngõ", value=True)
    st.markdown(f'<div class="layer-row"><span class="swatch" style="background:{bld_col_sw};"></span><b>KhoiNhaVaNha</b> (OSM thật)</div>', unsafe_allow_html=True)
    lyr_buildings = st.checkbox("Hiển thị Khối nhà thật", value=True)
    max_bldg_web = st.slider(
        "Giới hạn khối nhà trên WebGIS tương tác",
        1000,
        15000,
        6500,
        step=500,
        help="Chế độ Bản in QGIS 300 DPI luôn vẽ 100% toàn bộ khối nhà!",
    )
    if BASEMAPS[basemap_label] is not None:
        st.caption("💡 Khi dùng nền ảnh (CartoDB / OSM / Esri), lớp đường & khối nhà vector sẽ tạm ẩn trên WebGIS để giữ rõ tên đường. Chuyển sang **Bản in QGIS 300 DPI** vẫn vẽ đầy đủ 100%.")

    st.divider()
    st.header("🦠 Tham số Dịch tễ (Tab 2)")
    disease_opts = ["Tất cả nhóm bệnh"] + sorted(cases_all["disease"].unique().tolist())
    sel_disease = st.selectbox("Nhóm bệnh theo dõi", disease_opts)
    week_range = st.slider("Tuần dịch", 1, 12, (6, 10))
    metric_mode = st.radio("Chỉ số phân tích lục giác", ["Tỷ lệ mắc / 10.000 dân", "Tổng số ca"])
    dist_thresh = st.slider("Ngưỡng lân cận W (m)", 1800, 4500, 2300, step=100)
    idw_power = st.slider("Bậc nội suy Raster IDW", 1.0, 4.0, 2.0, step=0.5)

# ================= PHÂN TÍCH DỊCH TỄ =================
cases_flt = cases_all[(cases_all["week"] >= week_range[0]) & (cases_all["week"] <= week_range[1])].copy()
if sel_disease != "Tất cả nhóm bệnh":
    cases_flt = cases_flt[cases_flt["disease"] == sel_disease].copy()

counts_by_cell = cases_flt.groupby("cell_id").size().rename("case_count")
hex_4326 = hex_base.merge(counts_by_cell, on="cell_id", how="left")
hex_4326["case_count"] = hex_4326["case_count"].fillna(0).astype(int)
hex_4326["rate_per_10k"] = np.round(hex_4326["case_count"] * 10000.0 / hex_4326["population"].clip(lower=1), 2)
active_col = "rate_per_10k" if metric_mode == "Tỷ lệ mắc / 10.000 dân" else "case_count"

hex_utm = hex_4326.to_crs(UTM48N)
hex_gi_utm = compute_getis_ord_gi_star(hex_utm, active_col, threshold_m=dist_thresh)
cents = hex_gi_utm.geometry.centroid
xy_hex = np.column_stack((cents.x.to_numpy(), cents.y.to_numpy()))
w_moran = build_distance_weights(xy_hex, threshold_m=dist_thresh, include_self=False, row_standardize=True)
moran_res = compute_moran_i(hex_gi_utm[active_col].to_numpy(), w_moran, n_perm=299)
hex_gi_utm["moran_z"] = np.round(moran_res["z_vals"], 3)
hex_gi_utm["moran_lag"] = np.round(moran_res["lag_z"], 3)
hex_gi_utm["moran_quad"] = classify_moran_quadrants(moran_res["z_vals"], moran_res["lag_z"])
hex_gi_4326 = hex_gi_utm.to_crs(WGS84)

# ================= 5 TABS CHÍNH =================
tab_qgis, tab_epi, tab_route, tab_ahp, tab_db = st.tabs([
    "🖥️ QGIS Vector Studio & Truy vấn Không gian",
    "🦠 Dịch tễ (Gi* / Moran's I / IDW)",
    "🚑 Điều phối Cấp cứu (Dijkstra)",
    "🎯 Quy hoạch Trạm Dã chiến (AHP)",
    "🗄️ CSDL SQL, R-Tree & Xuất QGIS",
])

# ----------------- TAB 1: QGIS VECTOR STUDIO -----------------
with tab_qgis:
    if not has_osm:
        st.info(
            "👉 **Để hiển thị hàng chục nghìn khối nhà, đường ngõ & bệnh viện thật giống 2 ảnh mẫu QGIS**, "
            "hãy bấm nút **`🚀 Tải dữ liệu Vector thực từ OpenStreetMap`** ở thanh bên trái "
            "(hoặc chạy lệnh `python osm_vector_pipeline.py --zone core` trong Terminal)."
        )
        fallback_r = edges_sql_gdf.to_crs(UTM48N).rename(columns={"road_name": "name"})
        fallback_r["road_class"] = fallback_r["road_class"].map({
            "Vành đai": "TrucChinh", "Cầu vượt sông": "TrucChinh",
            "Trục chính": "DuongGom", "Nội đô": "DuongNoiDo",
        }).fillna("DuongNoiDo")
        boundary_utm = gpd.GeoDataFrame(geometry=[unary_union(hex_utm.geometry.tolist()).envelope], crs=UTM48N)
        roads_utm = fallback_r
        blocks_utm = gpd.GeoDataFrame(geometry=[], crs=UTM48N)
        buildings_utm = gpd.GeoDataFrame(geometry=[], crs=UTM48N)
        hc_pts_utm = hosp_sql_gdf.to_crs(UTM48N).assign(amenity="hospital")
    else:
        boundary_utm = osm_data["boundary"]
        roads_utm = osm_data["roads"]
        blocks_utm = osm_data["urban_blocks"]
        buildings_utm = osm_data["buildings"]
        hc_pts_utm = osm_data["healthcare_pts"]

    qc1, qc2, qc3, qc4 = st.columns([1.6, 1.5, 1.2, 1.3])
    with qc1:
        sq_mode = st.selectbox(
            "🔍 Chế độ Truy vấn Không gian (STRtree)",
            [
                "Quanh 1 Bệnh viện cụ thể (Buffer)",
                "Quanh TẤT CẢ Bệnh viện cấp cứu (Buffer)",
                "Trong Điểm nóng dịch Gi* (≥ 95%)",
                "Click điểm bất kỳ trên bản đồ",
            ],
        )
    hosp_only_df = (
        hc_pts_utm[hc_pts_utm["amenity"] == "hospital"]
        if not hc_pts_utm.empty
        else gpd.GeoDataFrame(geometry=[], crs=UTM48N)
    )
    hosp_names = (
        sorted(n.strip() for n in hosp_only_df["name"].dropna().astype(str).unique() if n.strip())
        if not hosp_only_df.empty
        else []
    ) or ["Không có"]
    with qc2:
        default_h_idx = next((i for i, nm in enumerate(hosp_names) if "Bạch Mai" in nm), 0)
        sel_hosp_sq = st.selectbox("Bệnh viện tâm truy vấn", hosp_names, index=default_h_idx, disabled="1 Bệnh viện" not in sq_mode)
    with qc3:
        sq_radius_m = st.slider("Bán kính vùng đệm (m)", 150, 1500, 450, step=50, disabled="Điểm nóng" in sq_mode)
    with qc4:
        view_mode = st.radio("Chế độ kết xuất", ["WebGIS tương tác", "Bản in QGIS 300 DPI"], horizontal=True)

    clicked_pt = st.session_state.get("sq_clicked_pt")
    if sq_mode == "Click điểm bất kỳ trên bản đồ" and clicked_pt is None:
        st.info("👆 Hãy click vào một vị trí bất kỳ trên bản đồ bên dưới để dựng vùng đệm và truy vấn khối nhà.")
    matched_bld_utm, q_geom_utm, sq_ms = _run_spatial_query(
        sq_mode, buildings_utm, hc_pts_utm, hex_gi_utm, sel_hosp_sq, sq_radius_m, clicked_ll=clicked_pt
    )

    m_area_ha = round(matched_bld_utm["area_m2"].sum() / 10000.0, 2) if not matched_bld_utm.empty else 0.0
    est_pop = int((matched_bld_utm["area_m2"].sum() * 2.0) / 28.0) if not matched_bld_utm.empty else 0
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Đối tượng khớp Spatial Query", f"{len(matched_bld_utm):,}", f"{sq_ms:.2f} ms (STRtree)")
    s2.metric("Tổng diện tích sàn trệt", f"{m_area_ha:.2f} ha")
    s3.metric("Dân số ước tính bị ảnh hưởng", f"~{est_pop:,} người", "Hệ số 2 tầng / 28 m²")
    s4.metric("Cơ sở y tế trong vùng OSM", f"{len(hc_pts_utm):,}", f"{len(hosp_only_df)} bệnh viện")

    b_bounds_4326 = boundary_utm.to_crs(WGS84).total_bounds
    center_lat = float((b_bounds_4326[1] + b_bounds_4326[3]) / 2.0)
    center_lon = float((b_bounds_4326[0] + b_bounds_4326[2]) / 2.0)

    if view_mode == "Bản in QGIS 300 DPI":
        default_titles = {
            "google_maps": "BẢN ĐỒ Y TẾ & HẠ TẦNG ĐÔ THỊ HÀ NỘI (PHONG CÁCH GOOGLE MAPS)",
            "urban_cad": "BẢN ĐỒ ĐÔ THỊ & HẠ TẦNG Y TẾ HÀ NỘI (PHONG CÁCH HÌNH 3.2)",
            "building_query": "BẢN ĐỒ KHỐI NHÀ & TRUY VẤN KHÔNG GIAN Y TẾ HÀ NỘI",
        }
        c_t1, c_t2 = st.columns([2.2, 1.0])
        with c_t1:
            map_title = st.text_input("Tiêu đề khung bản in QGIS", value=default_titles[active_style_mode])
        with c_t2:
            print_dpi = st.select_slider("Độ phân giải xuất ảnh (DPI)", options=[180, 220, 300], value=300)

        with st.spinner(f"Đang kết xuất 100% vector thật ở {print_dpi} DPI..."):
            png_bytes = render_qgis_print_layout(
                style_mode=active_style_mode,
                boundary_utm=boundary_utm,
                roads_utm=roads_utm,
                blocks_utm=blocks_utm,
                buildings_utm=buildings_utm,
                hc_pts_utm=hc_pts_utm,
                query_bld_utm=matched_bld_utm,
                buffer_geom_utm=q_geom_utm,
                title_text=map_title,
                subtitle_text=(
                    f"Hệ quy chiếu: EPSG:32648 (UTM 48N) · Chế độ: {sq_mode} · "
                    f"Khớp: {len(matched_bld_utm):,} khối nhà"
                ),
                dpi=print_dpi,
                show_roads=lyr_roads,
                show_blocks=lyr_blocks,
                show_buildings=lyr_buildings,
                show_query=lyr_query,
                show_pts=lyr_pts,
                pin_style=pin_style_key,
                show_labels=show_hosp_labels,
            )
        st.image(png_bytes, width="stretch")
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            f"🖼️ Tải ảnh bản in PNG ({print_dpi} DPI) cho Word / Slide",
            data=png_bytes,
            file_name=f"epicare_hanoi_{active_style_mode}_{print_dpi}dpi.png",
            mime="image/png",
            width="stretch",
        )
        if not matched_bld_utm.empty:
            dl2.download_button(
                "⬇️ Tải lớp KetQua_SpatialQuery (.geojson)",
                data=matched_bld_utm.to_crs(WGS84).to_json().encode("utf-8"),
                file_name="KetQua_SpatialQuery.geojson",
                mime="application/geo+json",
                width="stretch",
            )
    else:
        is_tile_bm = BASEMAPS[basemap_label] is not None
        is_click_active = sq_mode == "Click điểm bất kỳ trên bản đồ" and clicked_pt is not None
        m_qgis = folium.Map(
            location=[clicked_pt[0], clicked_pt[1]] if is_click_active else [center_lat, center_lon],
            zoom_start=14 if is_click_active else 13,
            tiles=None,
            control_scale=True,
            prefer_canvas=True,
        )
        _add_folium_basemap(m_qgis, basemap_label, bg_color="#f1f3f4" if is_gmaps_theme else "#ffffff")
        Fullscreen(position="topleft").add_to(m_qgis)
        MeasureControl(position="topleft", primary_length_unit="meters", primary_area_unit="sqmeters").add_to(m_qgis)
        if is_tile_bm:
            MiniMap(toggle_display=True, position="bottomright", zoom_level_offset=-4).add_to(m_qgis)

        # Khi dùng nền ảnh (CartoDB Voyager / OSM / Esri), chỉ phủ nhẹ vùng bệnh viện để giữ rõ tên đường Việt
        if lyr_blocks and blocks_utm is not None and not blocks_utm.empty:
            b_order = {"KhuChucNang_Tim": 0, "CongVien_CayXanh": 1, "MatNuoc": 2, "BenhVien_YTe": 3}
            blk_src = blocks_utm[blocks_utm["block_type"] == "BenhVien_YTe"] if is_tile_bm else blocks_utm
            if not blk_src.empty:
                blk_sorted = blk_src.copy()
                blk_sorted["_ord"] = blk_sorted["block_type"].map(lambda x: b_order.get(x, 0))
                blk_sorted = blk_sorted.sort_values("_ord")
                blk_json = _compact_4326_json(blk_sorted, ["name", "block_type", "category"], simplify_m=1.2)
                if blk_json:
                    if is_gmaps_theme:
                        b_styles = {
                            "MatNuoc": ("#aadaff", "#7ab8f5", 0.7),
                            "CongVien_CayXanh": ("#c6e5b1", "#a5d697", 0.5),
                            "KhuChucNang_Tim": ("#e8eaed", "#dadce0", 0.4),
                            "BenhVien_YTe": ("#fde2e4", "#f28b82", 1.0),
                        }
                    elif is_cad_theme:
                        b_styles = {
                            "MatNuoc": ("#b8ddf8", "#4a90c2", 0.8),
                            "CongVien_CayXanh": ("#d6f0d1", "#5f9a66", 0.7),
                            "KhuChucNang_Tim": ("#8b4e9e", "#4a235a", 0.9),
                            "BenhVien_YTe": ("#f49cb8", "#881337", 1.2),
                        }
                    else:
                        b_styles = {
                            "MatNuoc": ("#e0f2fe", "#93c5fd", 0.7),
                            "CongVien_CayXanh": ("#f1f5f9", "#cbd5e1", 0.4),
                            "KhuChucNang_Tim": ("#e2e8f0", "#cbd5e1", 0.4),
                            "BenhVien_YTe": ("#fce7f3", "#db2777", 0.8),
                        }
                    fill_op = 0.28 if is_tile_bm else 0.92

                    def _style_block(feat, palette=b_styles, fo=fill_op):
                        bt = feat["properties"].get("block_type", "KhuChucNang_Tim")
                        fc, ec, lw = palette.get(bt, ("#e8eaed", "#dadce0", 0.5))
                        return {"fillColor": fc, "color": ec, "weight": lw, "fillOpacity": fo}

                    folium.GeoJson(
                        blk_json,
                        name="KhuChucNang_DoThi / BenhVien_YTe",
                        style_function=_style_block,
                        tooltip=folium.GeoJsonTooltip(
                            fields=["name", "block_type", "category"],
                            aliases=["Tên:", "Nhóm lớp:", "Chi tiết OSM:"],
                        ),
                    ).add_to(m_qgis)

        # Chỉ vẽ đè khối nhà & mạng đường khi dùng nền vector thuần
        if not is_tile_bm and lyr_buildings and buildings_utm is not None and not buildings_utm.empty:
            bld_web = buildings_utm.nlargest(min(max_bldg_web, len(buildings_utm)), "area_m2")
            bld_json = _compact_4326_json(bld_web, ["name", "building_type"], simplify_m=0.8)
            if bld_json:
                b_fc = "#dfe3e8" if is_gmaps_theme else ("#374151" if is_cad_theme else "#2c7fb8")
                b_ec = "#c7ced6" if is_gmaps_theme else ("#111827" if is_cad_theme else "#1d5a8a")
                folium.GeoJson(
                    bld_json,
                    name=f"KhoiNhaVaNha ({len(bld_web):,}/{len(buildings_utm):,})",
                    style_function=lambda _, fc=b_fc, ec=b_ec: {
                        "fillColor": fc,
                        "color": ec,
                        "weight": 0.35,
                        "fillOpacity": 0.90,
                    },
                ).add_to(m_qgis)

        if not is_tile_bm and lyr_roads and roads_utm is not None and not roads_utm.empty:
            if is_gmaps_theme:
                fg_gmaps_roads = folium.FeatureGroup(name="MangLuoiGiaoThong (Google Maps)", show=True)
                minor_rd = roads_utm[roads_utm["road_class"].isin(["NgoHem", "DuongNoiDo"])]
                minor_json = _compact_4326_json(minor_rd, ["name", "road_class"], simplify_m=1.2)
                if minor_json:
                    folium.GeoJson(
                        minor_json,
                        style_function=lambda f: {
                            "color": "#ffffff",
                            "weight": 1.1 if f["properties"].get("road_class") == "NgoHem" else 2.0,
                            "opacity": 0.96,
                        },
                    ).add_to(fg_gmaps_roads)

                major_rd = roads_utm[roads_utm["road_class"].isin(["DuongGom", "TrucChinh"])]
                major_json = _compact_4326_json(major_rd, ["name", "road_class"], simplify_m=1.0)
                if major_json:
                    folium.GeoJson(
                        major_json,
                        style_function=lambda f: {
                            "color": "#d9922b" if f["properties"].get("road_class") == "TrucChinh" else "#e0c068",
                            "weight": 5.6 if f["properties"].get("road_class") == "TrucChinh" else 3.8,
                            "opacity": 0.95,
                        },
                    ).add_to(fg_gmaps_roads)
                    folium.GeoJson(
                        major_json,
                        style_function=lambda f: {
                            "color": "#fdd663" if f["properties"].get("road_class") == "TrucChinh" else "#fff2a8",
                            "weight": 3.8 if f["properties"].get("road_class") == "TrucChinh" else 2.4,
                            "opacity": 1.0,
                        },
                        tooltip=folium.GeoJsonTooltip(fields=["name", "road_class"], aliases=["Đường:", "Cấp đường:"]),
                    ).add_to(fg_gmaps_roads)
                fg_gmaps_roads.add_to(m_qgis)
            else:
                rd_subset = roads_utm if is_cad_theme else roads_utm[roads_utm["road_class"].isin(["TrucChinh", "DuongGom"])]
                rd_json = _compact_4326_json(rd_subset, ["name", "road_class"], simplify_m=1.2)
                if rd_json:
                    r_palette = (
                        {
                            "NgoHem": ("#94c49b", 0.85),
                            "DuongNoiDo": ("#6fa878", 1.35),
                            "DuongGom": ("#4b8b55", 2.1),
                            "TrucChinh": ("#2b6a37", 3.0),
                        }
                        if is_cad_theme
                        else {
                            "NgoHem": ("#e2e8f0", 0.6),
                            "DuongNoiDo": ("#cbd5e1", 0.9),
                            "DuongGom": ("#94a3b8", 1.4),
                            "TrucChinh": ("#64748b", 2.0),
                        }
                    )
                    folium.GeoJson(
                        rd_json,
                        name="MangLuoiGiaoThong",
                        style_function=lambda f, pal=r_palette: {
                            "color": pal.get(f["properties"].get("road_class", "DuongNoiDo"), ("#6fa878", 1.2))[0],
                            "weight": pal.get(f["properties"].get("road_class", "DuongNoiDo"), ("#6fa878", 1.2))[1],
                            "opacity": 0.92,
                        },
                    ).add_to(m_qgis)

        if lyr_query and q_geom_utm is not None and not q_geom_utm.is_empty:
            q_buf_4326 = gpd.GeoSeries([q_geom_utm], crs=UTM48N).to_crs(WGS84)
            folium.GeoJson(
                json.loads(q_buf_4326.to_json()),
                name="Vùng đệm truy vấn",
                style_function=lambda _: {
                    "fillColor": "#fef08a",
                    "color": "#ea4335",
                    "weight": 1.8,
                    "dashArray": "6, 5",
                    "fillOpacity": 0.14,
                },
            ).add_to(m_qgis)

        if lyr_query and not matched_bld_utm.empty:
            q_web = matched_bld_utm.nlargest(min(8000, len(matched_bld_utm)), "area_m2")
            q_json = _compact_4326_json(q_web, ["name", "area_m2"], simplify_m=0.6)
            if q_json:
                folium.GeoJson(
                    q_json,
                    name=f"KetQua_SpatialQuery ({len(matched_bld_utm):,})",
                    style_function=lambda _: {
                        "fillColor": "#facc15",
                        "color": "#d97706",
                        "weight": 0.75,
                        "fillOpacity": 0.92,
                    },
                    tooltip=folium.GeoJsonTooltip(
                        fields=["name", "area_m2"],
                        aliases=["Công trình:", "Diện tích (m²):"],
                    ),
                ).add_to(m_qgis)

        if lyr_pts and not hosp_only_df.empty:
            fg_pins = folium.FeatureGroup(name="CoSoYTe_CapCuu (Ghim địa chỉ)", show=True)
            placed_lbl_xy = []
            seen_lbl_names = set()

            # Ưu tiên đúng 1 ghim của bệnh viện đang truy vấn (khớp với tâm vùng đệm)
            hosp_draw = hosp_only_df.copy()
            hosp_draw["_prio"] = 0
            if "1 Bệnh viện" in sq_mode:
                hit_idx = hosp_draw.index[hosp_draw["name"].fillna("").astype(str) == str(sel_hosp_sq)]
                if len(hit_idx) > 0:
                    hosp_draw.loc[hit_idx[0], "_prio"] = 1
            hosp_draw = hosp_draw.sort_values("_prio", ascending=False)

            for _, hr in hosp_draw.iterrows():
                lat_h, lon_h = float(hr["lat"]), float(hr["lon"])
                nm = "" if pd.isna(hr["name"]) else str(hr["name"]).strip()
                tier_txt = str(hr.get("tier", "Bệnh viện"))
                disp_nm = nm or "Bệnh viện (OSM)"
                is_focus = bool(hr["_prio"] == 1)

                folium.Marker(
                    location=[lat_h, lon_h],
                    icon=make_pin_icon(pin_style_key, height=34 if is_focus else 28, color="#b91c1c" if is_focus else "#ea4335"),
                    tooltip=f"📍 {disp_nm} ({tier_txt})",
                    popup=folium.Popup(
                        f"<b>{html.escape(disp_nm)}</b><br>Loại: {html.escape(tier_txt)}<br>"
                        f"Tọa độ WGS84: {lat_h:.5f}, {lon_h:.5f}",
                        max_width=240,
                    ),
                ).add_to(fg_pins)

                if show_hosp_labels and "(OSM)" not in nm and nm:
                    short_nm = (
                        nm.replace("Bệnh viện ", "BV ")
                        .replace("Trung ương", "TW")
                        .replace("Đa khoa ", "ĐK ")
                        .replace("đa khoa ", "ĐK ")
                        .replace("Phòng khám ", "PK ")
                    )
                    if len(short_nm) > 22:
                        short_nm = short_nm[:20] + "…"
                    pt_c = hr.geometry.centroid
                    ux, uy = pt_c.x, pt_c.y
                    can_place = (short_nm.lower() not in seen_lbl_names) and (
                        is_focus or all(np.hypot(ux - px, uy - py) >= 850.0 for px, py in placed_lbl_xy)
                    )
                    if can_place:
                        bg_pill = "rgba(255,255,255,0.88)" if is_focus else "rgba(255,255,255,0.72)"
                        txt_col = "#991b1b" if is_focus else "#b31412"
                        folium.Marker(
                            location=[lat_h, lon_h],
                            z_index_offset=1000 if is_focus else 200,
                            icon=folium.DivIcon(
                                html=(
                                    f'<div style="display:inline-block;width:max-content;white-space:nowrap;'
                                    f'position:absolute;left:0;top:0;pointer-events:none;'
                                    f'font-family:Arial,sans-serif;font-size:{"11.5px" if is_focus else "10px"};'
                                    f'font-weight:700;color:{txt_col};background:{bg_pill};'
                                    f'padding:1px 5px;border-radius:4px;transform:translate(-50%, 5px);'
                                    f'box-shadow:0 1px 2px rgba(0,0,0,0.16);">{html.escape(short_nm)}</div>'
                                ),
                                icon_size=(0, 0),
                                icon_anchor=(0, 0),
                            ),
                        ).add_to(fg_pins)
                        placed_lbl_xy.append((ux, uy))
                        seen_lbl_names.add(short_nm.lower())
            fg_pins.add_to(m_qgis)

        if sq_mode == "Click điểm bất kỳ trên bản đồ" and clicked_pt is not None:
            folium.Marker(
                location=[clicked_pt[0], clicked_pt[1]],
                icon=make_pin_icon("pin", height=32, color="#1a73e8"),
                tooltip=f"Tâm truy vấn click: {clicked_pt[0]:.5f}, {clicked_pt[1]:.5f}",
            ).add_to(m_qgis)

        folium.LayerControl(position="topright", collapsed=True).add_to(m_qgis)

        map_ev = st_folium(
            m_qgis,
            height=600,
            use_container_width=True,
            returned_objects=["last_clicked"] if sq_mode == "Click điểm bất kỳ trên bản đồ" else [],
            key="map_qgis_studio_v3",
        )
        if sq_mode == "Click điểm bất kỳ trên bản đồ" and map_ev and map_ev.get("last_clicked"):
            lc = map_ev["last_clicked"]
            new_ll = (round(lc["lat"], 6), round(lc["lng"], 6))
            if st.session_state.get("sq_clicked_pt") != new_ll:
                st.session_state["sq_clicked_pt"] = new_ll
                st.rerun()

        trans_to_utm = Transformer.from_crs(WGS84, UTM48N, always_xy=True)
        if sq_mode == "Click điểm bất kỳ trên bản đồ" and clicked_pt is not None:
            disp_lat, disp_lon = clicked_pt
        elif "1 Bệnh viện" in sq_mode and not hosp_only_df.empty:
            hit_disp = hosp_only_df[hosp_only_df["name"].fillna("").astype(str) == str(sel_hosp_sq)]
            disp_lat, disp_lon = (
                (float(hit_disp["lat"].iloc[0]), float(hit_disp["lon"].iloc[0]))
                if not hit_disp.empty
                else (center_lat, center_lon)
            )
        else:
            disp_lat, disp_lon = (center_lat, center_lon)
        ux, uy = trans_to_utm.transform(disp_lon, disp_lat)
        st.markdown(
            f"""
            <div class="qgis-statusbar">
                <span><b>Coordinate:</b> {ux:,.0f} E, {uy:,.0f} N</span>
                <span><b>Spatial Index:</b> STRtree ({sq_ms:.2f} ms)</span>
                <span><b>Active Query:</b> {len(matched_bld_utm):,} khối nhà</span>
                <span><b>CRS:</b> EPSG:32648</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        e_c1, e_c2 = st.columns(2)
        e_c1.download_button(
            "🌐 Xuất WebGIS Vector (.html toàn màn hình — chạy mượt 60fps)",
            data=m_qgis.get_root().render().encode("utf-8"),
            file_name="epicare_gmaps_vector_studio.html",
            mime="text/html",
            width="stretch",
        )
        if not matched_bld_utm.empty:
            e_c2.download_button(
                "⬇️ Tải lớp KetQua_SpatialQuery (.geojson)",
                data=matched_bld_utm.to_crs(WGS84).to_json().encode("utf-8"),
                file_name="KetQua_SpatialQuery.geojson",
                mime="application/geo+json",
                width="stretch",
            )

# ----------------- TAB 2: DỊCH TỄ (GI* / MORAN'S I / IDW) -----------------
with tab_epi:
    n_hot99 = int((hex_gi_4326["gi_class"] == "Hot Spot (99%)").sum())
    n_hot95 = int((hex_gi_4326["gi_class"] == "Hot Spot (95%)").sum())
    severe_pct = float((cases_flt["severity"] == "Nặng").mean() * 100.0) if len(cases_flt) > 0 else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Tổng ca (đang lọc)", f"{len(cases_flt):,}", f"Tuần {week_range[0]}–{week_range[1]}")
    k2.metric("Tỷ lệ ca nặng", f"{severe_pct:.1f}%")
    k3.metric("Ô điểm nóng (≥ 95%)", f"{n_hot99 + n_hot95}", f"{n_hot99} ô mức 99%", delta_color="inverse")
    k4.metric("Global Moran's I", f"{moran_res['I']:.3f}", f"p = {moran_res['p_value']:.4f}")
    k5.metric("Bệnh viện / ICU (SQLite)", f"{len(hosp_sql_gdf)}", f"{int(hosp_sql_gdf['icu_beds'].sum())} giường ICU")

    eo1, eo2, eo3, eo4, eo5 = st.columns(5)
    epi_show_gi = eo1.checkbox(r"Lục giác Gi*", value=True, key="epi_gi")
    epi_show_idw = eo2.checkbox("Raster nội suy IDW", value=False, key="epi_idw")
    epi_show_heat = eo3.checkbox("HeatMap ca bệnh", value=False, key="epi_heat")
    epi_show_pts = eo4.checkbox("Điểm ca bệnh mẫu", value=False, key="epi_pts")
    epi_opacity = eo5.slider("Độ đậm Gi*", 0.15, 0.78, 0.45, step=0.05, key="epi_op")

    m_epi = folium.Map(location=[21.020, 105.825], zoom_start=12, tiles=None, control_scale=True, prefer_canvas=True)
    _add_folium_basemap(m_epi, basemap_label, fallback_tiles=True)
    Fullscreen(position="topleft").add_to(m_epi)
    MeasureControl(position="topleft", primary_length_unit="meters").add_to(m_epi)

    if epi_show_gi:
        tooltip_df = hex_gi_4326[[
            "cell_id", "district", "population", "case_count", "rate_per_10k", "gi_z", "gi_class", "geometry"
        ]].copy()

        def _gi_style(feat, op=epi_opacity):
            cls = feat["properties"].get("gi_class", "Không có ý nghĩa")
            return {
                "fillColor": GI_COLORS.get(cls, "#e2e8f0"),
                "color": "#334155",
                "weight": 0.9,
                "fillOpacity": op if cls != "Không có ý nghĩa" else max(0.08, op * 0.28),
            }

        folium.GeoJson(
            json.loads(tooltip_df.to_json()),
            name="Getis-Ord Gi*",
            style_function=_gi_style,
            tooltip=folium.GeoJsonTooltip(
                fields=["cell_id", "district", "population", "case_count", "rate_per_10k", "gi_z", "gi_class"],
                aliases=["Ô lưới:", "Quận:", "Dân số:", "Số ca:", "Tỷ lệ /10k:", "Z-score Gi*:", "Phân loại:"],
                localize=True,
            ),
        ).add_to(m_epi)

    if epi_show_idw:
        uri, bounds = build_idw_raster_overlay(hex_4326, hex_gi_utm, active_col, power=idw_power)
        if uri and bounds:
            folium.raster_layers.ImageOverlay(
                image=uri, bounds=bounds, opacity=0.62, name=f"Raster IDW (p={idw_power})"
            ).add_to(m_epi)

    if epi_show_heat and len(cases_flt) > 0:
        HeatMap(cases_flt[["lat", "lon"]].values.tolist(), radius=14, blur=17, min_opacity=0.25, name="HeatMap").add_to(m_epi)

    if epi_show_pts and len(cases_flt) > 0:
        sample_c = cases_flt.sample(min(260, len(cases_flt)), random_state=42)
        for _, cr in sample_c.iterrows():
            col_s = "#b91c1c" if cr["severity"] == "Nặng" else ("#f59e0b" if cr["severity"] == "Trung bình" else "#64748b")
            folium.CircleMarker(
                location=[cr["lat"], cr["lon"]],
                radius=2.6,
                color=col_s,
                fill=True,
                fill_opacity=0.75,
                tooltip=f"{cr['disease']} | Tuần {cr['week']} | Mức: {cr['severity']}",
            ).add_to(m_epi)

    for _, hr in hosp_sql_gdf.iterrows():
        folium.Marker(
            location=[hr["lat"], hr["lon"]],
            icon=make_pin_icon(pin_style_key, height=28),
            tooltip=f"{hr['name']} (ICU: {int(hr['icu_beds'])})",
        ).add_to(m_epi)

    folium.LayerControl(position="topright", collapsed=True).add_to(m_epi)

    col_em, col_el = st.columns([4.0, 1.1])
    with col_em:
        st_folium(m_epi, height=520, use_container_width=True, returned_objects=[], key="map_epi_v3")
    with col_el:
        st.markdown(r"**Chú giải Getis-Ord Gi\***")
        for lbl, hex_c in GI_COLORS.items():
            st.markdown(
                f"<div style='margin-bottom:3px;font-size:0.84rem;'>"
                f"<span style='display:inline-block;width:13px;height:13px;background:{hex_c};"
                f"border:1px solid #334155;margin-right:6px;vertical-align:middle;'></span>{lbl}</div>",
                unsafe_allow_html=True,
            )
        st.divider()
        st.info(
            f"**Moran's I = `{moran_res['I']:.3f}`**\n\n"
            f"Z = `{moran_res['z_score']:.2f}` | p = `{moran_res['p_value']:.4f}`\n\n"
            f"→ **{moran_res['pattern']}**"
        )
        top_hot = hex_gi_4326.sort_values("gi_z", ascending=False).head(5)[["cell_id", "district", "gi_z", "case_count"]]
        st.markdown("**Top 5 ô nóng nhất:**")
        st.dataframe(top_hot, hide_index=True, width="stretch")

    st.divider()
    c_s1, c_s2 = st.columns(2)
    with c_s1:
        fig_moran = px.scatter(
            hex_gi_4326.drop(columns=["geometry"]),
            x="moran_z",
            y="moran_lag",
            color="moran_quad",
            color_discrete_map=QUAD_COLORS,
            hover_data=["cell_id", "district", "case_count", "rate_per_10k"],
            title=f"Moran Scatter Plot (I = {moran_res['I']:.4f}, p = {moran_res['p_value']:.4f})",
            labels={"moran_z": "Giá trị chuẩn hóa (Z)", "moran_lag": "Độ trễ không gian (W·Z)", "moran_quad": "Góc phần tư"},
        )
        mz_valid = hex_gi_4326["moran_z"].dropna()
        if not mz_valid.empty and np.isfinite(moran_res["I"]):
            z_min, z_max = float(mz_valid.min()), float(mz_valid.max())
            if z_max > z_min:
                xs = np.linspace(z_min, z_max, 30)
                fig_moran.add_trace(
                    go.Scatter(
                        x=xs,
                        y=moran_res["I"] * xs,
                        mode="lines",
                        name=f"Slope = {moran_res['I']:.3f}",
                        line=dict(color="#0f172a", dash="dash"),
                    )
                )
        fig_moran.add_hline(y=0, line_color="#94a3b8", line_width=1)
        fig_moran.add_vline(x=0, line_color="#94a3b8", line_width=1)
        fig_moran.update_layout(height=400)
        st.plotly_chart(fig_moran, width="stretch")

    with c_s2:
        trend_df = cases_all.copy()
        if sel_disease != "Tất cả nhóm bệnh":
            trend_df = trend_df[trend_df["disease"] == sel_disease]
        grp_w = trend_df.groupby(["week", "disease"]).size().reset_index(name="cases")
        fig_epi = px.line(
            grp_w, x="week", y="cases", color="disease", markers=True,
            title="Đường cong dịch tễ theo 12 tuần",
            labels={"week": "Tuần dịch", "cases": "Số ca", "disease": "Nhóm bệnh"},
        )
        if week_range[0] == week_range[1]:
            fig_epi.add_vline(x=week_range[0], line_color="#ef4444", line_dash="dash", line_width=1.8)
        else:
            fig_epi.add_vrect(x0=week_range[0], x1=week_range[1], fillcolor="#ef4444", opacity=0.08, line_width=0)
        st.plotly_chart(fig_epi, width="stretch")

    dist_agg = (
        hex_gi_4326.drop(columns=["geometry"])
        .groupby("district")
        .agg(
            dan_so=("population", "sum"),
            tong_ca=("case_count", "sum"),
            o_nong=("gi_class", lambda s: int(s.str.contains("Hot Spot").sum())),
        )
        .reset_index()
    )
    dist_agg["ty_le_10k"] = np.round(dist_agg["tong_ca"] * 10000.0 / dist_agg["dan_so"].clip(lower=1), 2)
    dist_agg = dist_agg.sort_values("ty_le_10k", ascending=False)
    fig_bar = px.bar(
        dist_agg, x="district", y="ty_le_10k", color="o_nong", color_continuous_scale="YlOrRd",
        title="Tỷ lệ ca mắc (/10.000 dân) và số ô điểm nóng giữa 12 quận",
        labels={"district": "Quận", "ty_le_10k": "Ca / 10.000 dân", "o_nong": "Số ô nóng Gi*"},
    )
    fig_bar.update_layout(height=340)
    st.plotly_chart(fig_bar, width="stretch")

# ----------------- TAB 3: ĐIỀU PHỐI CẤP CỨU DIJKSTRA -----------------
# ----------------- TAB 3: ĐIỀU PHỐI CẤP CỨU DIJKSTRA -----------------
with tab_route:
    st.subheader("Điều phối xe cấp cứu né tắc đường / ngập lụt trên đồ thị 42 nút giao Hà Nội")
    r_ctrl, r_map = st.columns([1.2, 2.8])

    def _reset_route_click():
        st.session_state["route_clicked_node"] = None
        st.session_state["route_last_raw_click"] = None
        st.session_state["route_map_ver"] = st.session_state.get("route_map_ver", 0) + 1

    with r_ctrl:
        node_label_map = {
            f"{r['node_id']} — {r['name']}": str(r["node_id"])
            for _, r in nodes_gdf.iterrows()
        }
        sel_start_lbl = st.selectbox(
            "Điểm gọi cấp cứu (hoặc click lên bản đồ)",
            list(node_label_map.keys()),
            index=1,
            key="route_sel_start_lbl",
            on_change=_reset_route_click,
        )
        st.button(
            "Dùng lại nút từ danh sách",
            width="stretch",
            on_click=_reset_route_click,
        )

        valid_node_ids = set(nodes_gdf["node_id"].astype(str).tolist())
        clicked_nid = st.session_state.get("route_clicked_node")
        if (
            clicked_nid is not None
            and str(clicked_nid) in valid_node_ids
            and str(clicked_nid) in base_graph
        ):
            start_node_id = str(clicked_nid)
            is_using_map_click = True
        else:
            start_node_id = node_label_map[sel_start_lbl]
            is_using_map_click = False

        start_info = nodes_gdf[nodes_gdf["node_id"].astype(str) == start_node_id].iloc[0]
        if is_using_map_click:
            st.caption(f"📍 Đang dùng điểm click bản đồ: **{start_node_id} — {start_info['name']}**")

        traffic_mode = st.selectbox("Tình trạng giao thông", list(TRAFFIC_PROFILES.keys()), index=1)
        opt_metric = st.radio("Tiêu chí tối ưu Dijkstra", ["Thời gian nhanh nhất (phút)", "Quãng đường ngắn nhất (km)"])
        opt_key = "time" if "Thời gian" in opt_metric else "dist"
        disrupt_mode = st.radio("Mức độ sự cố", ["Chặn hoàn toàn", "Tắc nặng (chậm x4)"], horizontal=True)
        blocked_zones = st.multiselect(
            "Khu vực bị ngập / tắc đường",
            list(DISRUPTION_ZONES.keys()),
            default=["Ngập lụt / Cấm cầu Chương Dương"],
        )

    g_normal = build_weighted_graph(base_graph, traffic_mode=traffic_mode, blocked_zones=[])
    g_disrupt = build_weighted_graph(base_graph, traffic_mode=traffic_mode, blocked_zones=blocked_zones, disrupt_mode=disrupt_mode)
    res_normal, _ = dispatch_nearest_hospitals(g_normal, start_node_id, hosp_sql_gdf, optimize_by=opt_key, top_k=3)
    res_after, _ = dispatch_nearest_hospitals(g_disrupt, start_node_id, hosp_sql_gdf, optimize_by=opt_key, top_k=5)

    best_old = res_normal.iloc[0] if not res_normal.empty else None
    best_new = res_after.iloc[0] if not res_after.empty else None
    has_valid_old = (
        best_old is not None
        and len(best_old["coords"]) >= 2
        and str(best_old["node_id"]) != start_node_id
    )
    has_valid_new = (
        best_new is not None
        and len(best_new["coords"]) >= 2
        and str(best_new["node_id"]) != start_node_id
    )

    m_rt = folium.Map(location=[21.022, 105.830], zoom_start=12, tiles=None, control_scale=True, prefer_canvas=True)
    _add_folium_basemap(m_rt, basemap_label, fallback_tiles=True)
    Fullscreen(position="topleft").add_to(m_rt)

    affected_road_names = set()
    for z in blocked_zones:
        affected_road_names.update(DISRUPTION_ZONES.get(z, []))

    # Tắt interactive trên mọi đường vẽ để click xuyên thẳng xuống nền bản đồ
    for _, er in edges_sql_gdf.iterrows():
        line_coords = [(lat, lon) for lon, lat in er.geometry.coords]
        is_blk = er["road_name"] in affected_road_names
        col_r = "#dc2626" if is_blk else ("#5b9a68" if is_cad_theme else "#64748b")
        folium.PolyLine(
            locations=line_coords,
            color=col_r,
            weight=5.0 if is_blk else 2.0,
            opacity=0.92 if is_blk else 0.58,
            dash_array="8, 6" if is_blk else None,
            interactive=False,
        ).add_to(m_rt)

    if has_valid_old:
        folium.PolyLine(
            locations=best_old["coords"],
            color="#334155",
            weight=4.0,
            dash_array="8, 8",
            opacity=0.82,
            interactive=False,
        ).add_to(m_rt)

    if has_valid_new:
        AntPath(
            locations=best_new["coords"],
            color="#2563eb",
            pulse_color="#ffffff",
            weight=5.5,
            delay=650,
            interactive=False,
        ).add_to(m_rt)

    # Chỉ vẽ ghim xanh lá khi có lộ trình hợp lệ (khác điểm xuất phát)
    best_target_id = best_new["hospital_id"] if has_valid_new else None
    for _, hr in hosp_sql_gdf.iterrows():
        if best_target_id is not None and hr["hospital_id"] == best_target_id:
            folium.Marker(
                location=[hr["lat"], hr["lon"]],
                icon=folium.Icon(color="green", icon="ok-sign", prefix="glyphicon"),
                tooltip=f"BV TỐI ƯU: {hr['name']}",
            ).add_to(m_rt)
        else:
            folium.Marker(
                location=[hr["lat"], hr["lon"]],
                icon=make_pin_icon(pin_style_key, height=28),
                tooltip=f"{hr['name']} (ICU: {int(hr['icu_beds'])})",
            ).add_to(m_rt)

    # Vẽ ghim đen xuất phát SAU CÙNG + z_index_offset để không bao giờ bị che
    folium.Marker(
        location=[float(start_info["lat"]), float(start_info["lon"])],
        icon=folium.Icon(color="black", icon="screenshot", prefix="glyphicon"),
        tooltip=f"ĐIỂM XUẤT PHÁT: {start_info['name']}",
        z_index_offset=1000,
    ).add_to(m_rt)

    with r_map:
        st_rt = st_folium(
            m_rt,
            height=530,
            use_container_width=True,
            returned_objects=["last_clicked"],
            key=f"map_route_v3_{start_node_id}_{st.session_state.get('route_map_ver', 0)}",
        )
        if st_rt and st_rt.get("last_clicked"):
            lc = st_rt["last_clicked"]
            raw_click = (round(float(lc["lat"]), 6), round(float(lc["lng"]), 6))
            if st.session_state.get("route_last_raw_click") != raw_click:
                snapped_id, _, _ = snap_point_to_nearest_node(lc["lat"], lc["lng"], nodes_gdf)
                st.session_state["route_last_raw_click"] = raw_click
                if str(snapped_id) != start_node_id:
                    st.session_state["route_clicked_node"] = str(snapped_id)
                    st.session_state["route_map_ver"] = st.session_state.get("route_map_ver", 0) + 1
                    st.rerun()

    with r_ctrl:
        st.divider()
        st.markdown(f"**Xuất phát:** `{start_info['name']}`")
        if best_new is None:
            st.error("Các tuyến xung quanh bị chặn hoàn toàn — không tìm thấy đường!")
        elif not has_valid_new:
            st.warning(
                f"Điểm xuất phát đang trùng đúng nút bệnh viện **{best_new['name']}** (0 km). "
                "Hãy chọn hoặc click sang nút giao khác để xem lộ trình."
            )
        else:
            delta_t = f" ({best_new['eta_min'] - best_old['eta_min']:+.1f} phút)" if best_old is not None else ""
            st.success(
                f"**BV tối ưu:** {best_new['name']}\n\n"
                f"📏 `{best_new['dist_km']} km` | ⏱️ **`{best_new['eta_min']} phút`**{delta_t}"
            )
            if best_old is not None and best_old["hospital_id"] != best_new["hospital_id"]:
                st.warning(f"🔁 **Đổi bệnh viện đích!** Trước sự cố: *{best_old['name']}* ({best_old['eta_min']} phút).")
            st.caption("**Lộ trình:** " + " → ".join(best_new["roads"]))

        st.download_button(
            "🌐 Xuất bản đồ tuyến (.html)",
            data=m_rt.get_root().render().encode("utf-8"),
            file_name="epicare_hanoi_routing.html",
            mime="text/html",
            width="stretch",
        )

    if not res_after.empty:
        st.dataframe(
            res_after[["name", "tier", "dist_km", "eta_min", "icu_beds", "ambulances"]].rename(columns={
                "name": "Bệnh viện", "tier": "Tuyến", "dist_km": "Quãng đường (km)",
                "eta_min": "ETA (phút)", "icu_beds": "Giường ICU", "ambulances": "Xe cứu thương",
            }),
            hide_index=True,
            width="stretch",
        )
# ----------------- TAB 4: QUY HOẠCH TRẠM DÃ CHIẾN (AHP) -----------------
with tab_ahp:
    st.subheader("Phân tích đa tiêu chí AHP — Đề xuất vị trí đặt Trạm cấp cứu dã chiến")
    st.caption("Thang Saaty (1 = ngang nhau, 3 = quan trọng hơn nhẹ, 5 = quan trọng hơn nhiều). Kiểm định bắt buộc: **CR < 0.10**.")

    saaty_vals = [0.2, 0.33, 0.5, 1.0, 2.0, 3.0, 5.0]
    a_c1, a_c2, a_c3 = st.columns(3)
    with a_c1:
        a12 = st.select_slider("C1 (Nóng dịch) vs C2 (Xa BV)", options=saaty_vals, value=2.0)
        a13 = st.select_slider("C1 (Nóng dịch) vs C3 (Dân dễ tổn thương)", options=saaty_vals, value=2.0)
    with a_c2:
        a14 = st.select_slider("C1 (Nóng dịch) vs C4 (Gần nút giao)", options=saaty_vals, value=3.0)
        a23 = st.select_slider("C2 (Xa BV) vs C3 (Dân dễ tổn thương)", options=saaty_vals, value=1.0)
    with a_c3:
        a24 = st.select_slider("C2 (Xa BV) vs C4 (Gần nút giao)", options=saaty_vals, value=2.0)
        a34 = st.select_slider("C3 (Dân dễ tổn thương) vs C4 (Gần nút giao)", options=saaty_vals, value=2.0)

    _, w_ahp, lam_max, ci_val, cr_val = compute_ahp_matrix(a12, a13, a14, a23, a24, a34)
    crit_names = ["C1: Điểm nóng Gi*", "C2: Xa bệnh viện", "C3: Dân cư tổn thương", "C4: Gần nút giao"]

    w_col, cr_col = st.columns([2, 1])
    with w_col:
        fig_w = px.bar(
            x=crit_names, y=np.round(w_ahp * 100, 1), text=np.round(w_ahp * 100, 1),
            title="Trọng số ưu tiên AHP (%)", labels={"x": "Tiêu chí", "y": "Trọng số (%)"}, color=crit_names,
        )
        fig_w.update_layout(showlegend=False, height=280)
        st.plotly_chart(fig_w, width="stretch")
    with cr_col:
        st.metric("λ_max", f"{lam_max}")
        st.metric("Chỉ số CI", f"{ci_val}")
        if cr_val < 0.10:
            st.success(f"**CR = {cr_val:.4f} < 0.10** — Nhất quán hợp lệ ✅")
        else:
            st.error(f"**CR = {cr_val:.4f} ≥ 0.10** — Cảnh báo mâu thuẫn ⚠️")

    ahp_utm = compute_ahp_suitability(hex_gi_utm, hosp_sql_gdf.to_crs(UTM48N), nodes_gdf.to_crs(UTM48N), w_ahp)
    ahp_4326 = ahp_utm.to_crs(WGS84)
    top5 = ahp_4326.sort_values("ahp_score", ascending=False).head(5)

    m_ahp = folium.Map(location=[21.022, 105.826], zoom_start=12, tiles=None, control_scale=True, prefer_canvas=True)
    _add_folium_basemap(m_ahp, basemap_label, fallback_tiles=True)
    Fullscreen(position="topleft").add_to(m_ahp)
    folium.Choropleth(
        geo_data=json.loads(ahp_4326[["cell_id", "ahp_score", "geometry"]].to_json()),
        data=ahp_4326.drop(columns=["geometry"]),
        columns=["cell_id", "ahp_score"],
        key_on="feature.properties.cell_id",
        fill_color="PuRd",
        fill_opacity=0.56,
        line_opacity=0.35,
        legend_name="Điểm thích hợp đặt Trạm dã chiến AHP (0–100)",
        name="Bản đồ AHP",
    ).add_to(m_ahp)

    for rank, (_, tr) in enumerate(top5.iterrows(), start=1):
        folium.Marker(
            location=[tr["center_lat"], tr["center_lon"]],
            icon=folium.Icon(color="purple", icon="star", prefix="glyphicon"),
            tooltip=f"Hạng #{rank}: {tr['cell_id']} ({tr['district']}) — {tr['ahp_score']:.1f} điểm",
        ).add_to(m_ahp)

    for _, hr in hosp_sql_gdf.iterrows():
        folium.Marker(
            location=[hr["lat"], hr["lon"]],
            icon=make_pin_icon(pin_style_key, height=26),
            tooltip=f"BV hiện hữu: {hr['name']}",
        ).add_to(m_ahp)

    st_folium(m_ahp, height=470, use_container_width=True, returned_objects=[], key="map_ahp_v3")
    st.dataframe(
        top5[["cell_id", "district", "ahp_score", "case_count", "gi_z", "dist_hosp_m", "center_lat", "center_lon"]].rename(columns={
            "cell_id": "Ô ưu tiên", "district": "Quận", "ahp_score": "Điểm AHP",
            "case_count": "Số ca", "gi_z": "Z-score Gi*", "dist_hosp_m": "Cách BV gần nhất (m)",
            "center_lat": "Vĩ độ", "center_lon": "Kinh độ",
        }),
        hide_index=True,
        width="stretch",
    )

# ----------------- TAB 5: CSDL SQL, R-TREE & XUẤT QGIS -----------------
with tab_db:
    db_mtime = os.path.getmtime(DB_PATH) if os.path.exists(DB_PATH) else 0.0
    crs_rep, bm = _cached_tab5_metrics(db_mtime, hosp_sql_gdf, cases_all, hex_utm)

    st.subheader("1. Đối chiếu hệ tọa độ: Geodesic vs UTM 48N vs WGS84 độ ")
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Trắc địa cầu ({crs_rep['pair']})", f"{crs_rep['geod_km']} km", "Chuẩn đối chiếu")
    c2.metric("UTM 48N (EPSG:32648)", f"{crs_rep['utm_km']} km", f"Lệch {crs_rep['utm_err_m']} m")
    c3.metric("Tính sai WGS84 (độ × 111.320)", f"{crs_rep['naive_km']} km", f"Sai {crs_rep['naive_err_pct']}% ({crs_rep['naive_err_m']} m)", delta_color="inverse")

    st.divider()
    st.subheader("2. Benchmark cấu trúc chỉ mục không gian STRtree (R-Tree) ")
    b1, b2, b3 = st.columns(3)
    b1.metric("Quét tuần tự O(N×M)", f"{bm['ms_brute']} ms", f"{bm['n_points']} điểm × {bm['n_polygons']} ô")
    b2.metric("Chỉ mục STRtree (R-Tree)", f"{bm['ms_tree']} ms", f"Khớp {bm['hits_tree']} điểm")
    b3.metric("Tốc độ nhanh hơn", f"{bm['speedup']}×")

    st.divider()
    st.subheader("3. Truy vấn SQL trực tiếp trên CSDL SQLite ")
    sample_queries = {
        "Top 10 ô có nhiều ca bệnh Nặng nhất": (
            "SELECT h.cell_id, h.district, h.population, COUNT(c.case_id) AS ca_nang\n"
            "FROM hex_cells h\n"
            "JOIN epidemic_cases c ON h.cell_id = c.cell_id\n"
            "WHERE c.severity = 'Nặng'\n"
            "GROUP BY h.cell_id, h.district, h.population\n"
            "ORDER BY ca_nang DESC\n"
            "LIMIT 10"
        ),
        "Thống kê năng lực cấp cứu theo tuyến bệnh viện": (
            "SELECT tier, COUNT(*) AS so_bv, SUM(beds) AS tong_giuong,\n"
            "       SUM(icu_beds) AS tong_icu, SUM(ambulances) AS tong_xe_cc\n"
            "FROM hospitals\n"
            "GROUP BY tier\n"
            "ORDER BY tong_giuong DESC"
        ),
        "Các tuyến đường dài nhất nối với nút giao": (
            "SELECT e.road_name, e.road_class, ROUND(e.length_m, 1) AS chieu_dai_m,\n"
            "       n1.name AS tu_nut, n2.name AS den_nut\n"
            "FROM road_edges e\n"
            "JOIN road_nodes n1 ON e.source = n1.node_id\n"
            "JOIN road_nodes n2 ON e.target = n2.node_id\n"
            "ORDER BY e.length_m DESC\n"
            "LIMIT 10"
        ),
    }
    q_pick = st.selectbox("Chọn câu SQL mẫu", list(sample_queries.keys()))
    sql_text = st.text_area("Câu lệnh SQL (chế độ chỉ đọc SELECT)", value=sample_queries[q_pick], height=125)

    if st.button("▶️ Thực thi truy vấn SQL"):
        _sql_tok = re.compile(r"'(?:''|[^'])*'|/\*.*?\*/|--[^\n]*", re.S)
        check_sql = _sql_tok.sub(
            lambda m: "''" if m.group(0).startswith("'") else " ",
            sql_text,
        ).strip().rstrip(";").strip()
        first_kw = check_sql.split()[0].upper() if check_sql else ""
        forbidden = re.compile(
            r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|ATTACH|DETACH|PRAGMA|CREATE|VACUUM|REINDEX)\b|\bREPLACE\s+INTO\b",
            re.I,
        )
        if first_kw not in ("SELECT", "WITH") or ";" in check_sql or forbidden.search(check_sql):
            st.error("Chỉ cho phép 1 câu lệnh SELECT / WITH an toàn ở chế độ chỉ đọc.")
        else:
            ro_conn = None
            try:
                ro_conn = sqlite3.connect(f"{Path(DB_PATH).resolve().as_uri()}?mode=ro", uri=True)
                q_df = pd.read_sql(sql_text.strip().rstrip(";"), ro_conn)
                st.dataframe(q_df, hide_index=True, width="stretch")
                st.caption(f"Trả về **{len(q_df)}** dòng.")
            except Exception as exc:
                st.error(f"Lỗi cú pháp SQL: {exc}")
            finally:
                if ro_conn is not None:
                    ro_conn.close()

    st.divider()
    st.subheader("4. Xuất chuẩn mở GIS & Tích hợp trực tiếp QGIS Desktop")
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "⬇️ Lục giác Gi* & AHP (.geojson)",
        data=ahp_4326.to_json().encode("utf-8"),
        file_name="epicare_hanoi_hex_gi_ahp.geojson",
        mime="application/geo+json",
        width="stretch",
    )
    d2.download_button(
        "⬇️ Mạng lưới đường (.geojson)",
        data=edges_sql_gdf.to_json().encode("utf-8"),
        file_name="epicare_hanoi_roads.geojson",
        mime="application/geo+json",
        width="stretch",
    )
    d3.download_button(
        "⬇️ Bảng tổng hợp Excel (.csv)",
        data=ahp_4326.drop(columns=["geometry"]).to_csv(index=False).encode("utf-8-sig"),
        file_name="epicare_hanoi_summary.csv",
        mime="text/csv",
        width="stretch",
    )

    if has_osm and os.path.exists(GPKG_PATH):
        st.divider()
        st.subheader("5. Báo cáo ETL OpenStreetMap & Script nạp thẳng vào QGIS Desktop")
        st.json(osm_data["report"])
        q1, q2 = st.columns(2)
        q1.download_button(
            "📦 Tải GeoPackage chuẩn EPSG:32648 (.gpkg)",
            data=_read_file_bytes(GPKG_PATH, gpkg_mtime),
            file_name="epicare_hanoi_osm.gpkg",
            mime="application/geopackage+sqlite3",
            width="stretch",
        )
        if os.path.exists(QGIS_SCRIPT_PATH):
            q2.download_button(
                "🐍 Tải Script tự tô màu QGIS (.py)",
                data=_read_file_bytes(QGIS_SCRIPT_PATH, os.path.getmtime(QGIS_SCRIPT_PATH)),
                file_name="load_in_qgis.py",
                mime="text/x-python",
                key="dl_qgis_py",
                width="stretch",
            )
        
        st.caption(
            "Mở QGIS Desktop → **Plugins → Python Console → Show Editor → Open Script** → "
            f"chọn **`{QGIS_SCRIPT_PATH}`** → bấm **Run Script** (tự động nạp đủ các lớp, đặt `EPSG:32648` và tô đúng màu 2 ảnh mẫu)."
        )