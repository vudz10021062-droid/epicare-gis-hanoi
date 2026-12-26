import os
import json
import gzip
import time
import math
import argparse
from datetime import datetime
import urllib.request
import urllib.parse

import numpy as np
import pandas as pd
import geopandas as gpd
from pyproj import Transformer
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import polygonize, unary_union
from shapely.validation import make_valid

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
GPKG_PATH = os.path.join(DATA_DIR, "epicare_hanoi_osm.gpkg")
REPORT_PATH = os.path.join(DATA_DIR, "osm_etl_report.json")
QGIS_SCRIPT_PATH = os.path.join(DATA_DIR, "load_in_qgis.py")

WGS84 = "EPSG:4326"
UTM48N = "EPSG:32648"

# Hai vùng nghiên cứu thực tế tại Hà Nội: (south, west, north, east)
ZONE_BBOXES = {
    # ~26 km2: Đống Đa, Ba Đình, Hoàn Kiếm, Hai Bà Trưng (BV Bạch Mai, Việt Đức, 108, Nhi TW, Xanh Pôn, Thanh Nhàn, ĐH Y...)
    "core": (20.998, 105.802, 21.036, 105.862),
    # ~57 km2: Mở rộng thêm Cầu Giấy, Tây Hồ (Nam), Thanh Xuân (BV E, 19-8, Huyết học, ĐHQGHN...)
    "wide": (20.992, 105.775, 21.048, 105.868),
}

OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]

HEADERS = {
    "User-Agent": "EpiCare-GIS-Hanoi-VectorStudio/3.0 (academic GIS project)",
    "Accept-Encoding": "gzip",
}


def _fetch_overpass(query, timeout=90, log_fn=print):
    payload = urllib.parse.urlencode({"data": query}).encode("utf-8")
    last_err = None
    for idx, url in enumerate(OVERPASS_MIRRORS, start=1):
        try:
            log_fn(f"  → Đang truy vấn máy chủ Overpass #{idx}: {url}")
            req = urllib.request.Request(url, data=payload, headers=HEADERS, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                enc = resp.headers.get("Content-Encoding", "").lower()
                if "gzip" in enc or raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            last_err = exc
            log_fn(f"    [Thử lại] Máy chủ #{idx} lỗi/bận: {exc}")
            time.sleep(2.0)
    raise RuntimeError(f"Không kết nối được Overpass API sau {len(OVERPASS_MIRRORS)} máy chủ: {last_err}")


def _extract_polygonal(geom):
    """Chỉ giữ lại Polygon/MultiPolygon hợp lệ sau make_valid."""
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    if geom.geom_type == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty]
        if not polys:
            return None
        return unary_union(polys)
    return None


def _build_poly_from_element(el):
    """Chuyển way/relation từ Overpass (out geom) thành Polygon/MultiPolygon chuẩn."""
    etype = el.get("type")
    if etype == "way":
        g_pts = el.get("geometry", [])
        if len(g_pts) < 3:
            return None
        coords = [(p["lon"], p["lat"]) for p in g_pts]
        if coords[0] != coords[-1]:
            coords.append(coords[0])
        if len(coords) < 4:
            return None
        try:
            return _extract_polygonal(Polygon(coords))
        except Exception:
            return None

    if etype == "relation":
        outer_lines = []
        inner_lines = []
        for m in el.get("members", []):
            if m.get("type") != "way":
                continue
            g_pts = m.get("geometry", [])
            if len(g_pts) < 2:
                continue
            ls = LineString([(p["lon"], p["lat"]) for p in g_pts])
            if m.get("role") == "inner":
                inner_lines.append(ls)
            else:
                outer_lines.append(ls)
        if not outer_lines:
            return None
        try:
            outer_polys = list(polygonize(unary_union(outer_lines)))
            if not outer_polys:
                return None
            geom = unary_union(outer_polys)
            if inner_lines:
                inner_polys = list(polygonize(unary_union(inner_lines)))
                if inner_polys:
                    geom = geom.difference(unary_union(inner_polys))
            return _extract_polygonal(geom)
        except Exception:
            return None
    return None


def _classify_road(highway):
    if highway in ("motorway", "trunk", "primary", "motorway_link", "trunk_link", "primary_link"):
        return "TrucChinh"
    if highway in ("secondary", "tertiary", "secondary_link", "tertiary_link"):
        return "DuongGom"
    if highway in ("residential", "unclassified", "living_street"):
        return "DuongNoiDo"
    return "NgoHem"


def _classify_block(tags):
    amenity = tags.get("amenity", "")
    healthcare = tags.get("healthcare", "")
    landuse = tags.get("landuse", "")
    leisure = tags.get("leisure", "")
    natural = tags.get("natural", "")

    if amenity in ("hospital", "clinic", "doctors", "nursing_home", "social_facility") or healthcare:
        return "BenhVien_YTe", amenity or healthcare or "healthcare"
    if natural == "water" or landuse == "reservoir":
        return "MatNuoc", natural or landuse
    if leisure in ("park", "garden", "stadium", "pitch", "playground") or landuse in ("grass", "forest", "recreation_ground", "cemetery"):
        return "CongVien_CayXanh", leisure or landuse
    return "KhuChucNang_Tim", landuse or amenity or "urban_block"


def _dedupe_healthcare_points(gdf_utm, min_dist_m=120.0):
    """Loại trùng khi cùng 1 bệnh viện có cả node và way polygon trên OSM."""
    if gdf_utm.empty:
        return gdf_utm
    priority = {"hospital": 0, "clinic": 1, "doctors": 2, "pharmacy": 3}
    df = gdf_utm.copy()
    df["_prio"] = df["amenity"].map(lambda x: priority.get(x, 9))
    df["_has_name"] = df["name"].ne("Cơ sở y tế (OSM)").astype(int)
    df = df.sort_values(["_prio", "_has_name"], ascending=[True, False]).reset_index(drop=True)

    keep_idx = []
    kept_xy = []
    kept_names = []
    for idx, row in df.iterrows():
        x, y = row.geometry.x, row.geometry.y
        nm = str(row["name"]).strip().lower()
        is_dup = False
        if nm != "cơ sở y tế (osm)":
            for (kx, ky), kn in zip(kept_xy, kept_names):
                if nm == kn and math.hypot(x - kx, y - ky) < 350.0:
                    is_dup = True
                    break
        if not is_dup and row["amenity"] in ("hospital", "clinic"):
            for (kx, ky), kn in zip(kept_xy, kept_names):
                if kn == nm and math.hypot(x - kx, y - ky) < min_dist_m:
                    is_dup = True
                    break
        if not is_dup:
            keep_idx.append(idx)
            kept_xy.append((x, y))
            kept_names.append(nm)

    return df.loc[keep_idx].drop(columns=["_prio", "_has_name"]).reset_index(drop=True)


def generate_qgis_script(gpkg_path, script_path=QGIS_SCRIPT_PATH):
    """Sinh script PyQGIS nạp toàn bộ GeoPackage vào QGIS Desktop với màu y hệt 2 ảnh mẫu."""
    code = f'''# -*- coding: utf-8 -*-
# Cách dùng trong QGIS Desktop:
#   Plugins -> Python Console -> Show Editor -> Open Script -> chọn file này -> Run Script
from qgis.core import (
    QgsCategorizedSymbolRenderer,
    QgsCoordinateReferenceSystem,
    QgsFillSymbol,
    QgsLineSymbol,
    QgsMarkerSymbol,
    QgsProject,
    QgsRendererCategory,
    QgsSingleSymbolRenderer,
    QgsVectorLayer,
)

GPKG_PATH = {os.path.abspath(gpkg_path)!r}
project = QgsProject.instance()
project.setCrs(QgsCoordinateReferenceSystem("EPSG:32648"))

def add_layer(layer_name, display_name):
    uri = f"{{GPKG_PATH}}|layername={{layer_name}}"
    lyr = QgsVectorLayer(uri, display_name, "ogr")
    if lyr.isValid():
        project.addMapLayer(lyr)
        return lyr
    return None

# 1. Nền giao thông & đô thị (Phong cách Hình 3.2 QGIS)
lyr_blocks = add_layer("urban_blocks", "KhuChucNang_DoThi")
if lyr_blocks:
    cats = [
        QgsRendererCategory("BenhVien_YTe", QgsFillSymbol.createSimple({{"color": "#f49cb8", "outline_color": "#881337", "outline_width": "0.35"}}), "Bệnh viện / Y tế"),
        QgsRendererCategory("KhuChucNang_Tim", QgsFillSymbol.createSimple({{"color": "#8b4e9e", "outline_color": "#4a235a", "outline_width": "0.28"}}), "Khu chức năng / Trường / TM"),
        QgsRendererCategory("CongVien_CayXanh", QgsFillSymbol.createSimple({{"color": "#d4efd0", "outline_color": "#5b9a68", "outline_width": "0.25"}}), "Công viên / Cây xanh"),
        QgsRendererCategory("MatNuoc", QgsFillSymbol.createSimple({{"color": "#b8ddf8", "outline_color": "#3b82f6", "outline_width": "0.30"}}), "Mặt nước / Sông hồ"),
    ]
    lyr_blocks.setRenderer(QgsCategorizedSymbolRenderer("block_type", cats))

lyr_roads = add_layer("roads", "MangLuoiGiaoThong")
if lyr_roads:
    rcats = [
        QgsRendererCategory("TrucChinh", QgsLineSymbol.createSimple({{"color": "#3f7a47", "width": "0.90"}}), "Trục chính / Vành đai"),
        QgsRendererCategory("DuongGom", QgsLineSymbol.createSimple({{"color": "#5b9a68", "width": "0.60"}}), "Đường gom / Liên phường"),
        QgsRendererCategory("DuongNoiDo", QgsLineSymbol.createSimple({{"color": "#74ac7d", "width": "0.35"}}), "Đường nội đô"),
        QgsRendererCategory("NgoHem", QgsLineSymbol.createSimple({{"color": "#94c49b", "width": "0.18"}}), "Ngõ / Hẻm"),
    ]
    lyr_roads.setRenderer(QgsCategorizedSymbolRenderer("road_class", rcats))

# 2. Khối nhà (mặc định xanh thép giống ảnh QGIS số 2)
lyr_bld = add_layer("buildings", "KhoiNhaVaNha")
if lyr_bld:
    lyr_bld.setRenderer(QgsSingleSymbolRenderer(
        QgsFillSymbol.createSimple({{"color": "#2c7fb8", "outline_color": "#1d5a8a", "outline_width": "0.08"}})
    ))

# 3. Cơ sở y tế cấp cứu (Ngôi sao đỏ giống DonViQuanLyDienLuc)
lyr_pts = add_layer("healthcare_pts", "CoSoYTe_CapCuu")
if lyr_pts:
    lyr_pts.setSubsetString("amenity IN ('hospital', 'clinic')")
    lyr_pts.setRenderer(QgsSingleSymbolRenderer(
        QgsMarkerSymbol.createSimple({{"name": "star", "color": "#ef4444", "outline_color": "#7f1d1d", "outline_width": "0.35", "size": "5.2"}})
    ))

# Zoom đến vùng dữ liệu
if lyr_roads:
    iface.setActiveLayer(lyr_roads)
    iface.zoomToActiveLayer()
print("Đã nạp thành công bản đồ EpiCare-GIS Hà Nội (EPSG:32648) vào QGIS!")
'''
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(code)
    return script_path


def run_osm_pipeline(zone="core", include_buildings=True, log_fn=print):
    """Chạy toàn bộ ETL OpenStreetMap -> làm sạch Topo -> EPSG:32648 -> GeoPackage."""
    os.makedirs(DATA_DIR, exist_ok=True)
    bbox = ZONE_BBOXES.get(zone, ZONE_BBOXES["core"])
    s, w, n, e = bbox
    bbox_str = f"{s},{w},{n},{e}"
    log_fn(f"Bắt đầu tải dữ liệu OpenStreetMap vùng '{zone}' ({bbox_str})...")

    # Lưu vùng bao chuẩn
    clip_4326 = box(w, s, e, n)
    clip_gdf_utm = gpd.GeoDataFrame(
        {"zone": [zone], "bbox": [bbox_str]},
        geometry=[clip_4326],
        crs=WGS84,
    ).to_crs(UTM48N)
    clip_geom_utm = clip_gdf_utm.geometry.iloc[0]

    fixed_count = 0

    # ---------- 1. Mạng lưới đường & ngõ ----------
    log_fn("[1/4] Tải mạng lưới đường phố & ngõ ngách (roads)...")
    q_roads = f"""
    [out:json][timeout:60];
    way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|service|primary_link|secondary_link|trunk_link)$"]({bbox_str});
    out geom;
    """
    roads_raw = _fetch_overpass(q_roads, timeout=75, log_fn=log_fn).get("elements", [])
    road_rows = []
    for el in roads_raw:
        if el.get("type") != "way":
            continue
        pts = el.get("geometry", [])
        if len(pts) < 2:
            continue
        tags = el.get("tags", {})
        hw = tags.get("highway", "service")
        road_rows.append({
            "osm_id": str(el.get("id", "")),
            "name": str(tags.get("name", ""))[:80],
            "highway": hw,
            "road_class": _classify_road(hw),
            "geometry": LineString([(p["lon"], p["lat"]) for p in pts]),
        })
    roads_utm = gpd.GeoDataFrame(road_rows, crs=WGS84).to_crs(UTM48N)
    roads_utm = roads_utm[~roads_utm.geometry.is_empty].copy()
    roads_utm["length_m"] = np.round(roads_utm.geometry.length, 1)
    log_fn(f"    ✓ Đã lưu {len(roads_utm):,} đoạn đường/ngõ thật.")
    time.sleep(1.5)

    # ---------- 2. Khối chức năng đô thị, Bệnh viện, Công viên, Mặt nước ----------
    log_fn("[2/4] Tải khối đô thị (tím), bệnh viện (hồng), công viên & mặt nước...")
    q_blocks = f"""
    [out:json][timeout:60];
    (
      way["landuse"~"^(commercial|retail|industrial|institutional|education|military|construction|garages|grass|recreation_ground|cemetery|forest|reservoir)$"]({bbox_str});
      way["amenity"~"^(hospital|clinic|doctors|university|college|school|marketplace|bus_station|public_building|social_facility|nursing_home)$"]({bbox_str});
      way["leisure"~"^(park|garden|stadium|pitch|playground)$"]({bbox_str});
      way["natural"="water"]({bbox_str});
      relation["amenity"~"^(hospital|university|college|school)$"]({bbox_str});
      relation["natural"="water"]({bbox_str});
      relation["leisure"="park"]({bbox_str});
      relation["landuse"~"^(commercial|industrial|education|institutional|military|cemetery)$"]({bbox_str});
    );
    out geom;
    """
    blocks_raw = _fetch_overpass(q_blocks, timeout=75, log_fn=log_fn).get("elements", [])
    block_rows = []
    for el in blocks_raw:
        poly = _build_poly_from_element(el)
        if poly is None:
            continue
        if not poly.is_valid:
            fixed_count += 1
        tags = el.get("tags", {})
        btype, cat = _classify_block(tags)
        block_rows.append({
            "osm_id": str(el.get("id", "")),
            "name": str(tags.get("name", ""))[:90],
            "block_type": btype,
            "category": cat,
            "geometry": poly,
        })
    blocks_utm = gpd.GeoDataFrame(block_rows, crs=WGS84).to_crs(UTM48N)
    blocks_utm["geometry"] = blocks_utm.geometry.intersection(clip_geom_utm)
    blocks_utm = blocks_utm[~blocks_utm.geometry.is_empty & blocks_utm.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    blocks_utm["area_m2"] = np.round(blocks_utm.geometry.area, 1)
    blocks_utm = blocks_utm[blocks_utm["area_m2"] >= 40.0].reset_index(drop=True)
    log_fn(f"    ✓ Đã lưu {len(blocks_utm):,} khối chức năng / công viên / hồ / bệnh viện.")
    time.sleep(1.5)

    # ---------- 3. Điểm cơ sở y tế (Hospital, Clinic, Doctors, Pharmacy) ----------
    log_fn("[3/4] Tải danh sách cơ sở y tế thực tế (hospital, clinic, pharmacy)...")
    q_hc = f"""
    [out:json][timeout:45];
    (
      node["amenity"~"^(hospital|clinic|doctors|pharmacy)$"]({bbox_str});
      way["amenity"~"^(hospital|clinic|doctors|pharmacy)$"]({bbox_str});
      relation["amenity"~"^(hospital|clinic)$"]({bbox_str});
    );
    out center tags;
    """
    hc_raw = _fetch_overpass(q_hc, timeout=60, log_fn=log_fn).get("elements", [])
    hc_rows = []
    for el in hc_raw:
        lat = el.get("lat") or el.get("center", {}).get("lat")
        lon = el.get("lon") or el.get("center", {}).get("lon")
        if lat is None or lon is None:
            continue
        tags = el.get("tags", {})
        am = tags.get("amenity", "clinic")
        name = tags.get("name") or ("Bệnh viện (OSM)" if am == "hospital" else "Cơ sở y tế (OSM)")
        tier_map = {
            "hospital": "Bệnh viện",
            "clinic": "Phòng khám",
            "doctors": "Phòng khám BS",
            "pharmacy": "Nhà thuốc",
        }
        hc_rows.append({
            "osm_id": str(el.get("id", "")),
            "name": str(name)[:90],
            "amenity": am,
            "tier": tier_map.get(am, "Cơ sở y tế"),
            "lat": round(float(lat), 6),
            "lon": round(float(lon), 6),
            "geometry": Point(float(lon), float(lat)),
        })
    hc_utm = gpd.GeoDataFrame(hc_rows, crs=WGS84).to_crs(UTM48N)
    hc_utm = _dedupe_healthcare_points(hc_utm)
    log_fn(f"    ✓ Đã lưu {len(hc_utm):,} cơ sở y tế (trong đó {(hc_utm['amenity'] == 'hospital').sum()} bệnh viện).")
    time.sleep(1.5)

    # ---------- 4. Dấu chân khối nhà thật (KhoiNhaVaNha) ----------
    if include_buildings:
        log_fn("[4/4] Tải dấu chân khối nhà thật (KhoiNhaVaNha — bước nặng nhất, chờ 15–45s)...")
        q_bld = f"""
        [out:json][timeout:95];
        way["building"]({bbox_str});
        out geom;
        """
        bld_raw = _fetch_overpass(q_bld, timeout=110, log_fn=log_fn).get("elements", [])
        bld_rows = []
        for el in bld_raw:
            poly = _build_poly_from_element(el)
            if poly is None:
                continue
            tags = el.get("tags", {})
            bld_rows.append({
                "osm_id": str(el.get("id", "")),
                "name": str(tags.get("name", ""))[:70],
                "building_type": str(tags.get("building", "yes"))[:40],
                "geometry": poly,
            })
        bld_utm = gpd.GeoDataFrame(bld_rows, crs=WGS84).to_crs(UTM48N)
        bld_utm["area_m2"] = np.round(bld_utm.geometry.area, 1)
        bld_utm = bld_utm[(bld_utm["area_m2"] >= 8.0) & (bld_utm["area_m2"] <= 80000.0)].reset_index(drop=True)
        log_fn(f"    ✓ Đã lưu {len(bld_utm):,} khối nhà thật (KhoiNhaVaNha).")
    else:
        bld_utm = gpd.GeoDataFrame(
            columns=["osm_id", "name", "building_type", "area_m2", "geometry"],
            crs=UTM48N,
        )

    # ---------- Ghi vào chuẩn mở GeoPackage (EPSG:32648) ----------
    if os.path.exists(GPKG_PATH):
        os.remove(GPKG_PATH)

    clip_gdf_utm.to_file(GPKG_PATH, layer="boundary", driver="GPKG")
    roads_utm.to_file(GPKG_PATH, layer="roads", driver="GPKG")
    blocks_utm.to_file(GPKG_PATH, layer="urban_blocks", driver="GPKG")
    hc_utm.to_file(GPKG_PATH, layer="healthcare_pts", driver="GPKG")
    if not bld_utm.empty:
        bld_utm.to_file(GPKG_PATH, layer="buildings", driver="GPKG")

    size_mb = round(os.path.getsize(GPKG_PATH) / (1024 * 1024), 2)
    report = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": "OpenStreetMap (Overpass API)",
        "zone": zone,
        "bbox_wgs84": list(bbox),
        "crs": UTM48N,
        "gpkg_size_mb": size_mb,
        "invalid_geom_fixed": fixed_count,
        "layers": {
            "roads": len(roads_utm),
            "urban_blocks": len(blocks_utm),
            "healthcare_pts": len(hc_utm),
            "hospitals_only": int((hc_utm["amenity"] == "hospital").sum()),
            "clinics_only": int((hc_utm["amenity"] == "clinic").sum()),
            "pharmacies_only": int((hc_utm["amenity"] == "pharmacy").sum()),
            "buildings": len(bld_utm),
        },
        "total_features": int(len(roads_utm) + len(blocks_utm) + len(hc_utm) + len(bld_utm)),
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    generate_qgis_script(GPKG_PATH, QGIS_SCRIPT_PATH)
    log_fn(f"\n[HOÀN TẤT] GeoPackage: {GPKG_PATH} ({size_mb} MB) | Tổng {report['total_features']:,} đối tượng vector!")
    log_fn(f"[QGIS] Đã tạo script mở trực tiếp trong QGIS Desktop: {QGIS_SCRIPT_PATH}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ETL dữ liệu Vector OpenStreetMap Hà Nội cho EpiCare-GIS")
    parser.add_argument("--zone", choices=list(ZONE_BBOXES.keys()), default="core", help="core (~26 km2) hoặc wide (~57 km2)")
    parser.add_argument("--no-buildings", action="store_true", help="Bỏ qua lớp buildings nếu mạng chậm")
    args = parser.parse_args()
    run_osm_pipeline(zone=args.zone, include_buildings=not args.no_buildings)