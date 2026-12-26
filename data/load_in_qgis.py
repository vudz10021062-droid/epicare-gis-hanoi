# -*- coding: utf-8 -*-
# Cách dùng trong QGIS Desktop:
#   Plugins -> Python Console -> Show Editor -> Open Script -> chọn file này -> Run Script
# pyright: reportMissingImports=false, reportUndefinedVariable=false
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

GPKG_PATH = 'D:\\epicare_gis_hanoi\\data\\epicare_hanoi_osm.gpkg'
project = QgsProject.instance()
project.setCrs(QgsCoordinateReferenceSystem("EPSG:32648"))

def add_layer(layer_name, display_name):
    uri = f"{GPKG_PATH}|layername={layer_name}"
    lyr = QgsVectorLayer(uri, display_name, "ogr")
    if lyr.isValid():
        project.addMapLayer(lyr)
        return lyr
    return None

# 1. Nền giao thông & đô thị (Phong cách Hình 3.2 QGIS)
lyr_blocks = add_layer("urban_blocks", "KhuChucNang_DoThi")
if lyr_blocks:
    cats = [
        QgsRendererCategory("BenhVien_YTe", QgsFillSymbol.createSimple({"color": "#f49cb8", "outline_color": "#881337", "outline_width": "0.35"}), "Bệnh viện / Y tế"),
        QgsRendererCategory("KhuChucNang_Tim", QgsFillSymbol.createSimple({"color": "#8b4e9e", "outline_color": "#4a235a", "outline_width": "0.28"}), "Khu chức năng / Trường / TM"),
        QgsRendererCategory("CongVien_CayXanh", QgsFillSymbol.createSimple({"color": "#d4efd0", "outline_color": "#5b9a68", "outline_width": "0.25"}), "Công viên / Cây xanh"),
        QgsRendererCategory("MatNuoc", QgsFillSymbol.createSimple({"color": "#b8ddf8", "outline_color": "#3b82f6", "outline_width": "0.30"}), "Mặt nước / Sông hồ"),
    ]
    lyr_blocks.setRenderer(QgsCategorizedSymbolRenderer("block_type", cats))

lyr_roads = add_layer("roads", "MangLuoiGiaoThong")
if lyr_roads:
    rcats = [
        QgsRendererCategory("TrucChinh", QgsLineSymbol.createSimple({"color": "#3f7a47", "width": "0.90"}), "Trục chính / Vành đai"),
        QgsRendererCategory("DuongGom", QgsLineSymbol.createSimple({"color": "#5b9a68", "width": "0.60"}), "Đường gom / Liên phường"),
        QgsRendererCategory("DuongNoiDo", QgsLineSymbol.createSimple({"color": "#74ac7d", "width": "0.35"}), "Đường nội đô"),
        QgsRendererCategory("NgoHem", QgsLineSymbol.createSimple({"color": "#94c49b", "width": "0.18"}), "Ngõ / Hẻm"),
    ]
    lyr_roads.setRenderer(QgsCategorizedSymbolRenderer("road_class", rcats))

# 2. Khối nhà (mặc định xanh thép giống ảnh QGIS số 2)
lyr_bld = add_layer("buildings", "KhoiNhaVaNha")
if lyr_bld:
    lyr_bld.setRenderer(QgsSingleSymbolRenderer(
        QgsFillSymbol.createSimple({"color": "#2c7fb8", "outline_color": "#1d5a8a", "outline_width": "0.08"})
    ))

# 3. Cơ sở y tế cấp cứu (Ngôi sao đỏ giống DonViQuanLyDienLuc)
lyr_pts = add_layer("healthcare_pts", "CoSoYTe_CapCuu")
if lyr_pts:
    lyr_pts.setSubsetString("amenity IN ('hospital', 'clinic')")
    lyr_pts.setRenderer(QgsSingleSymbolRenderer(
        QgsMarkerSymbol.createSimple({"name": "star", "color": "#ef4444", "outline_color": "#7f1d1d", "outline_width": "0.35", "size": "5.2"})
    ))

# Zoom đến vùng dữ liệu
if lyr_roads:
    iface.setActiveLayer(lyr_roads)
    iface.zoomToActiveLayer()
print("Đã nạp thành công bản đồ EpiCare-GIS Hà Nội (EPSG:32648) vào QGIS!")
