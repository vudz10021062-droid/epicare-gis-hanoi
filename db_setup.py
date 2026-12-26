import os
import math
import sqlite3
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, Polygon, LineString
from pyproj import Transformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "epicare_gis.db")

WGS84 = "EPSG:4326"
UTM48N = "EPSG:32648"
HEX_RADIUS_M = 950.0  # Bán kính mỗi ô lục giác (mét)

# Đường bao khu vực nghiên cứu (bao phủ nội thành Hà Nội & Long Biên)
STUDY_RING_LONLAT = [
    (105.720, 20.960),
    (105.745, 20.945),
    (105.875, 20.945),
    (105.915, 20.985),
    (105.925, 21.065),
    (105.890, 21.095),
    (105.760, 21.095),
    (105.720, 21.055),
]

# Tâm tham khảo 12 quận để gán nhãn hành chính & mật độ nền cho ô lục giác
DISTRICT_CENTERS = [
    ("Hoàn Kiếm",    21.0285, 105.8542, 19500, 0.72),
    ("Ba Đình",      21.0365, 105.8260, 16500, 0.58),
    ("Đống Đa",      21.0155, 105.8270, 21000, 0.78),
    ("Hai Bà Trưng", 21.0065, 105.8575, 18500, 0.74),
    ("Cầu Giấy",     21.0345, 105.7920, 16000, 0.60),
    ("Tây Hồ",       21.0665, 105.8215, 9500,  0.48),
    ("Thanh Xuân",   20.9935, 105.8050, 20000, 0.76),
    ("Hoàng Mai",    20.9745, 105.8515, 14500, 0.85),
    ("Long Biên",    21.0450, 105.8950, 7800,  0.55),
    ("Hà Đông",      20.9690, 105.7740, 11500, 0.68),
    ("Nam Từ Liêm",  21.0110, 105.7625, 9200,  0.56),
    ("Bắc Từ Liêm",  21.0675, 105.7580, 7600,  0.62),
]

# 42 nút giao thông & đầu mối bệnh viện Hà Nội
# (node_id, name, lat, lon)
ROAD_NODES_SPEC = [
    ("HK",    "Hồ Hoàn Kiếm",                21.0285, 105.8525),
    ("TND",   "Đầu cầu Chương Dương",        21.0355, 105.8535),
    ("BD",    "Ba Đình - Hoàng Thành",       21.0368, 105.8346),
    ("XP",    "BV Đa khoa Xanh Pôn",         21.0309, 105.8364),
    ("VD",    "BV Hữu nghị Việt Đức",        21.0294, 105.8469),
    ("BV108", "BV TW Quân đội 108",          21.0190, 105.8602),
    ("KM",    "Kim Mã - Liễu Giai",          21.0315, 105.8125),
    ("NHI",   "BV Nhi Trung ương",           21.0256, 105.8075),
    ("LH",    "Láng Hạ - Thái Hà",           21.0155, 105.8158),
    ("NTS",   "Ngã Tư Sở",                   21.0031, 105.8199),
    ("KD",    "Khương Đình - Thanh Xuân",    20.9925, 105.8150),
    ("BM",    "BV Bạch Mai - Ngã Tư Vọng",   21.0005, 105.8412),
    ("TN",    "BV Thanh Nhàn",               21.0038, 105.8576),
    ("DL",    "Đại La - Phố Huế",            21.0085, 105.8515),
    ("MK",    "Minh Khai - Vinmec",          20.9965, 105.8693),
    ("VT",    "Chân cầu Vĩnh Tuy (Tây)",     21.0020, 105.8765),
    ("CL",    "Cổ Linh - Aeon Long Biên",    21.0270, 105.9000),
    ("DG",    "BV Đa khoa Đức Giang",        21.0642, 105.8998),
    ("TA",    "BV Đa khoa Tâm Anh",          21.0427, 105.8758),
    ("NVC",   "Nguyễn Văn Cừ (Long Biên)",   21.0410, 105.8695),
    ("NT",    "Nghi Tàm - Âu Cơ",            21.0660, 105.8340),
    ("NTAN",  "Đầu cầu Nhật Tân",            21.0790, 105.8170),
    ("PD",    "BV Đa khoa Phương Đông",      21.0688, 105.7760),
    ("CN",    "Cổ Nhuế - Phạm Văn Đồng",     21.0640, 105.7795),
    ("HQV",   "Hoàng Quốc Việt",             21.0465, 105.7905),
    ("BVE",   "BV E",                        21.0480, 105.7885),
    ("CG",    "Cầu Giấy - Xuân Thủy",        21.0368, 105.7830),
    ("BV198", "BV 19-8 Bộ Công an",          21.0320, 105.7798),
    ("CD",    "Cầu Diễn - Hồ Tùng Mậu",      21.0390, 105.7640),
    ("NH",    "Nhổn - Bắc Từ Liêm",          21.0535, 105.7365),
    ("MD",    "Mỹ Đình - Lê Đức Thọ",        21.0220, 105.7715),
    ("TDH",   "Big C - Trần Duy Hưng",       21.0070, 105.7928),
    ("KDT",   "Khuất Duy Tiến - Nguyễn Trãi",20.9912, 105.8015),
    ("LVL",   "Tố Hữu - Lê Văn Lương",       20.9965, 105.7780),
    ("DLTL",  "Đại lộ Thăng Long - Mễ Trì",  21.0070, 105.7565),
    ("HD",    "BV Đa khoa Hà Đông",          20.9718, 105.7755),
    ("BV103", "BV Quân y 103",               20.9688, 105.7897),
    ("TT",    "BV K Tân Triều - Văn Quán",   20.9585, 105.7920),
    ("LD",    "Linh Đàm - Hoàng Mai",        20.9648, 105.8260),
    ("GB",    "Bến xe Giáp Bát",             20.9800, 105.8415),
    ("YS",    "Yên Sở - Vành đai 3",         20.9655, 105.8630),
    ("LN",    "Lĩnh Nam - Tam Trinh",        20.9785, 105.8705),
]

# Các tuyến đường liên thông (u, v, tên tuyến, cấp đường, tốc độ chuẩn km/h)
ROAD_EDGES_SPEC = [
    ("HK", "TND", "Trần Quang Khải", "Trục chính", 32),
    ("HK", "VD", "Tràng Thi - Phủ Doãn", "Nội đô", 25),
    ("HK", "DL", "Phố Huế - Bà Triệu", "Trục chính", 28),
    ("VD", "XP", "Điện Biên Phủ - Nguyễn Thái Học", "Nội đô", 26),
    ("XP", "BD", "Chu Văn An - Hoàng Diệu", "Nội đô", 28),
    ("BD", "NT", "Thanh Niên - Nghi Tàm", "Trục chính", 34),
    ("BD", "KM", "Kim Mã", "Trục chính", 30),
    ("XP", "KM", "Giảng Võ - Cát Linh", "Nội đô", 26),
    ("HK", "BV108", "Trần Hưng Đạo", "Trục chính", 32),
    ("BV108", "TN", "Lò Đúc - Thanh Nhàn", "Nội đô", 26),
    ("DL", "TN", "Đại Cồ Việt - Bạch Mai", "Trục chính", 28),
    ("TN", "MK", "Kim Ngưu - Minh Khai", "Trục chính", 26),
    ("BV108", "MK", "Nguyễn Khoái", "Trục chính", 34),
    ("DL", "BM", "Giải Phóng (đoạn Lê Duẩn)", "Trục chính", 28),
    ("TN", "BM", "Lê Thanh Nghị", "Nội đô", 24),
    ("KM", "NHI", "Nguyễn Chí Thanh - Đê La Thành", "Trục chính", 26),
    ("KM", "LH", "Thái Hà - Huỳnh Thúc Kháng", "Nội đô", 25),
    ("NHI", "LH", "Đường Láng (đoạn trên)", "Trục chính", 28),
    ("NHI", "CG", "Cầu Giấy - Kim Mã", "Trục chính", 28),
    ("LH", "NTS", "Tây Sơn - Đường Láng", "Trục chính", 22),
    ("NTS", "BM", "Trường Chinh (Vành đai 2)", "Vành đai", 35),
    ("NTS", "KD", "Khương Trung - Nguyễn Trãi", "Nội đô", 22),
    ("NTS", "KDT", "Nguyễn Trãi", "Trục chính", 24),
    ("KD", "KDT", "Khương Đình - Vành đai 2.5", "Nội đô", 26),
    ("KD", "LD", "Bùi Xương Trạch - Định Công", "Nội đô", 25),
    ("BM", "GB", "Giải Phóng", "Trục chính", 30),
    ("GB", "LD", "Giải Phóng - Linh Đàm", "Trục chính", 32),
    ("BM", "MK", "Minh Khai (Vành đai 2)", "Vành đai", 34),
    ("MK", "VT", "Minh Khai - Chân cầu Vĩnh Tuy", "Vành đai", 36),
    ("MK", "LN", "Tam Trinh", "Trục chính", 28),
    ("VT", "LN", "Nguyễn Khoái - Lĩnh Nam", "Trục chính", 32),
    ("GB", "LN", "Vành đai 2.5 - Tân Mai", "Nội đô", 26),
    ("GB", "YS", "Pháp Vân - Tam Trinh", "Trục chính", 34),
    ("LD", "YS", "Vành đai 3 (Hoàng Mai)", "Vành đai", 48),
    ("LN", "YS", "Vành đai 3 - Yên Sở", "Vành đai", 45),
    ("LD", "TT", "Nguyễn Xiển - Xa La", "Vành đai", 40),
    ("TND", "NVC", "Cầu Chương Dương", "Cầu vượt sông", 30),
    ("VT", "CL", "Cầu Vĩnh Tuy", "Cầu vượt sông", 45),
    ("NVC", "TA", "Nguyễn Văn Cừ - Hoàng Như Tiếp", "Trục chính", 34),
    ("TA", "DG", "Ngô Gia Tự", "Trục chính", 36),
    ("NVC", "CL", "Cổ Linh - Nguyễn Văn Linh", "Vành đai", 40),
    ("CL", "DG", "Đoàn Khuê - Vành đai", "Trục chính", 38),
    ("TND", "NT", "Yên Phụ - Nghi Tàm", "Trục chính", 34),
    ("TA", "CL", "Đàm Quang Trung", "Trục chính", 36),
    ("NT", "NTAN", "Âu Cơ - An Dương Vương", "Trục chính", 36),
    ("NTAN", "PD", "Võ Chí Công - Cổ Nhuế", "Vành đai", 44),
    ("NT", "HQV", "Võ Chí Công (đoạn Bưởi)", "Vành đai", 44),
    ("KM", "HQV", "Vành đai 2 - Bưởi", "Vành đai", 40),
    ("PD", "CN", "Phạm Văn Đồng (Vành đai 3)", "Vành đai", 46),
    ("CN", "HQV", "Phạm Văn Đồng", "Vành đai", 44),
    ("HQV", "BVE", "Hoàng Quốc Việt - Trần Cung", "Trục chính", 30),
    ("CN", "BVE", "Tân Xuân - Trần Cung", "Nội đô", 28),
    ("BVE", "CG", "Nguyễn Phong Sắc", "Trục chính", 30),
    ("HQV", "CG", "Nguyễn Văn Huyên", "Trục chính", 32),
    ("CG", "BV198", "Xuân Thủy - Trần Bình", "Trục chính", 28),
    ("CN", "CD", "Phúc Diễn - Cầu Diễn", "Trục chính", 34),
    ("BV198", "CD", "Hồ Tùng Mậu", "Trục chính", 32),
    ("CD", "NH", "Quốc lộ 32 (Nhổn)", "Trục chính", 36),
    ("BV198", "MD", "Phạm Hùng (Vành đai 3)", "Vành đai", 45),
    ("CD", "MD", "Lê Đức Thọ", "Trục chính", 34),
    ("NH", "DLTL", "Đường 70 (Tây Tựu - Xuân Phương)", "Trục chính", 36),
    ("MD", "DLTL", "Lê Quang Đạo - Đại lộ Thăng Long", "Vành đai", 50),
    ("MD", "TDH", "Phạm Hùng - Big C", "Vành đai", 44),
    ("CG", "TDH", "Đường Láng - Trần Duy Hưng", "Trục chính", 30),
    ("LH", "TDH", "Trần Duy Hưng - Láng Hạ", "Trục chính", 28),
    ("TDH", "KDT", "Khuất Duy Tiến (Vành đai 3)", "Vành đai", 44),
    ("TDH", "DLTL", "Đại lộ Thăng Long", "Vành đai", 52),
    ("TDH", "LVL", "Hoàng Đạo Thúy - Lê Văn Lương", "Trục chính", 28),
    ("DLTL", "LVL", "Sa Đôi - Tố Hữu", "Trục chính", 36),
    ("LVL", "KDT", "Tố Hữu - Khuất Duy Tiến", "Trục chính", 28),
    ("LVL", "HD", "Tố Hữu - Quang Trung", "Trục chính", 32),
    ("KDT", "HD", "Nguyễn Trãi - Trần Phú", "Trục chính", 28),
    ("KDT", "TT", "Nguyễn Xiển (Vành đai 3)", "Vành đai", 44),
    ("HD", "BV103", "Phùng Hưng", "Trục chính", 28),
    ("BV103", "TT", "Đường 70 - Tân Triều", "Trục chính", 30),
    ("HD", "TT", "Văn Quán - Chiến Thắng", "Nội đô", 26),
]

# 13 bệnh viện cấp cứu gắn trực tiếp vào các nút giao thông thực
# (hospital_id, name, node_id, tier, beds, icu_beds, ambulances, emergency_24h)
HOSPITALS_SPEC = [
    ("H01", "BV Bạch Mai",                  "BM",    "Tuyến TW / Đặc biệt",    3200, 140, 12, 1),
    ("H02", "BV Hữu nghị Việt Đức",         "VD",    "Tuyến TW / Đặc biệt",    1500, 110, 10, 1),
    ("H03", "BV TW Quân đội 108",           "BV108", "Tuyến TW / Đặc biệt",    2000, 120, 10, 1),
    ("H04", "BV Nhi Trung ương",            "NHI",   "Tuyến TW / Đặc biệt",    1900,  95,  6, 1),
    ("H05", "BV E",                         "BVE",   "Tuyến TW / Đặc biệt",     950,  55,  6, 1),
    ("H06", "BV K (CS Tân Triều)",          "TT",    "Tuyến TW / Đặc biệt",    1800,  70,  4, 1),
    ("H07", "BV Quân y 103",                "BV103", "Tuyến TW / Đặc biệt",    1400,  80,  7, 1),
    ("H08", "BV 19-8 Bộ Công an",           "BV198", "Tuyến TW / Đặc biệt",     850,  42,  5, 1),
    ("H09", "BV Đa khoa Xanh Pôn",          "XP",    "Tuyến Thành phố / Quận",  650,  38,  5, 1),
    ("H10", "BV Thanh Nhàn",                "TN",    "Tuyến Thành phố / Quận",  750,  40,  5, 1),
    ("H11", "BV Đa khoa Đức Giang",         "DG",    "Tuyến Thành phố / Quận",  700,  35,  6, 1),
    ("H12", "BV Đa khoa Hà Đông",           "HD",    "Tuyến Thành phố / Quận",  800,  42,  6, 1),
    ("H13", "BV ĐKQT Vinmec Times City",    "MK",    "Tư nhân / Quốc tế",       500,  35,  6, 1),
    ("H14", "BV Đa khoa Tâm Anh",           "TA",    "Tư nhân / Quốc tế",       450,  30,  4, 1),
    ("H15", "BV Đa khoa Phương Đông",       "PD",    "Tư nhân / Quốc tế",       280,  18,  3, 1),
]


def _make_flat_top_hex(cx, cy, r):
    return Polygon([
        (cx + r * math.cos(math.radians(60 * k)), cy + r * math.sin(math.radians(60 * k)))
        for k in range(6)
    ])


def _generate_hex_grid(seed=2026):
    rng = np.random.default_rng(seed)
    trans_to_utm = Transformer.from_crs(WGS84, UTM48N, always_xy=True)
    trans_to_4326 = Transformer.from_crs(UTM48N, WGS84, always_xy=True)

    study_4326 = Polygon(STUDY_RING_LONLAT)
    study_utm = gpd.GeoSeries([study_4326], crs=WGS84).to_crs(UTM48N).iloc[0]
    minx, miny, maxx, maxy = study_utm.bounds

    # Tâm tham khảo các quận theo hệ mét UTM 48N
    d_info = []
    for name, lat, lon, dens, base_vuln in DISTRICT_CENTERS:
        dx, dy = trans_to_utm.transform(lon, lat)
        d_info.append((name, dx, dy, dens, base_vuln))

    hex_area_km2 = (1.5 * math.sqrt(3) * HEX_RADIUS_M ** 2) / 1e6
    step_x = 1.5 * HEX_RADIUS_M
    step_y = math.sqrt(3) * HEX_RADIUS_M

    rows = []
    col_idx = 0
    x = minx
    cell_num = 1
    while x <= maxx + HEX_RADIUS_M:
        y_offset = 0.0 if (col_idx % 2 == 0) else 0.5 * step_y
        y = miny + y_offset
        while y <= maxy + HEX_RADIUS_M:
            pt = Point(x, y)
            if study_utm.contains(pt):
                poly_utm = _make_flat_top_hex(x, y, HEX_RADIUS_M)
                poly_4326 = Polygon([trans_to_4326.transform(px, py) for px, py in poly_utm.exterior.coords])
                clon, clat = trans_to_4326.transform(x, y)

                # Gán quận gần nhất
                best_d = min(d_info, key=lambda item: (item[1] - x) ** 2 + (item[2] - y) ** 2)
                d_name, _, _, dens, base_vuln = best_d

                pop = int(max(3500, dens * hex_area_km2 * rng.uniform(0.75, 1.25)))
                vuln = float(np.clip(base_vuln + rng.normal(0.0, 0.08), 0.20, 0.95))

                rows.append({
                    "cell_id": f"HEX{cell_num:03d}",
                    "district": d_name,
                    "population": pop,
                    "vuln_index": round(vuln, 3),
                    "center_lat": round(clat, 6),
                    "center_lon": round(clon, 6),
                    "geom_wkt": poly_4326.wkt,
                    "cx_utm": x,
                    "cy_utm": y,
                })
                cell_num += 1
            y += step_y
        x += step_x
        col_idx += 1

    return pd.DataFrame(rows)


def _generate_epidemic_cases(hex_df, seed=2026):
    """Mô phỏng lan truyền dịch tễ theo 12 tuần (ổ dịch di chuyển & nở rộng theo thời gian)."""
    rng = np.random.default_rng(seed)
    trans_to_utm = Transformer.from_crs(WGS84, UTM48N, always_xy=True)
    trans_to_4326 = Transformer.from_crs(UTM48N, WGS84, always_xy=True)

    # Tọa độ tâm ổ dịch tham chiếu cho 3 nhóm bệnh
    epi_centers = {
        "Sốt xuất huyết": [
            (20.974, 105.845, 1, 1.00),   # Hoàng Mai / Giáp Bát (bùng phát sớm)
            (21.012, 105.825, 4, 0.85),   # Đống Đa (lan từ tuần 4)
            (20.985, 105.802, 7, 0.65),   # Thanh Xuân (bùng phát muộn)
        ],
        "Cúm A": [
            (21.033, 105.792, 1, 0.95),   # Cầu Giấy (đại học, văn phòng)
            (21.028, 105.848, 3, 0.80),   # Hoàn Kiếm - Ba Đình
            (21.045, 105.885, 6, 0.60),   # Long Biên
        ],
        "Chấn thương cấp cứu": [
            (21.003, 105.820, 1, 0.80),   # Trục Ngã Tư Sở
            (20.991, 105.801, 1, 0.70),   # Trục Khuất Duy Tiến - Nguyễn Trãi
            (21.038, 105.862, 1, 0.55),   # Cầu Chương Dương - NVC
        ],
    }

    hex_xy = hex_df[["cx_utm", "cy_utm"]].to_numpy()
    hex_ids = hex_df["cell_id"].to_numpy()
    hex_polys = gpd.GeoSeries.from_wkt(hex_df["geom_wkt"], crs=WGS84).to_crs(UTM48N).tolist()

    # Dùng STRtree để khớp nhanh ca bệnh rơi vào đúng ô lục giác
    from shapely import STRtree
    hex_tree = STRtree(hex_polys)

    records = []
    case_idx = 1

    for disease, seeds_list in epi_centers.items():
        utm_seeds = []
        for lat, lon, start_w, intensity in seeds_list:
            sx, sy = trans_to_utm.transform(lon, lat)
            utm_seeds.append((sx, sy, start_w, intensity))

        for week in range(1, 13):
            # Đường cong dịch tễ (đỉnh dịch quanh tuần 8-9 đối với truyền nhiễm)
            if disease == "Chấn thương cấp cứu":
                n_week = int(rng.integers(24, 34))
            elif disease == "Sốt xuất huyết":
                n_week = int(20 + 55 * math.exp(-0.5 * ((week - 8.2) / 2.8) ** 2))
            else:
                n_week = int(16 + 44 * math.exp(-0.5 * ((week - 7.0) / 2.6) ** 2))

            active_seeds = [s for s in utm_seeds if s[2] <= week]
            weights = np.array([s[3] for s in active_seeds], dtype=float)
            weights /= weights.sum()

            for _ in range(n_week):
                if rng.random() < 0.80:
                    chosen = active_seeds[rng.choice(len(active_seeds), p=weights)]
                    spread = 1800.0 if disease == "Chấn thương cấp cứu" else (1400.0 + (week - chosen[2]) * 260.0)
                    px = chosen[0] + rng.normal(0.0, spread)
                    py = chosen[1] + rng.normal(0.0, spread)
                    # Bám về ô gần nhất nếu trôi ra ngoài rìa
                    d2 = (hex_xy[:, 0] - px) ** 2 + (hex_xy[:, 1] - py) ** 2
                    if d2.min() > HEX_RADIUS_M ** 2:
                        k = int(np.argmin(d2))
                        px = hex_xy[k, 0] + rng.uniform(-450, 450)
                        py = hex_xy[k, 1] + rng.uniform(-450, 450)
                else:
                    # Ca rải rác nền
                    k = int(rng.integers(0, len(hex_df)))
                    px = hex_xy[k, 0] + rng.uniform(-500, 500)
                    py = hex_xy[k, 1] + rng.uniform(-500, 500)

                pt_utm = Point(px, py)
                hits = hex_tree.query(pt_utm, predicate="intersects")
                if len(hits) > 0:
                    cell_id = str(hex_ids[int(hits[0])])
                else:
                    d2 = (hex_xy[:, 0] - px) ** 2 + (hex_xy[:, 1] - py) ** 2
                    cell_id = str(hex_ids[int(np.argmin(d2))])

                lon, lat = trans_to_4326.transform(px, py)
                sev = rng.choice(["Nhẹ", "Trung bình", "Nặng"], p=[0.52, 0.34, 0.14])
                records.append({
                    "case_id": f"C{case_idx:05d}",
                    "week": week,
                    "disease": disease,
                    "severity": sev,
                    "cell_id": cell_id,
                    "lat": round(lat, 6),
                    "lon": round(lon, 6),
                    "geom_wkt": Point(lon, lat).wkt,
                })
                case_idx += 1

    return pd.DataFrame(records)


def build_database(db_path=DB_PATH, force_rebuild=False):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    if os.path.exists(db_path) and not force_rebuild:
        return db_path

    if os.path.exists(db_path):
        os.remove(db_path)

    trans_to_utm = Transformer.from_crs(WGS84, UTM48N, always_xy=True)

    # 1) Nút giao thông
    nodes_rows = []
    nodes_lookup = {}
    for nid, name, lat, lon in ROAD_NODES_SPEC:
        x_m, y_m = trans_to_utm.transform(lon, lat)
        nodes_lookup[nid] = (lat, lon, x_m, y_m, name)
        nodes_rows.append({
            "node_id": nid,
            "name": name,
            "lat": lat,
            "lon": lon,
            "geom_wkt": Point(lon, lat).wkt,
        })
    nodes_df = pd.DataFrame(nodes_rows)

    # 2) Tuyến đường (chiều dài thực tính trên hệ mét UTM 48N * hệ số quanh co thực 1.12)
    edges_rows = []
    for i, (u, v, rname, rclass, spd) in enumerate(ROAD_EDGES_SPEC, start=1):
        lat1, lon1, x1, y1, _ = nodes_lookup[u]
        lat2, lon2, x2, y2, _ = nodes_lookup[v]
        length_m = round(math.hypot(x2 - x1, y2 - y1) * 1.12, 1)
        geom = LineString([(lon1, lat1), (lon2, lat2)])
        edges_rows.append({
            "edge_id": f"E{i:03d}",
            "source": u,
            "target": v,
            "road_name": rname,
            "road_class": rclass,
            "length_m": length_m,
            "base_speed_kmh": float(spd),
            "geom_wkt": geom.wkt,
        })
    edges_df = pd.DataFrame(edges_rows)

    # 3) Bệnh viện
    hosp_rows = []
    for hid, name, nid, tier, beds, icu, amb, em in HOSPITALS_SPEC:
        lat, lon, _, _, _ = nodes_lookup[nid]
        hosp_rows.append({
            "hospital_id": hid,
            "name": name,
            "node_id": nid,
            "tier": tier,
            "beds": beds,
            "icu_beds": icu,
            "ambulances": amb,
            "emergency_24h": em,
            "lat": lat,
            "lon": lon,
            "geom_wkt": Point(lon, lat).wkt,
        })
    hosp_df = pd.DataFrame(hosp_rows)

    # 4) Lưới lục giác & ca bệnh
    hex_df = _generate_hex_grid()
    cases_df = _generate_epidemic_cases(hex_df)

    # 5) Ghi vào SQLite với ràng buộc quan hệ & chỉ mục
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript("""
        PRAGMA foreign_keys = ON;

        CREATE TABLE road_nodes (
            node_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            geom_wkt TEXT NOT NULL
        );

        CREATE TABLE road_edges (
            edge_id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            target TEXT NOT NULL,
            road_name TEXT NOT NULL,
            road_class TEXT NOT NULL,
            length_m REAL NOT NULL,
            base_speed_kmh REAL NOT NULL,
            geom_wkt TEXT NOT NULL,
            FOREIGN KEY (source) REFERENCES road_nodes(node_id),
            FOREIGN KEY (target) REFERENCES road_nodes(node_id)
        );

        CREATE TABLE hospitals (
            hospital_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            node_id TEXT NOT NULL,
            tier TEXT NOT NULL,
            beds INTEGER NOT NULL,
            icu_beds INTEGER NOT NULL,
            ambulances INTEGER NOT NULL,
            emergency_24h INTEGER NOT NULL,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            geom_wkt TEXT NOT NULL,
            FOREIGN KEY (node_id) REFERENCES road_nodes(node_id)
        );

        CREATE TABLE hex_cells (
            cell_id TEXT PRIMARY KEY,
            district TEXT NOT NULL,
            population INTEGER NOT NULL,
            vuln_index REAL NOT NULL,
            center_lat REAL NOT NULL,
            center_lon REAL NOT NULL,
            geom_wkt TEXT NOT NULL
        );

        CREATE TABLE epidemic_cases (
            case_id TEXT PRIMARY KEY,
            week INTEGER NOT NULL,
            disease TEXT NOT NULL,
            severity TEXT NOT NULL,
            cell_id TEXT NOT NULL,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            geom_wkt TEXT NOT NULL,
            FOREIGN KEY (cell_id) REFERENCES hex_cells(cell_id)
        );

        CREATE INDEX idx_cases_week ON epidemic_cases(week);
        CREATE INDEX idx_cases_disease ON epidemic_cases(disease);
        CREATE INDEX idx_cases_cell ON epidemic_cases(cell_id);
        CREATE INDEX idx_hex_district ON hex_cells(district);
    """)

    nodes_df.to_sql("road_nodes", conn, if_exists="append", index=False)
    edges_df.to_sql("road_edges", conn, if_exists="append", index=False)
    hosp_df.to_sql("hospitals", conn, if_exists="append", index=False)
    hex_df.drop(columns=["cx_utm", "cy_utm"]).to_sql("hex_cells", conn, if_exists="append", index=False)
    cases_df.to_sql("epidemic_cases", conn, if_exists="append", index=False)

    conn.commit()
    conn.close()
    print(
        f"[OK] Đã tạo CSDL {db_path}: {len(hex_df)} ô lục giác, {len(hosp_df)} bệnh viện, "
        f"{len(nodes_df)} nút giao, {len(edges_df)} tuyến đường, {len(cases_df)} ca bệnh."
    )
    return db_path


if __name__ == "__main__":
    build_database(force_rebuild=True)