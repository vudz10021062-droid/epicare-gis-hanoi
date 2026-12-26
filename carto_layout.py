import io
import math
import numpy as np
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import matplotlib.ticker as mticker
import matplotlib.patheffects as patheffects
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.path import Path


def make_pin_marker():
    """Path giọt nước chuẩn (mũi nhọn tại (0, 0)) dùng cho bảng chú giải."""
    angles = np.linspace(-0.1854 * math.pi, 1.1854 * math.pi, 32)
    cx, cy, r = 0.0, 0.56, 0.36
    arc = [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in angles]
    verts = [(0.0, 0.0)] + arc + [(0.0, 0.0)]
    codes = [Path.MOVETO] + [Path.LINETO] * (len(verts) - 2) + [Path.CLOSEPOLY]
    return Path(verts, codes)


def _add_map_pin(ax, x, y, style="hospital", color="#ea4335", scale=1.0):
    """Vẽ icon ghim địa chỉ Google Maps sắc nét ở mọi mức DPI, mũi nhọn neo đúng (x, y)."""
    w, h = 22.0 * scale, 29.0 * scale
    da = DrawingArea(w, h, 0, 0)

    # Bóng đổ mềm dưới mũi ghim
    da.add_artist(
        mpatches.Ellipse((w * 0.5, h * 0.068), w * 0.34, h * 0.082, facecolor="#000000", alpha=0.22, lw=0)
    )

    # Thân giọt nước (tiếp tuyến mượt giữa mũi nhọn và hình tròn trên)
    cx, cy = w * 0.5, h * 0.62
    r = w * 0.40
    tip_y = h * 0.069
    angles = np.linspace(-0.1854 * math.pi, 1.1854 * math.pi, 36)
    arc_pts = [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in angles]
    verts = [(w * 0.5, tip_y)] + arc_pts + [(w * 0.5, tip_y)]
    codes = [Path.MOVETO] + [Path.LINETO] * (len(verts) - 2) + [Path.CLOSEPOLY]
    da.add_artist(
        mpatches.PathPatch(
            Path(verts, codes),
            facecolor=color,
            edgecolor="#ffffff",
            linewidth=1.2 * scale,
            zorder=2,
        )
    )

    # Chấm trắng hoặc chữ thập y tế ở tâm
    da.add_artist(mpatches.Circle((cx, cy), r * 0.56, facecolor="#ffffff", edgecolor="none", zorder=3))
    if style == "hospital":
        cw, ch = r * 0.30, r * 0.78
        da.add_artist(mpatches.Rectangle((cx - cw / 2, cy - ch / 2), cw, ch, facecolor=color, lw=0, zorder=4))
        da.add_artist(mpatches.Rectangle((cx - ch / 2, cy - cw / 2), ch, cw, facecolor=color, lw=0, zorder=4))
    else:
        da.add_artist(mpatches.Circle((cx, cy), r * 0.24, facecolor="#b31412", edgecolor="none", zorder=4))

    ab = AnnotationBbox(
        da,
        (x, y),
        xycoords="data",
        box_alignment=(0.5, tip_y / h),
        frameon=False,
        pad=0,
        zorder=20,
    )
    ax.add_artist(ab)


def _draw_scale_bar(ax, xmin, ymin, width_m, height_m):
    target = width_m * 0.22
    candidates = [200, 500, 1000, 2000, 5000]
    bar_m = min(candidates, key=lambda c: abs(c - target))
    x0 = xmin + width_m * 0.035
    y0 = ymin + height_m * 0.042
    bar_h = height_m * 0.015

    ax.add_patch(mpatches.Rectangle((x0, y0), bar_m / 2, bar_h, facecolor="#202124", edgecolor="#202124", lw=0.7, zorder=25))
    ax.add_patch(mpatches.Rectangle((x0 + bar_m / 2, y0), bar_m / 2, bar_h, facecolor="#ffffff", edgecolor="#202124", lw=0.7, zorder=25))

    end_label = f"{bar_m // 1000} km" if bar_m >= 1000 else f"{bar_m} m"
    mid_label = f"{bar_m // 2} m" if bar_m < 1000 else f"{bar_m / 2000:.1f} km"
    bbox_style = dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none", alpha=0.85)
    ax.text(x0, y0 + bar_h * 1.45, "0", fontsize=7.5, ha="center", va="bottom", fontweight="bold", color="#202124", bbox=bbox_style, zorder=26)
    ax.text(x0 + bar_m / 2, y0 + bar_h * 1.45, mid_label, fontsize=7.5, ha="center", va="bottom", color="#202124", bbox=bbox_style, zorder=26)
    ax.text(x0 + bar_m, y0 + bar_h * 1.45, end_label, fontsize=7.5, ha="center", va="bottom", fontweight="bold", color="#202124", bbox=bbox_style, zorder=26)


def _draw_north_arrow(ax, xmax, ymax, width_m, height_m):
    cx = xmax - width_m * 0.048
    cy = ymax - height_m * 0.078
    s = height_m * 0.042
    ax.add_patch(mpatches.Polygon([[cx, cy + s], [cx - s * 0.42, cy - s * 0.55], [cx, cy - s * 0.25]],
                                  facecolor="#202124", edgecolor="#202124", lw=0.7, zorder=25))
    ax.add_patch(mpatches.Polygon([[cx, cy + s], [cx + s * 0.42, cy - s * 0.55], [cx, cy - s * 0.25]],
                                  facecolor="#ffffff", edgecolor="#202124", lw=0.7, zorder=25))
    ax.text(cx, cy + s * 1.18, "N", fontsize=10, fontweight="bold", ha="center", va="bottom", color="#202124", zorder=26)


def render_qgis_print_layout(
    style_mode,
    boundary_utm,
    roads_utm,
    blocks_utm,
    buildings_utm,
    hc_pts_utm,
    query_bld_utm=None,
    buffer_geom_utm=None,
    title_text="BẢN ĐỒ KHÔNG GIAN Y TẾ & HẠ TẦNG ĐÔ THỊ HÀ NỘI",
    subtitle_text="Hệ quy chiếu: WGS 84 / UTM Zone 48N (EPSG:32648) · Nguồn Vector: OpenStreetMap",
    dpi=220,
    show_roads=True,
    show_blocks=True,
    show_buildings=True,
    show_query=True,
    show_pts=True,
    pin_style="hospital",
    show_labels=True,
):
    """
    style_mode:
      - "google_maps": Phong cách Google Maps (nền xám kem, đường 2 lớp vàng cam/trắng, hồ xanh nhạt, BV hồng phấn)
      - "urban_cad": Phong cách Hình 3.2 (đường xanh lá, khối tím, bệnh viện hồng)
      - "building_query": Phong cách Ảnh QGIS 2 (khối nhà xanh thép, truy vấn vàng)
    """
    bg_color = "#f1f3f4" if style_mode == "google_maps" else "#ffffff"
    fig, ax = plt.subplots(figsize=(11.5, 7.6), dpi=dpi, facecolor="#ffffff")
    ax.set_facecolor(bg_color)

    minx, miny, maxx, maxy = boundary_utm.total_bounds
    width_m = max(maxx - minx, 1.0)
    height_m = max(maxy - miny, 1.0)

    if style_mode == "google_maps":
        if show_blocks and blocks_utm is not None and not blocks_utm.empty:
            water = blocks_utm[blocks_utm["block_type"] == "MatNuoc"]
            parks = blocks_utm[blocks_utm["block_type"] == "CongVien_CayXanh"]
            urban = blocks_utm[blocks_utm["block_type"] == "KhuChucNang_Tim"]
            hosp_zone = blocks_utm[blocks_utm["block_type"] == "BenhVien_YTe"]

            if not urban.empty:
                urban.plot(ax=ax, facecolor="#e8eaed", edgecolor="#dadce0", linewidth=0.25, zorder=1)
            if not parks.empty:
                parks.plot(ax=ax, facecolor="#c6e5b1", edgecolor="#a5d697", linewidth=0.25, zorder=2)
            if not water.empty:
                water.plot(ax=ax, facecolor="#aadaff", edgecolor="#7ab8f5", linewidth=0.35, zorder=3)
            if not hosp_zone.empty:
                hosp_zone.plot(ax=ax, facecolor="#fde2e4", edgecolor="#f28b82", linewidth=0.45, zorder=4)

        if show_buildings and buildings_utm is not None and not buildings_utm.empty:
            buildings_utm.plot(ax=ax, facecolor="#dfe3e8", edgecolor="#c7ced6", linewidth=0.12, alpha=0.95, zorder=5)

        # Vẽ đường 2 lớp (casing trước, lõi sau) đúng chất Google Maps
        if show_roads and roads_utm is not None and not roads_utm.empty:
            tiers = [
                ("NgoHem", "#d5d9df", 0.55, "#ffffff", 0.30, 6),
                ("DuongNoiDo", "#cfd4dc", 1.05, "#ffffff", 0.65, 8),
                ("DuongGom", "#e0c068", 1.75, "#fff2a8", 1.18, 10),
                ("TrucChinh", "#d9922b", 2.60, "#fdd663", 1.85, 12),
            ]
            for cls, c_col, c_lw, f_col, f_lw, zo in tiers:
                sub = roads_utm[roads_utm["road_class"] == cls]
                if not sub.empty:
                    sub.plot(ax=ax, color=c_col, linewidth=c_lw, zorder=zo)
                    sub.plot(ax=ax, color=f_col, linewidth=f_lw, zorder=zo + 1)

        legend_items = [
            mpatches.Patch(facecolor="#fde2e4", edgecolor="#f28b82", label="Khuôn viên Bệnh viện / Y tế"),
            mpatches.Patch(facecolor="#c6e5b1", edgecolor="#a5d697", label="Công viên / Cây xanh"),
            mpatches.Patch(facecolor="#aadaff", edgecolor="#7ab8f5", label="Mặt nước / Sông hồ"),
            mpatches.Patch(facecolor="#e8eaed", edgecolor="#dadce0", label="Khu chức năng / Trường / TM"),
            mpatches.Patch(facecolor="#dfe3e8", edgecolor="#c7ced6", label="Khối nhà (KhoiNhaVaNha)"),
            mlines.Line2D([], [], color="#fdd663", lw=2.8, path_effects=[patheffects.Stroke(linewidth=4.0, foreground="#d9922b"), patheffects.Normal()], label="Trục chính / Vành đai"),
            mlines.Line2D([], [], color="#fff2a8", lw=2.2, path_effects=[patheffects.Stroke(linewidth=3.2, foreground="#e0c068"), patheffects.Normal()], label="Đường gom / Liên phường"),
            mlines.Line2D([], [], color="#ffffff", lw=1.6, path_effects=[patheffects.Stroke(linewidth=2.6, foreground="#cfd4dc"), patheffects.Normal()], label="Đường nội đô / Ngõ hẻm"),
        ]

    elif style_mode == "urban_cad":
        if show_blocks and blocks_utm is not None and not blocks_utm.empty:
            water = blocks_utm[blocks_utm["block_type"] == "MatNuoc"]
            parks = blocks_utm[blocks_utm["block_type"] == "CongVien_CayXanh"]
            purple = blocks_utm[blocks_utm["block_type"] == "KhuChucNang_Tim"]
            pink = blocks_utm[blocks_utm["block_type"] == "BenhVien_YTe"]

            if not water.empty:
                water.plot(ax=ax, facecolor="#b8ddf8", edgecolor="#4a90c2", linewidth=0.35, zorder=1)
            if not parks.empty:
                parks.plot(ax=ax, facecolor="#d6f0d1", edgecolor="#5f9a66", linewidth=0.30, zorder=2)
            if not purple.empty:
                purple.plot(ax=ax, facecolor="#8b4e9e", edgecolor="#4a235a", linewidth=0.38, alpha=0.88, zorder=3)
            if not pink.empty:
                pink.plot(ax=ax, facecolor="#f49cb8", edgecolor="#881337", linewidth=0.55, alpha=0.92, zorder=4)

        if show_roads and roads_utm is not None and not roads_utm.empty:
            for cls, col, lw, zo in [
                ("NgoHem", "#8bc093", 0.22, 5),
                ("DuongNoiDo", "#6ea877", 0.42, 6),
                ("DuongGom", "#4e8c58", 0.72, 7),
                ("TrucChinh", "#2f6b3a", 1.15, 8),
            ]:
                sub = roads_utm[roads_utm["road_class"] == cls]
                if not sub.empty:
                    sub.plot(ax=ax, color=col, linewidth=lw, alpha=0.92, zorder=zo)

        if show_buildings and buildings_utm is not None and not buildings_utm.empty:
            buildings_utm.plot(ax=ax, facecolor="#374151", edgecolor="#111827", linewidth=0.10, alpha=0.78, zorder=9)

        legend_items = [
            mpatches.Patch(facecolor="#8b4e9e", edgecolor="#4a235a", label="Khu chức năng / Trường / TM"),
            mpatches.Patch(facecolor="#f49cb8", edgecolor="#881337", label="Khuôn viên Bệnh viện / Y tế"),
            mpatches.Patch(facecolor="#d6f0d1", edgecolor="#5f9a68", label="Công viên / Cây xanh"),
            mpatches.Patch(facecolor="#b8ddf8", edgecolor="#4a90c2", label="Mặt nước / Sông hồ"),
            mlines.Line2D([], [], color="#2f6b3a", lw=1.6, label="Trục chính / Vành đai"),
            mlines.Line2D([], [], color="#74ac7d", lw=0.9, label="Đường phố / Ngõ hẻm"),
            mpatches.Patch(facecolor="#374151", edgecolor="#111827", label="Khối nhà (KhoiNhaVaNha)"),
        ]

    else:
        if show_blocks and blocks_utm is not None and not blocks_utm.empty:
            water = blocks_utm[blocks_utm["block_type"] == "MatNuoc"]
            if not water.empty:
                water.plot(ax=ax, facecolor="#e0f2fe", edgecolor="#93c5fd", linewidth=0.35, zorder=1)
        if show_roads and roads_utm is not None and not roads_utm.empty:
            major_rd = roads_utm[roads_utm["road_class"].isin(["TrucChinh", "DuongGom"])]
            if not major_rd.empty:
                major_rd.plot(ax=ax, color="#cbd5e1", linewidth=0.45, alpha=0.65, zorder=2)
        if show_buildings and buildings_utm is not None and not buildings_utm.empty:
            buildings_utm.plot(ax=ax, facecolor="#2c7fb8", edgecolor="#1d5a8a", linewidth=0.08, alpha=0.94, zorder=4)

        legend_items = [
            mpatches.Patch(facecolor="#2c7fb8", edgecolor="#1d5a8a", label="KhoiNhaVaNha (OpenStreetMap)"),
            mpatches.Patch(facecolor="#e0f2fe", edgecolor="#93c5fd", label="Mặt nước / Sông hồ"),
            mlines.Line2D([], [], color="#cbd5e1", lw=1.1, label="Trục giao thông chính"),
        ]

    if show_query and buffer_geom_utm is not None and not buffer_geom_utm.is_empty:
        gpd.GeoSeries([buffer_geom_utm], crs=boundary_utm.crs).plot(
            ax=ax, facecolor="#fef08a", edgecolor="#ea4335", linewidth=1.2, linestyle="--", alpha=0.22, zorder=14
        )
        legend_items.append(mpatches.Patch(facecolor="#fef08a", edgecolor="#ea4335", linestyle="--", label="Vùng đệm truy vấn"))

    if show_query and query_bld_utm is not None and not query_bld_utm.empty:
        query_bld_utm.plot(ax=ax, facecolor="#facc15", edgecolor="#d97706", linewidth=0.4, alpha=0.96, zorder=15)
        legend_items.append(mpatches.Patch(facecolor="#facc15", edgecolor="#d97706", label=f"KetQua_SpatialQuery ({len(query_bld_utm):,} nhà)"))

    # Ghim địa chỉ giọt nước chuẩn Google Maps
    if show_pts and hc_pts_utm is not None and not hc_pts_utm.empty:
        hosp = hc_pts_utm[hc_pts_utm["amenity"] == "hospital"]
        if not hosp.empty:
            for _, hr in hosp.iterrows():
                _add_map_pin(ax, hr.geometry.x, hr.geometry.y, style=pin_style, color="#ea4335", scale=0.82)

            if show_labels and style_mode == "google_maps":
                placed_xy = []
                named_h = hosp[~hosp["name"].astype(str).str.contains(r"\(OSM\)|^$", case=False, na=True)]
                for _, hr in named_h.iterrows():
                    hx, hy = hr.geometry.x, hr.geometry.y
                    if all(math.hypot(hx - px, hy - py) >= width_m * 0.085 for px, py in placed_xy):
                        lbl = str(hr["name"]).replace("Bệnh viện ", "BV ").strip()
                        if len(lbl) > 26:
                            lbl = lbl[:24] + "…"
                        ax.text(
                            hx, hy - height_m * 0.012, lbl,
                            fontsize=6.5, fontweight="bold", color="#b31412",
                            ha="center", va="top", zorder=22,
                            path_effects=[patheffects.withStroke(linewidth=2.3, foreground="#ffffff")],
                        )
                        placed_xy.append((hx, hy))

            legend_items.append(
                mlines.Line2D(
                    [], [], color="w", marker=make_pin_marker(), markersize=11,
                    markerfacecolor="#ea4335", markeredgecolor="#b31412", markeredgewidth=0.7,
                    label=f"CoSoYTe_CapCuu ({len(hosp)} BV)",
                )
            )

    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", linewidth=0.4, color="#9aa0a6", alpha=0.45, zorder=0)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,} E"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,} N"))
    ax.tick_params(labelsize=7.2, colors="#3c4043")
    for spine in ax.spines.values():
        spine.set_edgecolor("#5f6368")
        spine.set_linewidth(1.0)

    _draw_scale_bar(ax, minx, miny, width_m, height_m)
    _draw_north_arrow(ax, maxx, maxy, width_m, height_m)

    ax.set_title(f"{title_text}\n{subtitle_text}", fontsize=11.5, fontweight="bold", color="#202124", pad=12)
    ax.legend(
        handles=legend_items,
        loc="upper left",
        bbox_to_anchor=(1.015, 1.0),
        frameon=True,
        facecolor="#ffffff" if style_mode == "google_maps" else "#f8fafc",
        edgecolor="#dadce0",
        fontsize=8.0,
        title="CHÚ GIẢI LỚP DỮ LIỆU",
        title_fontsize=8.2,
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="#ffffff", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return buf.getvalue()