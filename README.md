# EpiCare-GIS Hà Nội

Hệ thống WebGIS phân tích dịch tễ không gian, truy vấn dữ liệu vector OpenStreetMap (`EPSG:32648`), điều phối cấp cứu Dijkstra kết hợp đường cong OSRM lưu đệm SQLite và quy hoạch trạm dã chiến theo mô hình AHP.

## Dữ liệu đi kèm (`data/`)
- `data/epicare_gis.db`: CSDL SQLite (dữ liệu dịch tễ, mạng giao thông 42 nút, cache đường cong OSRM).
- `data/epicare_hanoi_osm.gpkg`: Gói dữ liệu vector OpenStreetMap vùng lõi Hà Nội (`EPSG:32648`).
- `data/load_in_qgis.py`: Script PyQGIS nạp tự động các lớp vào QGIS Desktop.
- `data/osm_etl_report.json`: Báo cáo thống kê quá trình ETL dữ liệu OSM.

## Cách cài đặt và chạy (khuyến nghị Python 3.13)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Mở dữ liệu trên QGIS Desktop
Mở **QGIS Desktop** → **Plugins** → **Python Console** → **Show Editor** → **Open Script** → chọn **`data/load_in_qgis.py`** → bấm **Run Script**.