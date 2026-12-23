# 📈 BB & SMA Portfolio Optimizer (Streamlit Web App)

Ứng dụng web định lượng tối ưu hóa danh mục đầu tư trên **Streamlit**, được chuyển thể và nâng cấp từ notebook `BB_SMA_v4_Colab_FINAL.ipynb`.

Hệ thống kết hợp:
- **Bollinger Bands (%B)** và **bộ lọc xu hướng SMA** (`SMA Fast > SMA Slow` và `Close > SMA Slow`).
- **Bộ lọc thanh khoản thực chiến:** chỉ chọn cổ phiếu có `Vol MA20 >= 100,000` cổ phiếu/phiên (có thể tùy chỉnh).
- **Bộ lọc vĩ mô Market Regime:** dùng `SMA 200` (hoặc `SMA 100`/tùy chỉnh) của chỉ số Equal-Weight toàn rổ để phòng thủ khi thị trường downtrend.
- **Tối ưu danh mục Minimum Variance** bằng ma trận hiệp phương sai co rút **Ledoit-Wolf** và thuật toán **SLSQP** (ràng buộc `0 <= w_i <= max_weight`).
- **Grid Search** tìm bộ tham số tối ưu trên tập Training theo **Sharpe Ratio**.
- **Walk-Forward Analysis (WFA)** (mở rộng / cuộn theo từng năm) để kiểm định Out-of-Sample chống quá khớp (Overfitting).
- **Xuất báo cáo Excel đa sheet (`.xlsx`)**, CSV và JSON cấu hình ngay trên trình duyệt.

---

## 📁 Cấu trúc thư mục khi đưa lên GitHub

```text
your-repo-name/
├── app.py                  # Mã nguồn chính của Streamlit Web App
├── requirements.txt        # Danh sách thư viện Python cần cài đặt
├── README.md               # Tài liệu hướng dẫn sử dụng & deploy
└── HOSE_2020_2023.csv      # Dữ liệu mẫu (nếu muốn app tự nạp sẵn khi mở)
```

> **Lưu ý:** Nếu bạn không đưa `HOSE_2020_2023.csv` lên GitHub (hoặc muốn dùng bộ dữ liệu khác), ứng dụng vẫn hoạt động bình thường nhờ chức năng **tải file CSV trực tiếp trên thanh bên trái (Sidebar)**.

---

## 🖥️ Chạy thử trên máy cá nhân (Local)

1. Cài đặt Python 3.10 trở lên.
2. Cài đặt các thư viện cần thiết:
   ```bash
   pip install -r requirements.txt
   ```
3. Khởi chạy ứng dụng:
   ```bash
   streamlit run app.py
   ```
4. Trình duyệt sẽ tự động mở tại địa chỉ `http://localhost:8501`.

---

## ☁️ Hướng dẫn tải lên GitHub & Deploy lên Streamlit Community Cloud

### Bước 1: Tạo repository trên GitHub
1. Đăng nhập vào [GitHub](https://github.com) và nhấn **New repository**.
2. Đặt tên repo (ví dụ: `bb-sma-portfolio-optimizer`), chọn **Public** (hoặc Private nếu kết nối tài khoản phù hợp), nhấn **Create repository**.
3. Tải lên các file:
   - `app.py`
   - `requirements.txt`
   - `README.md`
   - `HOSE_2020_2023.csv` *(khuyến nghị để app có sẵn dữ liệu ngay khi truy cập)*

Hoặc push bằng Git trên máy:
```bash
git init
git add app.py requirements.txt README.md HOSE_2020_2023.csv
git commit -m "Add BB & SMA Portfolio Optimizer Streamlit app"
git branch -M main
git remote add origin https://github.com/<USERNAME>/<REPO_NAME>.git
git push -u origin main
```

### Bước 2: Deploy trên Streamlit Community Cloud
1. Truy cập [share.streamlit.io](https://share.streamlit.io) và đăng nhập bằng tài khoản GitHub.
2. Nhấn **Create app** (hoặc **New app**).
3. Chọn:
   - **Repository:** `<USERNAME>/<REPO_NAME>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Nhấn **Deploy!** và chờ khoảng 1–2 phút để hệ thống cài đặt thư viện từ `requirements.txt` và khởi động ứng dụng.

---

## 📊 Các chức năng chính trong Web App

| Tab | Mô tả |
|---|---|
| **📊 Tổng quan & Backtest** | KPI hiệu suất (`Return`, `CAGR`, `Sharpe`, `Volatility`, `Max Drawdown`, chi phí GD), biểu đồ Equity & Drawdown tương tác (Plotly), bảng so sánh In-Sample / Out-of-Sample, biểu đồ bộ lọc Market Regime và bộ kiểm thử ràng buộc tự động (`Assert Tests`). |
| **🔍 Tối ưu hóa (Grid Search)** | Quét nhanh (16 tổ hợp), đầy đủ (128 tổ hợp giống notebook) hoặc tùy chỉnh lưới tham số; nút áp dụng trực tiếp cấu hình tốt nhất; biểu đồ Risk–Return, Heatmap và công cụ so sánh độ nhạy `SMA 100` vs `SMA 200` vs `Không lọc`. |
| **🔄 Walk-Forward (WFA)** | Kiểm định động Out-of-Sample theo từng năm (`Expanding Window` hoặc `Rolling Window`), bảng tham số từng vòng và so sánh trực tiếp giữa WFA (động), Static Grid Search (tĩnh) và benchmark. |
| **💼 Phân bổ & Tín hiệu** | Xem cơ cấu danh mục Ledoit-Wolf Min-Variance tại bất kỳ ngày tín hiệu cuối tháng nào, so sánh với Equal Weight, bảng sàng lọc cổ phiếu toàn rổ và nhật ký tái cân bằng (`Rebalance Log`). |
| **📥 Dữ liệu & Xuất báo cáo** | Biểu đồ kỹ thuật từng mã (Close + Bollinger Bands + SMA Fast/Slow + Volume MA20) và tải về báo cáo Excel đa sheet (`BB_SMA_Portfolio_Results.xlsx`), CSV tổng hợp hoặc JSON cấu hình. |

---

## 📋 Định dạng dữ liệu CSV hỗ trợ

File CSV cần có tối thiểu các cột (không phân biệt chữ hoa/thường):
- `date` (tự động nhận diện `%m/%d/%Y`, `%Y-%m-%d`, `%d/%m/%Y` hoặc chọn thủ công ở Sidebar)
- `ticker`
- `open`, `close` (hoặc `adj_open`, `adj_close` nếu bật tùy chọn dùng giá điều chỉnh)
- `volume` *(khuyến nghị để bật bộ lọc thanh khoản `Vol MA20` và kiểm tra phiên mất thanh khoản)*

Ứng dụng tự động bỏ qua các cột rỗng thừa (như `,,,,,` ở cuối dòng trong `HOSE_2020_2023.csv`).

### Lưu ý về mã `VNINDEX` trong `HOSE_2020_2023.csv`
File dữ liệu `HOSE_2020_2023.csv` có tổng cộng 100 mã, trong đó bao gồm cả chỉ số **`VNINDEX`**.
- **Mặc định trong app:** bật tùy chọn **"Loại bỏ mã VNINDEX khỏi rổ giao dịch"** để tránh mua trực tiếp chỉ số như một cổ phiếu thực tế, đồng thời vẫn hiển thị đường `VNINDEX` làm benchmark tham chiếu.
- Nếu muốn tái lập sát nhất kết quả gốc trong notebook, bạn có thể bỏ chọn tùy chọn này ở mục *1. Nguồn dữ liệu* trên Sidebar.

### Lưu ý về cắt lỗ (Stop Loss)
- Theo khuyến nghị ở phần kết luận của notebook (giảm Drawdown trong các giai đoạn Downtrend như năm 2022), app tích hợp thêm thanh trượt **Cắt lỗ từng vị thế (%)**.
- Mặc định để **0% (Tắt)** để giữ đúng logic backtest gốc trong notebook; bạn có thể kéo lên `7%–10%` để kiểm chứng hiệu quả quản trị rủi ro.

---

## ⚠️ Tuyên bố miễn trừ trách nhiệm
Ứng dụng được xây dựng cho mục đích nghiên cứu, học tập và kiểm định định lượng trên dữ liệu lịch sử. Kết quả backtest không đảm bảo hiệu suất trong tương lai và không phải là khuyến nghị đầu tư tài chính.
