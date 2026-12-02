# Cài đặt thuật toán tách token BPE cho tiếng Việt

Cài đặt thuật toán **Byte Pair Encoding (BPE)** từ đầu bằng Python thuần cho văn bản tiếng Việt, gồm 4 mức tăng tốc huấn luyện, bộ mã hóa/giải mã có LRU Cache, kịch bản đánh giá chất lượng tách token và đối chiếu với Hugging Face `tokenizers`.

* **Sinh viên thực hiện:** Ngô Quang Tiến — **MSSV:** 66133843
* **Giảng viên hướng dẫn:** ThS. Ngô Nguyễn Tường Nghi

---

## 1. Cấu trúc thư mục

```text
├── data/
│   ├── data.py           # Tải và chuẩn hóa NFC 80 MB Wikipedia tiếng Việt
│   └── vi_wiki_80mb.txt  # Ngữ liệu 80 MB (bỏ qua trên Git)
├── logs/                 # Nhật ký chạy thực nghiệm
├── results/              # Bảng số liệu CSV và biểu đồ khảo sát
├── BPE_AIO.py            # Huấn luyện BPE theo 4 mức tăng tốc (0 → 3)
├── encoding.py           # Lớp BPETokenizer (encode/decode, IDs, LRU Cache)
├── Syllable.py           # Lọc âm tiết tiếng Việt và đối chiếu tách nguyên âm tiết (F = 1)
├── UnitTest.py           # Bộ kiểm thử đơn vị (4 ca kiểm thử)
├── run_logs.py           # Đo trung vị 3 lượt cho huấn luyện, LRU Cache và khảo sát K
├── log_to_csv.py         # Tổng hợp log sang bảng CSV
├── graph.py              # Vẽ biểu đồ khảo sát chỉ số F theo K
├── eval_k.py             # Đánh giá chất lượng tách ngoài F (K = 4,000 vs K = 8,000)
├── word_samples.py       # Trích 20 mẫu tên riêng và từ hiếm bị tách
├── compare_hf.py         # Đối chiếu BPE tự cài (Mức 3) với Hugging Face tokenizers
└── readme.md
```

---

## 2. Dữ liệu và cài đặt chính

* **Ngữ liệu:** 80 MB từ `wikimedia/wikipedia` (`20231101.vi`), chuẩn hóa Unicode NFC, chia theo ranh giới dòng thành **75 MB huấn luyện** và **5.56 MB kiểm thử độc lập**.
* **4 mức huấn luyện (`BPE_AIO.py`):** Mức 0 (cơ bản) $\rightarrow$ Mức 1 (Inverted Index) $\rightarrow$ Mức 2 (+ Max-Heap) $\rightarrow$ Mức 3 (+ Doubly Linked List), sử dụng quy tắc phá hòa `body_first`.
* **Kiểm thử (`UnitTest.py`):** Gồm 4 ca kiểm thử cho ví dụ chạy tay, round-trip `decode(encode(x)) == x`, chuẩn hóa NFD $\rightarrow$ NFC và điều kiện biên.

---

## 3. Hướng dẫn chạy

**Yêu cầu:** Python 3.8+ (các module lõi chỉ dùng thư viện chuẩn). Cài thêm thư viện ngoài khi cần tải dữ liệu, vẽ biểu đồ hoặc đối chiếu Hugging Face:

```bash
pip install datasets matplotlib tokenizers
```

**Các lệnh thực thi chính:**

```bash
python data/data.py                 # Tải 80 MB dữ liệu (bỏ qua nếu đã có)
python BPE_AIO.py                   # Huấn luyện BPE (chọn mức 0, 1, 2, 3)
python encoding.py                  # Kiểm tra mã hóa và tốc độ LRU Cache
python -m unittest -v UnitTest.py   # Chạy 4 ca kiểm thử đơn vị
python run_logs.py                  # Đo trung vị 3 lượt và khảo sát K
python Syllable.py                  # So sánh lọc từ ngoại lai và tách nguyên âm tiết
python eval_k.py                    # Đánh giá chất lượng tách (K = 4,000 vs 8,000)
python word_samples.py              # Trích 20 mẫu tên riêng và từ hiếm bị tách
python compare_hf.py                # Đối chiếu với Hugging Face tokenizers
```