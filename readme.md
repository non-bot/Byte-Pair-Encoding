# Cài đặt thuật toán tách token BPE cho tiếng Việt

Cài đặt thuật toán **Byte Pair Encoding (BPE)** từ đầu bằng Python thuần cho văn bản tiếng Việt, gồm 4 mức tăng tốc huấn luyện, bộ mã hóa/giải mã có LRU Cache, chương trình demo tương tác, kịch bản đánh giá chất lượng tách token và đối chiếu với Hugging Face `tokenizers`.

* **Sinh viên thực hiện:** Ngô Quang Tiến — **MSSV:** 66133843
* **Giảng viên hướng dẫn:** ThS. Ngô Nguyễn Tường Nghi

---

## 1. Cấu trúc thư mục

```text
├── data/
│   ├── Data.py           # Tải và chuẩn hóa NFC 80 MB Wikipedia tiếng Việt
│   └── vi_wiki_80mb.txt  # Ngữ liệu 80 MB (bỏ qua trên Git)
├── logs/                 # Nhật ký chạy thực nghiệm
├── model/                # Mô hình JSON sinh ra khi chạy (giữ sẵn bpe_k8000_eow.json cho demo)
├── results/              # Bảng số liệu CSV và biểu đồ khảo sát
├── BPE_AIO.py            # Huấn luyện BPE 4 mức tăng tốc (0 → 3), hỗ trợ attach_eow
├── encoding.py           # Lớp BPETokenizer (encode/decode, IDs, LRU Cache)
├── Syllable.py           # Lọc âm tiết tiếng Việt và đối chiếu tách nguyên âm tiết (F = 1)
├── UnitTest.py           # Bộ kiểm thử đơn vị (7 ca kiểm thử, gồm attach_eow & chuẩn hóa NFC)
├── run_logs.py           # Đo trung vị 3 lượt cho huấn luyện, LRU Cache và khảo sát K
├── log_to_csv.py         # Tổng hợp log sang bảng CSV
├── graph.py              # Vẽ biểu đồ khảo sát chỉ số F theo K
├── eval_k.py             # Đánh giá chất lượng tách ngoài F (|V| = 4,185 vs 8,185; tách rời & gắn </w>)
├── word_samples.py       # Phân tích cách tách 20 từ tiếng Việt hiếm (địa danh, Hán Việt, từ láy)
├── compare_hf.py         # Đối chiếu BPE tự cài (tách/gắn </w>) với Hugging Face tokenizers cùng |V|
├── demo.py               # Demo dòng lệnh: nhập câu tiếng Việt → hiển thị tokens, IDs, F và decode
└── readme.md
```

---

## 2. Dữ liệu và cài đặt chính

* **Ngữ liệu:** 80 MB từ `wikimedia/wikipedia` (`20231101.vi`), chuẩn hóa Unicode NFC, chia theo ranh giới dòng thành **75 MB huấn luyện** và **5.56 MB kiểm thử độc lập**.
* **4 mức huấn luyện (`BPE_AIO.py`):** Mức 0 (cơ bản) $\rightarrow$ Mức 1 (Inverted Index) $\rightarrow$ Mức 2 (+ Max-Heap) $\rightarrow$ Mức 3 (+ Doubly Linked List), sử dụng quy tắc phá hòa `body_first`; hỗ trợ cả 2 chế độ hậu tố `</w>` (tách rời và gắn vào ký tự cuối `attach_eow=True` tương tự HF) và tham số `target_vocab_size`.
* **Kiểm thử (`UnitTest.py`):** Gồm 7 ca kiểm thử cho ví dụ chạy tay (4 mức), round-trip `decode(encode(x)) == x`, chuẩn hóa NFD $\rightarrow$ NFC, chế độ `attach_eow=True` + `target_vocab_size`, xử lý `EXTRA_TOKENS`/`<unk>` và tự nhận diện `attach_eow` khi nạp JSON.

---

## 3. Hướng dẫn chạy

**Yêu cầu:** Python 3.8+ (các module lõi chỉ dùng thư viện chuẩn). Cài thêm thư viện ngoài khi cần tải dữ liệu, vẽ biểu đồ hoặc đối chiếu Hugging Face:

```bash
pip install datasets matplotlib tokenizers
```

### Chạy nhanh Demo
Repo đã kèm sẵn tệp mô hình `model/bpe_k8000_eow.json` (`|V| = 8,185`, `K = 7,818`, `attach_eow=True`) để chạy ngay mà không cần tải 80 MB ngữ liệu:

```bash
python demo.py
```

Nếu muốn **tự tải dữ liệu và huấn luyện lại mô hình từ đầu** trước khi chạy demo:

```bash
python data/Data.py      # 1. Tải và chuẩn hóa NFC 80 MB Wikipedia tiếng Việt vào data/vi_wiki_80mb.txt
python eval_k.py         # 2. Huấn luyện và xuất model/bpe_k8000_eow.json (và bpe_k4000/8000.json)
python demo.py           # 3. Chạy demo (hoặc: python demo.py model/bpe_k8000.json)
```

*(Hoặc chạy `python BPE_AIO.py` chọn mức `3` để tạo `model/bpe_level_3.json` rồi chạy `python demo.py model/bpe_level_3.json`.)*

### Toàn bộ các lệnh thực nghiệm & kiểm thử

```bash
python -m unittest -v UnitTest.py   # Chạy 7 ca kiểm thử đơn vị (không cần dữ liệu 80 MB)
python data/Data.py                 # Tải 80 MB dữ liệu (bỏ qua nếu đã có)
python BPE_AIO.py                   # Huấn luyện BPE (chọn mức 0, 1, 2, 3)
python encoding.py                  # Kiểm tra mã hóa và tốc độ LRU Cache
python run_logs.py                  # Đo trung vị 3 lượt và khảo sát K
python Syllable.py                  # So sánh lọc từ ngoại lai và tách nguyên âm tiết
python eval_k.py                    # Đánh giá chất lượng tách (|V| = 4,185 vs 8,185; tách/gắn </w>)
python word_samples.py              # Phân tích 20 từ tiếng Việt hiếm (K = 4,000 vs 8,000)
python compare_hf.py                # Đối chiếu BPE tự cài (tách/gắn </w>) với Hugging Face tokenizers
python demo.py                      # Chạy demo nhập câu tiếng Việt và hiển thị token
```