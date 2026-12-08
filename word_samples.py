import os
import sys
import unicodedata

from BPE_AIO import load_words
from encoding import BPETokenizer
from eval_k import BASE_DIR, CORPUS_PATH, TRAIN_MB, write_csv

SAMPLES = [
    # 7 Địa danh Việt Nam
    ("Địa danh", "Mù Cang Chải"),
    ("Địa danh", "Khâu Phạ"),
    ("Địa danh", "Lũng Cú"),
    ("Địa danh", "Nậm Nhùn"),
    ("Địa danh", "Sìn Hồ"),
    ("Địa danh", "Pác Bó"),
    ("Địa danh", "Mường Nhé"),
    # 7 Từ Hán Việt ít gặp
    ("Hán Việt", "nhiễu nhương"),
    ("Hán Việt", "uẩn khúc"),
    ("Hán Việt", "khiếm nhã"),
    ("Hán Việt", "tị hiềm"),
    ("Hán Việt", "khuyển mã"),
    ("Hán Việt", "bĩ cực"),
    ("Hán Việt", "lẫm liệt"),
    # 6 Từ láy
    ("Từ láy", "khúc khuỷu"),
    ("Từ láy", "ngoằn ngoèo"),
    ("Từ láy", "khấp khểnh"),
    ("Từ láy", "lởm chởm"),
    ("Từ láy", "ngấp nghé"),
    ("Từ láy", "loạng choạng"),
]


if __name__ == "__main__":
    k1, k2 = map(int, sys.argv[1:3]) if len(sys.argv) >= 3 else (4000, 8000)
    os.makedirs(os.path.join(BASE_DIR, "logs"), exist_ok=True)

    tok1 = BPETokenizer.from_json(os.path.join(BASE_DIR, "model", f"bpe_k{k1}.json"))
    tok2 = BPETokenizer.from_json(os.path.join(BASE_DIR, "model", f"bpe_k{k2}.json"))
    word_counts, _ = load_words(CORPUS_PATH, min_word_freq=1, vn_only=True, max_mb=TRAIN_MB)

    rows = []
    tot_s = tot_n1 = tot_n2 = intact1 = intact2 = 0
    for group, word in SAMPLES:
        norm = unicodedata.normalize("NFC", word)
        syls = BPETokenizer.DEFAULT_RX.findall(norm)
        s = len(syls)
        train_freq = ", ".join(f"{syl}:{word_counts.get(syl, 0)}" for syl in syls)
        t1 = tok1.encode(norm, use_unk=True)
        t2 = tok2.encode(norm, use_unk=True)

        tot_s += s
        tot_n1 += len(t1)
        tot_n2 += len(t2)
        intact1 += int(len(t1) == s)
        intact2 += int(len(t2) == s)
        rows.append([group, norm, s, train_freq, " | ".join(t1), len(t1), " | ".join(t2), len(t2), len(t1) - len(t2)])

    write_csv(
        "results/word_samples.csv",
        ["Nhom", "Tu", "So_am_tiet", "Tan_suat_train_am_tiet", f"Tach_K{k1}", f"So_tok_K{k1}", f"Tach_K{k2}", f"So_tok_K{k2}", "Giam_tok"],
        rows,
    )
    with open(os.path.join(BASE_DIR, "logs", "word_samples.log"), "w", encoding="utf-8") as f:
        f.write(
            f"=== 20 TỪ TIẾNG VIỆT HIẾM | K=({k1}, {k2}) | Tổng âm tiết={tot_s} | "
            f"K{k1}: {tot_n1} tok (giữ nguyên {intact1}/20) | K{k2}: {tot_n2} tok (giữ nguyên {intact2}/20) ===\n"
        )
        for i, r in enumerate(rows, 1):
            f.write(f"  {i:>2}. [{r[0]}] {r[1]} (S={r[2]}, train=[{r[3]}]) | K{k1}({r[5]}): {r[4]} | K{k2}({r[7]}): {r[6]}\n")
    print(f"Hoàn tất phân tích 20 từ tiếng Việt hiếm! Xem 'logs/word_samples.log' và 'results/word_samples.csv'.")