import os
import sys
import unicodedata
from collections import Counter

from BPE_AIO import load_words
from encoding import BPETokenizer, load_test_text
from eval_k import BASE_DIR, CORPUS_PATH, TRAIN_MB, write_csv
from Syllable import is_vn_syllable

NUM_EACH, MAX_TRAIN_FREQ, MAX_TEST_FREQ = 10, 0, 4


def pick_evenly(items, n):
    m = len(items)
    return items if m <= n else [items[(2 * i + 1) * m // (2 * n)] for i in range(n)]


def pick_samples(cands, limit=NUM_EACH):
    one = [x for x in cands if len(x[5]) == 1]
    multi = [x for x in cands if len(x[5]) >= 2]
    n2 = min(len(multi), limit - min(len(one), limit // 2))
    n1 = min(len(one), limit - n2)
    return pick_evenly(one, n1) + pick_evenly(multi, n2)


def find_samples(tok1, tok2, test_words, word_counts):
    test_freq = Counter(w for w in test_words if w.isalpha() and len(w) >= 2)
    fn1, fn2, unk1, unk2 = tok1._encode_cached, tok2._encode_cached, tok1.unk_token, tok2.unk_token
    proper, rare = [], []

    for w, ct in test_freq.items():
        t1 = fn1(w, True)
        if len(t1) < 2 or unk1 in t1:
            continue
        t2 = fn2(w, True)
        if unk2 in t2:
            continue
        ctr = word_counts.get(w, 0)
        if w[0].isupper() and not w.isupper() and word_counts.get(w.lower(), 0) <= max(ctr, 5):
            proper.append(("Tên riêng", w, ct, ctr, list(t1), list(t2)))
        elif w.islower() and ctr <= MAX_TRAIN_FREQ and ct <= MAX_TEST_FREQ and is_vn_syllable(w):
            rare.append(("Từ hiếm", w, ct, ctr, list(t1), list(t2)))

    proper.sort(key=lambda x: (-x[2], x[1]))
    rare.sort(key=lambda x: (x[3], x[2], x[1]))
    stats = (len(proper), sum(len(x[5]) == 1 for x in proper), len(rare), sum(len(x[5]) == 1 for x in rare))
    return pick_samples(proper) + pick_samples(rare), stats


if __name__ == "__main__":
    k1, k2 = map(int, sys.argv[1:3]) if len(sys.argv) >= 3 else (4000, 8000)
    os.makedirs(os.path.join(BASE_DIR, "logs"), exist_ok=True)

    tok1 = BPETokenizer.from_json(os.path.join(BASE_DIR, "model", f"bpe_k{k1}.json"))
    tok2 = BPETokenizer.from_json(os.path.join(BASE_DIR, "model", f"bpe_k{k2}.json"))
    word_counts, _ = load_words(CORPUS_PATH, min_word_freq=1, vn_only=True, max_mb=TRAIN_MB)
    test_words = BPETokenizer.DEFAULT_RX.findall(unicodedata.normalize("NFC", load_test_text(CORPUS_PATH, skip_mb=TRAIN_MB)[0]))

    rows, (n_prop, p_one, n_rare, r_one) = find_samples(tok1, tok2, test_words, word_counts)
    write_csv(
        "results/word_samples.csv",
        ["Nhom", "Tu", "Tan_suat_test", "Tan_suat_train", f"Tach_K{k1}", f"So_tok_K{k1}", f"Tach_K{k2}", f"So_tok_K{k2}"],
        [[g, w, ct, ctr, " | ".join(t1), len(t1), " | ".join(t2), len(t2)] for g, w, ct, ctr, t1, t2 in rows],
    )
    with open(os.path.join(BASE_DIR, "logs", "word_samples.log"), "w", encoding="utf-8") as f:
        f.write(f"=== K=({k1}, {k2}) | Quet_full_file | Ten_rieng={n_prop} (gop_1={p_one}) | Tu_hiem={n_rare} (gop_1={r_one}) | Lay_mau={len(rows)} ===\n")
        for i, (g, w, ct, ctr, t1, t2) in enumerate(rows, 1):
            f.write(f"  {i:>2}. [{g}] {w} (test={ct}, train={ctr}) | K{k1}({len(t1)}): {t1} | K{k2}({len(t2)}): {t2}\n")
    print(f"Hoàn tất ({len(rows)} mẫu từ)! Xem 'logs/word_samples.log' và 'results/word_samples.csv'.")