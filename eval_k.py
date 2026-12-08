import csv
import os
import statistics
import sys
import time
import unicodedata
from collections import Counter

from BPE_AIO import EXTRA_TOKENS, load_words, save_model, train_bpe
from encoding import BPETokenizer, load_test_text
from Syllable import is_vn_syllable

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(BASE_DIR, "data", "vi_wiki_80mb.txt")
TRAIN_MB, REPEATS = 75, 3


def median_time(fn, repeats=REPEATS, ndigits=4):
    runs, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        runs.append(round(time.perf_counter() - t0, ndigits))
    return out, runs, round(statistics.median(runs), ndigits)


def write_csv(rel_path, header, rows):
    path = os.path.join(BASE_DIR, rel_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def eval_token(tok, test_counts):
    fn, unk = tok._encode_cached, tok.unk_token
    S = N = unk_tok = 0
    g = [[0, 0, 0, 0], [0, 0, 0, 0]]  # [0]=vn, [1]=khac

    for w, c in test_counts.items():
        if not w:
            continue
        toks = fn(w, True)
        S += c
        N += c * len(toks)
        unk_tok += c * toks.count(unk)
        if w.isalpha():
            kept = int(len(toks) == 1 and unk not in toks)
            r = g[0 if is_vn_syllable(w) else 1]
            r[0] += c * kept; r[1] += c; r[2] += kept; r[3] += 1

    pct = lambda a, b: round(a / b * 100, 2) if b else 0.0
    return (
        S, N, round(N / S, 4) if S else 0.0, round(unk_tok / N * 100, 4) if N else 0.0,
        pct(g[0][0], g[0][1]), pct(g[0][2], g[0][3]), pct(g[1][0], g[1][1]), pct(g[1][2], g[1][3]),
    )


def run_eval(k_list, word_counts, prep_t, norm_test, test_counts, test_mb, attach_eow=False, target_vs=None):
    suffix = "_eow" if attach_eow else ""
    rows, logs, vocab_sizes = [], [], {}
    for k in k_list:
        target_v = target_vs[k] if target_vs else None
        tr_runs = []
        for _ in range(REPEATS):
            res = train_bpe(
                word_counts, k, level="3", min_pair_freq=2,
                log_interval=0, extra_tokens=EXTRA_TOKENS,
                attach_eow=attach_eow, target_vocab_size=target_v,
            )
            tr_runs.append(res["time"])

        k_done, V = len(res["merges"]), len(res["vocab"])
        vocab_sizes[k] = V
        tr_med = round(statistics.median(tr_runs), 3)
        size_kb = save_model(
            os.path.join(BASE_DIR, "model", f"bpe_k{k}{suffix}.json"),
            res, preprocess_time=prep_t,
        )
        tok = BPETokenizer(res["vocab"], res["merges"], attach_eow=attach_eow)
        S, N, F, unk_pct, vn_tok, vn_type, khac_tok, khac_type = eval_token(tok, test_counts)
        _, enc_runs, enc_med = median_time(lambda: (tok.clear_cache(), tok.encode(norm_test, use_cache=True))[1])

        rows.append([k_done, V, S, N, F, unk_pct, vn_tok, vn_type, khac_tok, khac_type, tr_med, enc_med, size_kb])
        logs.append(
            f"  K={k_done} | |V|={V} | S={S} | N={N} | F={F:.4f} | UNK={unk_pct:.4f}% | "
            f"VN_luot={vn_tok:.2f}% | VN_loai={vn_type:.2f}% | Khac_luot={khac_tok:.2f}% | Khac_loai={khac_type:.2f}% | "
            f"Train={tr_med:.3f}s {tr_runs} | Encode={enc_med:.4f}s {enc_runs} | File={size_kb} KB\n"
        )

    csv_rel = f"results/eval_k{suffix}.csv"
    log_rel = f"logs/eval_k{suffix}.log"
    write_csv(csv_rel, [
        "K", "Vocab_size", "Test_S", "Test_N", "F", "UNK_tok_pct",
        "VN_luot_pct", "VN_loai_pct", "Khac_luot_pct", "Khac_loai_pct", "Train_s", "Encode_s", "File_KB",
    ], rows)
    with open(os.path.join(BASE_DIR, log_rel), "w", encoding="utf-8") as f:
        tag = " | attach_eow=True" if attach_eow else ""
        f.write(f"=== K={k_list}{tag} | Repeats={REPEATS} | Train={TRAIN_MB}MB (U'={len(word_counts)}, Prep={prep_t}s) | Test={test_mb}MB ===\n")
        f.writelines(logs)
    return csv_rel, log_rel, vocab_sizes


if __name__ == "__main__":
    k_list = list(dict.fromkeys(map(int, sys.argv[1:]))) if len(sys.argv) > 1 else [4000, 8000]
    os.makedirs(os.path.join(BASE_DIR, "logs"), exist_ok=True)

    word_counts, prep_t = load_words(CORPUS_PATH, min_word_freq=5, vn_only=True, max_mb=TRAIN_MB)
    test_text, test_mb = load_test_text(CORPUS_PATH, skip_mb=TRAIN_MB)
    norm_test = unicodedata.normalize("NFC", test_text)
    test_counts = Counter(BPETokenizer.DEFAULT_RX.findall(norm_test))

    target_vs = None
    for attach_eow in (False, True):
        csv_rel, log_rel, vs = run_eval(
            k_list, word_counts, prep_t, norm_test, test_counts, test_mb,
            attach_eow=attach_eow, target_vs=target_vs,
        )
        if not attach_eow:
            target_vs = vs
        print(f"Hoàn tất K={k_list} (attach_eow={attach_eow})! Xem '{log_rel}' và '{csv_rel}'.")