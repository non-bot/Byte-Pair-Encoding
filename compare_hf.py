import json
import os
import sys
import unicodedata
from itertools import chain

from BPE_AIO import EXTRA_TOKENS, load_words, train_bpe
from encoding import BPETokenizer, load_test_text
from eval_k import BASE_DIR, CORPUS_PATH, REPEATS, TRAIN_MB, median_time, write_csv
from Syllable import eval_bpe
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers, trainers

EOW, UNK = "</w>", "<unk>"
CSV_HEADER = ["Phuong_phap", "K", "Vocab_size", "Train_s", "Test_S", "Test_N", "F", "UNK_tok_pct", "Encode_s", "Am_tiet_moi_giay"]


def train_hf(word_counts, vocab_size):
    tk = Tokenizer(models.BPE(unk_token=UNK, end_of_word_suffix=EOW))
    tk.normalizer = normalizers.NFC()
    tk.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r"\s+"), "removed"),
        pre_tokenizers.Split(Regex(r"[^\w]"), "isolated"),
    ])
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=[UNK], end_of_word_suffix=EOW, show_progress=False)
    alphabet = sorted({ch for w in word_counts for ch in w} | set(EXTRA_TOKENS))
    tk.train_from_iterator(chain([" ".join(alphabet)], ((w + " ") * c for w, c in word_counts.items())), trainer=trainer)
    return tk


def eval_hf(tk, text, S):
    ids = tk.encode(text).ids
    N = len(ids)
    return S, N, round(N / S, 4) if S else 0.0, round(ids.count(tk.token_to_id(UNK)) / N * 100, 4) if N else 0.0


if __name__ == "__main__":
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    os.makedirs(os.path.join(BASE_DIR, "logs"), exist_ok=True)

    word_counts, prep_t = load_words(CORPUS_PATH, min_word_freq=5, vn_only=True, max_mb=TRAIN_MB)
    test_text, test_mb = load_test_text(CORPUS_PATH, skip_mb=TRAIN_MB)
    norm_test = unicodedata.normalize("NFC", test_text)
    lines = norm_test.splitlines()

    res_o, tr_o_runs, tr_o_med = median_time(
        lambda: train_bpe(word_counts, k, level="3", min_pair_freq=2, log_interval=0, extra_tokens=EXTRA_TOKENS)
    )
    k_o, ours = len(res_o["merges"]), BPETokenizer(res_o["vocab"], res_o["merges"])
    target_v = len(ours.vocab)

    res_e, tr_e_runs, tr_e_med = median_time(lambda: train_bpe(word_counts, k, level="3", min_pair_freq=2, log_interval=0, extra_tokens=EXTRA_TOKENS, attach_eow=True, target_vocab_size=target_v))
    k_e, ours_eow = len(res_e["merges"]), BPETokenizer(res_e["vocab"], res_e["merges"], attach_eow=True)

    hf_tok, tr_h_runs, tr_h_med = median_time(lambda: train_hf(word_counts, target_v))
    k_h = len(json.loads(hf_tok.to_str())["model"]["merges"])
    assert [w for w, _ in hf_tok.pre_tokenizer.pre_tokenize_str(norm_test[:50_000])] == BPETokenizer.DEFAULT_RX.findall(norm_test[:50_000])

    S, N_o, F_o, unk_o = eval_bpe(ours, norm_test)
    _, N_e, F_e, unk_e = eval_bpe(ours_eow, norm_test)
    _, N_h, F_h, unk_h = eval_hf(hf_tok, norm_test, S)
    stats = {
        "BPE_tu_cai": (k_o, target_v, tr_o_med, tr_o_runs, N_o, F_o, unk_o),
        "BPE_tu_cai_eow": (k_e, len(ours_eow.vocab), tr_e_med, tr_e_runs, N_e, F_e, unk_e),
        "HF_tokenizers": (k_h, hf_tok.get_vocab_size(), tr_h_med, tr_h_runs, N_h, F_h, unk_h),
    }
    modes = [
        ("BPE_tu_cai", "khong cache", lambda: ours.encode(norm_test, use_cache=False)),
        ("BPE_tu_cai", "LRU cache, cold", lambda: (ours.clear_cache(), ours.encode(norm_test, use_cache=True))[1]),
        ("BPE_tu_cai_eow", "khong cache", lambda: ours_eow.encode(norm_test, use_cache=False)),
        ("BPE_tu_cai_eow", "LRU cache, cold", lambda: (ours_eow.clear_cache(), ours_eow.encode(norm_test, use_cache=True))[1]),
        ("HF_tokenizers", "encode", lambda: hf_tok.encode(norm_test)),
        ("HF_tokenizers", "encode_batch", lambda: hf_tok.encode_batch(lines)),
    ]

    rows, mode_logs = [], []
    for name, mode, fn in modes:
        _, enc_runs, enc_med = median_time(fn)
        km, V, tr_med, _, N, F, unk = stats[name]
        speed = round(S / enc_med) if enc_med > 0 else 0
        rows.append([f"{name} ({mode})", km, V, tr_med, S, N, F, unk, enc_med, speed])
        mode_logs.append(f"    {name:<14} ({mode:<15}): {enc_med:.4f}s {enc_runs} | {speed:>9,} âm tiết/s\n")

    write_csv("results/compare_hf.csv", CSV_HEADER, rows)
    with open(os.path.join(BASE_DIR, "logs/compare_hf.log"), "w", encoding="utf-8") as f:
        f.write(f"=== |V|={target_v} | Repeats={REPEATS} | Train={TRAIN_MB}MB (U'={len(word_counts)}, Prep={prep_t}s) | Test={test_mb}MB (S={S}) ===\n")
        for name, (km, V, tr_med, tr_runs, N, F, unk) in stats.items():
            f.write(f"  {name:<14}: K={km:<4} | |V|={V} | N={N:>7} | F={F:.4f} | UNK={unk:.4f}% | Train={tr_med:.4f}s {tr_runs}\n")
        f.write("  Toc_do_encode:\n")
        f.writelines(mode_logs)
    print(f"Hoàn tất so sánh HF (|V|={target_v})! Xem 'logs/compare_hf.log' và 'results/compare_hf.csv'.")