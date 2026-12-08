import os
import sys
import unicodedata

from encoding import BPETokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def pick_model():
    if len(sys.argv) > 1:
        return sys.argv[1]
    for name in ("bpe_k8000_eow.json","bpe_k8000.json", "bpe_level_3.json"):
        path = os.path.join(BASE_DIR, "model", name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError("Không tìm thấy mô hình trong thư mục 'model/'. Hãy chạy eval_k.py hoặc BPE_AIO.py trước.")


def main():
    model_path = pick_model()
    tok = BPETokenizer.from_json(model_path)
    print(f"=== DEMO TÁCH TOKEN BPE TIẾNG VIỆT ({os.path.basename(model_path)} | |V|={len(tok.vocab):,}) ===")
    print("Nhập câu tiếng Việt rồi nhấn Enter (để trống hoặc gõ 'q' để thoát).\n")

    while True:
        try:
            text = input("Câu đầu vào >> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text or text.lower() in ("q", "exit"):
            break

        norm = unicodedata.normalize("NFC", text)
        units = tok._rx.findall(norm)
        tokens = tok.encode(norm, use_unk=True)
        ids = tok.encode_ids(norm)
        ws_tokens = tok.encode(norm, keep_whitespace=True)
        decoded = tok.decode(ws_tokens, has_whitespace=True)
        f_val = len(tokens) / len(units) if units else 0.0

        print(f"  Tokens ({len(tokens)}): {tokens}")
        print(f"  IDs        : {ids}")
        print(f"  Chỉ số     : S={len(units)} | N={len(tokens)} | F={f_val:.4f}")
        print(f"  Decode lại : {decoded} (khớp NFC: {decoded == norm})\n")


if __name__ == "__main__":
    main()