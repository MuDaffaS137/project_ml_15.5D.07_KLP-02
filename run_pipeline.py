"""
run_pipeline.py
---------------
Satu perintah untuk mengisi data/processed/ dan models/ (opsional + reports/).

Cara pakai (dari root project):
    python run_pipeline.py            # isi data/processed/ dan models/
    python run_pipeline.py --all      # + jalankan evaluasi RQ1-RQ5 -> reports/
"""
import sys

from src import data, train


def main():
    print("=== [1/2] Preprocessing -> data/processed/ ===")
    data.main()
    print("\n=== [2/2] Training -> models/ ===")
    train.main()
    if "--all" in sys.argv:
        from src import evaluate
        print("\n=== [3/3] Evaluasi -> reports/ ===")
        evaluate.main()
    print("\nSelesai. Cek folder data/processed/ dan models/.")


if __name__ == "__main__":
    main()
