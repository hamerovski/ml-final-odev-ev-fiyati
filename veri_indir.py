"""
Ames Housing veri setini indirip ev_fiyatlari.csv olarak kaydeder.

Kaynak, veri setini yayınlayan makalenin kendi sayfası:
Dean De Cock (2011), "Ames, Iowa: Alternative to the Boston Housing Data Set",
Journal of Statistics Education, Cilt 19, Sayı 3.
http://jse.amstat.org/v19n3/decock.pdf

Dosya orijinalinde sekmeyle ayrılmış (.txt). Ben CSV'ye çeviriyorum ki
pandas ile okurken ayraç belirtmek gerekmesin.

Kullanım:
    python veri_indir.py
"""

import urllib.request

import pandas as pd

KAYNAK = "http://jse.amstat.org/v19n3/decock/AmesHousing.txt"
HEDEF = "ev_fiyatlari.csv"


def indir():
    print(f"İndiriliyor: {KAYNAK}")
    with urllib.request.urlopen(KAYNAK, timeout=60) as cevap:
        ham = cevap.read().decode("utf-8")

    with open("AmesHousing.txt", "w", encoding="utf-8") as f:
        f.write(ham)

    # Sekmeli dosyayı okuyup normal CSV olarak yaz
    df = pd.read_csv("AmesHousing.txt", sep="\t")
    df.to_csv(HEDEF, index=False, encoding="utf-8")

    print(f"Kaydedildi: {HEDEF}  ({df.shape[0]} satır, {df.shape[1]} sütun)")


if __name__ == "__main__":
    indir()
