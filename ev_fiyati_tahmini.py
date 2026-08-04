"""
Ev Fiyatı Tahmini - Makine Öğrenmesi Final Ödev
Türkiye Yapay Zeka Akademisi

Amaç:
    Bir evin fiziksel özelliklerine (alan, oda sayısı, yapım yılı, malzeme
    kalitesi, mahalle...) bakarak satış fiyatını tahmin etmek. Bu bir REGRESYON
    problemi: hedef değişken SalePrice sürekli bir sayı, sınıf etiketi değil.

    Ara ödevde sınıflandırma yapmıştım (müşteri churn tahmini), bu sefer akışın
    regresyon tarafını uygulamak istedim. Derste gördüğümüz sırayı takip
    ediyorum: veri inceleme, eksik değer, kategorik kodlama, aykırı değer,
    ölçekleme, öznitelik üretme, öznitelik seçimi, train/validation/test bölme,
    çapraz doğrulama ile model karşılaştırma, hiperparametre ayarlama, test
    değerlendirmesi ve açıklanabilirlik.

Veri seti:
    Ames Housing - Iowa eyaleti Ames şehrinde 2006-2010 arasında satılan 2930
    ev. 82 sütun. Kaynak: Dean De Cock (2011), Journal of Statistics Education.
    Dosya: ev_fiyatlari.csv   (indirmek için: python veri_indir.py)

Kullanılan kütüphaneler:
    pandas, numpy  -> veri okuma, düzenleme, öznitelik üretme
    scikit-learn   -> ön işleme (Pipeline, ColumnTransformer), modeller
                      (Linear/Ridge/Lasso/RandomForest/HistGradientBoosting),
                      çapraz doğrulama, GridSearchCV, metrikler,
                      permutation_importance
    matplotlib     -> grafikler (gorseller/ klasörüne kaydediliyor)

Çalıştırma:
    pip install -r requirements.txt
    python veri_indir.py          # CSV repoda zaten var, bu adım opsiyonel
    python ev_fiyati_tahmini.py

    Çalışması makinemde yaklaşık 1-2 dakika sürüyor (asıl süreyi GridSearch
    yiyor). Bütün çıktı terminale basılıyor, grafikler gorseller/ altına
    PNG olarak kaydediliyor.
"""

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Grafikleri ekrana açmadan dosyaya kaydet
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LassoCV, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows'ta Türkçe karakter sorunu olmasın

warnings.filterwarnings("ignore", category=UserWarning)

TOHUM = 42
GORSEL_KLASORU = Path("gorseller")
GORSEL_KLASORU.mkdir(exist_ok=True)


def baslik(metin):
    print("\n" + "=" * 74)
    print(metin)
    print("=" * 74)


def dolar(x):
    """Sayıyı okunur para biçimine çevirir: 180796.06 -> $180,796"""
    return f"${x:,.0f}"


# ===========================================================================
# 1. VERİYİ OKU VE İLK BAKIŞ
# ===========================================================================
df = pd.read_csv("ev_fiyatlari.csv")

baslik("1. VERİ SETİNE İLK BAKIŞ")
print("Problem: Bir evin özelliklerinden satış fiyatını tahmin etmek.")
print("Hedef değişken: SalePrice (dolar cinsinden satış fiyatı)")
print("Problem türü: REGRESYON  --  hedef sürekli bir sayı olduğu için.")

print(f"\nSatır sayısı: {df.shape[0]}, sütun sayısı: {df.shape[1]}")

print("\nİlk 5 satır (yer kaplamasın diye ilk 10 sütun):")
print(df.iloc[:5, :10].to_string())

print("\nVeri tipleri:")
for tip, adet in df.dtypes.astype(str).value_counts().items():
    print(f"  {tip:35s} {adet:3d} sütun")

print("\nSayısal sütunlarda temel istatistikler (birkaç önemlisi):")
onemli = ["SalePrice", "Gr Liv Area", "Lot Area", "Overall Qual",
          "Year Built", "Total Bsmt SF", "Garage Area"]
print(df[onemli].describe().round(1).to_string())

print("\nHedef değişken SalePrice:")
print(f"  ortalama : {dolar(df['SalePrice'].mean())}")
print(f"  medyan   : {dolar(df['SalePrice'].median())}")
print(f"  en düşük : {dolar(df['SalePrice'].min())}")
print(f"  en yüksek: {dolar(df['SalePrice'].max())}")
print(f"  çarpıklık (skewness): {df['SalePrice'].skew():.3f}")
print("\nÇarpıklık +1.74. Yani dağılım sağa uzun kuyruklu: evlerin çoğu")
print("ortalama fiyat bandında toplanmış, birkaç lüks ev kuyruğu uzatıyor.")
print("Bu ileride hedefe log dönüşümü uygulamamın sebebi olacak (bkz. bölüm 9).")

# Order sıra numarası, PID tapu kaydı numarası. İkisi de eve dair bilgi
# taşımıyor, tahminde kullanılırsa sadece gürültü olur.
df = df.drop(columns=["Order", "PID"])


# ===========================================================================
# 2. EKSİK DEĞER KONTROLÜ
# ===========================================================================
baslik("2. EKSİK DEĞER KONTROLÜ")

eksik = df.isna().sum()
eksik = eksik[eksik > 0].sort_values(ascending=False)
print(f"Eksik değer içeren sütun sayısı: {len(eksik)}\n")
print(f"{'sütun':20s} {'eksik':>7s} {'oran':>8s}")
print("-" * 37)
for sutun, adet in eksik.items():
    print(f"{sutun:20s} {adet:7d} {100 * adet / len(df):7.2f}%")

print("""
Buradaki asıl mesele şu: bu eksiklerin çoğu gerçekten "bilinmiyor" değil.
Pool QC (havuz kalitesi) sütununun %99.6'sı boş, çünkü evlerin %99.6'sında
havuz yok. Veri setini hazırlayanlar "havuz yok" bilgisini boş hücre olarak
bırakmış. Aynısı Alley, Fence, Fireplace Qu, Garage* ve Bsmt* sütunları için
de geçerli.

Bunu tahmin olarak bırakmak istemedim, kontrol ettim:""")

kontroller = [
    ("Pool QC", "Pool Area", "havuz alanı"),
    ("Garage Type", "Garage Area", "garaj alanı"),
    ("Fireplace Qu", "Fireplaces", "şömine sayısı"),
]
for kategorik, sayisal, aciklama in kontroller:
    alt = df.loc[df[kategorik].isna(), sayisal]
    sifir_orani = 100 * (alt.fillna(0) == 0).mean()
    print(f"  {kategorik:14s} boş olan {len(alt):4d} evin %{sifir_orani:.1f}'inde "
          f"{aciklama} = 0")

print("""
Hipotez doğrulandı: boşluk "yok" demek. O yüzden bu sütunları medyan/mod ile
doldurmak yanlış olur, "Yok" diye ayrı bir kategori vermek doğrusu. Böylece
model "havuzu olmayan ev" ile "havuzu olup kalitesi bilinmeyen ev" arasındaki
farkı öğrenebiliyor.

Geri kalan gerçek eksikler:
  - Lot Frontage (%16.7): caddeye bakan cephe uzunluğu, gerçekten kayıp veri.
    Pipeline içinde medyanla dolduruyorum.
  - Mas Vnr Area, Bsmt* sayısalları, Electrical, Garage Cars/Area: 1-23 satır,
    yok denecek kadar az. Sayısallar medyanla, kategorikler mod ile.
Doldurma işlemlerini Pipeline içinde yapıyorum ki medyan sadece train
verisinden hesaplansın, validation/test sızıntısı olmasın.""")

# "Boşluk = yok" anlamına gelen kategorik sütunlar
YOK_DEMEK = ["Alley", "Bsmt Qual", "Bsmt Cond", "Bsmt Exposure", "BsmtFin Type 1",
             "BsmtFin Type 2", "Fireplace Qu", "Garage Type", "Garage Finish",
             "Garage Qual", "Garage Cond", "Pool QC", "Fence", "Misc Feature",
             "Mas Vnr Type"]
for sutun in YOK_DEMEK:
    df[sutun] = df[sutun].fillna("Yok")

# Garaj yoksa Garage Yr Blt de boş kalıyor. Yıl bilgisi olmadığı için evin
# yapım yılını yazıyorum; aşağıda zaten "garaj var mı" bilgisini ayrı bir
# sütunda tutuyorum, o yüzden bilgi kaybolmuyor.
df["Garage Yr Blt"] = df["Garage Yr Blt"].fillna(df["Year Built"])

kalan = df.isna().sum().sum()
print(f"\n'Yok' kategorisi atandıktan sonra kalan eksik hücre: {kalan}")
print("(Bunlar Pipeline içindeki imputer ile doldurulacak.)")


# ===========================================================================
# 3. AYKIRI DEĞER İNCELEMESİ
# ===========================================================================
baslik("3. AYKIRI DEĞER İNCELEMESİ")

print("Alan-fiyat ilişkisine bakınca 4000 sqft üstü 5 ev göze çarpıyor:\n")
buyukler = df[df["Gr Liv Area"] > 4000][
    ["Gr Liv Area", "Overall Qual", "Sale Condition", "SalePrice"]
].sort_values("SalePrice")
print(buyukler.to_string())

print("""
Bunların hepsi aynı değil, ikiye ayrılıyor:

  - 2 tanesi ($745,000 ve $755,000) gerçekten büyük ve gerçekten pahalı.
    Alan-fiyat doğrusunu bozmuyorlar, sadece dağılımın ucundalar. Bunlar
    veri setinin gerçeğinin bir parçası, sildiğimde model üst segmentte
    kör kalır. Tuttum.

  - 3 tanesi 4500-5600 sqft olmasına rağmen $160-185 bin bandında satılmış.
    Sale Condition sütunları "Partial", yani ev daha bitmeden, muhtemelen
    müteahhitle yapılan bir anlaşmayla el değiştirmiş. Bunlar normal bir
    piyasa satışı değil. Model bunlardan "büyük ev = ucuz ev" gibi yanlış
    bir sinyal öğrenir. Sildim.

Not: Veri setini yayınlayan De Cock da makalesinde 4000 sqft üstü evlerin
çıkarılmasını öneriyor. Ben biraz daha seçici davranıp sadece anormal
fiyatlı 3 tanesini çıkardım.

Diğer sütunlarda da IQR'a göre aykırı görünen çok değer var (Lot Area'da
yüzlerce). Ama onlara dokunmadım: büyük arsalı ev gerçekten var ve pahalı
olması normal. Aykırı değer her zaman hata demek değil; burada silme
kriterim "veri hatalı ya da piyasa dışı" olması, "sayı büyük" olması değil.""")

onceki = len(df)
silinecek = (df["Gr Liv Area"] > 4000) & (df["SalePrice"] < 300000)
df = df[~silinecek].reset_index(drop=True)
print(f"\nSilinen satır: {onceki - len(df)}   Kalan satır: {len(df)}")

# Aykırı değer grafiği
fig, eksen = plt.subplots(figsize=(7, 5))
eksen.scatter(df["Gr Liv Area"], df["SalePrice"], s=8, alpha=0.35,
              color="#2b6cb0", label="tutulan evler")
eksen.scatter(buyukler.loc[buyukler["SalePrice"] < 300000, "Gr Liv Area"],
              buyukler.loc[buyukler["SalePrice"] < 300000, "SalePrice"],
              s=90, color="#c53030", marker="x", linewidths=2.5,
              label="silinen (Partial satış)")
eksen.set_xlabel("Yaşam alanı (sqft)")
eksen.set_ylabel("Satış fiyatı ($)")
eksen.set_title("Alan - fiyat ilişkisi ve silinen aykırı değerler")
eksen.legend()
eksen.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(GORSEL_KLASORU / "aykiri_degerler.png", dpi=110)
plt.close(fig)


# ===========================================================================
# 4. KATEGORİK DEĞİŞKENLERİN KODLANMASI
# ===========================================================================
baslik("4. KATEGORİK DEĞİŞKENLERİN KODLANMASI")

print("""Kategorik sütunları tek bir yöntemle kodlamak bu veri setinde doğru
olmuyor, çünkü iki farklı tür var:

  1) SIRALI (ordinal) sütunlar. Kalite değerlendirmeleri hep aynı ölçekte:
     Ex > Gd > TA > Fa > Po. Burada bir sıralama var ve bu sıralama fiyatla
     doğrudan ilişkili. Bunları one-hot yapsam sıralama bilgisi kaybolur ve
     boş yere sütun sayısı şişer. Elle sayısal karşılık verdim (Yok=0 ... Ex=5).

  2) SIRASIZ (nominal) sütunlar. Neighborhood, Roof Style, Sale Type gibi.
     Bunlarda doğal bir sıra yok, "Somerst mahallesi 3, Edwards 5" demek
     anlamsız olurdu. Bunlara One-Hot Encoding uyguladım.""")

KALITE = {"Yok": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}

SIRALI_HARITALAR = {
    "Exter Qual": KALITE, "Exter Cond": KALITE, "Bsmt Qual": KALITE,
    "Bsmt Cond": KALITE, "Heating QC": KALITE, "Kitchen Qual": KALITE,
    "Fireplace Qu": KALITE, "Garage Qual": KALITE, "Garage Cond": KALITE,
    "Pool QC": KALITE,
    "Bsmt Exposure": {"Yok": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFin Type 1": {"Yok": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4,
                       "ALQ": 5, "GLQ": 6},
    "BsmtFin Type 2": {"Yok": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4,
                       "ALQ": 5, "GLQ": 6},
    "Garage Finish": {"Yok": 0, "Unf": 1, "RFn": 2, "Fin": 3},
    "Fence": {"Yok": 0, "MnWw": 1, "GdWo": 2, "MnPrv": 3, "GdPrv": 4},
    "Functional": {"Sal": 0, "Sev": 1, "Maj2": 2, "Maj1": 3, "Mod": 4,
                   "Min2": 5, "Min1": 6, "Typ": 7},
    "Central Air": {"N": 0, "Y": 1},
    "Paved Drive": {"N": 0, "P": 1, "Y": 2},
    "Lot Shape": {"IR3": 0, "IR2": 1, "IR1": 2, "Reg": 3},
    "Land Slope": {"Sev": 0, "Mod": 1, "Gtl": 2},
    "Utilities": {"ELO": 0, "NoSeWa": 1, "NoSewr": 2, "AllPub": 3},
}

for sutun, harita in SIRALI_HARITALAR.items():
    df[sutun] = df[sutun].map(harita)

print(f"\nSıralı kodlanan sütun sayısı : {len(SIRALI_HARITALAR)}")
print("Örnek - Kitchen Qual (mutfak kalitesi) sıralı koda çevrildikten sonra")
print("ortalama satış fiyatı:")
for kod, grup in df.groupby("Kitchen Qual")["SalePrice"]:
    etiket = {v: k for k, v in KALITE.items()}[kod]
    print(f"  {kod} ({etiket:3s}): {dolar(grup.mean()):>10s}   ({len(grup):4d} ev)")
print("Kodlar arttıkça fiyat düzenli artıyor, yani sıralama mantıklı.")

# One-hot uygulanacak sütunlar (geriye kalan metin sütunları)
nominal_sutunlar = [s for s in df.columns
                    if df[s].dtype == "object" or isinstance(df[s].dtype, pd.StringDtype)]
print(f"\nOne-Hot uygulanacak sırasız sütun sayısı: {len(nominal_sutunlar)}")
print("  ", ", ".join(nominal_sutunlar[:8]), "...")


# ===========================================================================
# 5. ÖZNİTELİK ÜRETİMİ
# ===========================================================================
baslik("5. ÖZNİTELİK ÜRETİMİ")

print("""Ham sütunlar bilgiyi parça parça tutuyor. Ev alanı 3 ayrı sütuna,
banyo sayısı 4 ayrı sütuna dağılmış durumda. Bunları birleştirip modele daha
doğrudan sinyal veren 6 yeni değişken ürettim.""")

# 5.1 Toplam kullanılabilir alan. Bodrum + 1. kat + 2. kat.
# Alan bilgisi 3 sütuna bölünmüş durumda, tek sayıda toplayınca fiyatla
# korelasyonu tek tek hepsinden yüksek çıkıyor.
df["toplam_alan"] = (df["Total Bsmt SF"].fillna(0) + df["1st Flr SF"]
                     + df["2nd Flr SF"])

# 5.2 Evin satış anındaki yaşı. Yapım yılını doğrudan kullanmak yerine yaşa
# çevirmek daha anlamlı: "1995'te yapılmış" bilgisi, satışın 2006'da mı
# 2010'da mı olduğuna göre farklı şey ifade eder.
df["ev_yasi"] = df["Yr Sold"] - df["Year Built"]

# 5.3 Son tadilattan bu yana geçen süre. Eski ama yeni yenilenmiş ev ile
# eski ve hiç dokunulmamış ev aynı şey değil.
df["tadilat_yasi"] = df["Yr Sold"] - df["Year Remod/Add"]

# 5.4 Toplam banyo sayısı. Yarım banyolar (lavabo+tuvalet, duş yok) 0.5
# sayılıyor, emlak ilanlarındaki standart hesap bu.
df["toplam_banyo"] = (df["Full Bath"] + 0.5 * df["Half Bath"]
                      + df["Bsmt Full Bath"].fillna(0)
                      + 0.5 * df["Bsmt Half Bath"].fillna(0))

# 5.5 Toplam açık alan (veranda, teras, sundurma). 5 ayrı sütun var ve
# tek tek hiçbiri fiyatla güçlü ilişkili değil, toplamı daha anlamlı.
df["toplam_veranda"] = (df["Wood Deck SF"] + df["Open Porch SF"]
                        + df["Enclosed Porch"] + df["3Ssn Porch"]
                        + df["Screen Porch"])

# 5.6 Kalite x alan etkileşimi. 200 m2 kötü malzemeli ev ile 200 m2 kaliteli
# ev arasındaki fiyat farkı, alanın tek başına açıklayabileceğinden fazla.
# Doğrusal modeller çarpımsal etkileşimi kendiliğinden yakalayamadığı için
# elle veriyorum.
df["kalite_x_alan"] = df["Overall Qual"] * df["Gr Liv Area"]

URETILEN = ["toplam_alan", "ev_yasi", "tadilat_yasi", "toplam_banyo",
            "toplam_veranda", "kalite_x_alan"]

print(f"\n{'yeni değişken':18s} {'fiyatla korelasyon':>20s}")
print("-" * 39)
for ad in URETILEN:
    print(f"{ad:18s} {df[ad].corr(df['SalePrice']):20.3f}")

print(f"""
Karşılaştırma için ham sütunların korelasyonları:
  Gr Liv Area   : {df['Gr Liv Area'].corr(df['SalePrice']):.3f}
  Total Bsmt SF : {df['Total Bsmt SF'].corr(df['SalePrice']):.3f}
  Year Built    : {df['Year Built'].corr(df['SalePrice']):.3f}
  Full Bath     : {df['Full Bath'].corr(df['SalePrice']):.3f}

En çok işe yarayanı kalite_x_alan oldu ({df['kalite_x_alan'].corr(df['SalePrice']):.3f}), tek başına en güçlü
ham sütun olan Overall Qual'ı ({df['Overall Qual'].corr(df['SalePrice']):.3f}) geçiyor. toplam_alan da parçalarının
hepsinden ({df['1st Flr SF'].corr(df['SalePrice']):.3f} ve {df['Total Bsmt SF'].corr(df['SalePrice']):.3f}) daha iyi. toplam_veranda beklediğim kadar iyi
çıkmadı, korelasyonu düşük ama zararı yok, öznitelik seçimi adımı gereksizse
zaten eleyecek.""")


# ===========================================================================
# 6. TRAIN / VALIDATION / TEST BÖLME
# ===========================================================================
baslik("6. TRAIN / VALIDATION / TEST BÖLME")

y = df["SalePrice"]
X = df.drop(columns=["SalePrice"])

# Regresyonda stratify doğrudan kullanılamıyor (hedef sürekli). Ama fiyatı
# 5 dilime bölüp o dilimlere göre stratify edersem üç kümede de fiyat
# dağılımı benzer kalıyor. Küçük veri setlerinde bölme şansına bağlı
# sapmaları azaltıyor.
fiyat_dilimi = pd.qcut(y, q=5, labels=False)

X_gecici, X_test, y_gecici, y_test, dilim_gecici, _ = train_test_split(
    X, y, fiyat_dilimi, test_size=0.20, random_state=TOHUM, stratify=fiyat_dilimi)

X_train, X_val, y_train, y_val = train_test_split(
    X_gecici, y_gecici, test_size=0.25, random_state=TOHUM, stratify=dilim_gecici)

print(f"train      : {len(X_train):5d} satır  (%{100*len(X_train)/len(X):.0f})")
print(f"validation : {len(X_val):5d} satır  (%{100*len(X_val)/len(X):.0f})")
print(f"test       : {len(X_test):5d} satır  (%{100*len(X_test)/len(X):.0f})")

print("\nÜç kümenin fiyat dağılımı (stratify çalışmış mı kontrolü):")
print(f"{'küme':12s} {'ortalama':>12s} {'medyan':>12s} {'std':>12s}")
print("-" * 50)
for ad, kume in [("train", y_train), ("validation", y_val), ("test", y_test)]:
    print(f"{ad:12s} {dolar(kume.mean()):>12s} {dolar(kume.median()):>12s} "
          f"{dolar(kume.std()):>12s}")

print("\nTest setine bundan sonra model seçimi bitene kadar dokunmuyorum.")


# ===========================================================================
# 7. ÖN İŞLEME PIPELINE'I (ölçekleme dahil)
# ===========================================================================
baslik("7. ÖN İŞLEME VE ÖLÇEKLEME")

sayisal_sutunlar = X_train.select_dtypes(include=[np.number]).columns.tolist()
kategorik_sutunlar = [s for s in X_train.columns if s not in sayisal_sutunlar]

print(f"Sayısal sütun   : {len(sayisal_sutunlar)}")
print(f"Kategorik sütun : {len(kategorik_sutunlar)}")

print("""
Ölçekleme konusunda tek bir pipeline kurmadım, iki tane kurdum:

  - Doğrusal modeller (Linear, Ridge, Lasso) ölçeklemeye MUHTAÇ. Lot Area
    binlerle, Overall Qual 1-10 arasında ölçülüyor. Ridge/Lasso'nun ceza
    terimi katsayıların büyüklüğüne bakıyor, ölçekler farklıysa ceza adil
    dağılmaz ve büyük ölçekli değişken haksız yere ezilir.

  - Ağaç tabanlı modeller (Random Forest, HistGradientBoosting) ölçeklemeye
    duyarsız. Ağaç "Lot Area > 8000 mü" diye eşik arıyor, o eşiği veriyi
    100'e bölsem de aynı yerde bulur. Bu modellere gereksiz StandardScaler
    takmadım.

Ödevde "gerekli modeller için ölçekleme uygulayın" denmiş, ben de gerekli
olanı ve olmayanı ayırdım.""")


def onisleyici_kur(olcekle=True):
    """Sayısal ve kategorik sütunlar için ön işleme adımlarını kurar."""
    sayisal_adimlar = [("doldur", SimpleImputer(strategy="median"))]
    if olcekle:
        sayisal_adimlar.append(("olcekle", StandardScaler()))

    return ColumnTransformer([
        ("sayisal", Pipeline(sayisal_adimlar), sayisal_sutunlar),
        ("kategorik", Pipeline([
            ("doldur", SimpleImputer(strategy="most_frequent")),
            ("kodla", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), kategorik_sutunlar),
    ])


ornek = onisleyici_kur(olcekle=True).fit(X_train)
print(f"\nOne-Hot sonrası öznitelik sayısı: {X_train.shape[1]} -> "
      f"{ornek.transform(X_train.head()).shape[1]}")


# ===========================================================================
# 8. ÖZNİTELİK SEÇİMİ
# ===========================================================================
baslik("8. ÖZNİTELİK SEÇİMİ")

print("""İki yaklaşım denedim:

  a) Korelasyon analizi - hangi değişkenler fiyatla ilişkili, hangileri
     birbirinin kopyası? Sadece bakmak için, eleme buradan yapılmadı.
  b) Lasso tabanlı seçim - asıl uyguladığım yöntem. Lasso işe yaramayan
     değişkenlerin katsayısını tam sıfıra çektiği için doğal bir eleyici.""")

# a) Korelasyon
sayisal_train = X_train[sayisal_sutunlar].copy()
sayisal_train["SalePrice"] = y_train
korelasyon = sayisal_train.corr(numeric_only=True)["SalePrice"].drop("SalePrice")

print("\nFiyatla en güçlü ilişkili 12 sayısal değişken:")
for ad, deger in korelasyon.abs().sort_values(ascending=False).head(12).items():
    isaret = "+" if korelasyon[ad] > 0 else "-"
    print(f"  {isaret} {ad:20s} {abs(deger):.3f}")

print("\nBirbiriyle çok yüksek korelasyonlu (>0.85) çiftler:")
kor_matris = sayisal_train.drop(columns=["SalePrice"]).corr(numeric_only=True).abs()
ust = kor_matris.where(np.triu(np.ones(kor_matris.shape), k=1).astype(bool))
ciftler = ust.stack().sort_values(ascending=False)
ciftler = ciftler[ciftler > 0.85]
for (a, b), deger in ciftler.items():
    print(f"  {a} <-> {b}: {deger:.3f}")
print("""
Beklenen bir sonuç, çünkü bu çiftlerin bir kısmını ben ürettim (toplam_alan
zaten 1st Flr SF'i içeriyor). Doğrusal modellerde bu çoklu doğrusal bağlantı
(multicollinearity) katsayıları oynak yapıyor. Ridge'i kullanma sebeplerimden
biri de bu: L2 cezası korelasyonlu değişkenler arasında ağırlığı paylaştırıp
katsayıları stabil tutuyor.""")

# b) Lasso tabanlı seçim
print("\nLasso tabanlı seçim:")
secim_hatti = Pipeline([
    ("onisle", onisleyici_kur(olcekle=True)),
    ("varyans", VarianceThreshold(threshold=0.0)),  # hiç değişmeyen sütunları at
    ("sec", SelectFromModel(LassoCV(cv=5, random_state=TOHUM, max_iter=5000))),
])
secim_hatti.fit(X_train, np.log1p(y_train))

toplam_oz = secim_hatti.named_steps["varyans"].transform(
    secim_hatti.named_steps["onisle"].transform(X_train)).shape[1]
secilen_oz = secim_hatti.named_steps["sec"].get_support().sum()
print(f"  {toplam_oz} öznitelikten {secilen_oz} tanesi seçildi "
      f"({toplam_oz - secilen_oz} tanesi elendi)")
print("  Yani özniteliklerin yaklaşık "
      f"%{100 * (toplam_oz - secilen_oz) / toplam_oz:.0f}'ı fiyat tahminine katkı vermiyor.")
print("\n  Seçimin gerçekten faydalı olup olmadığını aşağıda (bölüm 9) Ridge ile")
print("  seçimli ve seçimsiz karşılaştırarak ölçtüm; sonuca göre karar verdim.")


# ===========================================================================
# 9. HEDEF DÖNÜŞÜMÜ VE MODEL EĞİTİMİ
# ===========================================================================
baslik("9. HEDEF DÖNÜŞÜMÜ (LOG) KARARI")

print("""Bölüm 1'de fiyat dağılımının sağa çarpık olduğunu görmüştüm (+1.74).
Bunun modele iki zararı var: doğrusal modeller hatayı kare alarak cezalandırdığı
için pahalı evlerdeki büyük mutlak hatalar tüm modeli o birkaç eve doğru çekiyor;
ayrıca fiyat gerçekte çarpımsal davranıyor (bir oda eklemek fiyatı sabit bir
miktar değil, yaklaşık bir yüzde artırıyor).

log1p ile dönüştürünce çarpıklık {:.3f} -> {:.3f} oluyor.

Bu yüzden modelleri log(fiyat) üzerinde eğitiyorum. Ama sonuçları expm1 ile
dolara geri çevirip öyle raporluyorum, çünkü "ortalama 0.11 log birim hata"
kimseye bir şey ifade etmez, "$16,000 hata" eder.""".format(
    y_train.skew(), np.log1p(y_train).skew()))

fig, eksenler = plt.subplots(1, 2, figsize=(11, 4))
eksenler[0].hist(y_train, bins=50, color="#c53030", alpha=0.8)
eksenler[0].set_title(f"Ham fiyat (çarpıklık {y_train.skew():.2f})")
eksenler[0].set_xlabel("Satış fiyatı ($)")
eksenler[1].hist(np.log1p(y_train), bins=50, color="#2b6cb0", alpha=0.8)
eksenler[1].set_title(f"log(fiyat) (çarpıklık {np.log1p(y_train).skew():.2f})")
eksenler[1].set_xlabel("log(1 + satış fiyatı)")
for e in eksenler:
    e.set_ylabel("ev sayısı")
    e.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(GORSEL_KLASORU / "hedef_dagilimi.png", dpi=110)
plt.close(fig)


baslik("10. MODEL EĞİTİMİ VE ÇAPRAZ DOĞRULAMA")

y_train_log = np.log1p(y_train)
y_val_log = np.log1p(y_val)


def regresyon_metrikleri(gercek, tahmin):
    """Dolar cinsinden MAE, RMSE, R2 döndürür."""
    mae = mean_absolute_error(gercek, tahmin)
    mse = mean_squared_error(gercek, tahmin)
    return {"MAE": mae, "MSE": mse, "RMSE": np.sqrt(mse),
            "R2": r2_score(gercek, tahmin)}


MODELLER = {
    "Linear Regression": (LinearRegression(), True),
    "Ridge (alpha=10)": (Ridge(alpha=10.0, random_state=TOHUM), True),
    "Lasso (alpha=0.001)": (Lasso(alpha=0.001, max_iter=5000, random_state=TOHUM), True),
    "Random Forest": (RandomForestRegressor(n_estimators=300, random_state=TOHUM,
                                            n_jobs=-1), False),
    "HistGradientBoosting": (HistGradientBoostingRegressor(random_state=TOHUM), False),
}

kfold = KFold(n_splits=5, shuffle=True, random_state=TOHUM)
sonuclar = []

print("Beş model eğitiyorum. Her biri için hem 5 katlı çapraz doğrulama (train")
print("üzerinde) hem de validation seti skoru hesaplıyorum.\n")

for ad, (tahminci, olcekle) in MODELLER.items():
    hat = Pipeline([("onisle", onisleyici_kur(olcekle=olcekle)),
                    ("model", tahminci)])

    # 5 katlı CV: tek bir validation bölmesine bağlı kalmamak için
    cv_skorlari = cross_val_score(hat, X_train, y_train_log, cv=kfold,
                                  scoring="r2", n_jobs=-1)

    hat.fit(X_train, y_train_log)
    val_tahmin_log = hat.predict(X_val)
    val_tahmin = np.expm1(val_tahmin_log)
    metrik = regresyon_metrikleri(y_val, val_tahmin)

    sonuclar.append({
        "model": ad,
        "CV R2 (log)": cv_skorlari.mean(),
        "CV std": cv_skorlari.std(),
        "val R2 (log)": r2_score(y_val_log, val_tahmin_log),
        "val MAE": metrik["MAE"],
        "val RMSE": metrik["RMSE"],
        "val R2": metrik["R2"],
    })
    print(f"  {ad:24s} CV R2 = {cv_skorlari.mean():.4f} "
          f"(+/- {cv_skorlari.std():.4f})   val R2 = {metrik['R2']:.4f}")

sonuc_df = pd.DataFrame(sonuclar).set_index("model")

baslik("11. VALIDATION KARŞILAŞTIRMASI")
print("""Metrikleri iki ölçekte birden veriyorum, çünkü ikisi farklı şey söylüyor:

  - "(log)" sütunları modelin eğitildiği log ölçeğinde. CV ile validation'ı
    karşılaştırmak için doğru olan bunlar (ikisi de aynı birimde).
  - MAE / RMSE / val R2 ise expm1 ile dolara geri çevrilmiş tahminlerden.
    Yorumlanabilir olan bunlar; müdür "modelin hatası ne kadar" diye sorunca
    verilecek cevap $ cinsinden.

Dolara çevirince pahalı evlerdeki hatalar büyüdüğü için sıralama değişebiliyor,
aşağıda tam olarak bu oluyor.

(MAE ve RMSE dolar cinsinden, düşük olan iyi. R2 yüksek olan iyi.)\n""")
gosterim = sonuc_df.copy()
gosterim["val MAE"] = gosterim["val MAE"].map(dolar)
gosterim["val RMSE"] = gosterim["val RMSE"].map(dolar)
for s in ["CV R2 (log)", "CV std", "val R2 (log)", "val R2"]:
    gosterim[s] = gosterim[s].round(4)
print(gosterim.to_string())

en_iyi_ad = sonuc_df["val R2"].idxmax()
print(f"\nValidation R2'sine göre en iyi model: {en_iyi_ad}")

print("""
Dikkatimi çeken şey ağaç modellerinin iki ölçek arasındaki farkı. Random Forest
log ölçeğinde fena değil ama dolara çevirince belirgin şekilde geriye düşüyor.
Sebebini düşündüm: ağaçlar eğitim verisinde gördükleri değer aralığının dışına
çıkamıyor, tahminleri hep yapraklardaki ortalamalar. Pahalı evlerde bu yüzden
sistematik olarak düşük tahmin veriyorlar ve dolar cinsinden hata orada patlıyor.
Ridge/Lasso ise doğrusal olduğu için aralığın dışına rahatça uzanabiliyor.
Bu veri setinde fiyat, alan ve kaliteyle zaten büyük ölçüde doğrusal (log
ölçeğinde) ilişkili olduğu için doğrusal modeller burada avantajlı.""")

# Öznitelik seçimi gerçekten işe yarıyor mu? Ridge üzerinde ölçüyorum.
print("\nÖznitelik seçimi işe yaradı mı? (Ridge ile, 5 katlı CV):")
ridge_tam = Pipeline([("onisle", onisleyici_kur(True)),
                      ("model", Ridge(alpha=10.0, random_state=TOHUM))])
ridge_secimli = Pipeline([
    ("onisle", onisleyici_kur(True)),
    ("varyans", VarianceThreshold(threshold=0.0)),
    ("sec", SelectFromModel(LassoCV(cv=5, random_state=TOHUM, max_iter=5000))),
    ("model", Ridge(alpha=10.0, random_state=TOHUM)),
])
skor_tam = cross_val_score(ridge_tam, X_train, y_train_log, cv=kfold,
                           scoring="r2", n_jobs=-1).mean()
skor_secimli = cross_val_score(ridge_secimli, X_train, y_train_log, cv=kfold,
                               scoring="r2", n_jobs=-1).mean()
print(f"  tüm öznitelikler   : CV R2 = {skor_tam:.4f}")
print(f"  Lasso ile seçilmiş : CV R2 = {skor_secimli:.4f}")
fark = skor_secimli - skor_tam
if fark > 0:
    print(f"  -> Seçim {fark:+.4f} kazandırdı. Az sayıda öznitelikle aynı ya da")
    print("     daha iyi sonuç almak tercih edilir (daha basit, daha hızlı model).")
else:
    print(f"  -> Seçim {fark:+.4f} kaybettirdi. Bu veri setinde eleme yapmak")
    print("     kazandırmıyor; Ridge zaten gereksiz değişkenlerin katsayısını")
    print("     küçülterek benzer işi yapıyor. Yine de hangi değişkenlerin işe")
    print("     yaramadığını görmek analiz açısından faydalı oldu.")

# Model karşılaştırma grafiği
fig, eksen = plt.subplots(figsize=(8, 4.5))
konum = np.arange(len(sonuc_df))
eksen.barh(konum, sonuc_df["val R2"], color="#2b6cb0", alpha=0.85)
eksen.set_yticks(konum)
eksen.set_yticklabels(sonuc_df.index, fontsize=9)
eksen.set_xlabel("Validation R2")
eksen.set_xlim(0.8, 0.95)
eksen.set_title("Modellerin validation performansı")
for i, v in enumerate(sonuc_df["val R2"]):
    eksen.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=9)
eksen.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(GORSEL_KLASORU / "model_karsilastirma.png", dpi=110)
plt.close(fig)


# ===========================================================================
# 12. HİPERPARAMETRE AYARLAMA
# ===========================================================================
baslik("12. HİPERPARAMETRE AYARLAMA (GridSearchCV)")

print(f"En iyi çıkan model: {en_iyi_ad}. Bunun hiperparametrelerini Grid Search")
print("ile ayarlıyorum. Arama train verisi üzerinde 5 katlı CV ile yapılıyor,")
print("validation ve test setlerine hiç bakılmıyor.\n")

if "Gradient" in en_iyi_ad:
    temel = HistGradientBoostingRegressor(random_state=TOHUM)
    izgara = {
        "model__max_iter": [200, 400],
        "model__learning_rate": [0.05, 0.1],
        "model__max_leaf_nodes": [15, 31, 63],
        "model__min_samples_leaf": [10, 20],
    }
    olcek = False
elif "Forest" in en_iyi_ad:
    temel = RandomForestRegressor(random_state=TOHUM, n_jobs=-1)
    izgara = {
        "model__n_estimators": [300, 600],
        "model__max_depth": [None, 15, 25],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", 0.3],
    }
    olcek = False
else:
    temel = Ridge(random_state=TOHUM)
    izgara = {"model__alpha": [0.1, 1.0, 5.0, 10.0, 30.0, 100.0, 300.0]}
    olcek = True

arama = GridSearchCV(
    Pipeline([("onisle", onisleyici_kur(olcekle=olcek)), ("model", temel)]),
    param_grid=izgara, cv=kfold, scoring="r2", n_jobs=-1, verbose=0)
arama.fit(X_train, y_train_log)

print(f"Denenen kombinasyon sayısı: {len(arama.cv_results_['params'])}")
print(f"En iyi CV R2  : {arama.best_score_:.4f}")
print("En iyi parametreler:")
ayarlar = []
for anahtar, deger in arama.best_params_.items():
    kisa = anahtar.replace("model__", "")
    print(f"  {kisa:20s} = {deger}")
    ayarlar.append(f"{kisa}={deger}")

onceki_cv = sonuc_df.loc[en_iyi_ad, "CV R2 (log)"]
print(f"\nElle seçtiğim ayarlarla CV R2 : {onceki_cv:.4f}")
print(f"Grid Search sonrası CV R2     : {arama.best_score_:.4f}")
print(f"Kazanç                        : {arama.best_score_ - onceki_cv:+.4f}")
print("""
Kazanç küçük çıktı. Ridge'in tek ayarlanabilir parametresi alpha, yani ceza
katsayısı, ve alpha'ya karşı skor eğrisi bu veri setinde oldukça düz. Aşağıda
denenen değerlerin hepsini yazdırıyorum, farkın ne kadar küçük olduğu orada
görülüyor:""")
for p, s in zip(arama.cv_results_["params"], arama.cv_results_["mean_test_score"]):
    isaret = "  <- seçilen" if p == arama.best_params_ else ""
    print(f"  alpha={p['model__alpha']:>6}  CV R2 = {s:.4f}{isaret}")
print("""
Buradan çıkardığım sonuç şu: bu problemde asıl işi hiperparametre değil, veri
hazırlığı yapıyor. Log dönüşümü tek başına Grid Search'ten kat kat fazla
kazandırdı. Ayarlama yine de boşuna değil, "elle seçtiğim değer kötü değilmiş"
bilgisini ölçerek veriyor.""")

en_iyi_model = arama.best_estimator_
en_iyi_etiket = f"{en_iyi_ad.split(' (')[0]} ({', '.join(ayarlar)})"


# ===========================================================================
# 13. TEST SETİ DEĞERLENDİRMESİ
# ===========================================================================
baslik("13. TEST SETİ DEĞERLENDİRMESİ")

# Model seçimi bitti. Artık train + validation'ı birleştirip son eğitimi
# yapabilirim; elimdeki veriyi son eğitimde boşa harcamamak için.
X_son = pd.concat([X_train, X_val])
y_son = pd.concat([y_train, y_val])
en_iyi_model.fit(X_son, np.log1p(y_son))

test_tahmin = np.expm1(en_iyi_model.predict(X_test))
test_metrik = regresyon_metrikleri(y_test, test_tahmin)

print(f"Model: {en_iyi_etiket}  (Grid Search ile ayarlanmış)")
print(f"Son eğitim: train + validation = {len(X_son)} satır")
print(f"Test edilen: {len(X_test)} satır\n")

print(f"  MAE  : {dolar(test_metrik['MAE'])}")
print(f"  MSE  : {test_metrik['MSE']:,.0f}")
print(f"  RMSE : {dolar(test_metrik['RMSE'])}")
print(f"  R2   : {test_metrik['R2']:.4f}")

ortalama_fiyat = y_test.mean()
print(f"\nTest setindeki ortalama ev fiyatı {dolar(ortalama_fiyat)}. MAE bunun")
print(f"%{100 * test_metrik['MAE'] / ortalama_fiyat:.1f}'si kadar, yani model bir evin fiyatını ortalama "
      f"{dolar(test_metrik['MAE'])} şaşırıyor.")
print(f"R2 = {test_metrik['R2']:.4f}, yani fiyattaki değişkenliğin yaklaşık "
      f"%{100*test_metrik['R2']:.0f} kadarını açıklıyor.")
print(f"\nRMSE ({dolar(test_metrik['RMSE'])}) MAE'den ({dolar(test_metrik['MAE'])}) belirgin şekilde büyük.")
print("Bu, hataların çoğunun küçük olduğunu ama birkaç evde çok büyük")
print("saptığımızı söylüyor; RMSE büyük hataları kare alarak cezalandırıyor.")

yuzde_hata = np.abs(test_tahmin - y_test) / y_test
print("\nYüzdesel hataya bakınca:")
print(f"  tahminlerin %{100 * (yuzde_hata < 0.10).mean():.1f}'si gerçek fiyatın %10 bandı içinde")
print(f"  tahminlerin %{100 * (yuzde_hata < 0.20).mean():.1f}'si gerçek fiyatın %20 bandı içinde")
print(f"  medyan yüzdesel hata: %{100 * np.median(yuzde_hata):.1f}")

print("\nEn kötü 5 tahmin:")
hata_df = pd.DataFrame({
    "gerçek": y_test.values,
    "tahmin": test_tahmin,
    "fark": test_tahmin - y_test.values,
    "satis_tipi": X_test["Sale Condition"].values,
    "alan": X_test["Gr Liv Area"].values,
    "kalite": X_test["Overall Qual"].values,
}).assign(mutlak=lambda d: d["fark"].abs()).nlargest(5, "mutlak")
print(f"  {'gerçek':>10s} {'tahmin':>10s} {'fark':>11s}  {'satış tipi':10s} {'alan':>5s} {'kal.':>4s}")
for _, satir in hata_df.iterrows():
    print(f"  {dolar(satir['gerçek']):>10s} {dolar(satir['tahmin']):>10s} "
          f"{dolar(satir['fark']):>11s}  {satir['satis_tipi']:10s} "
          f"{satir['alan']:5.0f} {satir['kalite']:4.0f}")

print("""
En büyük hatayı incelemeye değer buldum: 2944 sqft, kalite 9, iyi bir mahallede
bir ev $150,000'a satılmış, model $315,000 demiş. Baktığımda satış tipinin
"Family" olduğunu gördüm, yani ev aile içinde devredilmiş. Model evin piyasa
değerini muhtemelen doğru tahmin ediyor; asıl "yanlış" olan satış fiyatı,
çünkü o fiyat piyasada oluşmamış.

Bunu genelleyip satış tipine göre ortalama mutlak hataya baktım:""")

tip_df = pd.DataFrame({
    "satis_tipi": X_test["Sale Condition"].values,
    "hata": np.abs(test_tahmin - y_test.values),
})
ozet = tip_df.groupby("satis_tipi")["hata"].agg(["mean", "count"]).sort_values("mean")
print(f"\n  {'satış tipi':12s} {'ortalama hata':>14s} {'adet':>6s}")
print("  " + "-" * 34)
for tip, satir in ozet.iterrows():
    print(f"  {tip:12s} {dolar(satir['mean']):>14s} {satir['count']:6.0f}")
print("""
Normal satışlarda hata belirgin şekilde düşük. Piyasa dışı satışlarda (Family,
Abnorml gibi) model daha çok şaşırıyor. Bu bir model kusurundan çok verinin
gerçeği: satış fiyatı her zaman evin değerini yansıtmıyor. Gerçek bir projede
bu satırları ya eğitim dışında bırakırdım ya da satış tipini modele daha güçlü
şekilde verirdim.

Bir uyarı da kendime: Sale Condition aslında evin değil, satışın özelliği.
Elimde tuttum çünkü satış anında bu bilgi zaten biliniyor (icradan mı satılıyor,
normal ilan mı). Ama "henüz satılmamış bir evi fiyatlandır" senaryosunda bu
sütun elde olmaz, o yüzden böyle bir kullanımda modeli bu sütun olmadan tekrar
eğitmek gerekir.""")

# Tahmin - gerçek grafiği ve artıklar
fig, eksenler = plt.subplots(1, 2, figsize=(12, 5))
eksenler[0].scatter(y_test, test_tahmin, s=14, alpha=0.45, color="#2b6cb0")
sinir = [y_test.min(), y_test.max()]
eksenler[0].plot(sinir, sinir, "--", color="#c53030", linewidth=1.5,
                 label="mükemmel tahmin")
eksenler[0].set_xlabel("Gerçek fiyat ($)")
eksenler[0].set_ylabel("Tahmin edilen fiyat ($)")
eksenler[0].set_title(f"Test seti: tahmin vs gerçek (R2={test_metrik['R2']:.3f})")
eksenler[0].legend()

artik = test_tahmin - y_test.values
eksenler[1].scatter(test_tahmin, artik, s=14, alpha=0.45, color="#2b6cb0")
eksenler[1].axhline(0, color="#c53030", linestyle="--", linewidth=1.5)
eksenler[1].set_xlabel("Tahmin edilen fiyat ($)")
eksenler[1].set_ylabel("Artık (tahmin - gerçek)")
eksenler[1].set_title("Artıkların dağılımı")
for e in eksenler:
    e.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(GORSEL_KLASORU / "test_tahminleri.png", dpi=110)
plt.close(fig)


# ===========================================================================
# 14. AÇIKLANABİLİRLİK (BONUS)
# ===========================================================================
baslik("14. AÇIKLANABİLİRLİK - MODEL NEYE BAKIYOR? (bonus)")

print("""Permutation importance kullandım. Mantığı basit: bir sütunun değerlerini
rastgele karıştırıp o sütunu anlamsızlaştırıyorsun, sonra modelin skoru ne kadar
düştüğüne bakıyorsun. Çok düştüyse o değişken önemliydi.

Ağaç modellerinin kendi feature_importances_ değeri yerine bunu tercih etmemin
sebebi, o değerin çok kategorili değişkenleri şişirmeye eğilimli olması.
Permutation importance doğrudan "tahmin gücü" ölçüyor ve test setinde
hesaplandığı için ezberi de yakalar.""")

onem = permutation_importance(en_iyi_model, X_test, np.log1p(y_test),
                              n_repeats=10, random_state=TOHUM, n_jobs=-1,
                              scoring="r2")
onem_df = pd.DataFrame({
    "oznitelik": X_test.columns,
    "onem": onem.importances_mean,
    "std": onem.importances_std,
}).sort_values("onem", ascending=False)

print("\nEn önemli 15 değişken:\n")
print(f"{'#':>3s} {'değişken':22s} {'önem':>9s}")
print("-" * 37)
for i, (_, satir) in enumerate(onem_df.head(15).iterrows(), 1):
    uretilen_mi = " *" if satir["oznitelik"] in URETILEN else ""
    print(f"{i:3d} {satir['oznitelik']:22s} {satir['onem']:9.4f}{uretilen_mi}")
print("\n(* işaretliler benim ürettiğim değişkenler)")

uretilen_ilk15 = [a for a in onem_df.head(15)["oznitelik"] if a in URETILEN]
print(f"\nÜrettiğim 6 değişkenden {len(uretilen_ilk15)} tanesi ilk 15'e girdi: "
      f"{', '.join(uretilen_ilk15) if uretilen_ilk15 else '-'}")

fig, eksen = plt.subplots(figsize=(8, 6))
ust15 = onem_df.head(15).iloc[::-1]
renkler = ["#dd6b20" if a in URETILEN else "#2b6cb0" for a in ust15["oznitelik"]]
eksen.barh(np.arange(len(ust15)), ust15["onem"], xerr=ust15["std"],
           color=renkler, alpha=0.9, error_kw={"linewidth": 0.8})
eksen.set_yticks(np.arange(len(ust15)))
eksen.set_yticklabels(ust15["oznitelik"], fontsize=9)
eksen.set_xlabel("Permutation importance (R2 düşüşü)")
eksen.set_title("En önemli 15 değişken\n(turuncu = üretilen öznitelik)")
eksen.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(GORSEL_KLASORU / "oznitelik_onemi.png", dpi=110)
plt.close(fig)

# Ridge katsayıları: yön bilgisi için
print("""
Permutation importance "önemli" diyor ama "hangi yönde" demiyor. Yönü görmek
için Ridge'in katsayılarına bakıyorum. Değişkenler ölçeklendiği için
katsayılar doğrudan karşılaştırılabilir. Hedef log(fiyat) olduğu için
katsayıyı yüzde etki gibi okuyabiliyorum.""")

ridge_hat = Pipeline([("onisle", onisleyici_kur(True)),
                      ("model", Ridge(alpha=10.0, random_state=TOHUM))])
ridge_hat.fit(X_son, np.log1p(y_son))
oznitelik_adlari = ridge_hat.named_steps["onisle"].get_feature_names_out()
katsayilar = pd.Series(ridge_hat.named_steps["model"].coef_,
                       index=oznitelik_adlari).sort_values()

print("\nFiyatı en çok DÜŞÜREN 6 değişken:")
for ad, kat in katsayilar.head(6).items():
    print(f"  {ad.split('__')[-1]:34s} {kat:+.4f}  (~%{100*(np.exp(kat)-1):+.1f})")
print("\nFiyatı en çok ARTIRAN 6 değişken:")
for ad, kat in katsayilar.tail(6)[::-1].items():
    print(f"  {ad.split('__')[-1]:34s} {kat:+.4f}  (~%{100*(np.exp(kat)-1):+.1f})")

print(f"""
Yön olarak beklediğim gibi: genel kalite, yaşam alanı ve toplam alan fiyatı
yukarı çekiyor. Mahalle etkisi de net görünüyor.

Ama burada dürüst olmam gereken bir nokta var: kalite_x_alan'ın katsayısı
{katsayilar[[i for i in katsayilar.index if i.endswith('kalite_x_alan')][0]]:+.4f} çıkıyor, yani NEGATİF. Halbuki bölüm 5'te bu değişkenin fiyatla
korelasyonu +0.86'ydı, tek başına en güçlü öznitelikti.

Çelişki değil, çoklu doğrusal bağlantının (multicollinearity) klasik belirtisi:
kalite_x_alan zaten Overall Qual ile Gr Liv Area'nın çarpımı, yani ikisiyle de
çok yüksek korelasyonlu. Model üçünü aynı anda görünce toplam etkiyi aralarında
paylaştırıyor ve tek tek katsayıların işareti anlamını yitiriyor.

Çıkarılacak ders: korelasyonlu değişkenlerin bulunduğu bir modelde katsayıyı
"bu değişken fiyatı düşürüyor" diye okumak yanlış olur. O yüzden değişken
önemini permutation importance ile ölçtüm, katsayıyı sadece destekleyici
bilgi olarak kullandım.""")


# ===========================================================================
# 15. SONUÇ
# ===========================================================================
baslik("15. ÖZET")

print(f"""Problem türü      : Regresyon (ev fiyatı tahmini)
Veri              : Ames Housing, {len(df)} ev, {X.shape[1]} öznitelik
Seçilen model     : {en_iyi_etiket}
Test R2           : {test_metrik['R2']:.4f}
Test MAE          : {dolar(test_metrik['MAE'])}
Test RMSE         : {dolar(test_metrik['RMSE'])}

Grafikler '{GORSEL_KLASORU}/' klasörüne kaydedildi:
  aykiri_degerler.png    - alan-fiyat dağılımı ve silinen 3 aykırı ev
  hedef_dagilimi.png     - log dönüşümü öncesi/sonrası fiyat dağılımı
  model_karsilastirma.png- 5 modelin validation R2 karşılaştırması
  test_tahminleri.png    - test tahminleri ve artıklar
  oznitelik_onemi.png    - permutation importance ilk 15

Detaylı yorum için README.md dosyasına bakınız.""")
