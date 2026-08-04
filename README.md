# Ev Fiyatı Tahmini

Türkiye Yapay Zeka Akademisi, Makine Öğrenmesi Final Ödev.

Bir evin özelliklerine (alanı, oda sayısı, yapım yılı, malzeme kalitesi, hangi
mahallede olduğu gibi) bakarak satış fiyatını tahmin etmeye çalıştım. Hedef
değişken `SalePrice` ve sürekli bir sayı olduğu için bu bir **regresyon**
problemi. Ara ödevde sınıflandırma yapmıştım, bu sefer akışın regresyon tarafını
denemek istedim.

## Veri seti

Ames Housing veri setini kullandım. ABD'nin Iowa eyaletindeki Ames şehrinde
2006-2010 arasında satılan 2930 ev var, 82 sütun. Veriyi Dean De Cock hazırlamış
ve 2011'de bir makaleyle yayımlamış; amacı herkesin kullandığı ama artık eskimiş
olan Boston Housing veri setinin yerine daha zengin bir alternatif koymakmış.

Sütunlarda evin alanı, bodrum ve garaj bilgileri, oda ve banyo sayıları, yapım
ve tadilat yılları, mahalle, dış cephe malzemesi ve bir sürü kalite puanı var.
Fiyatlar dolar cinsinden, ortalama 180 bin dolar civarında.

CSV dosyası repoda duruyor. Yeniden indirmek isterseniz `python veri_indir.py`
çalıştırmanız yeterli.

## Çalıştırma

```bash
pip install -r requirements.txt
python ev_fiyati_tahmini.py
```

Bende 1-2 dakika sürüyor, süreyi çoğunlukla Grid Search yiyor. Bütün çıktı
terminale basılıyor, grafikler `gorseller/` klasörüne PNG olarak kaydediliyor.
Çalıştırmadan da bakabilmeniz için scriptin tam çıktısını `ornek_cikti.txt`
dosyasına koydum.

## Neler yaptım

**Eksik değerler.** 27 sütunda eksik var, bazılarında neredeyse tamamı boş.
Önce "bu veri çok delik" diye düşündüm ama kontrol edince boşlukların çoğunun
"bilinmiyor" değil "yok" anlamına geldiğini gördüm. Mesela havuz kalitesi sütunu
boş olan 2917 evin hepsinde havuz alanı sıfır çıkıyor, yani havuzu olmayan evin
havuz kalitesi hücresi boş bırakılmış. Bu yüzden o sütunları medyanla doldurmak
yerine "Yok" diye ayrı bir kategori verdim. Gerçekten kayıp olan tek ciddi sütun
cadde cephesi uzunluğuydu, onu ve birkaç küçük eksiği Pipeline içinde medyanla
doldurdum. Pipeline içinde olması önemli, yoksa medyan test verisinden de
hesaplanır ve sızıntı olur.

**Aykırı değerler.** 4000 sqft üstünde 5 ev var. Hepsini birden silmedim, tek tek
baktım. İkisi gerçekten büyük ve gerçekten pahalı (745 ve 755 bin dolar), onlar
veri setinin normal bir parçası, tuttum. Diğer üçü ise 4500-5600 sqft olmasına
rağmen 160-185 bin dolara satılmış ve üçünün de satış koşulu "Partial", yani ev
daha bitmeden el değiştirmiş. Bunlar normal bir piyasa satışı değil, model
bunlardan "büyük ev ucuzdur" gibi yanlış bir şey öğrenirdi. Sadece o üçünü
sildim.

**Kategorik değişkenler.** Hepsine aynı yöntemi uygulamadım. Kalite sütunları
zaten sıralı (Ex > Gd > TA > Fa > Po), bunlara elle sayı verdim çünkü one-hot
yapsam sıralama bilgisi kaybolurdu. Mahalle, çatı tipi gibi sıralaması olmayan
sütunlara ise one-hot uyguladım. Sonrasında öznitelik sayısı 85'ten 228'e çıktı.

**Yeni değişkenler.** Altı tane ürettim. En işe yarayanı genel kalite ile yaşam
alanının çarpımı oldu, fiyatla korelasyonu 0.878 çıktı ve tek başına en güçlü ham
sütunu geçti. Mantığı şu: aynı büyüklükte ama kaliteli bir evle kalitesiz bir ev
arasındaki fark, alanın tek başına anlatabileceğinden fazla. Bunun dışında bodrum
ve iki katı toplayıp toplam alan, satış yılından yapım yılını çıkarıp evin yaşı,
tam ve yarım banyoları toplayıp toplam banyo, bir de veranda alanlarını topladım.

**Öznitelik seçimi.** Lasso tabanlı seçim kullandım, çünkü Lasso işe yaramayan
değişkenlerin katsayısını sıfıra çekiyor. 228 öznitelikten 80'ini seçti, yani
üçte ikisi fiyat tahminine kayda değer bir katkı vermiyormuş. Skora etkisi
neredeyse sıfır çıktı ama hangi değişkenlerin boşuna durduğunu görmek yine de
faydalı oldu.

**Log dönüşümü.** Fiyat dağılımı sağa çarpıktı, birkaç lüks ev kuyruğu uzatıyordu.
`log1p` ile çarpıklık 1.45'ten -0.20'ye indi ve dağılım neredeyse simetrik oldu.
Modelleri log ölçeğinde eğittim ama sonuçları dolara geri çevirip raporladım,
çünkü "0.11 log birim hata" kimseye bir şey ifade etmiyor. Bu tek adım, sonradan
yaptığım Grid Search'ten kat kat fazla kazandırdı.

**Bölme ve modeller.** Veriyi %60 train, %20 validation, %20 test olarak böldüm.
Regresyonda stratify doğrudan kullanılamıyor, ben de fiyatı beş dilime bölüp o
dilimlere göre stratify ettim; üç kümede de fiyat dağılımı benzer kaldı. Beş model
eğittim: Linear Regression, Ridge, Lasso, Random Forest ve HistGradientBoosting.
Hepsini hem validation setinde hem de 5 katlı çapraz doğrulamayla ölçtüm.
Ölçeklemeyi sadece doğrusal modellere uyguladım, ağaçların ölçeğe ihtiyacı yok.
Test setine model seçimi bitene kadar hiç bakmadım.

## Sonuçlar

Validation'da en iyisi Ridge oldu (R² 0.9393), Lasso çok yakın takipçisiydi
(0.9385). Random Forest ve HistGradientBoosting beklediğimin aksine geride kaldı.
Grid Search ile Ridge'in alpha değerini aradım, 30 çıktı ama kazanç 0.001 bile
değil; alpha eğrisi bu veride oldukça düz.

Seçilen modeli train ve validation'ı birleştirip yeniden eğittim, sonra test
setinde ölçtüm:

MAE 12.957 dolar, RMSE 19.013 dolar, R² 0.9432. Test setindeki ortalama ev fiyatı
181 bin dolar olduğuna göre model ortalama %7 civarı şaşırıyor. Tahminlerin
%74'ü gerçek fiyatın %10 bandının, %93'ü ise %20 bandının içinde kalıyor.

## Yorum

Kazananın Random Forest değil de Ridge olması ilk başta tuhaf geldi, genelde bu
tür tablo verisinde ağaçlar önde olur. Sebebini düşününce iki şey buldum.
Birincisi log dönüşümünden sonra fiyat ile alan ve kalite arasındaki ilişki
büyük ölçüde doğrusal hale geliyor, yani doğrusal modelin varsayımı zaten
karşılanıyor. İkincisi ve daha önemlisi, ağaçlar eğitim verisinde gördükleri
aralığın dışına çıkamıyor, tahminleri hep yaprakların ortalaması. Pahalı evlerde
bu yüzden sürekli düşük tahmin veriyorlar ve dolar cinsinden hata tam orada
büyüyor. Ridge ise doğrusal olduğu için aralığın dışına rahatça uzanabiliyor.

Ridge ile Lasso arasındaki fark ise çok küçük, 0.0008. Bu kadar küçük bir farka
bakıp "Ridge daha iyi" demek doğru olmaz, veriyi başka türlü bölsem sıralama
değişebilir. Ridge'i seçmemin asıl sebebi çapraz doğrulamada standart sapmasının
biraz daha düşük olması.

Hangi değişkenler önemli diye permutation importance ile baktım. Açık ara önde
genel kalite ve yaşam alanı var, bir emlakçının da ilk söyleyeceği şey bu.
Ürettiğim değişkenlerden üçü ilk 15'e girdi. Mahallenin beklediğimden geride
çıkması ilginçti; sanırım mahalle etkisinin çoğu zaten kalite ve alan üzerinden
dolaylı olarak modele giriyor.

Katsayılara bakarken bir tuhaflık fark ettim: kalite ile alanın çarpımı olan
değişkenin katsayısı negatif çıkıyor, halbuki fiyatla korelasyonu +0.878'di.
Bu bir çelişki değil, çoklu doğrusal bağlantının belirtisi; o değişken zaten
diğer ikisinin çarpımı olduğu için model toplam etkiyi aralarında paylaştırıyor
ve tek tek katsayıların işareti anlamını yitiriyor. Buradan çıkardığım ders,
korelasyonlu değişkenlerin olduğu bir modelde katsayıya bakıp "bu değişken
fiyatı düşürüyor" dememek gerektiği.

## Modelin sınırlılıkları

En büyük test hatası aslında modelin hatası değil. 2944 sqft, kalite 9, iyi bir
mahallede bir ev 150 bin dolara satılmış, model 315 bin demiş. Satış tipine
bakınca "Family" olduğunu gördüm, yani ev aile içinde devredilmiş. Model evin
piyasa değerini muhtemelen doğru tahmin ediyor, satış fiyatı piyasada oluşmamış.
Nitekim normal satışlarda ortalama hata 12 bin dolar civarındayken aile içi
devirlerde 27 bine çıkıyor.

Bunun dışında veri tek bir şehirden ve tek bir dönemden geliyor, üstelik 2008
krizi tam bu aralığa denk düşüyor; başka bir şehre veya bugüne taşınca çalışmaz.
Artıklara baktığımda ucuz evlerde dar bir bantta toplandıklarını ama pahalı
evlerde saçıldıklarını gördüm, yani model ucuz evlerde daha güvenilir.

Daha iyisi için piyasa dışı satışları eğitimden çıkarmayı, mahalle sütununda
one-hot yerine target encoding denemeyi ve Ridge ile Gradient Boosting'i
harmanlamayı düşünüyorum. Bir de bonus adımını SHAP ile yapmak isterdim;
permutation importance "hangi değişken önemli" diyor ama "bu ev için neden bu
fiyatı tahmin ettin" sorusuna cevap vermiyor.

## Dosyalar

`ev_fiyati_tahmini.py` ana analiz akışı, `veri_indir.py` veriyi indiren yardımcı
script, `ev_fiyatlari.csv` veri seti, `ornek_cikti.txt` scriptin tam çıktısı,
`requirements.txt` gerekli kütüphaneler, `gorseller/` ise üretilen beş grafik
(aykırı değerler, fiyat dağılımı, model karşılaştırması, test tahminleri ve
öznitelik önemi).
