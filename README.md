# Müşteri Ayrılma (Churn) Tahmini

Türkiye Yapay Zeka Akademisi – Makine Öğrenmesi Ara Ödevi

## Amaç

Bir müşterinin ayrılıp ayrılmayacağını (`churn`: 0 = kalır, 1 = ayrılır) tahmin etmek. Proje; veri inceleme, ön işleme, öznitelik üretme, train-validation-test bölme, model eğitimi ve değerlendirme adımlarını tek bir Python dosyasında uygular.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `churn_tahmini.py` | Tüm makine öğrenmesi akışı |
| `musteri_verisi.csv` | 600 satırlık sentetik müşteri verisi |
| `requirements.txt` | Gerekli kütüphaneler |

Veri gerçek müşterilere ait değildir, kodun içindeki `veri_olustur()` fonksiyonuyla üretilmiştir. CSV silinirse kod çalışırken yeniden oluşturulur.

## Nasıl çalıştırılır?

```bash
pip install -r requirements.txt
python churn_tahmini.py
```

## Uygulanan adımlar

- **Eksik değerler:** Sayısal sütunlar medyanla, kategorik sütunlar en sık değerle doldurulur.
- **Dönüşümler:** Kategorik sütunlara One-Hot Encoding, sayısal sütunlara `StandardScaler` uygulanır.
- **Yeni öznitelikler:** `destek_talebi_var_mi` ve `yeni_musteri_mi` (abonelik süresi 12 ay veya daha kısa).
- **Bölme:** %60 train, %20 validation, %20 test; `stratify` ile.
- **Veri sızıntısı:** Ön işleme değerleri yalnızca train verisinden öğrenilir.

## Sonuçlar

Validation karşılaştırması:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** | 0.792 | 0.792 | 0.750 | **0.771** |
| KNN | 0.775 | 0.754 | 0.768 | 0.761 |
| Decision Tree (bonus) | 0.750 | 0.732 | 0.732 | 0.732 |

Seçilen modelin (Logistic Regression) test sonucu:

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.725 | 0.709 | 0.696 | 0.703 |

| | Tahmin: Kalır | Tahmin: Ayrılır |
|---|---|---|
| **Gerçek: Kalır** | 48 | 16 |
| **Gerçek: Ayrılır** | 17 | 39 |

## Kısa yorum

Validation F1 değeri en yüksek model Logistic Regression oldu, ancak KNN ile arasındaki fark yalnızca 0.010; bu küçük veri setinde kesin bir üstünlük sayılmaz. Destek talebi arttıkça ayrılma artıyor, abonelik süresi uzadıkça azalıyor. Doğrusal bir model bu tek yönlü ilişkileri iyi yakalıyor.

Model, testte ayrılan 56 müşteriden 39'unu yakaladı, 17'sini kaçırdı. Veri sentetik olduğu için sonuçlar gerçek müşterilere doğrudan genellenemez.
