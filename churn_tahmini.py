"""
Makine Öğrenmesi Ara Ödev - Müşteri Ayrılma (Churn) Tahmini
Türkiye Yapay Zeka Akademisi

Amaç:
    Bir müşterinin ayrılıp ayrılmayacağını (churn: 0 = kalır, 1 = ayrılır)
    tahmin eden temel bir makine öğrenmesi akışını uçtan uca kurmak:
    veri -> inceleme -> öznitelik üretme -> bölme -> ön işleme -> eğitim
    -> validation karşılaştırması -> test değerlendirmesi -> yorum

Kullanılan kütüphaneler:
    numpy, pandas, scikit-learn

Çalıştırma adımları:
    1) pip install -r requirements.txt
    2) python churn_tahmini.py

Not:
    musteri_verisi.csv varsa okunur, yoksa sentetik olarak oluşturulup kaydedilir.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RASTGELE_TOHUM = 42
VERI_YOLU = Path(__file__).parent / "musteri_verisi.csv"
HEDEF = "churn"


def baslik(metin):
    """Konsol çıktısını bölümlere ayırır."""
    print(f"\n{'=' * 64}\n{metin}\n{'=' * 64}")


def veri_olustur(satir_sayisi=600):
    """Sentetik müşteri verisi üretir (abonelik_suresi ay cinsindendir)."""
    rng = np.random.default_rng(RASTGELE_TOHUM)

    df = pd.DataFrame(
        {
            "yas": rng.integers(18, 70, satir_sayisi),
            "gelir": rng.normal(45000, 14000, satir_sayisi).clip(17000).round(-2),
            "abonelik_suresi": rng.integers(1, 73, satir_sayisi),
            "destek_talebi_sayisi": rng.poisson(1.8, satir_sayisi),
            "sehir": rng.choice(
                ["Istanbul", "Ankara", "Izmir", "Bursa"],
                satir_sayisi,
                p=[0.4, 0.25, 0.2, 0.15],
            ),
            "uyelik_tipi": rng.choice(
                ["Temel", "Standart", "Premium"], satir_sayisi, p=[0.45, 0.35, 0.2]
            ),
        }
    )

    # Ayrılma olasılığı: destek talebi arttıkça yükselir, abonelik süresi ve
    # gelir arttıkça düşer. Üyelik tipi de etkilidir; şehrin etkisi yoktur.
    skor = (
        -0.3
        + 0.75 * (df["destek_talebi_sayisi"] - 1.8)
        - 0.05 * (df["abonelik_suresi"] - 36)
        - 0.00002 * (df["gelir"] - 45000)
        + df["uyelik_tipi"].map({"Temel": 0.6, "Standart": 0.0, "Premium": -0.9})
    )
    olasilik = 1 / (1 + np.exp(-skor))
    df[HEDEF] = rng.binomial(1, olasilik)

    # Eksik değer adımını uygulayabilmek için bazı hücreler boş bırakılır.
    for sutun, oran in {"yas": 0.03, "gelir": 0.05, "uyelik_tipi": 0.02}.items():
        bos_satirlar = df.sample(frac=oran, random_state=RASTGELE_TOHUM).index
        df.loc[bos_satirlar, sutun] = np.nan

    return df


def veri_yukle():
    """CSV varsa okur, yoksa veriyi oluşturup kaydeder."""
    if not VERI_YOLU.exists():
        veri_olustur().to_csv(VERI_YOLU, index=False)
        print(f"Veri seti oluşturuldu: {VERI_YOLU.name}")
    return pd.read_csv(VERI_YOLU)


def veri_incele(df):
    """İlk satırları, boyutu, hedef dağılımını ve eksik değerleri yazdırır."""
    print("İlk 5 satır:")
    print(df.head().to_string())
    print(f"\nSatır sayısı: {df.shape[0]}, sütun sayısı: {df.shape[1]}")

    dagilim = pd.DataFrame(
        {
            "adet": df[HEDEF].value_counts(),
            "oran": df[HEDEF].value_counts(normalize=True).round(3),
        }
    )
    print("\nHedef değişken dağılımı (0 = kalır, 1 = ayrılır):")
    print(dagilim.to_string())

    print("\nEksik değer sayıları:")
    print(df.isna().sum().to_string())


def oznitelik_uret(df):
    """Mevcut sütunlardan iki basit öznitelik türetir."""
    df = df.copy()
    df["destek_talebi_var_mi"] = (df["destek_talebi_sayisi"] > 0).astype(int)
    df["yeni_musteri_mi"] = (df["abonelik_suresi"] <= 12).astype(int)
    return df


def on_isleyici_olustur():
    """Eksik doldurma, ölçekleme ve One-Hot Encoding adımlarını birleştirir."""
    sayisal = ["yas", "gelir", "abonelik_suresi", "destek_talebi_sayisi"]
    ikili = ["destek_talebi_var_mi", "yeni_musteri_mi"]  # 0/1, ölçek gerekmez
    kategorik = ["sehir", "uyelik_tipi"]

    sayisal_adimlar = Pipeline(
        [
            ("doldur", SimpleImputer(strategy="median")),
            ("olcekle", StandardScaler()),
        ]
    )
    kategorik_adimlar = Pipeline(
        [
            ("doldur", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("sayisal", sayisal_adimlar, sayisal),
            ("kategorik", kategorik_adimlar, kategorik),
            ("ikili", "passthrough", ikili),
        ]
    )


def metrikleri_hesapla(y_gercek, y_tahmin):
    return {
        "accuracy": accuracy_score(y_gercek, y_tahmin),
        "precision": precision_score(y_gercek, y_tahmin, zero_division=0),
        "recall": recall_score(y_gercek, y_tahmin, zero_division=0),
        "f1": f1_score(y_gercek, y_tahmin, zero_division=0),
    }


def yorum_yazdir(sonuclar, en_iyi, test_metrikleri, matris):
    """Hesaplanan sonuçlara göre kısa yorum üretir."""
    nedenler = {
        "Logistic Regression": (
            "Destek talebi arttıkça ayrılma artıyor, abonelik süresi uzadıkça "
            "azalıyor. Bu tek yönlü ilişkileri doğrusal bir model iyi yakalar. "
            "KNN ise şehir gibi etkisiz sütunları da uzaklık hesabına kattığı "
            "için gürültüden daha çok etkilenmiş olabilir."
        ),
        "KNN": (
            "Benzer müşteriler benzer davranıyor ve ölçekleme sayesinde "
            "uzaklık hesabı dengeli çalışıyor olabilir."
        ),
        "Decision Tree": (
            "Eşik temelli kurallar (ör. çok destek talebi ve kısa abonelik) "
            "bu veriyi iyi ayırmış olabilir."
        ),
    }
    ikinci = sonuclar.index[1]
    fark = sonuclar.loc[en_iyi, "f1"] - sonuclar.loc[ikinci, "f1"]
    kacirilan, yakalanan = matris[1]

    print(
        f"En iyi model: {en_iyi} "
        f"(validation F1 = {sonuclar.loc[en_iyi, 'f1']:.3f}; "
        f"ikinci sıradaki {ikinci} modelinden {fark:.3f} daha yüksek)."
    )
    print(f"Neden: {nedenler[en_iyi]}")
    print(
        f"Test: F1 = {test_metrikleri['f1']:.3f}. Ayrılan "
        f"{yakalanan + kacirilan} müşterinin {yakalanan} tanesi yakalandı, "
        f"{kacirilan} tanesi kaçırıldı."
    )
    print(
        "Sınırlılık: Veri sentetik ve küçük olduğu için sonuçlar gerçek "
        "müşterilere doğrudan genellenemez."
    )


def main():
    baslik("1) VERİ İNCELEME VE EKSİK DEĞER KONTROLÜ")
    df = veri_yukle()
    veri_incele(df)

    baslik("2) ÖZNİTELİK ÜRETME")
    df = oznitelik_uret(df)
    for sutun in ["destek_talebi_var_mi", "yeni_musteri_mi"]:
        print(f"{sutun} değerine göre ayrılma oranı:")
        print(df.groupby(sutun)[HEDEF].mean().round(3).to_string(), "\n")

    baslik("3) TRAIN / VALIDATION / TEST BÖLME (%60 / %20 / %20)")
    X, y = df.drop(columns=HEDEF), df[HEDEF]
    X_gecici, X_test, y_gecici, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RASTGELE_TOHUM
    )
    # Kalan %80'in %25'i, tüm verinin %20'sine karşılık gelir.
    X_train, X_val, y_train, y_val = train_test_split(
        X_gecici, y_gecici, test_size=0.25, stratify=y_gecici,
        random_state=RASTGELE_TOHUM,
    )
    for ad, hedef in [("Train", y_train), ("Validation", y_val), ("Test", y_test)]:
        print(f"{ad:<11}: {len(hedef)} satır, ayrılma oranı = {hedef.mean():.3f}")

    baslik("4) ÖN İŞLEME, MODEL EĞİTİMİ VE VALIDATION KARŞILAŞTIRMASI")
    modeller = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(n_neighbors=11),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=4, random_state=RASTGELE_TOHUM
        ),
    }

    egitilmis, sonuclar = {}, {}
    for ad, model in modeller.items():
        # Ön işleme pipeline içinde olduğu için medyan, ortalama gibi değerler
        # yalnızca train verisinden öğrenilir; veri sızıntısı olmaz.
        akis = Pipeline([("on_isleme", on_isleyici_olustur()), ("model", model)])
        akis.fit(X_train, y_train)
        egitilmis[ad] = akis
        sonuclar[ad] = metrikleri_hesapla(y_val, akis.predict(X_val))

    on_isleme = egitilmis["Logistic Regression"].named_steps["on_isleme"]
    islenmis = pd.DataFrame(
        on_isleme.transform(X_train),
        columns=[ad.split("__")[1] for ad in on_isleme.get_feature_names_out()],
    )
    print("Ön işleme sonrası train verisi (ilk 3 satır):")
    print(islenmis.head(3).round(2).T.to_string(header=False))
    print(f"Ön işleme sonrası eksik değer: {int(islenmis.isna().sum().sum())}")

    sonuclar = pd.DataFrame(sonuclar).T.sort_values("f1", ascending=False)
    print("\nValidation sonuçları (F1'e göre sıralı):")
    print(sonuclar.round(3).to_string())

    # F1, ayrılan müşteriyi kaçırmayı ve yanlış alarmı birlikte dikkate alır.
    en_iyi = sonuclar.index[0]
    print(f"\nSeçilen model: {en_iyi}")

    baslik("5) SEÇİLEN MODELİN TEST PERFORMANSI")
    y_tahmin = egitilmis[en_iyi].predict(X_test)
    test_metrikleri = metrikleri_hesapla(y_test, y_tahmin)
    matris = confusion_matrix(y_test, y_tahmin)

    print("Confusion matrix:")
    print(
        pd.DataFrame(
            matris,
            index=["Gerçek: Kalır", "Gerçek: Ayrılır"],
            columns=["Tahmin: Kalır", "Tahmin: Ayrılır"],
        ).to_string()
    )
    print()
    for ad, deger in test_metrikleri.items():
        print(f"{ad:<10}: {deger:.3f}")

    baslik("6) YORUM")
    yorum_yazdir(sonuclar, en_iyi, test_metrikleri, matris)


if __name__ == "__main__":
    main()
