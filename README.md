# Akıllı Ofis Enerji Planlama ve Tüketim Tahmin Sistemi

Ana teslim, ödev PDF'sinde istenen UCI çalışmasıdır: [PDF proje raporu](output/Akilli_Ofis_Enerji_Proje_Raporu.pdf). Aynı içeriğin HTML kopyası [HTML rapor](output/rapor.html) içindedir. Rapor 14 zorunlu bölümü, yeniden üretim eklerini ve sonunda en fazla bir sayfalık agent geçiş planını içerir.

## Kapsam ve sonuç

Gerçek UCI Appliances Energy Prediction verisi: 19.735 ölçüm, 136 tam gün ve geçmişler tamamlandıktan sonra 129 modelleme günü. Eğitim/doğrulama/final test 86/21/22 gündür. Kaynak bir Belçika konutudur; gerçek ofis ölçümü gibi sunulmaz. Hedef `sum(Appliances)/1000`, kWh/gündür. Aydınlatma hedefe eklenmez. Eksik/kısmi günler sıfır doldurulmaz.

Ana yöntem **Baseline (haftalık naive, lag_7)**; ek naive **önceki gün (lag_1)** olarak karşılaştırılır. Ridge ve RandomForest adayları da değerlendirilir. Baseline yöntemin referans rolünü, naive tahmin kuralını belirtir. Final test MAE 3,57 kWh, RMSE 5,42 kWh, WAPE %26,16. Bu değerler tesisin kabul edilebilir hata sınırı olarak yorumlanmaz; PDF böyle bir sayısal sınır vermemektedir.

Önceki sürümde eklenmiş ağırlıklı skor ve yüzde kazanım/tolerans kapıları kaldırıldı. Eğitim/doğrulama karşılaştırması yeniden üretildi. Seçilen baseline değişmediği için önceden hesaplanmış aynı final test sonuçları korundu; bu dönem yeni, görülmemiş bir test olarak sunulmaz. `--reuse-final-test` yalnızca yöntem ve test tarihleri değişmediğinde mevcut sonuçları korumaya izin verir. Revizyon sırasında test verisiyle yeni ayar seçilmez.

## Kurulum ve çalıştırma

ServBay Python 3.11 ile proje kökünde:

```sh
/Applications/ServBay/package/bin/python-3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/analysis.py
.venv/bin/python -m pytest -q tests/test_analysis.py
```

Başka ortamda ilk satır için `python3.11 -m venv .venv` kullanılabilir. Rapor fontları matplotlib paketinden gelir. Ham veri teslim edildiğinden analiz çevrimdışı çalışır; ilk paket kurulumu internet gerektirir. Veri silinirse `.venv/bin/python src/download.py` resmi UCI arşivini indirir. Tam sürümler requirements.txt ve output/manifest.json içindedir.

Yalnızca raporu yeniden dizmek için:

```sh
MPLCONFIGDIR=tmp/matplotlib .venv/bin/python -c "from pathlib import Path; import sys; sys.path.insert(0,'src'); from report import build_report; build_report(Path.cwd())"
```

Tarihsel bir günlük tahmin örneği:

```sh
.venv/bin/python src/predict.py --csv data/raw/energydata_complete.csv --date 2016-05-27
```

Yalnızca 26 Mayıs kapanışına kadarki ölçümler kullanılır; dosyadaki 27 Mayıs kısmi verisi dışarıda kalır. Beklenen nokta tahmini 9,32 kWh'dir. Bu güncel canlı tahmin değildir. Kodun ayrıca döndürdüğü doğrulama artıklarına dayalı istatistiksel bant isteğe bağlı teknik çıktıdır; ödevin kabul kriteri veya garanti edilen hata limiti değildir ve ana raporda kullanılmaz.

## PDF gereksinimlerinin uygulanması

- Kaynak, DOI, lisans, indirme tarihi, ham kolon sözlüğü ve paket sürümleri raporlanır.
- Eksik değerler, tekrar/zaman ızgarası, günlük ölçüm kapsamı, enerji/nem fiziksel kontrolleri ve gerçek sıcaklık aralıkları incelenir. Kaynakta belirtilmeyen sensör çalışma aralığı varsayılmaz.
- Altı açıklamalı EDA görseli, actual-versus-predicted, zaman içinde hata, hata dağılımı ve özellik etkisi grafiği üretilir.
- Takvim, lag_1/lag_7, geçmiş rolling özetler, gecikmeli hava/aydınlatma ve ölçülmüş iç-dış sıcaklık farkı kullanılır. Varsayımsal ısıtma set sıcaklığı kullanılmaz; rv1/rv2 rastgele değişkenleri dışlanır.
- Kronolojik ayırma korunur; imputation ve scaling Pipeline içinde eğitimde öğrenilir. Hiperparametre araması yalnızca doğrulama sonuçlarıyla yapılır.
- Model seçimi MAE, RMSE, yüksek gün MAE/bias, baseline faydası ve açıklanabilirliği birlikte değerlendirir. Bu ölçülerde başka bir aday tarafından bütünüyle geçilen modeller elenir; kalanlar arasında daha basit yöntem tercih edilir. Sayısal ağırlık veya zorunlu kazanım yüzdesi yoktur.
- Yüksek/düşük tüketim, grup hata analizi için yalnızca eğitim çeyrekleriyle tanımlanır; bina kapasitesi veya işletme sınırı sayılmaz.
- Final MAE/RMSE/WAPE, baseline iyileşmesi, işaretli hata, en kötü beş hata, yüksek/düşük gruplar ve dört vaka sunulur. Özellik etkileri nedensellik olarak yorumlanmaz.
- PDF'nin istediği operasyonel öneriler ve yeniden değerlendirme sıklığı öneri olarak yazılır; kurumun uyguladığı gerçek kurallar gibi sunulmaz. Otomatik ekipman veya mali işlem yoktur.

## Dosyalar

`src/analysis.py` analiz/model akışı; `src/report.py` rapor; `src/predict.py` kalite kontrollü tahmin; `src/download.py` veri indirme. `tests/test_analysis.py` dönüşüm, kapsam, sızıntı, zaman hizası, Pipeline ve yayın kontrolleri. `data/raw/` kaynak CSV ve indirme metadata kaydı; indirme betiği gerektiğinde orijinal arşivi de oluşturur. `output/tables/` günlük tablo, özellik/ham veri sözlükleri, aralıklar, deneyler, test tahminleri/metrikleri, segmentler ve vakalar. `output/figures/` grafikler. `output/model.joblib` güvenilir yerel model; `output/selection_lock.json` seçim ve tarih kaydı.

Bu repo ödevin zorunlu UCI çalışmasını içerir. Gerçek ofis verisi gibi sunulmayan kaynak tanımı ve bütün değerlendirme sınırlılıkları raporda açıklanır.

## Kaynak ve lisans

Candanedo, L. (2017). Appliances Energy Prediction [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G). [Resmi kaynak](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction). Veri lisansı CC BY 4.0; kaynak atfı korunmuştur. İndirme: 7 Aralık 2026 (Europe/Istanbul). Ham veri değiştirilmeden saklanmış; günlük tablolar ve özellikler bu projede türetilmiştir.
