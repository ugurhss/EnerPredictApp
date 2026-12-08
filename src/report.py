"""Turkish, single-project PDF report generated entirely from saved experiment outputs."""
from pathlib import Path
import json, html
import numpy as np
import pandas as pd
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_LEFT


def build_report(root):
    out=root/'output'; tab=out/'tables'; fig=out/'figures'
    load=lambda f:json.loads((out/f).read_text())
    q=load('quality.json'); lock=load('selection_lock.json'); manifest=load('manifest.json'); forecast=load('historical_forecast.json')
    read=lambda f:pd.read_csv(tab/(f+'.csv'),index_col=0)
    daily=read('daily'); exp=read('experiments'); final=read('test_metrics'); pred=read('test_predictions'); cases=read('cases'); ranges=read('ranges'); importance=read('importance')
    selected=lock['selected']; baseline=lock['best_baseline']; m=final.set_index('name').loc[selected]; bm=final.set_index('name').loc[baseline]
    import matplotlib
    fontdir=Path(matplotlib.get_data_path())/'fonts/ttf'
    pdfmetrics.registerFont(TTFont('Arial',str(fontdir/'DejaVuSans.ttf')))
    pdfmetrics.registerFont(TTFont('ArialBold',str(fontdir/'DejaVuSans-Bold.ttf')))
    pdfmetrics.registerFontFamily('Arial',normal='Arial',bold='ArialBold',italic='Arial',boldItalic='ArialBold')
    styles=getSampleStyleSheet()
    for style in styles.byName.values(): style.fontName='Arial'
    styles['BodyText'].fontSize=9; styles['BodyText'].leading=14; styles['BodyText'].spaceAfter=8
    styles['Heading1'].fontSize=17; styles['Heading1'].leading=22; styles['Heading1'].textColor=colors.HexColor('#176b72'); styles['Heading1'].spaceAfter=14
    styles['Heading2'].fontSize=11; styles['Heading2'].leading=15
    styles.add(ParagraphStyle(name='CellTR',fontName='Arial',fontSize=7,leading=10))
    styles.add(ParagraphStyle(name='CaptionTR',fontName='Arial',fontSize=8,leading=12,textColor=colors.HexColor('#334155'),spaceAfter=12))
    story=[]; htmlparts=['<!doctype html><html lang="tr"><meta charset="utf-8"><title>Akıllı Ofis Enerji Raporu</title><style>body{font:16px/1.6 Arial;max-width:1040px;margin:40px auto;padding:0 24px;color:#172b34}h1,h2{color:#176b72}table{border-collapse:collapse;width:100%;font-size:12px;margin:20px 0}td,th{border-bottom:1px solid #ddd;padding:8px;text-align:left}img{width:100%}section{margin:48px 0}p{max-width:950px}@media print{section{break-before:page}}</style>']
    display_names={'Naive_lag7':'Baseline (haftalık naive, lag_7)','Naive_lag1':'Ek naive (önceki gün, lag_1)'}
    selected_label=display_names.get(selected,selected)
    baseline_label=display_names.get(baseline,baseline)
    esc=lambda t:html.escape(str(t))
    def p(text,style='BodyText'):
        story.append(Paragraph(text,styles[style])); htmlparts.append(f'<p>{text}</p>')
    def heading(text,new=True):
        if new and story: story.append(PageBreak())
        story.append(Paragraph(text,styles['Heading1'])); htmlparts.append(f'<section><h1>{text}</h1>')
    def table(headers,rows,widths=None):
        def fmt(v):
            if isinstance(v,(float,np.floating)): return '—' if np.isnan(v) else f'{v:.3f}'
            return display_names.get(str(v),str(v))
        data=[[Paragraph(esc(v),styles['CellTR']) for v in headers]]+[[Paragraph(esc(fmt(v)),styles['CellTR']) for v in row] for row in rows]
        t=Table(data,colWidths=widths or [495/len(headers)]*len(headers),repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e6f0f0')),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#176b72')),('LINEBELOW',(0,1),(-1,-1),.25,colors.HexColor('#dbe2e8'))]))
        story.append(t); story.append(Spacer(1,10))
        htmlparts.append('<table><tr>'+''.join(f'<th>{esc(v)}</th>' for v in headers)+'</tr>'+''.join('<tr>'+''.join(f'<td>{esc(fmt(v))}</td>' for v in row)+'</tr>' for row in rows)+'</table>')
    def chart(name,caption):
        story.append(KeepTogether([Image(str(fig/(name+'.png')),width=495,height=209),Paragraph(caption,styles['CaptionTR'])])); htmlparts.append(f'<img src="figures/{name}.png" alt="{esc(caption)}"><p>{caption}</p>')
    heading('1. Yönetici özeti',False)
    p('<b>Akıllı Ofis Enerji Planlama ve Tüketim Tahmin Sistemi</b><br/>Yeniden üretilebilir analiz ve operasyon raporu | 8 Aralık 2026')
    p(f"UCI Appliances Energy Prediction ölçümlerinden {q['valid_daily_records']} tam gün elde edildi; geçmiş gerektiren özelliklerden sonra {q['feature_ready_records']} gün modellemeye girdi. Hedef, yalnızca Appliances cihaz enerjisinin günlük kWh toplamıdır; toplam bina elektriği veya aydınlatma dahil enerji değildir.")
    p(f"Ana yöntem (doğrulama seçimi): <b>{selected_label}</b>. Final test MAE {m.MAE_kwh:.2f} kWh, RMSE {m.RMSE_kwh:.2f} kWh, WAPE %{m.WAPE_pct:.1f}; seçilen baseline'a göre MAE değişimi %{m.MAE_improvement_pct:.1f}, RMSE iyileşmesi %{m.RMSE_improvement_pct:.1f}. Negatif iyileşme, baseline'dan kötü sonuç demektir.")
    p(f"Ortalama işaretli hata {m.bias_kwh:.2f} kWh (tahmin - gerçek). Eğitim üst çeyreğine göre yüksek günlerde hata yönü {m.high_bias_kwh:.2f} kWh. Bu nedenle yalnızca tek nokta tahminiyle kapasite veya bütçe kararı verilmemelidir.")
    p('Veri bir Belçika konutuna aittir. Ofise aktarılabilirlik, yaz/kış genellemesi ve ekipman kapasitesi bu veriyle doğrulanamaz. Sistem karar desteğidir; otomatik ekipman veya mali karar üretmez. Gerçek ofis için gölge pilot ve insan değerlendirmesi gerekir.')
    p('<b>Yöntem notu:</b> Raporda ana referans ve seçilen yöntem Baseline olarak adlandırılır. Bu baseline, geçen haftanın aynı gününün tüketimini kullanan haftalık naive yöntemdir (lag_7). Ek karşılaştırma olarak önceki günün tüketimini kullanan naive yöntem (lag_1) ayrıca değerlendirilmiştir. Baseline karşılaştırmadaki rolü, naive ise kullanılan tahmin kuralını belirtir; bunlar birbirinden bağımsız iki model ailesi değildir.')
    heading('2. İş problemi, kullanıcı ve karar bağlamı')
    p('Kullanıcı tesis yöneticisi ve enerji operasyon ekibidir. Amaç ertesi gün beklenen cihaz tüketimini ve belirsizliğini görmek, yüksek tüketim olasılığında sayaç, ekipman takvimi ve planlı faaliyetleri insan tarafından incelemektir. Çalışan sayısı, doluluk, gelir veya çalışma süresi veri setinde yoktur; böyle ölçümler üretilmemiştir.')
    p('Tahmin protokolü: gün t başlamadan önce t-1 gününün tamamlanmış verileri ve t gününün takvimi bilinir. Gelecek günün gerçek havası ve aydınlatması bilinmez. Bu yüzden bu değişkenler yalnızca t-1 özetlerinden alınır. Test, her gün bir önceki günün gerçek ölçümlerinin gelmiş olduğu bir günlük ilerleyen tahmin senaryosudur; 22 günlük sabit başlangıçlı çok adımlı tahmin değildir.')
    p('Ofiste gün kapanışı ile tahmin teslimi arasında veri gecikmesi varsa son tam günün ulaşması beklenir; veri yoksa tahmin yayımlanmaz. Hava tahmini entegrasyonu ayrı bir gelecek geliştirmedir; bu deneyde hava tahmini arşivi yoktur.')
    heading('3. Veri kaynağı, lisans, zaman aralığı ve veri sözleşmesi')
    p(f"Kaynak: <link href='{manifest['source_page']}' color='blue'>UCI Appliances Energy Prediction</link>. DOI: {manifest['doi']}. Lisans: CC BY 4.0; atıf ve değişikliklerin belirtilmesi gerekir. Atıf: {esc(manifest['citation'])}")
    p(f"İndirme: {manifest['download_date']} (Europe/Istanbul). Dosya: {manifest['filename']}. Ham veri teslimde data/raw altında korunur. SHA-256: {manifest['sha256'][:32]}<br/>{manifest['sha256'][32:]}")
    p(f"{q['raw_rows']} satır, zaman dahil {q['columns']} kolon. Kaynak zaman aralığı: {q['start']} - {q['end']}. Kaynak Belçika/Chievres hava istasyonu ile eşlenmiş konut sensörleridir; zaman damgasının zaman dilimi belirtilmediğinden yerel kaynak saatleri korunmuştur. DST gününde keyfi saat düzeltmesi uygulanmamıştır; kaynak 10 dakikalık düzenli zaman ızgarası esas alınır.")
    table(['Alan grubu / gerçek adlar','Anlam / birim','Sözleşme'],[
        ['date','Kaynak tarih-saat','Tekil, artan; 10 dk ızgarası'],['Appliances / lights','Cihaz / aydınlatma enerjisi, Wh/10 dk','Negatif olmamalı; kWh için toplam / 1000'],['T1,T2,T3,T4,T5,T7,T8,T9','İç sıcaklıklar, °C','T6 dış sensördür; iç ortalamaya katılmaz'],['T6 / T_out','Kuzey dış sensör / hava istasyonu, °C','Farklı kaynaklar; eşdeğer sayılmaz'],['RH_1 ... RH_9 / RH_out','Bağıl nem, %','0-100 fiziksel aralık'],['Press_mm_hg','Basınç, mmHg','Günlük ortalama'],['Windspeed / Visibility / Tdewpoint','m/s / km / °C','Günlük ortalama'],['rv1 / rv2','Rastgele kontrol değişkenleri, birimsiz','Tahmin özelliklerinden çıkarıldı']])
    p('Bütün kolonların gerçek veri tipleri, eksik sayıları ve ölçülen aralıkları aşağıdaki kalite ekinde ayrıca verilmiştir. UCI hedefi Wh olarak tanımlar; bu nedenle enerjiye tekrar 1/6 saat çarpanı uygulanmaz.')
    heading('4. Veri kalite raporu')
    table(['Kontrol','Sonuç'],[[k,q[k]] for k in ['duplicate_timestamps','missing_cells','missing_timestamps','negative_energy','zero_appliances','humidity_outside_0_100','temperature_below_absolute_zero','valid_daily_records','feature_ready_records']],[270,225])
    p('Fiziksel tarama eşikleri: enerji <0 Wh, bağıl nem [0,100] dışında, sıcaklık mutlak sıfırın (-273.15 °C) altında. Sıcaklık sensörünün üretici çalışma sınırları kaynakta verilmemiştir; keyfi bir normal çalışma aralığı kabul edilmemiştir; cihaz kapasitesi bilinmediği için yüksek enerjinin fiziksel imkânsız olduğunu kanıtlamaz. IQR aykırıları otomatik silinmedi; gerçek yüksek yük günlerini silebileceği için korundu.')
    partial=daily[daily.coverage.lt(1)]
    table(['Dışlanan gün','Ölçüm','Beklenen','Kapsama','Gözlenen kWh'],[[idx,row.measurement_count,144,f'%{100*row.coverage:.2f}',row.observed_energy_kwh] for idx,row in partial.iterrows()])
    p(f"Eksik değerlerin kolon ve zaman dağılımı output/tables/missing_by_day.csv ve raw_dictionary.csv dosyalarında saklandı. Ham eksik hücre {q['missing_cells']}; başlangıç/bitiş kısmi günleri hücre eksikliği değil zaman kapsama eksikliğidir. Beklenen kaynak ızgarasında eksik zaman damgası: {q['missing_timestamps']}.")
    p(f"Tam olmayan günleri de tam gün saysaydık ortalama {q['naive_all_day_mean_kwh']:.3f} kWh olacaktı; tam gün filtresiyle {q['complete_day_mean_kwh']:.3f} kWh. Gün dışlama etkisi bu farktır; eksikleri sıfır doldurmadık veya kısmi toplamları orantılayarak tahmin etmedik.")
    p(f"Tam gün hedefinin min/Q1/medyan/Q3/maks değerleri: {', '.join(f'{float(v):.2f}' for v in q['daily_quantiles'].values())} kWh. 1.5 IQR kuralına göre aykırı günler: {', '.join(q['iqr_outlier_days']) or 'yok'}. Mevsim, bina kapasitesi ve sensör kalibrasyonu olmadan bunlar arıza diye etiketlenemez.")
    heading('5. Günlük toplulaştırma ve birim dönüşümü')
    p('daily_energy_kwh(t) = Σ Appliances(t,i) / 1000. Örneğin 144 ölçümün her biri 100 Wh ise günlük tüketim 14.4 kWh olur. Bu, ortalama güç hesabı değildir. Aydınlatma ayrıca lights_kwh = Σ lights / 1000 olarak hesaplanır; hedefe eklenmez.')
    p('Beklenen ölçüm = 24 × 6 = 144; coverage = tekil 10 dakikalık kayıt sayısı / 144. Hedef sadece kapsam %100 ve Appliances dolu kayıt sayısı 144 ise geçerlidir. Zaman damgası tekrarı veya ızgara dışı kayıtta akış hata vererek durur. İç boşluklar olursa takvim reindex işlemi günleri korur; lag_7 yedi satır değil yedi takvim günü anlamını taşır.')
    p(f"Tam günler: {daily.daily_energy_kwh.dropna().index.min()} - {daily.daily_energy_kwh.dropna().index.max()}; {q['valid_daily_records']} kayıt. İlk yedi günlük geçmiş oluşmadığı için modelleme örnekleri {q['feature_ready_records']} güne iner. Şüpheli ama fiziksel taramayı geçen yüksek günler korunmuştur.")
    heading('6. Keşifsel analiz ve iş bulguları')
    months=q['monthly_mean_kwh']; maxmonth=max(months,key=months.get)
    chart('01_time',f"Bulgu: tam gün aylık ortalamaları {', '.join(f'{k}. ay: {v:.2f}' for k,v in months.items())} kWh; en yüksek ortalama {maxmonth}. ayda. Operasyon: dönemsel yük değişimleri izlenmeli; bu kısa seri yıllık mevsimsellik kanıtı değildir. EDA tam veri üzerinde betimseldir; model/eşik seçiminde test EDA bulguları kullanılmamıştır.")
    chart('02_distribution',f"Bulgu: medyan {q['daily_quantiles']['0.5']:.2f}, maksimum {q['daily_quantiles']['1.0']:.2f} kWh. Operasyon: ortalama tüketim yüksek günlerin riskini tek başına temsil etmez; üst çeyrek günler ayrıca incelenmelidir.")
    chart('03_weather',f"Bulgu: yalnızca eğitimde önceki gün dış sıcaklığı ile hedef korelasyonu {q['weather_train_correlation']:.3f}. Operasyon: hava ilişkisi tek başına tahmin faydası veya nedensellik değildir; doğrulama ablation karşılaştırmasıyla birlikte okunmalıdır.")
    chart('04_weekday',f"Bulgu: hafta içi ortalama {q['weekend_means'].get('false',q['weekend_means'].get('False',0)):.2f}, hafta sonu {q['weekend_means'].get('true',q['weekend_means'].get('True',0)):.2f} kWh. Operasyon: konut takvimi gerçek ofis çalışma düzeni yerine kullanılamaz; her gün grubunun sınırlı örnek sayısı vardır.")
    chart('05_coverage','Bulgu: başlangıç ve bitiş günleri tam kapsama sahip değildir; grafikte düşüşler görülür. Operasyon: bu günler hedef eğitimine alınmaz; eksik sayaç akışı az tüketim diye yorumlanmaz.')
    chart('06_lag',f"Bulgu: eğitimde lag_1 ile hedef Pearson korelasyonu {q['lag1_train_correlation']:.3f}. Operasyon: son gün tüketimi kolay erişilebilir bir sinyaldir; naive modele göre doğrulanmış kazanım olmadan karmaşıklık eklenmemelidir.")
    heading('7. Özellik mühendisliği')
    p('Her satır t gününü tahmin eder. Takvim t için önceden bilinir; diğer bütün özellikler en geç t-1 gününün kapanışında ölçülür. shift(-1) yoktur. Takvim tam günlük takvime oturtulmuştur. RH/T özetlerinin eksikleri eğitim median imputer ile doldurulur; hedef ve zorunlu enerji geçmişi doldurulmaz.')
    feature_rows=[['day_of_week','date(t)','Pzt=0 ... Paz=6','birimsiz','t öncesi'],['weekend','date(t)','day_of_week >=5','0/1','t öncesi'],['month','date(t)','ay numarası','1-12','t öncesi'],['holiday_be','date(t), holidays.BE','Belçika ulusal resmi tatili','0/1','t öncesi'],['lag_1 / lag_7','daily_energy_kwh','y(t-1) / y(t-7)','kWh','t-1 kapanışı'],['rolling_3_mean','daily_energy_kwh','mean(y(t-3:t-1))','kWh','t-1 kapanışı'],['rolling_7_mean/std/max','daily_energy_kwh','mean / örnek std(ddof=1) / max(y(t-7:t-1))','kWh','t-1 kapanışı']]
    for prefix,src in [('out_temp','T_out'),('indoor_temp','T1,T2,T3,T4,T5,T7,T8,T9')]:
        for stat in ['mean','min','max','range']:
            formula={'mean':'t-1 tüm sensör/ölçüm ortalaması','min':'t-1 tüm sensör/ölçüm minimumu','max':'t-1 tüm sensör/ölçüm maksimumu','range':'t-1 maksimum - minimum'}[stat]
            feature_rows.append([prefix+'_'+stat+'_lag1',src,formula,'°C','t-1 kapanışı'])
    for src in ['RH_out','RH_1']:
        for stat in ['mean','std']: feature_rows.append([src+'_'+stat+'_lag1',src,'t-1 '+('ortalama' if stat=='mean' else 'örnek std(ddof=1)'),'% puan','t-1 kapanışı'])
    for src,unit in [('Press_mm_hg','mmHg'),('Windspeed','m/s'),('Visibility','km'),('Tdewpoint','°C')]: feature_rows.append([src+'_mean_lag1',src,'t-1 günlük ortalama',unit,'t-1 kapanışı'])
    feature_rows += [['temp_gap_lag1','iç sensörler,T_out','t-1 iç ortalama - dış ortalama','°C','t-1 kapanışı'],['lights_kwh_lag1','lights','t-1 sum(lights)/1000','kWh','t-1 kapanışı']]
    table(['Özellik','Kaynak','Formül','Birim','Mevcut olma'],feature_rows,[125,80,150,45,95])
    pd.DataFrame(feature_rows,columns=['feature','source','formula','unit','availability']).to_csv(tab/'feature_dictionary.csv',index=False)
    p('İç-dış sıcaklık farkı ölçülmüş sıcaklıklardan hesaplanır ve ısı alışverişiyle ilişkili fiziksel bir vekildir; bina için varsayımsal bir ısıtma set sıcaklığı eklenmemiştir. Gerçek ısıtma/klima enerji ölçümü değildir; hedefteki cihaz enerjisiyle ilişki garanti edilmez. Tatil Belçika takviminden gelir; okul tatili veya Türkiye resmi tatili eklenmemiştir. rv1/rv2 rastgele kontrolleri dışarıda tutuldu.')
    p('Sızıntı doğrulaması: testler hedef gün t ve sonrasındaki tüm ham değerleri değiştirerek t özelliklerinin değişmediğini, lag_7 takvim hizasını, rolling istatistiklerin yalnızca geçmişe baktığını, Wh-kWh dönüşümünü ve ön işlemenin eğitim medyanıyla fit edildiğini sınar.')
    heading('8. Zaman bazlı doğrulama tasarımı')
    table(['Bölüm','Gün','Başlangıç','Bitiş','Pay'],[[label,len(lock[key]),lock[key][0][:10],lock[key][-1][:10],f'%{100*len(lock[key])/q["feature_ready_records"]:.1f}'] for key,label in [('train','Eğitim'),('validation','Doğrulama'),('test','Final test')]])
    p('Ayırma kuralı: ilk floor(%67) eğitim, sonraki floor(%16.5) doğrulama, kalan final test. Rastgele bölme yoktur. Medyan imputation ve Ridge StandardScaler Pipeline içinde yalnızca eğitimde fit edilir. Ağaçlar ölçeklenmez. Model ve hiperparametre seçimi doğrulamada tamamlanır; ardından seçili model ailesi eğitim+doğrulamada yeniden fit edilir. Final test model seçimine geri beslenmez.')
    p('PDF model seçiminde RMSE ile birlikte MAE, baseline faydası, yüksek tüketimli gün hatası, açıklanabilirlik ve kullanılabilirliğin değerlendirilmesini ister. Bu nedenle doğrulama MAE, RMSE, yüksek gün MAE ve mutlak yüksek gün bias ölçülerinde birlikte karşılaştırma yapıldı. Başka bir aday tarafından bu ölçülerin tamamında geçilen modeller elenir; geriye kalanlar içinde açıklaması ve işletimi daha basit yöntem tercih edilir. Ağırlıklı başarı skoru, zorunlu yüzde kazanım veya tolerans yüzdesi tanımlanmadı. Bu veri üzerinde seçilen baseline doğrulama ölçülerinde üstün olduğu için seçim nettir.')
    p(f"Yüksek/düşük gün analizi için yalnızca eğitim dağılımının üst/alt çeyrekleri kullanıldı: düşük ≤ {lock['low_threshold_train_q25']:.2f} kWh, yüksek ≥ {lock['high_threshold_train_q75']:.2f} kWh. Bunlar tesis kapasitesi veya işletme limitleri değildir; PDF'nin istediği grup hata analizini gerçekleştirmek için veri üzerinden tanımlanan betimsel gruplardır.")
    p('Revizyon notu: önceki sürümdeki ek sayısal seçim koşulları kaldırıldı ve eğitim/doğrulama karşılaştırması yenilendi. Seçilen yöntem ve final test tarihleri değişmedi. Daha önce hesaplanan aynı baseline final test sonuçları korundu; test tekrar model seçimi için kullanılmadı. Önceden görülmüş bu dönem yeni veya bağımsız bir test olarak sunulmamaktadır.')
    heading('9. Baseline ve model karşılaştırması')
    p('Baseline: geçen haftanın aynı günü (haftalık naive, lag_7). Ek naive karşılaştırması: son bilinen gün (lag_1). Ridge: alpha={1,10,100}; aşırı katsayıları sınırlama şiddeti incelenir. Her alpha aynı üç özellik grubunda çalıştırılır: history=takvim+enerji geçmişi; history_weather=bunlara gecikmeli hava/iç ortam; full=bunlara gecikmeli aydınlatma. Random Forest: 300 ağaç, max_features=0.8, leaf={3,7}, depth={3,sınırsız}, seed=42, n_jobs=1. Küçük örneklemde derinlik/yaprak düzenlemesi test edilir; geniş kütüphane taraması yapılmaz.')
    table(['Deney','Set','Süre(s)','MAE','RMSE','Yüksek MAE','Yüksek bias'],[[row['name'],row.feature_set,row.train_seconds,row.MAE_kwh,row.RMSE_kwh,row.high_MAE_kwh,row.high_bias_kwh] for _,row in exp.iterrows()],[145,85,40,50,55,60,60])
    p(f"Seçilen ana yöntem: {selected_label}; referans: {baseline_label}. Tüm parametreler ve WAPE/bias alanları experiments.csv içinde kayıtlıdır. Süreler fit+tahmin duvar saatidir; bilgisayar yüküne bağlıdır.")
    ridge=exp[exp.family.eq('Ridge')]; ab=ridge.groupby('feature_set').apply(lambda g:g.sort_values('MAE_kwh').iloc[0],include_groups=False)
    table(['Ridge ablation','Doğrulama MAE','RMSE','Yüksek gün MAE'],[[idx,row.MAE_kwh,row.RMSE_kwh,row.high_MAE_kwh] for idx,row in ab.iterrows()])
    h=ab.loc['history']; w=ab.loc['history_weather']; f=ab.loc['full']
    p(f"Hava eklenmesiyle MAE değişimi: {w.MAE_kwh-h.MAE_kwh:+.3f} kWh; aydınlatma eklenmesiyle: {f.MAE_kwh-w.MAE_kwh:+.3f} kWh. Negatif değişim faydadır. Bu sınırlı doğrulama kesitindeki tahmin katkısıdır; farklı dönemlerde aynı etki garanti değildir. Son günün sinyal gücü korelasyon ve her iki naive sonucu birlikte okunarak değerlendirilir.")
    heading('10. Final test sonuçları')
    table(['Model','MAE kWh','RMSE kWh','WAPE %','Bias kWh','MAE kazanım %','RMSE kazanım %'],[[r['name'],r.MAE_kwh,r.RMSE_kwh,r.WAPE_pct,r.bias_kwh,r.MAE_improvement_pct,r.RMSE_improvement_pct] for _,r in final.iterrows()],[150,55,55,50,55,65,65])
    p('Final testte doğrulama sonucunda seçilen yöntem ve referans baseline raporlanır; burada ikisi aynı yöntemdir. Final sonuç hangi modelin raporlanacağını değiştirmez. MAE = mean(|tahmin-gerçek|), RMSE = sqrt(mean(hata²)), WAPE = 100 × Σ|hata| / Σ|gerçek|. WAPE tekil sıfıra bölünmeden kaçınır; toplam enerji sıfırsa raporlanmamalıdır. İyileşme = 100 × (1 - model metriği / baseline metriği).')
    chart('07_predictions',f"Bulgu: seçili yöntemin final test MAE'si {m.MAE_kwh:.2f} kWh. Operasyon: bu ortalama mutlak günlük sapmadır; her gün için garanti edilen hata sınırı değildir.")
    chart('10_actual_predicted','Bulgu: diyagonalin altındaki noktalar eksik, üstündekiler fazla tahmindir. Operasyon: özellikle yüksek gerçek tüketimde diyagonal altına düşen günler hazırlık eksikliği riski taşır.')
    heading('11. Hata analizi ve vaka incelemeleri')
    chart('08_errors',f"Bulgu: ortalama hata {m.bias_kwh:.2f} kWh. Negatif hata eksik tüketim tahminidir. Operasyon: art arda negatif hatalar veya yüksek günlük fark insan incelemesini tetiklemelidir; bu kısa dönem kalıcı trend kanıtı değildir.")
    chart('09_error_hist',f"Bulgu: WAPE %{m.WAPE_pct:.1f}; büyük kuyruk hataları RMSE'yi MAE'den farklı etkiler. Operasyon: ortalama hata tek başına kötü gün riskini gizleyebilir.")
    seg=read('segments'); table(['Grup','Gün','MAE kWh','RMSE kWh','Bias kWh'],[[r.segment,r.days,r.MAE_kwh,r.RMSE_kwh,r.bias_kwh] for _,r in seg.iterrows()])
    p(f"Yüksek gün ortalama hatası {m.high_bias_kwh:.2f} kWh: {'eksik tahmin eğilimi gözleniyor' if m.high_bias_kwh<0 else 'fazla tahmin eğilimi gözleniyor'}. Gruplar eğitim çeyrekleriyle tanımlandığından test dağılımına göre yeniden eşik ayarlanmamıştır. Az gün sayısı nedeniyle genellenebilir sistematik hata veya istatistiksel anlamlılık iddiası yapılmaz.")
    worst=pred.nlargest(5,'absolute_error_kwh')
    table(['Tarih','Gerçek','Tahmin','Hata','Mutlak hata'],[[idx[:10],r.actual_kwh,r.prediction_kwh,r.error_kwh,r.absolute_error_kwh] for idx,r in worst.iterrows()])
    for _,r in cases.iterrows():
        p(f"<b>{esc(r['case'])}: {r.date}</b>. Gerçek {r.actual_kwh:.2f}, tahmin {r.prediction_kwh:.2f}, hata {r.error_kwh:+.2f} kWh. Önceki gün enerji {r.lag_1:.2f}; geçen hafta aynı gün {r.lag_7:.2f}; önceki gün dış sıcaklık {r.out_temp_mean_lag1:.2f} °C, aydınlatma {r.lights_kwh_lag1:.2f} kWh, hafta sonu={int(r.weekend)}. {'Gerçekleşen tüketim tahmini aştı; beklenmeyen faaliyet ve cihaz çalışma planı insan tarafından incelenmeli.' if r.error_kwh<0 else 'Tahmin gerçekleşenin üzerinde; tüketim düşüşünün sayaç eksikliği veya faaliyet değişiminden gelip gelmediği kontrol edilmeli.'} Bu bilgiler bağlam sunar; tekil hatanın nedenini kanıtlamaz.")
    p('Aynı gün birden fazla uç durumun karşılığı olabilir; dört vaka tanımı ayrı ayrı raporlandı. Geçmiş ölçümler tüketim rejimini tam temsil etmeyebilir; doluluk ve cihaz çizelgesi olmadığı için hata nedeninin açıklanması sınırlıdır.')
    heading('12. Özellik etkisi ve model yorumu')
    if selected.startswith('Naive'):
        p(f'Seçilen Baseline (haftalık naive) yöntemi, kod kimliği {selected}; tahmin {selected.split("_")[-1]} değerine bire bir eşittir. Küresel etki: bu özellik +1 kWh değiştiğinde tahmin de +1 kWh değişir; diğer değişkenlerin doğrudan etkisi sıfırdır. Bu deterministik model yapısıdır, nedensel etki değildir. Aday ML modellerinin daha karmaşık olması kullanımı gerekçelendirmemiştir.')
        chart('11_importance','Seçilen baseline için doğrulama lag_7 değerleri 20 kez karıştırıldı. Grafikteki MAE artışı gerçek doğrulama farkıdır; pozitif değer zaman eşleşmesinin faydasına işaret eder. Yalnızca 21 doğrulama günü üzerinden hesaplanmıştır.')
        coef=pd.read_csv(tab/'candidate_ridge_coefficients.csv'); coef=coef.reindex(coef.standardized_coefficient_kwh.abs().sort_values(ascending=False).index)
        p('Ek yorum: doğrulamadaki en iyi Ridge adayının ilk eğitim fitinde standartlaştırılmış katsayıları aşağıdadır. Bir eğitim standart sapması artışına karşı tahmin değişimini (kWh) gösterir; bu aday seçili baseline yerine geçmez. Pozitif katsayı diğer özellikler sabitken yüksek tahminle ilişkilidir. Korelasyonlu değişkenler nedeniyle kararlılık sınırlıdır.')
        table(['Ridge aday özelliği','Standartlaştırılmış katsayı kWh'],coef.head(10).values.tolist())
    else:
        chart('11_importance','Bulgu: doğrulama özellik karıştırması sonrası MAE artışı önem ölçüsüdür; negatif önem modelin o değişkenden istikrarlı fayda sağlamadığını gösterebilir. Operasyon: veri bakımında güçlü sinyallerin sensör kalitesine öncelik verilir. Korelasyonlu özellikler önemi paylaşır; tek başına neden-sonuç çıkarılmaz.')
        table(['Özellik','MAE artışı kWh','Tekrar std'],importance.head(12).values.tolist())
        if (tab/'ridge_coefficients.csv').exists():
            coef=pd.read_csv(tab/'ridge_coefficients.csv'); coef=coef.reindex(coef.standardized_coefficient_kwh.abs().sort_values(ascending=False).index)
            table(['Özellik','Standartlaştırılmış katsayı kWh'],coef.head(10).values.tolist())
            p('Katsayı bir eğitim standart sapması artışında diğer özellikler sabitken tahmin değişimidir; pozitif yön tahmini artırır. Korelasyonlu değişkenlerde işaretler kararsız olabilir. Bunlar seçime esas ilk eğitim modelinin katsayılarıdır; refit sonrası modelin nedensel etkisi değildir.')
    p('Özellik etkileri seçili modelin ilk eğitim fitinde doğrulama kesitinde hesaplandı; test üzerinden özellik seçimi yapılmadı. Hava, aydınlatma ve sıcaklık farkı ilişkileri bu veri/model kapsamındadır. Sonraki üretim refitinin katsayıları değişebilir.')
    heading('13. Operasyonel öneri ve sınırlılıklar')
    p('<b>Tesis yöneticisi için bir sayfalık kullanım notu</b>')
    p(f"Gün t tahmini, tamamlanmış t-1 verisiyle üretilen cihaz tüketimi beklentisidir. Örnek tarihsel tahmin {forecast['target_date']}: {forecast['forecast_kwh']:.2f} kWh. Bu, 2026 için canlı tahmin değildir; {forecast['information_cutoff']} bilgi kesimli tarihsel örnektir.")
    p(f"Beklenen hata: bu final kesitte ortalama mutlak sapma {m.MAE_kwh:.2f} kWh; ortalama yön {m.bias_kwh:+.2f} kWh. Bu değer günlük maksimum hata değildir. Kabul edilebilirlik tesisin yedek kapasitesi, hata maliyeti ve toleransına bağlıdır; bunlar verilmediğinden üretim için kabul onayı verilemez. PDF sayısal bir hata kabul sınırı vermemektedir; bu nedenle kabul edilebilir olduğuna ilişkin sayısal bir limit uydurulmamıştır.")
    p(f"Tahmin {lock['high_threshold_train_q75']:.2f} kWh eğitim üst çeyreğini geçerse planlı faaliyet, sayaç durumu, ekipman ve HVAC takvimi insan tarafından kontrol edilir. Konut eşiği gerçek ofise doğrudan taşınmaz; ofis pilotunda yeniden belirlenir.")
    p('Yayın durdurma: son tam gün kapsamı %100 değilse, enerji geçmişinin son yedi takvim günü eksikse, negatif enerji/nem sınır ihlali/ızgara dışı veya tekrar zaman varsa tahmin yayımlanmaz. Sensör birimi veya bina değişirse, zorunlu alan gelmezse ya da üretim girdisi eğitim aralığı dışına çıkarsa otomatik öneri yerine inceleme kaydı oluşturulur. Mevcut deneyde çevresel eksik değerler median ile doldurulabilir; üretimde zorunlu alan eksikliği için daha sıkı yayın kapısı önerilir.')
    p('Her gün veri kapsaması ve kalibrasyon, gerçekleşen günlük sonuçlarla MAE-WAPE-bias ve yüksek gün hata yönü izlenir. PDF yeniden değerlendirme aralığı önerisi istediği için aylık model incelemesi önerilir; bu bir ölçülmüş işletme kuralı değildir; mevsim, cihaz veya kullanım değişikliğinde hemen inceleme yapılır. Yeniden eğitim ve yayımlama insan onayıyla yapılır; otomatik ekipman veya mali işlem yürütülmez.')
    heading('14. Sonuç ve sonraki adımlar')
    p(f"Çalışma {q['valid_daily_records']} tam günle minimum veri gereğini karşılar. Modeller sızıntısız bir günlük tahmin protokolünde karşılaştırıldı; seçili {selected_label} yönteminin final hatası {m.MAE_kwh:.2f} kWh MAE ve %{m.WAPE_pct:.1f} WAPE'dir. Baseline'a göre fayda ve yüksek gün bias birlikte değerlendirilmelidir. Küçük test dönemi için güvenilir istatistiksel üstünlük iddiası yapılmaz.")
    p('Sonraki adımlar: gerçek ofis cihaz/ana sayaç verisi, ölçüm birimlerinin sayaçla doğrulanması, izinli doluluk/cihaz takvimi, yalnızca yayın zamanında mevcut hava tahmini arşivi ve daha uzun expanding-window değerlendirme. Tahmin hedefi toplam bina enerjisi isteniyorsa sayaç sözleşmesi ayrıca değiştirilmelidir. Sensör ve hedef kapsamı belirlenmeden otomatik tasarruf veya parasal kazanç hesaplanmaz.')
    heading('Ek A. Veri sözlüğü, aralıklar ve yeniden üretim')
    dictionary=read('raw_dictionary'); rows=[]
    for _,r in dictionary.iterrows():
        c=r['column']; v=ranges.loc[c] if c in ranges.index else None
        rows.append([c,r.dtype,int(r['missing']),'' if v is None else v['min'],'' if v is None else v['max']])
    table(['Kolon','Veri tipi','Eksik','Minimum','Maksimum'],rows,[120,100,55,110,110])
    p('İç sensör eşlemesi: T1 mutfak, T2 oturma, T3 çamaşır, T4 ofis odası, T5 banyo, T6 kuzey dışı, T7 ütü, T8 genç odası, T9 ebeveyn odası; RH_i aynı sensör alanının nemidir. Konut içindeki ofis odası tüm binayı ofis yapmaz.')
    p('Klasörler: data/raw/ ham UCI CSV ve arşiv; src/analysis.py veri/model akışı; src/report.py bu rapor; src/predict.py kalite kapılı tekrar tahmin; tests/ sızıntı ve dönüşüm testleri; output/tables/ günlük tablo, özellikler, deneyler ve hata kayıtları; output/figures/ görseller; output/model.joblib model paketi; output/selection_lock.json test öncesi karar kaydı.')
    p('Docker ile çalıştırma (proje kökünde): docker compose build; docker compose run --rm analysis. Testler: docker compose run --rm analysis python -m pytest -q tests/test_analysis.py. Python ve bağımlılıklar Docker imajında kurulur; yerel Python kurulumu gerekmez. output/ klasörü ana bilgisayara bağlanır ve rapor/tablolar burada saklanır. Ham CSV teslimdedir ve analiz sırasında salt okunur bağlanır. İlk imaj derlemesi internet ister; analiz hazır imajla çevrimdışı çalışır. İngilizce README bütün komutları açıklar.')
    p('Kullanılan sürümler: Python '+manifest['python']+'; '+ '; '.join(f'{k}={v}' for k,v in manifest['packages'].items())+'. requirements.txt doğrudan ve dolaylı bağımlılıkları tam sürümleriyle sabitler. Eğitim süresi makineye göre değişir; sabit seed ile sayısal sonuçlar aynı ortamda tekrar üretilebilir. İşletim sistemi ve BLAS farkları küçük sayısal fark yaratabilir.')
    p('Birleştirilmiş teslim bu PDF raporudur. HTML aynı içeriğin gezilebilir kopyası; CSV, kod ve model denetim/yeniden üretim ekleridir. Veri lisansı CC BY 4.0 olup kaynak atfı korunmuştur. Model dosyası yalnızca güvenilen yerel kaynaktan yüklenmelidir.')
    heading('Ek B. Kabul kriterleri izlenebilirliği')
    table(['Kriter','Kanıt'],[['≥90 tam gün; tarih aralığı','Bölüm 4-5, daily.csv'],['Kaynak, DOI, lisans, indirme','Bölüm 3, manifest.json'],['Eksik/tekrar/fiziksel kalite','Bölüm 4, Ek A, missing_by_day.csv'],['6 açıklamalı EDA; 3 hata grafiği','Bölüm 6,10,11; figures/'],['Özellik grupları ve formüller','Bölüm 7, feature_dictionary.csv'],['Sızıntı ve ön işleme fit sınırı','Bölüm 7-8, tests/test_analysis.py'],['Kronolojik ayırma / dondurma','Bölüm 8, selection_lock.json'],['3 yaklaşım, küçük arama, süreler','Bölüm 9, experiments.csv'],['Final metrikler, en kötü 5, segmentler','Bölüm 10-11, test_metrics/segments.csv'],['4 vaka ve küresel model etkisi','Bölüm 11-12, cases/importance.csv'],['Operasyon ve kabul sınırları','Bölüm 13; insan onaylı pilot'],['Kod, veri sözlüğü ve sürümler','Ek A, README, requirements.txt'],['Agent geçiş planı','Son sayfa']],[230,265])
    heading('Son değerlendirme: agent sistemine geçiş planı')
    p('<b>Görevler ve modelin rolü.</b> Agent günlük sayaç/sensör akışını alır, şema-birim-zaman kapsamasını doğrular, geçmiş karşılaştırması ve anomali taraması yapar, tahmin servisini çağırır ve tesis yöneticisine kanıtlı günlük rapor taslağı sunar. Model tek bir tahmin aracıdır; agentın bütün karar mantığı değildir. Agent gerçekleşen değerler gelince MAE, WAPE, bias ve yüksek yük sapmasını günceller.')
    p('<b>İnsan onayında kalanlar.</b> Ekipman açma/kapama, HVAC ayarı, enerji satın alma, mali taahhüt, arıza kapatma ve yeni modelin üretime alınması yalnızca yetkili kişi onayıyla yapılır. Agent öneri taslağını gerekçe, veri zamanı, belirsizlik ve önceki kararlarla sunar; onay verilmeden eylem aracına erişmez.')
    p('<b>Kaynak ve araçlar.</b> Gerçek ofisin izinli sayaçları, BMS sensörleri, bakım takvimi ve o anda yayımlanmış hava tahminleri kullanılır. Python veri doğrulama ve model servisi; salt okunur zaman serisi deposu, sürümlü model kayıt sistemi, raporlama ve denetim günlüğü araçları ayrılır. Doluluk ancak gerçek, izinli ve gerekli toplulaştırılmış veri varsa eklenir.')
    p('<b>İzleme ve güvenlik.</b> Günlük kapsam/tekrar/gecikme/birim kontrolleri, eğitim aralığı dışı girdiler ve dağılım kayması; gerçekleşen tüketim geldikçe performans ve baseline farkı izlenir. Model sürümü, girdi kesimi, öneri gerekçesi ve insan kararı kaydedilir. Araç yetkileri en az erişimle sınırlandırılır; serbest metindeki talimatlar ölçüm veya yetkilendirme kabul edilmez. Öneriler deterministik kapasite ve yetki kurallarından geçirilir.')
    p('<b>Öneri üretmeme.</b> Eksik son gün/yedi günlük geçmiş, bozuk veya yinelenen zaman, fiziksel sınır ihlali, güncelliğini yitirmiş kaynak, bina/cihaz rejimi değişimi, yetersiz belirsizlik kalibrasyonu veya tekrarlanan performans ihlalinde agent tahmin ve eylem önerisini durdurur. Sadece doğrulanamayan durumu ve gerekli insan incelemesini bildirir; eksik veriyi gerçek ölçüm gibi tamamlamaz.')
    p('<b>Aşamalar.</b> 1) Bu yeniden üretilebilir çevrimdışı akış ve birim testleri. 2) Gerçek ofis verisiyle salt okunur gölge pilot; maliyet temelli kabul eşikleri ve daha uzun geçmişin biriktirilmesi. 3) Sürümleme, alarm, geri alma ve onay ekranlarıyla sınırlı kullanıcı pilotu. 4) Farklı mevsimlerde doğrulama, erişim denetimi ve insan onaylı yeniden eğitimle üretim. Her aşamanın geçişi kapsama, baseline faydası, yüksek gün hatası ve kullanıcı değerlendirmesiyle onaylanır.')
    def footer(canvas,doc):
        canvas.setFont('Arial',8); canvas.setFillColor(colors.HexColor('#64748b')); canvas.drawString(50,28,'Akıllı Ofis Enerji | UCI konut verisi üzerinde analitik çalışma'); canvas.drawRightString(545,28,str(doc.page))
    path=out/'Akilli_Ofis_Enerji_Proje_Raporu.pdf'
    SimpleDocTemplate(str(path),pagesize=(595.28,841.89),rightMargin=50,leftMargin=50,topMargin=45,bottomMargin=48,title='Akıllı Ofis Enerji Planlama ve Tüketim Tahmin Sistemi',author='Enerji Analiz Projesi').build(story,onFirstPage=footer,onLaterPages=footer)
    (out/'rapor.html').write_text('\n'.join(htmlparts)+'</html>',encoding='utf-8')
    print('Report written:',path)
