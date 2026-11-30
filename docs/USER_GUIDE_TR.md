# EasyMold Kullanıcı Kılavuzu (v7.0.0)

EasyMold, 3D yazıcıda üretilecek fiziksel kalıpları (epoksi, alçı, mum vb. dökümler için) Blender 5.3+ üzerinde tasarlamak, fiziksel kalıptan çıkarma/çarpışma/sabitleme/sızdırmazlık/üretim kapısı doğrulamalarını gerçekleştirmek ve paylaşılabilir mühendislik raporu üretmek için geliştirilmiş bir eklentidir.

## Kurulum
1. Blender **5.3.0** veya üzerini açın.
2. `Edit → Preferences → Extensions / Add-ons → Install from Disk` menüsünden `easymold_v7.0.0.zip` paketini seçin.
3. Eklentiyi etkinleştirin; 3D Viewport yan panelinde (`N` tuşu) **EasyMold** sekmesi açılacaktır.

## Temel Akış
1. 3D modelinizi seçin ve **Malzeme ve Döküm Ayarları** panelinden kalıp malzemesini (PLA/PETG/ABS/ASA/Reçine) ve döküm malzemesini (Epoksi/Alçı/Mum) seçin (`ESTIMATED_DEFAULT`, düzenlenebilir).
2. **Akıllı Kalıp** veya manuel bölme araçlarıyla çok parçalı kalıbınızı oluşturun.
3. AŞAMA 2 (Kalıptan Çıkarma), AŞAMA 4 (Sabitleme), AŞAMA 5 (Montaj/Söküm Animasyonu), AŞAMA 6 (Döküm/Hava/Et Kalınlığı), AŞAMA 7 (Sızdırmazlık ve Mekanik Güvenlik) ve AŞAMA 8 (**Üretim Doğrulama Kapısı**) kontrollerini çalıştırın.
4. **Doğrulayarak Dışa Aktar (STL)** ile STL + `mold_manifest.json` + `printable_summary.md` üretim paketini alın.
5. **Mühendislik Raporu ve Geçmiş** panelinden tek dosya HTML (+ opsiyonel PDF) rapor oluşturun ve revizyon geçmişini izleyin.

## Varyant Optimizasyonu
- **Çoklu Varyant Kalıp Optimizasyonu** paneli modelinizi analiz eder (`MODEL_ANALYSIS_HINT`), deterministik 3 strateji (`V1_MINIMAL`, `V2_SYMMETRIC`, `V3_SAFETY`) üretir ve izole sandbox'ta AŞAMA 2–8 kontrollerinden geçirir.
- 8 ağırlıklı kriterle en uygun tasarım seçilir (ağırlıklar kullanıcı tarafından düzenlenebilir).
- **Kazananı Simüle Et** asıl sahneyi bozmadan izole önizleme yapar.
- **Kazananı Sahneye Uygula** yalnızca onay kutusu işaretliyken çalışır ve `EM_Winner_` önekiyle sahneye ekler.
- Revizyon geçmişinden **Diff Önizle (dry-run)** ve **Revizyonu Uygula (onay)** ile parametreleri güvenli biçimde geri alabilirsiniz (geometri değişmez; ardından Yeniden Hesapla çalıştırılmalıdır).

## Sık Karşılaşılan Hatalar
- **`NOZZLE_INVALID`:** Yazıcı profilinde nozzle çapı `0` girilmiştir; geçerli pozitif değer (ör. `0.4 mm`) girin.
- **`Export BLOCKED by Production Gate [FAIL]`:** AŞAMA 2–8 doğrulamalarından biri FAIL vermiştir; sorunu düzeltin veya risk kabulüyle kırmızı override seçeneğini kullanın.
- **`PDF_MANUAL_REQUIRED`:** Sistemde `wkhtmltopdf` kurulu değildir; üretilen HTML dosyasını tarayıcıda açıp `Yazdır → PDF olarak kaydet` kullanın.
- **`NO_DATA`:** Rapor yeniden analiz yapmaz; önce ilgili doğrulama butonlarını çalıştırın.
