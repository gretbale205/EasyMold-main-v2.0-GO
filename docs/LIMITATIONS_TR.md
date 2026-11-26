# EasyMold — Bilinen Sınırlamalar (v2.0.0)

## FEA/CFD Yoktur
- Bu sürümde sonlu elemanlar analizi (FEA) ve hesaplamalı akışkanlar dinamiği (CFD) yapılmamıştır.
- Eğilme hesabı basit mesnetli kiriş modelidir (`5wL⁴/384EI`, `ANALYTICAL_ESTIMATE`); sıkıştırma dağılımı Gauss süperpozisyonudur (`CLAMP_PRESSURE_ESTIMATE`); sızıntı riski sezgisel skordur (`LEAK_RISK_HEURISTIC`) ve deneysel olarak doğrulanmamıştır.
- Dolum görselleştirmesi `GEOMETRIC_FILL_PREVIEW (Non-CFD)` etiketlidir.
- Overhang köprü analizi, destek malzeme tahmini, warp/büzülme simülasyonu ve baskı yönü analizi bu sürümde yoktur; slicer'da doğrulanmalıdır.

## Varyant Sınırlamaları
- "En iyi" varyant 8 kriterli ağırlıklı skorlama sonucudur; ağırlıklar değiştirilince kazanan değişebilir.
- Tüm varyantlar `FAIL` ise sistem en az kötüyü seçer ve `ÜRETİME GÖNDERME` uyarısı verir.
- Timeout kontrolü aşama sınırlarındadır (`timeout granularity: stage boundary; per-stage hangs not preemptible`).
- `apply_revision_parameters` yalnızca parametreleri geri yükler, geometriyi değiştirmez; kullanıcı `Yeniden Hesapla` çalıştırmalıdır.

## PDF Bağımlılığı
- Blender yerleşik PDF üreticisi içermez; otomatik PDF dönüşümü sistemde `wkhtmltopdf` bulunmasına bağlıdır.
- `wkhtmltopdf` yoksa sistem sahte PDF üretmez; HTML raporu her zaman üretilir ve `PDF_MANUAL_REQUIRED` uyarısıyla tarayıcı üzerinden PDF alma yönlendirmesi yapılır.
- Görüntüler makine/GPU ayarlarına bağlıdır ve determinizm SHA-256 hash'ine dahil edilmez.
