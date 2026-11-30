# EasyMold v6.3.0 / v7.0.0 — Bilinen Sınırlar ve Dürüstlük Beyanı (`KNOWN_LIMITATIONS.md`)

1. **Fiziksel Doğrulama (`G7`) ve FEA/CFD Sınırı:**
   - EasyMold dijital geometrik ve kinematik doğrulama yapar; sonlu elemanlar mukavemet analizi (**FEA**), akışkanlar dinamiği (**CFD**), epoksi ekzotermik ısı/büzülme veya 3D baskı termal çarpılma (warp) simülasyonu yapmaz.
   - Gerçek 3D baskı ve Epoksi/Alçı dökümü yapılmadan hiçbir çıktı **"fiziksel olarak doğrulandı"** olarak işaretlenmez (`physical_verified = False`, `G7 = PENDING`).

2. **Kontrol Doğruluk Düzeyleri (`mold_qa_validator.py`):**
   - Her 18 QA kontrolü doğruluk sınıfıyla etiketlenir:
     - `EXACT`: Su geçirmezlik (`open_edges`), parça bütünlüğü/ada sayısı, tabla boyut sığması.
     - `CONTINUOUS_ORACLE`: Sürekli süpürme kilit kontrolü (`exact_swept_oracle`, sonlu grid çözünürlüğü `0.5–0.8 mm`).
     - `BOUNDED_BVH`: Parça-parça üçgen kesişimi, demolding yol taraması, 3B 8-oktant kapsama.
     - `APPROXIMATE_SAMPLED`: Örneklemeli ışın tabanlı duvar kalınlığı, pim/cıvata/dolum/hava kanalı açıklık kontrolleri, sanal hava cebi tahmini.
     - `HEURISTIC`: Sızdırmazlık risk skoru ve Bambu A1 filament/süre tahmini.

3. **%0 Esnek Sert Kalıpta Yüksek Detaylı Organik Modeller:**
   - İnce kavisli tüyler, kıvrık pençeler veya dar derin yarıklar içeren yüksek detaylı heykellerde (`KARTAAAL(2).stl` gibi) sıfır esnekliğe sahip doğrudan 3D baskı sert kalıplar 60+ parçaya bölünse bile fiziksel kilitlenme gösterebilir. EasyMold bu durumu gizlemez (`production_ready=False`), dışa aktarımı engeller ve **2 Aşamalı Esnek Silikon + Draftlı Sert Mother Mold** iş akışını önerir.

4. **Büyük Modellerde Proxy ve Bellek Koruması:**
   - `>120,000` yüzlü modellerde etkileşimli hız ve RAM güvenliği için analiz proxy'si (`mesh_proxy_engine`) ve `~55k` su geçirmez üretim kopyası kullanılır (`~0.3 mm` detay, standart `0.4 mm` FDM nozulundan daha ince).
   - `>350,000` yüzlü modellerde Blender 5.3 `ColorAttribute` boyama adımı RAM şişmesini önlemek için otomatik atlanır; geometrik bölge verisi JSON olarak yine üretilir.

5. **Renk ve Materyal İpuçları:**
   - Görsel renkler, boyanmış vertex renkleri veya materyal slotları fiziksel parça ayrımı olarak kabul edilmez; yalnızca kullanıcıya yönelik görsel ipucu (`is_geometric_proof=False`) olarak raporlanır.

6. **Blender Main-Thread Kısıtı:**
   - Blender'ın `bpy` ve `bmesh` API'si iş parçacığı güvenli (thread-safe) olmadığından ağır geometri işlemleri ana iş parçacığında `ExecutionGuard` zaman/iterasyon/RAM kesicileriyle çalıştırılır; ağır 1M+ modellerde arayüz kısa süreli meşgul kalabilir ancak süre/bellek sınırında güvenli biçimde durur.
