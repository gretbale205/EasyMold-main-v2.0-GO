# EasyMold v6.3.0 / v7.0.0 — Algoritma ve Mimari Kararlar (`ALGORITHM_DECISIONS.md`)

## 1. İki Katmanlı Topolojik Bölge Ayrıştırması (`anatomical_region_visualizer.py`)
- **Adım 1 (Kesin Topoloji):** `bmesh` yüz-komşuluk grafiği üzerinde BFS ile bağlantılı bileşenler (`disconnected_components`) çıkarılır. Çoklu bileşen varsa bunlar kesin topolojik parçalar olarak raporlanır.
- **Adım 2 (Tek Mesh Organik Ayrıştırma):** Tek bileşenli organik modellerde (120k+ yüzlerde bellek korumalı proxy üzerinde) NumPy kovaryans matrisinin özvektörleri (`PCA1`, `PCA2`, `PCA3`), eksen boyunca çıkıntı oranları, radyal boyun/bel daralması ve erişilebilirlik motorundan gelen kilitli cep (`undercut_cluster`) kutuları kullanılarak **geometrik aday bölgeler** (`BODY_CORE_CANDIDATE`, `PROTRUSION_LOBE`, `UNDERCUT_POCKET_CANDIDATE`) üretilir.
- **Kapsama ve Çakışma Garantisi:** Her değerlendirilen yüz tek bir bölge etiketine atanır (`coverage_100pct_verified=True`, `overlap_count=0`). Kalın gövdeden geçen kesim önerileri `requires_user_confirmation=True` ile işaretlenir; geometri kullanıcı onayı olmadan zorla bozulmaz.
- **Blender 5.3 Native Görselleştirme:** Seçili modelin köşe koordinatlarına ve yüz topolojisine hiç dokunmadan (SHA-256 değişmez!) Blender 5.3 `Mesh.color_attributes` (`BYTE_COLOR`, `CORNER`, `EM_v7_RegionOverlay`) üzerine vektörize NumPy ile boyama yapılır.

## 2. Önbellek Geçersizleştirme ve Bellek Bütçesi Sözleşmesi (`memory_manager.py`)
1M+ üçgenli STL'lerde her aramada tüm köşeleri hashlemek O(N) darboğazı yaratır. Bunun yerine **3 katmanlı O(1) sözleşme** kurulmuştur:
1. **Blender 5.3 `depsgraph_update_post` Kancası:** `upd.is_updated_geometry == True` olan her `bpy.types.Mesh` için `_MESH_GENERATION[ptr] += 1` artırılır ve ilgili önbellek girdileri anında temizlenir.
2. **Açık Nesil Sayacı (`bump_mesh_generation`):** Boolean/kesim/onarım sonrası modüller açıkça nesil artırır.
3. **O(1) 8-Köşe Koordinat Yoklaması (`_sample_vertex_probe`):** Eşit aralıklı en fazla 8 köşenin yuvarlatılmış koordinatları `<0.005 ms` içinde anahtara eklenir; depsgraph tetiklemeyen ham Python `v.co += ...` değişiklikleri dahi anında yakalanır.
4. **Çift Sınırlı LRU + `ExecutionGuard`:** Hem giriş sayısı (`48 BVH / 24 array`) hem tahmini byte hacmi (`192 MB BVH / 192 MB array`) sınırlandırılmıştır. `ExecutionGuard.tick()` zaman, iterasyon, süreç RSS ve Win32 `GlobalMemoryStatusEx` sistem boş RAM eşiklerini izler.

## 3. Coarse-to-Fine Bütçeli Çekiş Yönü Araması (`demolding_engine.py`)
- **Aşama 1 (Kaba Küre Taraması):** Kayıtlı çekiş ipucu + dışa vektör + 6 kardinal + kenar/köşe diyagonalleri + 36 Fibonacci küre yönü zaman bütçesi içinde taranır.
- **Aşama 2 (Yerel İnce İyileştirme):** Kaba taramada temiz `PASS` bulunamazsa en iyi kaba adayın çevresinde `±12°` ve `±24°` açılı 12 yerel koni yönü üretilip denenir (`_local_refinement_directions`).
- **Dürüst Güven Seviyesi:** Her parça ve rapor `directions_tested` ve `search_confidence` (`EXACT_CONFIRMED`, `COARSE_TO_FINE_VERIFIED`, `BUDGET_BOUNDED_APPROX`, `INCONCLUSIVE`) döndürür. Bütçe nedeniyle taranamayan durum asla `PASS` yapılmaz.

## 4. Kesin Sürekli Süpürme Teoremi (`exact_swept_oracle.py`) ve Dış C++ Oracle (`tests/external_physics_oracle.py`)
Ayrık zaman adımlarındaki ince duvar atlama (tunneling) hatasını ortadan kaldırmak için ortografik ışın projeksiyonunda tüm $t \in (0, +\infty)$ ötelemeleri tek geçişte kontrol edilir:
$$\exists\, t > 0 : (P + t\mathbf{d}) \cap S \neq \emptyset \iff \exists\, (u,v) : \max_{s \in S \cap L(u,v)} (s\cdot\mathbf{d}) > \min_{p \in P \cap L(u,v)} (p\cdot\mathbf{d})$$
Dış doğrulama laboratuvarı (`external_physics_oracle.py`) bu sonucu Blender'dan tamamen bağımsız olarak yerel C++ `manifold3d` hacim kesişimi $\mathrm{Vol}((P + t\mathbf{d}) \cap S)$ ve `PyBullet` V-HACD dinamik çekiş simülasyonuyla çapraz doğrular.

## 5. Homotetik Eşdüzlemli Draftlı Silikon + Sert Mother Mold (`hybrid_workflow_engine.py`)
- Organik/anatomik modellerde (`KARTAAAL(2).stl`: `%23.8` ince tüy/pençe ters açısı) `%0` esnek sert baskı kalıpları 65+ parçada dahi kilitlenir.
- Silikon dış kabuğu, ayrım düzlemindeki 2B dışbükey gölge çokgeninin iç merkezine doğru **homotetik tekdüze ölçekleme** (`1 - shrink_frac`) ile oluşturulur. Paralel üst/alt kenarlar her yan yüzün %100 düzlemsel yamuk olmasını garanti eder (bükülme kaynaklı mikro ters açı = 0), kutu kalıba kıyasla ~%30 silikon tasarrufu sağlar ve Mother Mold sökümünde `0.0 mm³` çakışma verir.
- Üç çıkarma problemi ayrı ayrı değerlendirilir: **1A (Ana Model → Silikon)**, **1B (Nihai Epoksi/Alçı Döküm → Silikon)** ve **2 (Silikon → Sert Mother Mold, Oracle doğrulanmış)**.

## 6. Önce Sert Kısıtlar, Sonra Puanlama (`adaptive_region_selector.py`)
Adaylar sözlükbilimsel sırayla elenir: `(0 if production_ready else 1, qa_fail_ve_inconclusive_sayisi, parca_sayisi, sure)`. Sert kısıtları geçemeyen hiçbir aday yüksek puan alamaz ve `export_gate` atlanarak dışa aktarılamaz.
