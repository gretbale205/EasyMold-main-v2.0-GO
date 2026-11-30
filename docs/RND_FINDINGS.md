# EasyMold v6.3.0 / v7.0.0 — Ar-Ge ve Kaynak Kod İnceleme Bulguları (`RND_FINDINGS.md`)

Bu doküman, EasyMold v6.2.0 kod tabanındaki 8 temel mimari riskin gerçek kaynak kodda doğrulanmasını ve Blender 5.3.0 üzerinde koşulan 15 senaryolu testlerde keşfedilip kök nedeninden giderilen bulguları belgeler.

## 1. Doğrulanan 8 Mimari Risk ve Çözümleri

| # | İlk İnceleme Riski | Kaynak Kod Doğrulaması (v6.2.0) | Uygulanan Kalıcı Çözüm (v6.3.0 / v7.0.0) |
|---|---|---|---|
| 1 | `analyze_directional_accessibility()` sonucu `best_cardinal_axis` ile X/Y/Z'ye indirgeniyor | **DOĞRULANDI:** `auto_mold_orchestrator.py:1148-1156` önce `best_cardinal_axis` atayıp hemen ardından `sem.recommended_split_axis` ile üzerine yazıyordu. | `chosen_cfg.primary_pull_vector` üzerine gerçek 3B `best_pull_axis` korundu; fizyonomi koruması ve erişilebilirlik kilit oranı üstünlüğü dikkate alınarak kör üzerine yazma kaldırıldı. |
| 2 | `variant_generator.py` yalnız `cuts_x/y/z` ızgarası üretiyor | **DOĞRULANDI:** `VariantConfig` yalnızca kardinal kesim sayaçları içeriyordu. | `ArbitraryPlaneSpec(origin, normal, label, target_region)`, `custom_planes`, `workflow_mode` ve `generate_arbitrary_plane_variants()` eklendi (eski `cuts_x/y/z` %100 geriye uyumlu korundu). |
| 3 | `regional_freeform_mold_engine.py` ana karar akışının dışında | **DOĞRULANDI:** Ayrı ikincil düğme arkasındaydı. | `adaptive_region_selector.py` eklendi, `auto_mold_orchestrator.smart_auto_mold_decision()` organik/çoklu undercut modellerde önce bölgesel adayları çalıştıracak şekilde bağlandı ve `ui.py`'de ana düğmelerin yanına **"Anatomik / Serbest Açılı Akıllı Kalıp"** eklendi. |
| 4 | `EASYMOLD_OT_generate_regional_freeform_mold` yalnız `[0, 1, 4]` deneyip ilk `production_ready` sonucuna duruyordu | **DOĞRULANDI:** `operators.py:2554-2558` ilk uygun adayda `break` yapıyordu. | `EASYMOLD_OT_generate_adaptive_regional` ve eski operatör, tüm seçili çeşitli adayları bellek/zaman bütçesiyle kıyaslayıp en iyi adayı tutan ve kaybeden koleksiyonları temizleyen `adaptive_region_selector.generate_best_regional_candidate()` motoruna bağlandı. |
| 5 | `demolding_engine.py` >35 parçada `max_dirs=14` ile yön aramasını erken kesiyordu | **DOĞRULANDI:** `demolding_engine.py:255` sabit `14` sınırı koyuyordu. | Zaman bütçeli **Coarse-to-Fine** 2 aşamalı yön araması (`_local_refinement_directions`, ±12° ve ±24° yerel koni iyileştirme) + `directions_tested` ve `search_confidence` raporlaması eklendi. |
| 6 | `memory_manager.mesh_fingerprint()` aynı vertex/face sayısında yerinde geometri değişimini kaçırabiliyordu | **DOĞRULANDI:** Yalnız `(ptr, n_v, n_p, mw)` anahtarı kullanılıyordu ve byte sınırı yoktu. | Blender 5.3 `bpy.app.handlers.depsgraph_update_post` (`is_updated_geometry`) + açık nesil sayacı (`bump_mesh_generation`) + O(1) 8-köşe koordinat yoklaması (`_sample_vertex_probe`, `<0.005 ms`) + byte-bütçeli LRU (`192 MB`) kuruldu. |
| 7 | Bağımsız test paketi sürümle birlikte doğrulanmalı | **DOĞRULANDI:** `tests/test_stage42_v700_full_suite.py` (15 senaryo: 12 geometri + 100k/500k/1M stres + cache/guard) ve `tests/external_physics_oracle.py` (C++ `manifold3d` + `PyBullet`) repoda sürümlendi. | Release paketinden önce 15/15 Blender 5.3 testi + izole temiz kurulum smoke testi zorunlu kapı yapıldı. |
| 8 | `mold_qa_validator.py` kontrollerinin doğruluk düzeyi ayrışmıyordu | **DOĞRULANDI:** `QACheckItem` içinde doğruluk etiketi yoktu. | Her 18 kontrole dürüst `accuracy_level` (`EXACT`, `CONTINUOUS_ORACLE`, `BOUNDED_BVH`, `APPROXIMATE_SAMPLED`, `HEURISTIC`) ve `accuracy_summary` eklendi. |

## 2. Blender 5.3.0 Canlı Testlerinde Keşfedilen Ek Kök Nedenler ve Düzeltmeler

1. **Blender 5.3 `MANIFOLD DIFFERENCE` Eşdüzlemli Kapak Hatası (`cutting_engine.py`):**
   - `T01_Sphere` (`24×16` UV-Küre) testinde, ayrım düzlemi `origin.y = -9.53e-7` ekvator hizasına denk geldiğinde Blender 5.3 `MANIFOLD` çözücüsünün `DIFFERENCE` işlemi negatif yarı (`Part_02`) üzerinde oyuk ağzını düz bir zar (`face=278`) ile kapattığı tespit edildi.
   - **Çözüm:** `cut_block_by_planes()` içinde `DIFFERENCE (+normal)` yerine simetrik `INTERSECT (+normal)` ve `INTERSECT (-normal)` yarı-uzay çiftine geçildi; küre oyuğu %100 açık ve hatasız (`2 yön, 0.88 sn, PASS`) doğrulandı.
2. **`adaptive_region_selector.py` Bütçe Kesintisi Sonrası `ReferenceError` Hatası:**
   - `ExecutionGuard` 1. aday başarılı olduktan sonra 2. adaydan önce devreye girdiğinde `except ExecutionBudgetExceeded` bloğu `best_collection` ile aynı nesne olan `coll` koleksiyonunu silip askıda referans bırakıyordu.
   - **Çözüm:** `if coll is not None and coll != best_collection` koruması ve `bpy.data.collections` canlılık doğrulaması eklendi.
3. **Export Gate Ön-Doğrulama Açığı (`operators.py`):**
   - `EASYMOLD_OT_wizard_export` daha önce STL/3MF dışa aktarımını QA'dan önce çalıştırıyordu; artık bağımsız QA'yı **dışa aktarımdan önce** koşturup `production_ready=False` adayları `force_export` olmadan kesinlikle engeller (`T05` ile doğrulandı).
4. **Materyal / Renk İpucu Koruması (`topology_anatomy_analyzer.py`, `anatomical_region_visualizer.py`):**
   - Çoklu materyal slotu veya boyanmış renk katmanları gerçek fiziksel parça ayrımı olarak kabul edilmez (`is_geometric_proof=False`); segmentasyon yalnızca mesh topolojisi, bağlantılı bileşen grafiği, PCA ve içbükeylik ile yapılır.
