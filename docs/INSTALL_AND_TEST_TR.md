# EasyMold v7.0.0 — Kurulum, Kullanım ve Test Kılavuzu (`INSTALL_AND_TEST_TR.md`)

## 1. Blender 5.3.0 Kurulumu
1. Blender **5.3.0** veya üzerini açın.
2. `Edit → Preferences → Add-ons` (veya `Extensions`) menüsünde sağ üstteki menüden **`Install from Disk...`** seçeneğini tıklayın.
3. `tests/out/stage10/easymold_v7.0.0.zip` dosyasını seçin ve **EasyMold** eklentisini etkinleştirin.
4. 3D Viewport içinde `N` tuşuna basıp sağ kenar çubuğundan **EasyMold** sekmesini açın.

> Kurulum sırasında `memory_manager.register_depsgraph_invalidation_handler()` otomatik olarak kaydedilir ve kaynak mesh üzerinde yaptığınız her geometri düzenlemesinde önbellekler otomatik güncellenir.

## 2. Önerilen Çalışma Akışı (Hibrit Mühendislik)
1. **1. Modeli Analiz Et:** Modelinizin alanını (**Anatomi/Fizyonomi** vs **Mühendislik CAD**), bilateral simetri düzlemini, topolojik aday bölgelerini, kilitli bölge yüzdesini ve görsel materyal/renk ipucu uyarısını hesaplar.
2. **Bölge (Blender 5.3):** Saf mesh topolojisine göre tespit edilen aday bölgeleri kaynak modelin geometrisini değiştirmeden Blender 5.3 `ColorAttribute` (`EM_v7_RegionOverlay`) üzerinde renklendirir.
3. **Kalıp Üretimi (İki Yol):**
   - **Anatomik / Serbest Açılı Akıllı Kalıp (`object.easymold_generate_adaptive_regional`):** Birden fazla serbest açılı bölgesel stratejiyi RAM/zaman korumasıyla kıyaslar, kaybeden adayları temizler ve yalnızca bağımsız 18-nokta QA'dan geçen adayı `Üretime Hazır=True` olarak işaretler.
   - **3. Kalıbı Oluştur (Basit / Hızlı):** Prizmatik/CAD parçalar için hızlı kardinal/ızgara yedek yolu (fallback).
   - **Silikon + Mother Mold Kabuğu Oluştur:** İnce tüylü/organik heykeller için homotetik draftlı, sıfır kilitli silikon iç kalıp + 2 parçalı sert destek kabuğu üretir (Aşama 1A, 1B ve 2 ayrı doğrulanır).
4. **Manuel Düzenleme & Otomatik Yeniden Doğrulama:** `+X/+Y/+Z Kes` veya `Simetrik Kesim` çizgilerini konumlandırıp **Seçili Parçaları Çizgilerle Kes** düğmesine bastığınızda etkilenen parçalar anında yeniden doğrulanır.
5. **Dışa Aktar (Export Gate):** Dışa aktarım yalnızca bağımsız QA `production_ready=True` verdiğinde izin verir; başarısız/kilitli kalıpların yanlışlıkla baskıya gitmesini engeller.

## 3. Otomatik Test Paketi ve Dış C++ Fizik Laboratuvarı
### A. Blender 5.3.0 15-Senaryolu Otomatik Test ve Stres Paketi
```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --factory-startup --python-exit-code 1 --python "E:\EasyMold-main\tests\test_stage42_v700_full_suite.py"
```
Test raporu `tests/out/stage42_v700_test_results.json` konumuna kaydedilir (12 geometri + önbellek/guard + 100k/500k/1M üçgen stres testleri).

### B. Blender'dan %100 Bağımsız Dış C++ `manifold3d` + `PyBullet` Oracle
```powershell
& "C:\Program Files\Python312\python.exe" "E:\EasyMold-main\tests\external_physics_oracle.py" "<kaynak_model.stl>" "<stl_parcalar_klasoru>"
```
Dışa aktarılan `.stl` parçalarını ham kaynak `.stl` ile C++ solid Boolean süpürme kesişimi ve `PyBullet` V-HACD dinamik çekiş simülasyonuyla çapraz doğrular.
