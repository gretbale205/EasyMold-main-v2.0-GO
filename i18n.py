# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Internationalization (English / Turkish) for EasyMold.

Works both when Blender's own language is set to Turkish (AUTO) and when the user
switches EasyMold's language directly to Türkçe or English from the EasyMold panel.
"""
import bpy

# Fallback when AddonPreferences is not registered (e.g. direct module import in tests).
_FALLBACK_LANG = 'AUTO'


def get_language():
    """Return active language code: 'TR' or 'EN'."""
    lang = _FALLBACK_LANG
    try:
        prefs = bpy.context.preferences.addons.get(__package__)
        if prefs is not None and hasattr(prefs.preferences, "language"):
            lang = prefs.preferences.language
    except Exception:
        pass
    if lang == 'AUTO':
        try:
            locale = getattr(bpy.app.translations, "locale", "") or ""
            return 'TR' if locale.lower().startswith("tr") else 'EN'
        except Exception:
            return 'EN'
    return lang


def set_language(lang):
    """Set the active language ('AUTO', 'EN', or 'TR')."""
    global _FALLBACK_LANG
    _FALLBACK_LANG = lang
    try:
        prefs = bpy.context.preferences.addons.get(__package__)
        if prefs is not None and hasattr(prefs.preferences, "language"):
            prefs.preferences.language = lang
    except Exception:
        pass


def is_tr():
    return get_language() == 'TR'


# Complete English -> Turkish dictionary for UI labels, panels, enums, hints, reports, and usability feedback.
TR = {
    # Main panel & headers
    "Mold Generator": "Kalıp Oluşturucu",
    "Language": "Dil",
    "Presets": "Hazır Ayarlar",
    "Select a mesh object": "Bir mesh nesnesi seçin",
    "Press Esc to cancel": "İptal etmek için Esc'ye basın",
    "Generate Mold": "Kalıp Oluştur",
    "Edit Layout (optional)": "Yerleşimi Düzenle (isteğe bağlı)",
    "Layout: click an element to edit it": "Yerleşim: düzenlemek için bir öğeye tıklayın",
    "Show": "Göster",
    "Reset": "Sıfırla",
    "Nothing selected": "Seçili öğe yok",
    "Add": "Ekle",
    "Move": "Taşı",
    "Size": "Boyut",
    "Rotate": "Döndür",
    "Preview": "Önizleme",
    "Auto Preview": "Oto Önizleme",

    # Element roles
    "Keys": "Kilit Pimleri",
    "Bolts": "Cıvatalar",
    "Pour Holes": "Döküm Delikleri",
    "Vents": "Hava Delikleri",
    "Blockers": "Delik Kapatıcılar",
    "Split Planes": "Kesim Düzlemleri",
    "Key": "Kilit Pimi",
    "Bolt": "Cıvata",
    "Pour Hole": "Döküm Deliği",
    "Vent": "Hava Deliği",
    "Blocker": "Delik Kapatıcı",
    "Core": "Maça (İç Çekirdek)",
    "Parting Surface": "Kavisli Ayırma Yüzeyi",
    "Parting Line": "Ayırma Çizgisi",
    "Split Plane": "Kesim Düzlemi",

    # Layout hints
    "Tab, then move its vertices": "Tab ile düzenle, köşeleri taşı",
    "(O = proportional editing)": "(O = orantılı düzenleme)",
    "Stays on the split plane": "Kesim düzleminde kalır",
    "Stays on the top of the object": "Modelin üst yüzeyinde kalır",
    "Cover the hole with it": "Deliği bununla kapatın",
    "Move it only (it keeps its prints)": "Yalnızca taşıyın (yuvaları korunur)",
    "Move it up or down": "Yukarı veya aşağı taşıyın",
    "Move along the split axis": "Kesim ekseni boyunca taşıyın",
    "Where it enters the part, on the split plane": "Kesim düzleminde parçaya giriş noktası",

    # Sub-panels
    "Usability & Check": "Kullanılabilirlik ve Kontrol",
    "Master": "Ana Model",
    "Mold": "Kalıp",
    "Parts": "Parçalar ve Kesim",
    "Sealing & Demolding": "Sızdırmazlık ve Çıkarma",
    "Pouring": "Döküm ve Hava Kanalları",
    "Output": "Çıktı",
    "Material": "Malzeme Hesabı",
    "Export": "Dışa Aktar",

    # Usability & Check panel
    "Check Usability": "Kullanılabilirliği Kontrol Et",
    "Auto-Optimize Split": "En İyi Kesimi Bul",
    "Run a check to analyze demoldability": "Kalıptan çıkma analizi için kontrol edin",
    "Demoldability": "Kalıptan Çıkma Skoru",
    "Status: Excellent": "Durum: Mükemmel",
    "Status: Good": "Durum: İyi",
    "Status: Caution": "Durum: Dikkat",
    "Status: Locked / Difficult": "Durum: Kilitli / Zor",
    "Releases cleanly": "Rahat çıkar",
    "Zero draft (tight)": "0° eğim (sıkı)",
    "Undercut (locked)": "Ters açı (kilitli)",
    "Air traps detected": "Tespit edilen hava cebi",
    "Open mesh edges": "Açık yüzey kenarı",
    "Through-holes": "İçten geçen delik",
    "Print bed": "Yazıcı tablası",
    "Fits bed": "Tablaya sığıyor",
    "Too big for bed": "Tablaya sığmıyor",
    "Recommendations": "Öneriler",

    # Stage 2: Manufacturing Profiles & Demolding Simulation
    "Manufacturing Profile": "Üretim Profili",
    "Max Stretch (mm)": "Maks. Esneme (mm)",
    "Shore A Hardness": "Shore A Sertliği",
    "Show Demold Overlay": "Hareket/Çarpışma Göster",
    "Simulate Demolding": "Çıkarma Simülasyonu (3B)",
    "Generate the mold first to run 3D simulation": "3B simülasyon için önce kalıbı oluşturun",
    "Rigid-Body Demold Simulation": "Katı Cisim Çıkarma Simülasyonu",
    "Product Extraction": "Ürün Çıkarma Testi",
    "Hardware & Channels": "Cıvata / Pim / Kanal Kontrolü",
    "Auto-Fix Suggestions": "Otomatik Düzeltme Önerileri",
    "Approx. flexible estimate (not FEA)": "Yaklaşık esneme analizi (kesin FEA değil)",

    # Stage 3: Smart Design Comparator & Piece Manager
    "Smart Design Comparator": "Akıllı Tasarım Karşılaştırıcı",
    "Compare Mold Designs": "Tasarımları Karşılaştır",
    "Comparative Preview (4/8/12/24)": "Karşılaştırmalı Önizleme (4/8/12/24)",
    "Clear Preview": "Önizlemeyi Temizle",
    "Apply": "Uygula",
    "Recommended": "Önerilen",
    "Mold Pieces": "Kalıp Parçaları",
    "Isolate": "İzole Et",

    # Stage 4: Fastening & Clamping Safety
    "Fastening & Clamping Safety": "Sabitleme ve Mekanik Güvenlik",
    "Verify Fastening": "Sabitlemeyi Doğrula",
    "Optimize Bolts": "Cıvata Planı Öner",
    "Mold Material": "Kalıp Malzemesi",
    "Casting Pressure (bar)": "Döküm Basıncı (bar)",
    "Bolt Preload (N)": "Cıvata Ön Yükü (N)",
    "Hole Type": "Delik Tipi",
    "Head Diameter": "Başlık Çapı (0=Oto)",
    "Washer Diameter": "Pul Çapı (0=Oto)",
    "Countersink Depth": "Gömme Derinliği (0=Oto)",
    "Threaded / Insert": "Dişli / Burçlu Delik",
    "Asymmetric Keys (Poka-Yoke)": "Asimetrik Pim (Ters Montaj Koruması)",
    "Unclamped Pieces": "Tutulmayan Parçalar!",
    "Clamping Analysis (Non-FEA)": "Sıkıştırma Analizi (Basitleştirilmiş / FEA Değil)",
    "Assembly Sequence": "Montaj Sırası",

    # Stage 5: Assembly & Disassembly Simulation
    "Assembly & Disassembly": "Montaj ve Söküm Simülasyonu",
    "Simulate Assembly": "Montajı Simüle Et",
    "Simulate Disassembly": "Sökümü Simüle Et",
    "Play / Pause": "Oynat / Duraklat",
    "Restart": "Baştan Başlat",
    "Show Collisions": "Çarpışmaları Göster",
    "Exploded View": "Patlatılmış Görünüm",
    "Closed View": "Kapalı Görünüm",
    "Step Back": "Önceki Adım",
    "Step Next": "Sonraki Adım",
    "Clear Animation": "Animasyonu Temizle",

    # Stage 6: Dual Materials, Smart Casting & Wall Thickness
    "Materials & Casting": "Malzeme ve Döküm Ayarları",
    "Smart Casting Design": "Akıllı Döküm Tasarımı",
    "Cast Material": "Dökülecek Malzeme",
    "Mold Heat Limit (°C)": "Kalıp Isı Sınırı (°C, 0=Oto)",
    "Min Wall Override (mm)": "Min. Duvar Sınırı (mm, 0=Oto)",
    "Cast Viscosity (cP)": "Viskozite (cP, 0=Oto)",
    "Pour Temp (°C)": "Döküm Sıcaklığı (°C, 0=Oto)",
    "Restore Defaults": "Varsayılanları Geri Yükle",
    "Create Smart Mold": "Akıllı Kalıp Oluştur",
    "Analyze Pour & Vents": "Dolum ve Hava Analizi",
    "Apply Recommended Sizes": "Önerilen Çapları Uygula",
    "Wall Thickness Map": "Et Kalınlığı Haritası (3B)",

    # Mold types
    "Mold Type": "Kalıp Türü",
    "Silicone Mold: Box": "Silikon Kalıp: Kutu",
    "Silicone Mold: Shell": "Silikon Kalıp: Kabuk",
    "Silicone Mold: 2-Part": "Silikon Kalıp: 2 Parçalı",
    "Direct Mold (Cast Part)": "Doğrudan Kalıp (Döküm Parçası)",

    # Master properties
    "Repair": "Onarım",
    "Shrinkage": "Çekme Payı (%)",
    "Auto Orient": "Otomatik Hizala",
    "Flat Pour Opening": "Düz Döküm Ağzı",
    "Plug Height": "Taban Tıkacı Yüksekliği",
    "Min Opening Width": "Min. Ağız Genişliği",
    "Block Through-Holes": "İçten Geçen Delikleri Kapat",
    "Blocker Thickness": "Kapatıcı Kalınlığı",
    "Analyze Undercuts": "Ters Açı Analizi (Renklendir)",

    # Mold properties
    "Block Margin": "Duvar Kalınlığı (Blok Payı)",
    "Auto Core": "Otomatik Maça (İç Boşluk)",
    "Auto Core needs 2 or 4 parts": "Otomatik Maça için 2 veya 4 parça gerekir",
    "Silicone Thickness": "Silikon Kalınlığı",
    "Wall Thickness": "Duvar Kalınlığı",
    "Base Thickness": "Taban Kalınlığı",
    "Lip Height": "Geçme Dudak Yüksekliği",
    "Print Master on Base": "Modeli Tabanla Birlikte Bas",
    "Print Master with Sprue": "Modeli Yollukla Birlikte Bas",
    "Auto Parting Line": "Otomatik Ayırma Çizgisi",
    "Parting Height": "Ayırma Yüksekliği (%)",
    "Curved Parting": "Kavisli Ayırma Yüzeyi",
    "Silicone Anchors": "Silikon Sabitleme Çukurları",
    "Resolution": "Çözünürlük (mm)",
    "Fast": "Hızlı",

    # Clamping
    "Clamping": "Sıkıştırma / Birleştirme",
    "Bolt Diameter": "Saplama / Cıvata Çapı (mm)",
    "Bolt Clearance": "Saplama Delik Boşluğu (mm)",
    "Bolts per Edge": "Kenar Başına Saplama Sayısı",
    "Clip Size": "Klips Genişliği (mm)",
    "Band Width": "Lastik Genişliği (mm)",
    "Flange Width": "Flanş Genişliği (mm)",
    "Flange Thickness": "Flanş Kalınlığı (mm)",
    "Bands can't hold a shell's base": "Lastikler kabuk kalıbın tabanını tutamaz",
    "A 1-part mold has nothing to clamp": "Tek parçalı kalıpta sıkıştırılacak parça yok",

    # Parts & Custom Split
    "Parts": "Parça Sayısı",
    "Split Axis": "Kesim Ekseni",
    "Split Position (%)": "1. Kesim Konumu (%)",
    "2nd Split Position (%)": "2. Kesim Konumu (%)",
    "Cuts X": "X Kesim",
    "Cuts Y": "Y Kesim",
    "Cuts Z": "Z Kesim",
    "Free / Diagonal Cut": "Serbest / Çapraz Kesim",
    "Add Cut Plane": "Çapraz Kesim Ekle",
    "Slice Piece + Bolts": "Parçayı Kes + Delik",
    "Side-by-Side": "Yan Yana Diz",
    "Assemble": "Birleştir",
    "Inspect & Layer Slicer": "İnceleme ve Katman Önizleme",
    "Layer Inspector": "Katman İnceleyici (3D Baskı)",
    "Slice Axis": "Kesit Ekseni",
    "Layer Height (mm)": "Katman Yüksekliği (mm)",
    "Layer / Step": "Katman / Adım",
    "Splits along X and Y": "X ve Y boyunca kesilir",
    "Use X or Y for a shell mold": "Kabuk kalıp için X veya Y seçin",
    "Registration Keys": "Hizalama Pimleri",
    "Key Shape": "Pim Şekli",
    "Key Radius": "Pim Yarıçapı (0=Oto)",
    "Key Tolerance": "Pim Boşluğu / Tolerans",

    # Sealing & Demolding
    "Sealing Layer": "Sızdırmazlık Katmanı",
    "Sealing Width": "Sızdırmazlık Genişliği (mm)",
    "Sealing Depth": "Sızdırmazlık Derinliği (mm)",
    "Pry Slots (Easy Open)": "Ayırma Çentikleri (Kolay Açma)",
    "Pry Slot Width": "Çentik Genişliği (mm)",
    "Pry Slot Depth": "Çentik Derinliği (mm)",
    "Only applies to split molds": "Yalnızca parçalı kalıplarda uygulanır",

    # Pouring & Vents
    "Pour Entry": "Döküm Girişi",
    "Pour Hole Style": "Döküm Deliği Tipi",
    "Pour Hole Radius": "Döküm Deliği Yarıçapı (mm)",
    "Sprue Height": "Huni Yüksekliği (mm)",
    "Funnel Depth": "Huni Derinliği (mm)",
    "Funnel Top Radius": "Huni Ağız Yarıçapı (0=Oto)",
    "Entry Tip": "Döküm Uç Yarıçapı (0=Oto)",
    "Vents": "Hava Deliği Sayısı",
    "Vent Radius": "Hava Deliği Yarıçapı (mm)",
    "Vent Tip": "Hava Deliği Uç Yarıçapı (0=Oto)",
    "Vent Path": "Hava Kanalı Yolu",

    # Output & Cache
    "Boolean Solver": "Boolean Çözücü",
    "Separate Parts": "Parçaları Ayır (Patlat)",
    "Print Bed": "Yazıcı Tablası",
    "Bed X": "Tabla X (mm)",
    "Bed Y": "Tabla Y (mm)",
    "Height": "Yükseklik Z (mm)",
    "Split to Fit": "Tablaya Sığdır (Böl)",
    "Cache": "Önbellek",
    "Clear Cache": "Önbelleği Temizle",
    "Empty": "Boş",

    # Material
    "Density": "Silikon Yoğunluğu (g/ml)",
    "A": "A Bileşeni",
    "B": "B Bileşeni",
    "Mix By": "Karışım Oranı",
    "Extra": "Fire Payı (%)",
    "Price / kg": "Fiyat / kg",
    "Cast Density": "Döküm Malzemesi Yoğunluğu",
    "Cast Price / kg": "Döküm Fiyat / kg",
    "Generate the mold to see the amounts": "Miktarları görmek için kalıbı oluşturun",
    "Cost": "Maliyet",
    "Silicone": "Silikon",
    "Each cast": "Her döküm",

    # Export
    "Format": "Biçim",
    "Folder": "Klasör",
    "Include Master": "Ana Modeli Dahil Et",
    "Export for Printing": "Baskı İçin Dışa Aktar",

    # Operator & status messages
    "Starting...": "Başlatılıyor...",
    "Cancelled": "İptal edildi",
    "Radius": "Yarıçap",
    "Arrange": "Dizilim",
    "Spacing": "Aralık (mm)",

    # Stage 7: Sealing & Mechanical Safety
    "Sealing & Mechanical Safety": "Sızdırmazlık ve Mekanik Güvenlik",
    "sealing_analyze_btn": "Birleşim Yüzeylerini Analiz Et",
    "sealing_section": "Sızdırmazlık (GEOMETRIC_SEAL_ESTIMATE)",
    "sealing_paint_btn": "Birleşim Hattını Boya",
    "clamp_section": "Sıkıştırma Dağılımı (CLAMP_PRESSURE_ESTIMATE)",
    "clamp_analyze_btn": "Sıkıştırma Dağılımını Hesapla",
    "clamp_paint_btn": "Basınç Haritasını Boya",
    "bending_section": "Eğilme / Açıklık (ANALYTICAL_ESTIMATE, Non-FEA)",
    "bending_analyze_btn": "Eğilme Analizi",
    "channel_collision_section": "Kanal Çakışması (BVH)",
    "channel_collision_btn": "Kanal Çakışmasını Kontrol Et",
    "leak_section": "Sızıntı Riski (LEAK_RISK_HEURISTIC)",
    "mech_run_all_btn": "Tüm Mekanik Güvenlik Kontrollerini Çalıştır",
    "mech_thresholds": "Eşikler ve Malzeme Override (ESTIMATED_DEFAULT)",
    "mech_need_2parts": "En az 2 parçalı bir kalıp gereklidir (SKIP).",
    "Analyze Mating Surfaces": "Birleşim Yüzeylerini Analiz Et",
    "Paint Seam": "Birleşim Hattını Boya",
    "Analyze Clamp Distribution": "Sıkıştırma Dağılımını Hesapla",
    "Analyze Bending": "Eğilme Analizi",
    "Check Channel Collisions": "Kanal Çakışmasını Kontrol Et",
    "Run All Mechanical Safety Checks": "Tüm Mekanik Güvenlik Kontrollerini Çalıştır",
    "Thresholds & Overrides (ESTIMATED_DEFAULT)": "Eşikler ve Override (ESTIMATED_DEFAULT)",
    "Need at least 2 mold pieces to run sealing & mechanical safety checks.": "Sızdırmazlık ve mekanik güvenlik için en az 2 kalıp parçası gereklidir.",

    # Stage 8: STL Production Validation Gate
    "Production Validation": "Üretim Doğrulama",
    "export_gate_run_btn": "Kapıyı Çalıştır",
    "export_gate_force_btn": "FAIL'lere Rağmen Dışa Aktar",
    "export_gate_export_btn": "Doğrulayarak Dışa Aktar (STL)",
    "printability_profile": "Yazıcı Profili (ESTIMATED_DEFAULT)",
    "printability_nozzle_warn": "Uyarı: Yanlış nozzle çapı girilirse doğrulama yanlış sonuç verir!",
    "manifest_generate_btn": "Manifest Oluştur",
    "Run Production Gate": "Kapıyı Çalıştır",
    "Export with Validation Gate": "Doğrulayarak Dışa Aktar (STL)",
    "Export Despite FAILs": "FAIL'lere Rağmen Dışa Aktar",
    "Generate Manifest": "Manifest Oluştur",
    "Printer Profile (ESTIMATED_DEFAULT)": "Yazıcı Profili (ESTIMATED_DEFAULT)",
    "WARNING: Incorrect nozzle diameter causes misleading validation!": "UYARI: Yanlış nozzle çapı girilirse doğrulama yanlış sonuç verir!",

    # Stage 9: Engineering Report & Project History
    "Engineering Report & History": "Mühendislik Raporu ve Geçmiş",
    "report_generate_btn": "Raporu Oluştur",
    "report_pdf_btn": "PDF Dışa Aktar",
    "report_format": "Rapor Biçimi",
    "report_language": "Rapor Dili",
    "history_save_btn": "Snapshot Al",
    "history_diff_btn": "Diff Karşılaştır",
    "history_prune_btn": "Budama (50)",
    "history_section": "Revizyon Geçmişi",
    "screenshot_viewport_btn": "Viewport Render",
    "screenshot_cross_section_btn": "Kesit Render",
    "pdf_manual_notice": "PDF dış araç (wkhtmltopdf / tarayıcı) gerektirir; HTML her zaman üretilir.",
    "Generate Engineering Report": "Raporu Oluştur",
    "Save Snapshot": "Snapshot Al",
    "Compare Revisions": "Diff Karşılaştır",
    "Capture Viewport": "Viewport Render",
    "Render Cross-Section": "Kesit Render",
    "Export Report PDF": "PDF Dışa Aktar",
    "PDF requires external tool (wkhtmltopdf / browser); HTML is always generated.": "PDF dış araç (wkhtmltopdf / tarayıcı) gerektirir; HTML her zaman üretilir.",

    # Stage 10D: Multi-Variant Optimizer
    "Multi-Variant Mold Optimizer": "Çoklu Varyant Kalıp Optimizasyonu",
    "Run 3-Variant Pipeline": "3 Varyantı Otomatik Çalıştır",
    "Cancel Pipeline": "İptal Et",
    "Simulate Winner": "Kazananı Simüle Et",
    "Apply Winner to Scene": "Kazananı Sahneye Uygula",
    "Confirm Apply Winner": "Sahneye Uygulamayı Onaylıyorum",
    "Scoring Weights (8 Criteria)": "Skorlama Ağırlıkları (8 Kriter)",

    # Stage 10E: System Verification & Safe Rollback
    "System Verification & Backup": "Sistem Doğrulama ve Yedekleme",
    "Run System Verification": "Sistem Doğrulamasını Çalıştır",
    "Create Settings Backup": "Ayar Yedeği Al",
    "Restore Latest Backup": "Son Yedeği Geri Yükle",
    "Preview Rollback Diff (Dry-Run)": "Diff Önizle (Dry-Run)",
    "Apply Revision Parameters": "Revizyonu Uygula (Onay)",
    "Rollback restores parameters only; re-run mold generation afterward.": "Rollback yalnızca parametreleri geri yükler; ardından Yeniden Hesapla çalıştırın.",

    # Stage 10F: Release & Packaging
    "Release & Packaging": "Sürüm ve Paketleme (v2.0)",
    "Run Release Check": "Release Kontrolü Çalıştır",
    "Build Clean ZIP Package": "Temiz ZIP Paketi Oluştur",
}


def tr(text):
    """Translate `text` to Turkish when TR is active; otherwise return `text` as-is."""
    if is_tr():
        return TR.get(text, text)
    return text


def trf(en_fmt, tr_fmt, *args, **kwargs):
    """Format a localized message choosing between English and Turkish templates."""
    fmt = tr_fmt if is_tr() else en_fmt
    return fmt.format(*args, **kwargs)


class EasyMoldPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    language: bpy.props.EnumProperty(
        name="Language / Dil",
        description="Interface language for EasyMold (Auto follows Blender's language)",
        items=[
            ('AUTO', "Auto", "Follow Blender's interface language"),
            ('TR', "Türkçe", "Türkçe arayüz"),
            ('EN', "English", "English interface"),
        ],
        default='AUTO',
    )

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "language")


class EASYMOLD_OT_set_language(bpy.types.Operator):
    bl_idname = "easymold.set_language"
    bl_label = "Switch Language"
    bl_description = "Switch EasyMold interface language between Türkçe and English"

    lang: bpy.props.EnumProperty(
        items=[('TR', "Türkçe", ""), ('EN', "English", ""), ('AUTO', "Auto", "")],
        default='TR',
    )

    def execute(self, context):
        set_language(self.lang)
        for area in context.screen.areas:
            area.tag_redraw()
        return {'FINISHED'}


classes = (
    EasyMoldPreferences,
    EASYMOLD_OT_set_language,
)

# Also register standard Blender translations for tr_TR so native panel headers & tooltips translate when
# Blender's own language is Turkish.
_BL_TRANSLATIONS = {
    "tr_TR": {("*", k): v for k, v in TR.items()},
}


def register():
    for cls in classes:
        try:
            bpy.utils.register_class(cls)
        except ValueError:
            pass
    try:
        bpy.app.translations.register(__name__, _BL_TRANSLATIONS)
    except ValueError:
        pass


def unregister():
    try:
        bpy.app.translations.unregister(__name__)
    except Exception:
        pass
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
