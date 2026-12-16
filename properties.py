# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

import bpy
from . import i18n

# Distances are plain scene units. STL files exported in millimeters import
# at 1 unit = 1 mm, so the defaults below are chosen in millimeters.

# Module-level cached enum item tuples (Blender requires dynamic enum callbacks to keep references alive).
_ENUM_ITEMS = {
    'mold_type': (
        [
            ('SILICONE_BOX', "Silicone Mold: Box",
             "Printable box + base to pour a block silicone mold around the master (e.g. a candle)"),
            ('SILICONE_SHELL', "Silicone Mold: Shell",
             "Printable shell that follows the master's shape to pour a thin silicone mold and save silicone"),
            ('SILICONE_TWO_PART', "Silicone Mold: 2-Part",
             "Printable frame + parting board to pour a silicone mold in two halves, for masters with no flat "
             "side (figures, balls): pour one half, flip, remove the board, pour the other"),
            ('DIRECT', "Direct Mold (Cast Part)",
             "Printable block mold to cast the object itself in silicone (e.g. a hot end sock)"),
        ],
        [
            ('SILICONE_BOX', "Silikon Kalıp: Kutu",
             "Model etrafına blok silikon kalıp dökmek için kutu ve taban (ör. mum, sabun)"),
            ('SILICONE_SHELL', "Silikon Kalıp: Kabuk",
             "Modelin şeklini takip ederek silikon tasarrufu sağlayan ince kabuk kalıp"),
            ('SILICONE_TWO_PART', "Silikon Kalıp: 2 Parçalı",
             "Düz tabanı olmayan modeller (figür, küre vb.) için çerçeve ve ayırma plakası"),
            ('DIRECT', "Doğrudan Kalıp (Döküm Parçası)",
             "Nesnenin kendisini doğrudan silikonla dökmek için yazdırılabilir blok kalıp"),
        ],
    ),
    'repair_mode': (
        [
            ('CLEAN', "Clean", "Merge duplicate vertices and fill holes in the surface"),
            ('REMESH', "Rebuild", "Clean, then rebuild a watertight surface with voxels (for broken or "
                                  "self-intersecting meshes; uses the Resolution setting)"),
            ('NONE', "None", "Use the object as it is"),
        ],
        [
            ('CLEAN', "Temizle", "Çift köşeleri birleştir ve yüzeydeki delikleri kapat"),
            ('REMESH', "Yeniden Oluştur", "Bozuk veya kendiyle kesişen modeller için su geçirmez voxel yüzey oluştur"),
            ('NONE', "Yok", "Modeli olduğu gibi kullan"),
        ],
    ),
    'clamp_method': (
        [
            ('SCREW', "Screws", "Tabs with bolt holes and nut traps"),
            ('CLIP', "Clips", "Flanges along the splits and around the base to grip with binder clips"),
            ('BAND', "Elastic Bands", "Grooves that keep rubber bands in place "
                                      "(box and direct molds; can't hold the base of a shell mold)"),
            ('NONE', "None", "Nothing: use your own clamps or tape"),
        ],
        [
            ('SCREW', "Cıvata / Vida", "Cıvata delikleri ve somun yuvaları"),
            ('CLIP', "Klips / Mandal", "Kıskaç mandal tutturmak için flanşlar"),
            ('BAND', "Lastik Bant", "Lastik bantların kaymaması için oluklar"),
            ('NONE', "Yok", "Kendi mengenelerinizi veya bandınızı kullanın"),
        ],
    ),
    'split_axis': (
        [('X', "X (Left/Right)", ""), ('Y', "Y (Front/Back)", ""), ('Z', "Z (Top/Bottom)", "")],
        [('X', "X (Sol/Sağ)", ""), ('Y', "Y (Ön/Arka)", ""), ('Z', "Z (Üst/Alt)", "")],
    ),
    'mold_parts': (
        [
            ('1', "1 Part", "No split (direct mold: open top)"),
            ('2', "2 Parts", "Single split"),
            ('4', "4 Parts", "Split along two perpendicular planes (a shell mold always uses X and Y)"),
            ('CUSTOM', "Multi-Grid (N)", "Split into any X × Y × Z grid (6, 8, 12, 24+ pieces for complex models)"),
        ],
        [
            ('1', "1 Parça", "Kesim yok (doğrudan kalıp: üstü açık)"),
            ('2', "2 Parça", "Tek kesim düzlemi"),
            ('4', "4 Parça", "İki dik kesim düzlemi (kabuk kalıpta X ve Y)"),
            ('CUSTOM', "Çoklu (N Parça)", "İstediğiniz sayıda X × Y × Z kalıp parçası (6, 8, 12, 24+ parça)"),
        ],
    ),
    'layer_slice_axis': (
        [
            ('Z', "Z (Print Layers)", "Inspect layer-by-layer from bottom to top like a 3D printer slicer"),
            ('X', "X (Cross-Section)", "Slice along X to inspect internal cavities and channels"),
            ('Y', "Y (Cross-Section)", "Slice along Y to inspect internal cavities and channels"),
        ],
        [
            ('Z', "Z (Baskı Katmanları)", "3D yazıcı dilimleyicisi gibi alttan üste katman katman incele"),
            ('X', "X (Kesit)", "İç boşlukları ve kanalları görmek için X boyunca kesit al"),
            ('Y', "Y (Kesit)", "İç boşlukları ve kanalları görmek için Y boyunca kesit al"),
        ],
    ),
    'bolt_hole_type': (
        [('THROUGH', "Through-Hole (Nut)", "Full through-hole with nut/washer on the exit side"),
         ('BLIND', "Blind / Threaded", "Blind hole with thread or heat-set insert")],
        [('THROUGH', "Boydan Boya (Somunlu)", "Karşı tarafta somun/pul ile boydan boya saplama deliği"),
         ('BLIND', "Kör / Dişli Delik", "Dişli veya ısıtmalı burç (insert) için kör delik")],
    ),
    'mold_material': (
        [('PLA', "PLA (3D Print)", "PLA rigid plastic (HDT ~55°C, min wall 2.4mm)"),
         ('PETG', "PETG (3D Print)", "PETG tough plastic (HDT ~72°C, min wall 2.4mm)"),
         ('ABS', "ABS (3D Print)", "ABS heat-resistant plastic (HDT ~95°C, min wall 2.2mm)"),
         ('ASA', "ASA (3D Print)", "ASA UV/heat-resistant plastic (HDT ~98°C, min wall 2.2mm)"),
         ('UV_RESIN', "Standard UV Resin (SLA)", "Standard photopolymer resin (HDT ~60°C, min wall 2.5mm)"),
         ('TOUGH_RESIN', "Tough Resin (SLA)", "Engineering tough resin (HDT ~80°C, min wall 2.0mm)"),
         ('CUSTOM', "Custom Mold Material", "User-defined 3D-printed mold material")],
        [('PLA', "PLA (3D Baskı)", "PLA rijit plastik (~55°C, min duvar 2.4mm)"),
         ('PETG', "PETG (3D Baskı)", "PETG sağlam plastik (~72°C, min duvar 2.4mm)"),
         ('ABS', "ABS (3D Baskı)", "ABS ısıya dayanıklı plastik (~95°C, min duvar 2.2mm)"),
         ('ASA', "ASA (3D Baskı)", "ASA UV/ısı dayanımlı plastik (~98°C, min duvar 2.2mm)"),
         ('UV_RESIN', "Standart UV Reçine (SLA)", "Standart SLA reçine (~60°C, min duvar 2.5mm)"),
         ('TOUGH_RESIN', "Tough Reçine (SLA)", "Mühendislik SLA reçine (~80°C, min duvar 2.0mm)"),
         ('CUSTOM', "Özel Kalıp Malzemesi", "Kullanıcı tanımlı kalıp malzemesi")],
    ),
    'cast_material': (
        [('EPOXY', "Epoxy Resin", "Epoxy casting resin (~900 cP, high bubble tendency, exothermic)"),
         ('PLASTER', "Plaster / Gypsum", "Casting plaster (~1800 cP, thick, needs wider sprue)"),
         ('WAX', "Casting Wax / Candle", "Hot melted wax (~72°C pour temp, 2.2% shrinkage)"),
         ('CUSTOM', "Custom Cast Material", "User-defined casting material")],
        [('EPOXY', "Epoksi Reçine", "Epoksi döküm reçinesi (~900 cP, kabarcık riski yüksek, ekzotermik)"),
         ('PLASTER', "Alçı / Döküm Alçısı", "Döküm alçısı (~1800 cP, koyu kıvam, geniş döküm kanalı gerekir)"),
         ('WAX', "Mum / Döküm Mumu", "Sıcak erimiş mum (~72°C döküm sıcaklığı, %2.2 çekme)"),
         ('CUSTOM', "Özel Döküm Malzemesi", "Kullanıcı tanımlı döküm malzemesi")],
    ),
    'manufacturing_profile': (
        [
            ('RIGID_TWO_PART', "Rigid 2-Part Mold",
             "Rigid plastic/metal 2-part mold: zero geometric penetration allowed along pull path"),
            ('RIGID_MULTI_PART', "Rigid Multi-Part Mold",
             "Rigid multi-part mold (4, 8, 12+ pieces): zero penetration, solved with disassembly order"),
            ('FLEXIBLE_SILICONE', "Flexible Silicone Mold",
             "Elastic silicone mold: bounded approximate stretch allowed (non-FEA estimate)"),
            ('CUT_SILICONE', "Cut-to-Open Silicone Mold",
             "Silicone mold opened via a release slit: recommends cut-line along locked regions"),
            ('REINFORCED_MOLD', "Reinforced Mother + Silicone",
             "Rigid outer mother shell (zero penetration) + flexible silicone inner liner"),
        ],
        [
            ('RIGID_TWO_PART', "Rijit 2 Parçalı Kalıp",
             "Sert 2 parçalı kalıp: çekme yolu boyunca hiçbir geometrik çarpışmaya izin verilmez"),
            ('RIGID_MULTI_PART', "Rijit Çok Parçalı Kalıp",
             "Sert çok parçalı kalıp (4, 8, 12+ parça): çarpışmasız sökme sırası ile doğrulanır"),
            ('FLEXIBLE_SILICONE', "Esnek Silikon Kalıp",
             "Esnek silikon kalıp: belirlenen sınıra kadar yaklaşık esneme analizi (kesin FEA değil)"),
            ('CUT_SILICONE', "Kesilerek Açılan Silikon",
             "Kilitli bölgelerden kesme hattı açılarak çıkarılan silikon kalıp"),
            ('REINFORCED_MOLD', "Takviyeli Kalıp (Kabuk+Silikon)",
             "Dış kabuk rijit (çarpışmasız), iç silikon astar esnek olarak ayrı doğrulanır"),
        ],
    ),
    'sealing_type': (
        [
            ('NONE', "None", "Flat split faces without a sealing channel"),
            ('GROOVE', "Gasket Groove",
             "Cut a continuous channel on both halves for a silicone cord, O-ring, or clay gasket"),
            ('TONGUE_GROOVE', "Tongue & Groove",
             "Interlocking raised ridge on one half and matching groove on the other to block leaks"),
        ],
        [
            ('NONE', "Yok", "Sızdırmazlık kanalı olmadan düz kesim yüzeyi"),
            ('GROOVE', "Conta Oluğu",
             "Silikon fitil, O-ring veya kil conta yerleştirmek için her iki yarıya sürekli oluk aç"),
            ('TONGUE_GROOVE', "Geçmeli Dudak",
             "Sıvı sızmasını engellemek için bir yarıya çıkıntı, diğerine toleranslı oluk oluştur"),
        ],
    ),
    'key_shape': (
        [
            ('SPHERE', "Sphere", "Half-sphere bumps"),
            ('TAPERED', "Tapered Peg", "Cone-shaped pegs, easier to fit and print"),
        ],
        [
            ('SPHERE', "Küre", "Yarım küre hizalama pimleri"),
            ('TAPERED', "Konik Pim", "Kolay oturan ve kolay basılan konik pimler"),
        ],
    ),
    'pour_style': (
        [
            ('FUNNEL', "Sprue Funnel", "Raised funnel (sprue cup) on top of the mold: easier to pour and keeps a reserve"),
            ('HOLE', "Straight Hole", "Plain cylindrical hole"),
        ],
        [
            ('FUNNEL', "Döküm Hunisi", "Kalıp üstünde kolay döküm ve rezerv sağlayan yükseltilmiş huni"),
            ('HOLE', "Düz Delik", "Pahlı düz silindirik döküm deliği"),
        ],
    ),
    'pour_entry': (
        [
            ('BOTTOM', "Parting Line, Bottom",
             "A channel runs down a split plane beside the part and enters it low on its side: it fills from below "
             "(fewer bubbles, the air leaves through the vents on top) and the mark is on the seam the mold leaves "
             "anyway"),
            ('TOP', "Top", "Straight down into the top of the part (marks its top)"),
        ],
        [
            ('BOTTOM', "Ayırma Çizgisi (Alttan)",
             "Kanal kesim düzleminden aşağı inip parçaya alttan girer: hava kabarcığı azalır, iz dikiş hattında kalır"),
            ('TOP', "Üstten", "Doğrudan parçanın üstünden aşağı doğru giriş"),
        ],
    ),
    'vent_route': (
        [
            ('STRAIGHT', "Straight", "Straight up from the part"),
            ('AWAY', "Away from Part", "Leans away where a straight vent would run close beside the part (e.g. "
                                       "next to a thin wall), so it doesn't leave a groove along its side"),
        ],
        [
            ('STRAIGHT', "Düz Yukarı", "Parçadan dikey olarak yukarı çıkar"),
            ('AWAY', "Parçadan Uzaklaşan", "İnce duvarların yanından geçerken parçadan dışa doğru eğilir"),
        ],
    ),
    'mix_by': (
        [
            ('WEIGHT', "Weight", "The A:B ratio is by weight (grams)"),
            ('VOLUME', "Volume", "The A:B ratio is by volume (ml)"),
        ],
        [
            ('WEIGHT', "Ağırlık (g)", "A:B oranı ağırlıkça (gram)"),
            ('VOLUME', "Hacim (ml)", "A:B oranı hacimce (ml)"),
        ],
    ),
    'tray_arrange': (
        [
            ('ROW', "Row", "Side by side in a row, lined up so the mold works for all of them"),
            ('GRID', "Grid", "In a compact grid (molds that are not split; otherwise a row)"),
            ('KEEP', "As Placed", "Where they are in the scene (they must not touch)"),
        ],
        [
            ('ROW', "Sıra", "Yan yana tek sıra halinde diz"),
            ('GRID', "Izgara", "Kompakt ızgara düzeninde diz"),
            ('KEEP', "Olduğu Gibi", "Sahnedeki mevcut konumlarını koru"),
        ],
    ),
}


def _enum_cb(key):
    en_items, tr_items = _ENUM_ITEMS[key]
    def _items(self, context):
        return tr_items if i18n.is_tr() else en_items
    return _items


def _poll_mesh(self, obj):
    return obj.type == 'MESH'


class EasyMoldProperties(bpy.types.PropertyGroup):
    mold_type: bpy.props.EnumProperty(
        name="Mold Type",
        description="Select the type of mold to generate",
        items=_enum_cb('mold_type'),
        default=0,
    )

    # --- Silicone mold (mold for the mold) ---
    silicone_thickness: bpy.props.FloatProperty(
        name="Silicone Thickness",
        description="Thickness of the silicone layer around the master",
        default=5.0, min=0.5, soft_max=50.0,
    )
    wall_thickness: bpy.props.FloatProperty(
        name="Wall Thickness",
        description="Thickness of the printed walls that contain the silicone",
        default=3.0, min=0.4, soft_max=20.0,
    )
    base_thickness: bpy.props.FloatProperty(
        name="Base Thickness",
        description="Thickness of the printed base plate",
        default=3.0, min=0.4, soft_max=20.0,
    )
    lip_height: bpy.props.FloatProperty(
        name="Lip Height",
        description="Height of the lip/groove that aligns the walls with the base",
        default=2.0, min=0.0, soft_max=10.0,
    )
    include_master: bpy.props.BoolProperty(
        name="Print Master on Base",
        description="Join the object to the base so master and base print as one piece. "
                    "Disable it to glue a physical original instead. The face on -Z becomes the pour opening. "
                    "2-part mold: print the master with its sprue and vents attached (disabled: only the sprue "
                    "and vents, to glue onto the original)",
        default=True,
    )
    repair_mode: bpy.props.EnumProperty(
        name="Repair",
        description="Fix the copy of the object used for the mold (the original is never modified)",
        items=_enum_cb('repair_mode'),
        default=0,
    )
    fill_holes: bpy.props.BoolProperty(
        name="Block Through-Holes",
        description="Close holes that go right through the object (handles, rings) with a thin wall, so "
                    "the silicone doesn't lock around them. Trim the thin flash off the casts afterwards",
        default=True,
    )
    blocker_thickness: bpy.props.FloatProperty(
        name="Blocker Thickness",
        description="Thickness of the walls that close through-holes",
        default=1.0, min=0.3, soft_max=5.0,
    )
    silicone_anchors: bpy.props.BoolProperty(
        name="Silicone Anchors",
        description="Dimples on the inside of the shell: the silicone fills them and always sits back "
                    "in the exact same place",
        default=True,
    )
    analyze_undercuts: bpy.props.BoolProperty(
        name="Analyze Undercuts",
        description="Color the layout master: green releases, yellow has no draft, red is an undercut",
        default=True,
    )
    clamp_method: bpy.props.EnumProperty(
        name="Clamping",
        description="How the mold parts are held together (and to the base) while the material cures",
        items=_enum_cb('clamp_method'),
        default=0,
    )
    bolt_diameter: bpy.props.FloatProperty(
        name="Bolt Diameter",
        description="Diameter of the through-bolts / tie rods holding the mold together (3 = M3, 4 = M4, 6 = M6)",
        default=3.0, min=1.5, max=20.0, soft_max=12.0,
    )
    bolt_clearance: bpy.props.FloatProperty(
        name="Bolt Clearance",
        description="Extra radial clearance added to bolt through-holes so rods/bolts slide in easily (mm)",
        default=0.2, min=0.0, max=2.0, soft_max=1.0,
    )
    bolt_count: bpy.props.IntProperty(
        name="Bolts per Edge",
        description="Number of through-bolts / tie rods along each outer edge of a split plane",
        default=1, min=1, max=50, soft_max=10,
    )
    bolt_head_diameter: bpy.props.FloatProperty(
        name="Head Diameter",
        description="Bolt head diameter for recess/countersink sizing (mm, 0 = auto 1.8×d)",
        default=0.0, min=0.0, max=40.0, soft_max=20.0,
    )
    bolt_washer_diameter: bpy.props.FloatProperty(
        name="Washer Diameter",
        description="Washer outer diameter for bearing stress calculation (mm, 0 = auto 2.1×d)",
        default=0.0, min=0.0, max=50.0, soft_max=25.0,
    )
    bolt_countersink: bpy.props.FloatProperty(
        name="Countersink Depth",
        description="Depth of bolt head / nut pocket (mm, 0 = auto)",
        default=0.0, min=0.0, max=20.0, soft_max=10.0,
    )
    bolt_hole_type: bpy.props.EnumProperty(
        name="Hole Type",
        description="Through-hole with nut or blind/threaded hole",
        items=_enum_cb('bolt_hole_type'),
        default=0,
    )
    bolt_threaded: bpy.props.BoolProperty(
        name="Threaded / Insert",
        description="Hole is threaded or uses a brass heat-set insert instead of a loose nut",
        default=False,
    )
    mold_material: bpy.props.EnumProperty(
        name="Mold Material",
        description="3D-printed mold body material (separate from cast material)",
        items=_enum_cb('mold_material'),
        default=0,
    )
    cast_material: bpy.props.EnumProperty(
        name="Cast Material",
        description="Material poured into the mold (Epoxy, Plaster, Wax, or Custom)",
        items=_enum_cb('cast_material'),
        default=0,
    )
    mold_heat_limit_c: bpy.props.FloatProperty(
        name="Mold Heat Limit (°C)",
        description="Custom heat distortion temperature override for mold material (0 = profile default)",
        default=0.0, min=0.0, max=250.0, soft_max=120.0,
    )
    mold_min_wall_mm: bpy.props.FloatProperty(
        name="Min Wall Override (mm)",
        description="Custom minimum wall thickness threshold (0 = profile default)",
        default=0.0, min=0.0, max=20.0, soft_max=8.0,
    )
    cast_viscosity_cp: bpy.props.FloatProperty(
        name="Cast Viscosity (cP)",
        description="Custom viscosity override for cast material (0 = profile default)",
        default=0.0, min=0.0, max=50000.0, soft_max=5000.0,
    )
    cast_pour_temp_c: bpy.props.FloatProperty(
        name="Pour Temp (°C)",
        description="Custom pouring temperature override (0 = profile default)",
        default=0.0, min=0.0, max=200.0, soft_max=100.0,
    )
    casting_pressure_bar: bpy.props.FloatProperty(
        name="Casting Pressure (bar)",
        description="Estimated internal casting pressure (0.15 bar = gravity pour, 2-4 bar = pressure pot / wax injection)",
        default=0.2, min=0.01, max=20.0, soft_max=5.0, precision=2,
    )
    bolt_preload_n: bpy.props.FloatProperty(
        name="Bolt Preload (N)",
        description="Estimated clamping force per bolt/stud (N; typical M3/M4 hand-tight printed mold = 120-250 N)",
        default=150.0, min=10.0, max=5000.0, soft_max=800.0,
    )
    key_asymmetric: bpy.props.BoolProperty(
        name="Asymmetric Keys (Poka-Yoke)",
        description="Offset one alignment key so the mold halves cannot be assembled backwards",
        default=True,
    )
    key_length: bpy.props.FloatProperty(
        name="Key Length",
        description="Protrusion length of alignment keys (mm, 0 = auto from radius)",
        default=0.0, min=0.0, max=30.0, soft_max=12.0,
    )
    clip_size: bpy.props.FloatProperty(
        name="Clip Size",
        description="Width of the binder clips (15, 19, 25, 32 mm...): sets how thick the flanges can be "
                    "so the clip still closes on them",
        default=25.0, min=10.0, soft_max=51.0,
    )
    band_width: bpy.props.FloatProperty(
        name="Band Width",
        description="Width of the rubber bands (the grooves are a bit wider)",
        default=6.0, min=1.0, soft_max=20.0,
    )
    shrinkage: bpy.props.FloatProperty(
        name="Shrinkage",
        description="How much the cast material shrinks as it sets: the master is enlarged so the copies come "
                    "out at the original size (resin ~0.5-2%, wax ~1-3%, silicone ~0.1%). Recreate the layout "
                    "after changing it",
        default=0.0, min=0.0, max=20.0, soft_max=5.0, subtype='PERCENTAGE', precision=2,
    )
    auto_orient: bpy.props.BoolProperty(
        name="Auto Orient",
        description="Rotate the object so its largest flat face rests on the base "
                    "(for a 1-part direct mold, faces up as the open side). The original is not modified",
        default=True,
    )
    flat_base: bpy.props.BoolProperty(
        name="Flat Pour Opening",
        description="If the bottom of the object is not flat, add a pour plug under it so it prints flat on the base "
                    "and leaves a flat pour opening in the silicone",
        default=True,
    )
    plug_height: bpy.props.FloatProperty(
        name="Plug Height",
        description="Height of the pour plug between the base and the object",
        default=5.0, min=0.5, soft_max=30.0,
    )
    plug_min_width: bpy.props.FloatProperty(
        name="Min Opening Width",
        description="Minimum width of the flat pour opening",
        default=10.0, min=1.0, soft_max=50.0,
    )
    voxel_size: bpy.props.FloatProperty(
        name="Resolution",
        description="Voxel size used to compute the offset surfaces (smaller = more detail, slower)",
        default=0.5, min=0.05, soft_max=5.0,
    )
    parting_auto: bpy.props.BoolProperty(
        name="Auto Parting Line",
        description="Put the parting line (where the two silicone halves meet) at the widest section of the master",
        default=True,
    )
    parting_height: bpy.props.FloatProperty(
        name="Parting Height",
        description="Height of the parting line, from the bottom (0%) to the top (100%) of the master",
        default=50.0, min=5.0, max=95.0, subtype='PERCENTAGE',
    )
    fast_surfaces: bpy.props.BoolProperty(
        name="Fast Surfaces",
        description="Build the shell and silicone surfaces with big faces where they are nearly flat: about 20 times "
                    "fewer faces and much faster, with ~0.1 mm of error. Disable for the exact voxel surface",
        default=True,
    )
    flange_width: bpy.props.FloatProperty(
        name="Flange Width",
        description="Width of the flanges along the splits of a shell (hold the keys, bolts and clips) and, "
                    "with clips, of the flange around the foot of the mold",
        default=8.0, min=0.0, soft_max=30.0,
    )
    flange_thickness: bpy.props.FloatProperty(
        name="Flange Thickness",
        description="Thickness of the flange on each half",
        default=3.0, min=0.4, soft_max=15.0,
    )

    # --- Several objects in one mold (tray) ---
    tray_arrange: bpy.props.EnumProperty(
        name="Arrange",
        description="How several selected objects are placed in one mold (the active object stays where it is)",
        items=_enum_cb('tray_arrange'),
        default=0,
    )
    tray_gap: bpy.props.FloatProperty(
        name="Spacing",
        description="Closest distance between the objects' surfaces (mold material between their cavities, at "
                    "least 1 mm). In a shell mold, between their silicone layers: 0 = the silicone of one touches "
                    "the silicone of the next; negative = they share silicone, down to minus the silicone "
                    "thickness",
        default=10.0, min=-50.0, soft_min=-10.0, soft_max=50.0,
    )

    # --- Direct mold ---
    simple_mode: bpy.props.BoolProperty(
        name="Kolay Mod",
        description="Sadece temel Kalıp Sihirbazı arayüzünü göster (kapalıysa tüm gelişmiş mühendislik panelleri görünür)",
        default=True,
        update=lambda self, ctx: _on_simple_mode_update(self, ctx),
    )
    wizard_cast_preset: bpy.props.EnumProperty(
        name="Döküm Malzemesi",
        description="Kalıba dökeceğiniz malzemeye göre duvar, kanal ve büzülme payını otomatik ayarlar",
        items=[
            ('SILICONE_TIN', "Kalay Silikon (OOMOO / RTV-2)", "Genel amaçlı RTV-2 / kalay kürlü silikon"),
            ('SILICONE_PLATINUM', "Platin Silikon (Dragon Skin)", "Yüksek dayanımlı platin kürlü silikon (SLA uyarısı dahil)"),
            ('RESIN_EPOXY', "Epoksi / Poliüretan Reçine", "Düşük viskoziteli döküm reçinesi"),
            ('PLASTER_CONCRETE', "Alçı / Beton / Taş Tozu", "Geniş dolum kanallı ağır harç dökümü"),
            ('WAX_SOAP', "Mum / Sabun", "Düşük basınçlı mum ve sabun dökümü"),
        ],
        default='RESIN_EPOXY',
    )
    wizard_printer_profile: bpy.props.EnumProperty(
        name="3D Yazıcı",
        description="Yazıcı tablasına göre sığma kontrolü ve pim toleransı (0.15-0.30 mm) otomatik ayarlanır",
        items=[
            ('BAMBU_256', "Bambu Lab A1/P1S/X1C (256 mm)", "256×256×256 mm FDM tabla, 0.25 mm tolerans"),
            ('PRUSA_MK4', "Prusa MK4 (250×210 mm)", "250×210×220 mm FDM tabla, 0.25 mm tolerans"),
            ('ENDER_220', "Creality Ender 3 / K1 (220 mm)", "220×220×250 mm FDM tabla, 0.30 mm tolerans"),
            ('SLA_RESIN', "SLA / MSLA Reçine (192×120 mm)", "192×120×200 mm SLA tabla, 0.15 mm tolerans"),
            ('CUSTOM', "Özel Yazıcı", "Varsayılan 220×220×250 mm profil"),
        ],
        default='BAMBU_256',
    )
    wizard_part_count: bpy.props.EnumProperty(
        name="Parça Sayısı",
        description="Otomatik kalıp üretiminde hedef parça sayısı (Otomatik dışındaki seçimler birebir uygulanır)",
        items=[
            ('AUTO', "Otomatik", "Model analizine göre parça sayısını Maks Parça sınırına kadar otomatik seç"),
            ('2', "2 Parça", "Klasik 2 parçalı kalıp"),
            ('4', "4 Parça (2×2)", "4 parçalı bölünmüş kalıp"),
            ('6', "6 Parça (2×3)", "6 parçalı bölünmüş kalıp"),
            ('9', "9 Parça (3×3 Alt/Orta/Üst)", "Alt, Orta ve Üst olarak 3 katman × 3 sütun = 9 parçalı kalıp"),
            ('CUSTOM_XYZ', "Özel X×Y×Z", "X, Y ve Z eksenlerinde belirlediğiniz parça sayısını birebir uygula"),
            ('8', "8 Parça (2×2×2)", "8 parçalı (2×2×2) bölünmüş kalıp"),
        ],
        default='AUTO',
    )
    draft_parts_x: bpy.props.IntProperty(
        name="X Parça",
        description="X eksenindeki kalıp parça sayısı (ör. 6)",
        default=3, min=1, max=12,
    )
    draft_parts_y: bpy.props.IntProperty(
        name="Y Parça",
        description="Y eksenindeki kalıp parça sayısı (ör. 3)",
        default=2, min=1, max=12,
    )
    draft_parts_z: bpy.props.IntProperty(
        name="Z Parça",
        description="Z eksenindeki kalıp parça sayısı (ör. 3)",
        default=1, min=1, max=12,
    )
    pin_shape: bpy.props.EnumProperty(
        name="Hizalama Pimi Şekli",
        description="Kalıp parçaları arasındaki erkek/dişi hizalama pimlerinin geometrisi",
        items=[
            ('CONICAL', "Konik (Honik)", "Kendinden merkezlemeli konik pim + toleranslı yuva"),
            ('CYLINDER', "Silindir", "Düz silindirik pim + toleranslı yuva"),
            ('SPHERE', "Küre", "Yarım küre hizalama pimi + küresel yuva"),
            ('SQUARE', "Kare", "Dönmeyi engelleyen kare prizma pim + kare yuva"),
            ('NONE', "Yok (Pimsiz)", "Hizalama pimi oluşturma"),
        ],
        default='CONICAL',
    )
    tier_bottom_height_pct: bpy.props.FloatProperty(
        name="Alt Yükseklik (%)",
        description="9 parçalı kalıpta Alt katmanın dikey yükseklik oranı (%)",
        default=33.3, min=10.0, max=80.0, subtype='PERCENTAGE',
    )
    tier_bottom_thickness_mm: bpy.props.FloatProperty(
        name="Alt Kalınlık (mm)",
        description="Alt bölgenin toplam Y kalınlığı (mm; 0 = otomatik model marjı)",
        default=0.0, min=0.0, max=500.0, soft_max=150.0,
    )
    tier_bottom_width_mm: bpy.props.FloatProperty(
        name="Alt Genişlik (mm)",
        description="Alt bölgenin toplam X genişliği (mm; 0 = otomatik model marjı)",
        default=0.0, min=0.0, max=1000.0, soft_max=300.0,
    )
    tier_middle_height_pct: bpy.props.FloatProperty(
        name="Orta Yükseklik (%)",
        description="9 parçalı kalıpta Orta katmanın dikey yükseklik oranı (%)",
        default=33.4, min=10.0, max=80.0, subtype='PERCENTAGE',
    )
    tier_middle_thickness_mm: bpy.props.FloatProperty(
        name="Orta Kalınlık (mm)",
        description="Orta bölgenin toplam Y kalınlığı (mm; 0 = otomatik model marjı)",
        default=0.0, min=0.0, max=500.0, soft_max=150.0,
    )
    tier_middle_width_mm: bpy.props.FloatProperty(
        name="Orta Genişlik (mm)",
        description="Orta bölgenin toplam X genişliği (mm; 0 = otomatik model marjı)",
        default=0.0, min=0.0, max=1000.0, soft_max=300.0,
    )
    tier_top_height_pct: bpy.props.FloatProperty(
        name="Üst Yükseklik (%)",
        description="9 parçalı kalıpta Üst katmanın dikey yükseklik oranı (%)",
        default=33.3, min=10.0, max=80.0, subtype='PERCENTAGE',
    )
    tier_top_thickness_mm: bpy.props.FloatProperty(
        name="Üst Kalınlık (mm)",
        description="Üst bölgenin toplam Y kalınlığı (mm; 0 = otomatik model marjı)",
        default=0.0, min=0.0, max=500.0, soft_max=150.0,
    )
    tier_top_width_mm: bpy.props.FloatProperty(
        name="Üst Genişlik (mm)",
        description="Üst bölgenin toplam X genişliği (mm; 0 = otomatik model marjı)",
        default=0.0, min=0.0, max=1000.0, soft_max=300.0,
    )
    margin: bpy.props.FloatProperty(
        name="Block Margin",
        description="Thickness of mold material between the object's bounding box and the outside of the block",
        default=10.0, min=1.0, soft_max=50.0,
    )
    core_object: bpy.props.PointerProperty(
        name="Core",
        description="Optional mesh that fills the hollow inside the part (e.g. a heater block shape). "
                    "It becomes a separate printed core; let it stick out of the block so it can be held",
        type=bpy.types.Object,
        poll=_poll_mesh,
    )
    curved_parting: bpy.props.BoolProperty(
        name="Curved Parting",
        description="Split along the object's outline instead of a flat plane: the parting surface follows its "
                    "widest edge as seen from the way the mold opens and flattens out toward the outside (keys, "
                    "bolts and clips stay on a flat rim). Editable in the layout. Direct molds in 2 parts and "
                    "2-part silicone molds",
        default=False,
    )
    auto_core: bpy.props.BoolProperty(
        name="Auto Core",
        description="Find the hollows of the part that the opened block can't let go of (like the inside of a "
                    "sock) and make a printed core for each, flush with the outside of the block and held by "
                    "key pegs. Needs a mold in 2 or 4 parts; not used when a Core object is set",
        default=False,
    )

    # --- Splitting ---
    split_axis: bpy.props.EnumProperty(
        name="Split Axis",
        description="Axis perpendicular to the main split plane",
        items=_enum_cb('split_axis'),
        default=0,
    )
    mold_parts: bpy.props.EnumProperty(
        name="Parts",
        description="Number of parts for the mold",
        items=_enum_cb('mold_parts'),
        default=1,
    )
    split_offset: bpy.props.FloatProperty(
        name="Split Position (%)",
        description="Shift the main split plane away from the center (-90% to +90% of the object width)",
        default=0.0, min=-90.0, max=90.0, soft_min=-80.0, soft_max=80.0, subtype='PERCENTAGE', precision=1,
    )
    split_offset_2: bpy.props.FloatProperty(
        name="2nd Split Position (%)",
        description="Shift the second split plane away from the center in 4-part molds (-90% to +90%)",
        default=0.0, min=-90.0, max=90.0, soft_min=-80.0, soft_max=80.0, subtype='PERCENTAGE', precision=1,
    )
    cuts_x: bpy.props.IntProperty(
        name="Cuts X",
        description="Number of split cuts along X (0 = no cut, 1 = 2 slices, 2 = 3 slices...)",
        default=1, min=0, max=6,
    )
    cuts_y: bpy.props.IntProperty(
        name="Cuts Y",
        description="Number of split cuts along Y (0 = no cut, 1 = 2 slices, 2 = 3 slices...)",
        default=1, min=0, max=6,
    )
    cuts_z: bpy.props.IntProperty(
        name="Cuts Z",
        description="Number of horizontal split cuts along Z (0 = no cut, 1 = 2 layers, 2 = 3 layers...)",
        default=1, min=0, max=6,
    )

    # --- Sealing & Easy Demolding ---
    sealing_type: bpy.props.EnumProperty(
        name="Sealing Layer",
        description="Leak-prevention seal along the split seam around the cavity",
        items=_enum_cb('sealing_type'),
        default=2,
    )
    sealing_width: bpy.props.FloatProperty(
        name="Sealing Width",
        description="Width of the sealing groove or interlocking tongue (mm)",
        default=2.0, min=0.8, soft_max=6.0,
    )
    sealing_depth: bpy.props.FloatProperty(
        name="Sealing Depth",
        description="Depth of the sealing groove or height of the interlocking tongue (mm)",
        default=1.2, min=0.4, soft_max=4.0,
    )
    use_pry_slots: bpy.props.BoolProperty(
        name="Pry Slots (Easy Open)",
        description="Cut recessed pry notches along the outer split seam so you can open the mold cleanly "
                    "with a flat screwdriver or spatula without damaging the cavity",
        default=False,
    )
    pry_slot_width: bpy.props.FloatProperty(
        name="Pry Slot Width",
        description="Width of each pry slot along the outer seam (mm)",
        default=12.0, min=4.0, soft_max=30.0,
    )
    pry_slot_depth: bpy.props.FloatProperty(
        name="Pry Slot Depth",
        description="Depth of each pry slot into the outer edge of the mold (mm)",
        default=3.0, min=1.0, soft_max=8.0,
    )

    use_keys: bpy.props.BoolProperty(
        name="Registration Keys",
        description="Add pegs and holes to align the mold parts",
        default=True,
    )
    key_shape: bpy.props.EnumProperty(
        name="Key Shape",
        items=_enum_cb('key_shape'),
        default=0,
    )
    key_radius: bpy.props.FloatProperty(
        name="Key Radius",
        description="Radius of the registration keys (0 = automatic from the wall/flange size)",
        default=0.0, min=0.0, soft_max=15.0,
    )
    key_tolerance: bpy.props.FloatProperty(
        name="Key Tolerance",
        description="Clearance added to the key holes so printed parts fit",
        default=0.2, min=0.0, soft_max=1.0,
    )

    use_sprues: bpy.props.BoolProperty(
        name="Pour Hole & Vents",
        description="Cut a pouring hole on the split line at the highest point, and air vents at other high points",
        default=True,
    )
    pour_style: bpy.props.EnumProperty(
        name="Pour Hole Style",
        items=_enum_cb('pour_style'),
        default=0,
    )
    pour_entry: bpy.props.EnumProperty(
        name="Pour Entry",
        description="Where the material enters the cast part (direct mold)",
        items=_enum_cb('pour_entry'),
        default=0,
    )
    sprue_height: bpy.props.FloatProperty(
        name="Sprue Height",
        description="How far the funnel rises above the mold (0 = funnel cut into the mold surface)",
        default=10.0, min=0.0, soft_max=40.0,
    )
    funnel_width: bpy.props.FloatProperty(
        name="Funnel Top Radius",
        description="Top opening radius of the pour funnel (0 = automatic from pour hole radius and funnel height)",
        default=0.0, min=0.0, soft_max=30.0,
    )
    sprue_radius: bpy.props.FloatProperty(
        name="Pour Hole Radius",
        description="Radius of the pouring hole",
        default=3.0, min=0.3, soft_max=15.0,
    )
    vent_radius: bpy.props.FloatProperty(
        name="Vent Radius",
        description="Radius of the air vents (small: they only let the air out)",
        default=1.5, min=0.3, soft_max=5.0,
    )
    vent_count: bpy.props.IntProperty(
        name="Vents",
        description="Number of air vents",
        default=2, min=0, max=8,
    )
    pour_tip: bpy.props.FloatProperty(
        name="Entry Tip",
        description="Radius of the pour hole or channel where it touches the cast part, narrowing in a short cone: a "
                    "smaller mark on the part (0 = as wide as the hole)",
        default=0.0, min=0.0, soft_max=3.0,
    )
    vent_tip: bpy.props.FloatProperty(
        name="Vent Tip",
        description="Radius of the vents where they touch the cast part, narrowing in a short cone: a smaller mark "
                    "(0 = as wide as the vent)",
        default=0.0, min=0.0, soft_max=2.0,
    )
    vent_route: bpy.props.EnumProperty(
        name="Vent Path",
        description="How the vents go up from the part (direct mold)",
        items=_enum_cb('vent_route'),
        default=0,
    )

    # --- Output ---
    boolean_solver: bpy.props.EnumProperty(
        name="Boolean Solver",
        items=[
            ('AUTO', "Auto", "Manifold if the object is closed, Exact otherwise"),
            ('EXACT', "Exact", "Slow but tolerant"),
            ('MANIFOLD', "Manifold", "Much faster and cleaner, requires a closed (manifold) mesh"),
        ],
        default='AUTO',
    )
    explode: bpy.props.BoolProperty(
        name="Separate Parts",
        description="Move the parts apart so they are easy to see",
        default=True,
    )

    # --- Material calculator ---
    silicone_density: bpy.props.FloatProperty(
        name="Density", description="Density of the mixed silicone (g/ml); most are 1.05 - 1.2",
        default=1.1, min=0.1, soft_max=3.0, precision=2,
    )
    mix_a: bpy.props.FloatProperty(
        name="A", description="Parts of component A in the mix", default=1.0, min=0.0, soft_max=100.0,
    )
    mix_b: bpy.props.FloatProperty(
        name="B", description="Parts of component B (catalyst) in the mix", default=1.0, min=0.0, soft_max=100.0,
    )
    mix_by: bpy.props.EnumProperty(
        name="Mix By",
        items=_enum_cb('mix_by'),
        default=0,
    )
    silicone_price: bpy.props.FloatProperty(
        name="Price / kg", description="Price of 1 kg of silicone (A + B), to estimate the cost (0 = don't show)",
        default=0.0, min=0.0, soft_max=200.0,
    )
    waste: bpy.props.FloatProperty(
        name="Extra", description="Extra to mix for what stays in the cup and on the stick",
        default=10.0, min=0.0, soft_max=50.0, subtype='PERCENTAGE',
    )
    cast_density: bpy.props.FloatProperty(
        name="Cast Density",
        description="Density of what will be cast in the silicone mold (wax ~0.9, soap ~1.05, resin ~1.1, "
                    "plaster ~1.6 g/ml)",
        default=0.9, min=0.1, soft_max=10.0, precision=2,
    )
    cast_price: bpy.props.FloatProperty(
        name="Cast Price / kg", description="Price of 1 kg of the cast material (0 = don't show)",
        default=0.0, min=0.0, soft_max=200.0,
    )

    # --- Print bed ---
    bed_x: bpy.props.FloatProperty(
        name="Bed X", description="Width of the printer's build plate",
        default=220.0, min=20.0, soft_max=500.0,
    )
    bed_y: bpy.props.FloatProperty(
        name="Bed Y", description="Depth of the printer's build plate",
        default=220.0, min=20.0, soft_max=500.0,
    )
    bed_z: bpy.props.FloatProperty(
        name="Height", description="Maximum print height",
        default=250.0, min=20.0, soft_max=500.0,
    )
    split_to_fit: bpy.props.BoolProperty(
        name="Split to Fit",
        description="Cut pieces that don't fit the bed (as they will be printed) in halves, with holes for "
                    "1.75 mm filament pins to line them up when gluing",
        default=False,
    )

    # --- Export ---
    export_format: bpy.props.EnumProperty(
        name="Format",
        items=[
            ('3MF', "3MF", "One file with every piece laid out on the plate (millimeters)"),
            ('STL', "STL", "One file per piece"),
        ],
        default='3MF',
    )
    export_folder: bpy.props.StringProperty(
        name="Folder",
        description="Where the files go (// = next to the .blend file)",
        default="//EasyMold_export",
        subtype='DIR_PATH',
        options={'PATH_SUPPORTS_BLEND_RELATIVE'},
    )
    export_master: bpy.props.BoolProperty(
        name="Include Master",
        description="Also export the (oriented, repaired) master on its own, e.g. to print it separately",
        default=False,
    )

    # --- 3D Printer-Style Layer / Step Inspector ---
    layer_preview_active: bpy.props.BoolProperty(
        name="Layer Inspector",
        description="Slice the generated mold at any print layer (e.g. layer 120) to inspect internal cavities, "
                    "bolt tunnels, vents and walls non-destructively",
        default=False,
        update=lambda self, ctx: _on_layer_update(self, ctx),
    )
    layer_slice_axis: bpy.props.EnumProperty(
        name="Slice Axis",
        description="Axis along which to inspect layers / cross-sections",
        items=_enum_cb('layer_slice_axis'),
        default=0,
        update=lambda self, ctx: _on_layer_update(self, ctx),
    )
    layer_height: bpy.props.FloatProperty(
        name="Layer Height (mm)",
        description="3D printer layer height in mm (e.g. 0.20 mm) used to calculate layer numbers",
        default=0.20, min=0.05, max=2.0, soft_max=0.6, precision=2,
        update=lambda self, ctx: _on_layer_update(self, ctx),
    )
    layer_index: bpy.props.IntProperty(
        name="Layer / Step",
        description="Current print layer number to preview (e.g. 120)",
        default=50, min=1, soft_max=1000,
        update=lambda self, ctx: _on_layer_update(self, ctx),
    )

    # --- Stage 2: Manufacturing Profile & Demolding Simulation ---
    manufacturing_profile: bpy.props.EnumProperty(
        name="Manufacturing Profile",
        description="Physical mold manufacturing profile used by the demolding & collision simulator",
        items=_enum_cb('manufacturing_profile'),
        default=1,
    )
    silicone_max_stretch: bpy.props.FloatProperty(
        name="Max Stretch (mm)",
        description="Approximate maximum overhang depth (mm) the flexible silicone is allowed to stretch over "
                    "(geometric estimate, not FEA)",
        default=3.0, min=0.5, max=15.0, soft_max=8.0,
    )
    silicone_shore_hardness: bpy.props.IntProperty(
        name="Shore A Hardness",
        description="Silicone Shore A hardness (e.g. 15 = soft, 30 = medium, 50 = firm; informational)",
        default=20, min=5, max=70,
    )
    show_demold_overlay: bpy.props.BoolProperty(
        name="Show Demold Overlay",
        description="Draw green/yellow/red pull direction arrows and red collision points in the 3D Viewport",
        default=True,
    )

    # --- Stage 21: Unified Fastener/Vent Diameters & Print-Friendly Exterior Assembly Marks ---
    pin_diameter_mm: bpy.props.FloatProperty(
        name="Hizalama Pimi Çapı (mm)",
        description="Hizalama pimlerinin taban çapı (mm)",
        default=5.6, min=2.0, max=12.0, soft_max=10.0,
    )
    vent_diameter_mm: bpy.props.FloatProperty(
        name="Hava Deliği Çapı (mm)",
        description="Hava tahliye kanallarının çapı (mm)",
        default=2.4, min=1.0, max=6.0, soft_max=5.0,
    )
    outer_mark_style: bpy.props.EnumProperty(
        name="Dış Yüzey İşareti",
        description="Kalıp parçalarının yanlış dizilmesini önleyen baskı dostu dış yüzey işareti",
        items=[
            ('NONE', "Kapalı", "Dış yüzey işareti ekleme"),
            ('ALIGN_LINE', "Birleşim Çizgisi (45° V-Oluk)", "Dış derzlerde birleşen 45° baskı dostu hizalama olukları"),
            ('NUMBER', "Parça Numarası (1, 2, 3...)", "Her parçanın dış yüzüne numara kazı"),
            ('LETTER_NUM', "Harf + Sayı (A1, A2, B1...)", "Her parçanın dış yüzüne harf-sayı kodu kazı"),
            ('BOTH', "Çizgi + Kod (Önerilen)", "Hem birleşim çizgisi hem harf-sayı kodu ekle"),
        ],
        default='ALIGN_LINE',
    )
    outer_mark_depth_mm: bpy.props.FloatProperty(
        name="İşaret Derinliği (mm)",
        description="Dış yüzey çizgi ve harf/sayı kazıma derinliği (mm, desteksiz 3D baskı için 0.6-1.2 mm önerilir)",
        default=0.8, min=0.4, max=2.0,
    )
    outer_mark_size_mm: bpy.props.FloatProperty(
        name="İşaret Boyutu (mm)",
        description="Dış yüzey harf/sayı yüksekliği ve çizgi genişliği (mm)",
        default=6.0, min=3.0, max=14.0,
    )
    use_nut_pockets: bpy.props.BoolProperty(
        name="Somun Yuvası (Altıgen)",
        description="Boydan boya sabitleme cıvatalarının dış çıkışlarına altıgen somun/cıvata başı yuvası açar",
        default=True,
    )
    # --- Stage 27 (v2.6.0): Anti-Fragmentation & Sliver Consolidation ---
    merge_sliver_pct: bpy.props.FloatProperty(
        name="Küçük Parça Birleştirme (%)",
        description="Toplam kalıp hacminin bu yüzdesinden küçük kırıntı parçaları en büyük komşusuyla birleştirir (0 = kapalı)",
        default=0.0, min=0.0, max=15.0,
    )
    max_mold_parts: bpy.props.IntProperty(
        name="Maks. Parça Hedefi",
        description="Otomatik modda kilit açma kesimlerinin ulaşabileceği üst parça sayısı hedefi (2-128)",
        default=24, min=2, max=128,
    )
    # --- v8.0.2: Thermal-Safe Default CPU Profile (SAFE_2 + BELOW_NORMAL), Guided Method & Gallery ---
    cpu_safety_profile: bpy.props.EnumProperty(
        name="CPU Profili",
        description="İşlemci çekirdek, öncelik ve ısı sınırı (varsayılan Güvenli 2 Çekirdek + düşük öncelik)",
        items=[
            ('SAFE_2', "Güvenli (2 Çekirdek)", "En düşük ısı ve kararlılık (2 çekirdek + BELOW_NORMAL öncelik)"),
            ('BALANCED_4', "Dengeli (4 Çekirdek)", "Hız/ısı dengesi (4 çekirdek + BELOW_NORMAL öncelik)"),
            ('FULL', "Tam Güç (Tüm Çekirdek)", "Tüm işlemci çekirdeklerini kullan (yüksek ısı/güç yükü)"),
        ],
        default='SAFE_2',
        update=lambda self, ctx: _on_cpu_profile_update(self, ctx),
    )
    mold_method_v8: bpy.props.EnumProperty(
        name="Kalıp Yöntemi",
        description="Doğrudan çok-parçalı veya hibrit kalıp üretim stratejisi",
        items=[
            ('AUTO_PARETO', "Otomatik (Non-Planar + Düzlemsel)", "v8 Non-Planar Graph-Cut ve düzlemsel adayları yarıştırıp en iyisini seç"),
            ('NONPLANAR', "v8 Non-Planar Graph-Cut", "Eğrisel ayırma yüzeyli doğrudan C++ süpürme kalıbı"),
            ('PLANAR_FAST', "Hızlı Düzlemsel", "Klasik düzlemsel kesimlerle hızlı üretim"),
            ('HYBRID_INSERT', "Hibrit (Sert + Lokal Silikon İnsert)", "Sert kalıp + çıkarılamaz kırmızı ceplere lokal esnek silikon insert"),
            ('KIT_SPLIT', "Geçmeli Karakter Kiti (Parçalı Ürün + Kalıplar)", "Karakteri D-Pim geçmeli alt-parçalara ayırıp her biri için 0-kilitli kalıp üret"),
        ],
        default='AUTO_PARETO',
    )
    show_manual_tools_easy: bpy.props.BoolProperty(
        name="Manuel Kes / Birleştir Araçları",
        description="Kolay Mod içinde manuel kesim çizgileri ve parça birleştirme araçlarını göster/gizle",
        default=False,
    )
    gallery_variant_count: bpy.props.IntProperty(
        name="Galeri Adedi",
        description="Tek sahnede çakışmasız yan yana üretilecek farklı kalıp sayısı (1-30; yüksek yüzlü modellerde 5-10 önerilir)",
        default=30, min=1, max=30,
    )
    gallery_cooldown_sec: bpy.props.FloatProperty(
        name="Soğuma (sn)",
        description="Her kalıp üretimi arasındaki CPU soğuma ve arayüz yenileme molası (saniye)",
        default=0.45, min=0.05, max=5.0, precision=2,
    )
    kit_max_product_parts: bpy.props.IntProperty(
        name="Kit Maks. Ürün Parçası",
        description="Karakterin geçmeli (D-Pim) olarak ayrılabileceği maksimum alt-parça sayısı (2-14)",
        default=10, min=2, max=14,
    )
    kit_max_mold_parts_per_sub: bpy.props.IntProperty(
        name="Alt-Kalıp Maks. Parça",
        description="Her bir kit alt-parçasının kalıbı için izin verilen maksimum kalıp parçası (2-10)",
        default=6, min=2, max=10,
    )
    kit_joint_clearance_mm: bpy.props.FloatProperty(
        name="Geçme Boşluğu (mm)",
        description="Ürün parçalarındaki D-Pim erkek/dişi geçme eklemlerinin tolerans boşluğu (mm)",
        default=0.25, min=0.10, max=0.60, precision=2,
    )
    manual_cut_angle_deg: bpy.props.FloatProperty(
        name="Kesim Açısı (°)",
        description="Yeni eklenecek +X/+Y/+Z veya Simetrik kesim düzleminin eğim açısı (-85°..+85°)",
        default=0.0, min=-85.0, max=85.0, precision=1,
    )
    manual_cut_at_cursor: bpy.props.BoolProperty(
        name="3B İmleçte Ekle",
        description="İşaretliyse yeni kesim düzlemi doğrudan sahnedeki 3B İmleç (Shift+Sağ Tık) konumunda oluşturulur",
        default=False,
    )
    auto_repin_after_cut: bpy.props.BoolProperty(
        name="Yeni Kesime Pim Ekle",
        description="Manuel kesim uygulandıktan sonra yeni oluşan birleşim yüzeyine otomatik C++ hizalama pimi ekle",
        default=True,
    )
    # --- v8.3.0: Interactive Draggable Pour Spout & Air Vent Placement Controls ---
    channel_placement_mode: bpy.props.EnumProperty(
        name="Kanal Yerleşimi",
        description="Dolum ağzı ve hava deliklerinin otomatik mi yoksa sahnede sürüklediğiniz 3B tutamaçlara göre mi açılacağını belirler",
        items=[
            ('CUSTOM_HANDLES', "Tutamaç Varsa Özel (Yoksa Oto)", "Sahnede sürüklediğiniz Dolum/Hava tutamacı varsa tam o konumlarda açar, yoksa otomatik yerleştirir"),
            ('AUTO', "Daima Otomatik", "Dolum ağzını üst tepeye, hava deliklerini otomatik yüksek noktalara aç"),
            ('MANUAL_ONLY', "Yalnızca Manuel (Delik Açma)", "Kalıbı deliksiz üretir; istediğiniz konuma Dolum/Hava tutamacı sürükleyip 'Kanalları İşle' ile açarsınız"),
        ],
        default='CUSTOM_HANDLES',
    )
    custom_pour_diameter_mm: bpy.props.FloatProperty(
        name="Dolum Ağzı Çapı (mm)",
        description="Dolum kanalı (sprue) giriş çapı (mm; üst huni otomatik genişler)",
        default=7.0, min=2.0, max=30.0, soft_max=18.0, precision=1,
    )
    show_channel_tools_easy: bpy.props.BoolProperty(
        name="Dolum & Hava Kanalı Konumları",
        description="Dolum ağzı ve hava deliklerini 3B sahnede istediğiniz noktaya sürükleme araçlarını göster/gizle",
        default=True,
    )
    # --- v9.0.0: 3-Mode Workspace (`SssKolay (Oto)` | `Kolay` | `Gelişmiş`), Micro-Merger & Lab/Dataset ---
    ui_mode_v9: bpy.props.EnumProperty(
        name="Çalışma Modu",
        description="SssKolay (Tam Otomatik Tek Buton), Kolay Mod (5 Adım Sihirbaz) veya Gelişmiş Mod (Tam Kontrol)",
        items=[
            ('SSSKOLAY', "SssKolay (Oto)", "Tek butonla tam otomatik, sade ve bellek kontrollü analiz + kesim + mikro birleştirme + test + onarım"),
            ('EASY', "Kolay", "Mevcut 5 adımlı rehberli sihirbaz, 30'lu galeri, Kit-Split, manuel kesim ve kanal araçları"),
            ('ADVANCED', "Gelişmiş", "Tüm uzman kalıp, mekanik güvenlik, varyant optimizasyonu ve mühendislik rapor panelleri"),
        ],
        default='EASY',
        update=lambda self, ctx: _on_ui_mode_v9_update(self, ctx),
    )
    micro_merge_vol_pct: bpy.props.FloatProperty(
        name="Mikro Parça Eşiği (%)",
        description="Toplam kalıp hacminin bu yüzdesinden küçük parçalar yanlarındaki en büyük komşu parçayla birleştirilir",
        default=3.5, min=0.5, max=15.0, precision=1,
    )
    v9_max_repair_rounds: bpy.props.IntProperty(
        name="Maks. Onarım Turu",
        description="SssKolay kapalı döngü otomatik düzeltme motorunun izin verilen en fazla onarım turu (0-4)",
        default=3, min=0, max=4,
    )
    v9_show_lab_drawer: bpy.props.BoolProperty(
        name="Kalıp Laboratuvarı & Veri Seti (v9)",
        description="14-aşamalı analiz, hata taksonomisi, veri seti kaydı ve fiziksel döküm geri bildirim araçlarını göster",
        default=False,
    )
    v9_dataset_dir: bpy.props.StringProperty(
        name="Veri Seti Klasörü",
        description="EasyMold v9 bağımsız Altın Veri Seti (Golden Set) çıktı klasörü (boşsa varsayılan klasör kullanılır)",
        default="",
        subtype='DIR_PATH',
    )
    v9_physical_defect_type: bpy.props.EnumProperty(
        name="Fiziksel Döküm Hatası",
        description="Gerçek döküm denemesinde gözlenen kusur türü",
        items=[
            ('air_bubble', "Hava Kabarcığı", "Dökümde hava cebi / kabarcık kaldı"),
            ('unfilled_tip', "Dolmamış İnce Uç", "Malzeme ince uçlara tam dolmadı"),
            ('sticking', "Takılma / Çıkmama", "Parça kalıptan zor çıktı veya takıldı"),
            ('leakage', "Sızıntı", "Birleşim yerinden malzeme sızdı"),
            ('flash', "Çapak / İz", "Ayrım çizgisinde kalın çapak oluştu"),
            ('breakage', "Kırılma / Mikro Çip", "İnce kalıp veya ürün parçası kırıldı"),
        ],
        default='air_bubble',
    )
    v9_physical_defect_note: bpy.props.StringProperty(
        name="Not",
        description="Fiziksel döküm denemesine ait kısa usta notu",
        default="",
    )
    # --- v9.0.2: Locked-Part Auto Diagonal Cutter, CatPin/BambuStudio Connectors & Objective Scorer ---
    v9_diag_max_rounds: bpy.props.IntProperty(
        name="Çapraz Kilit Turu",
        description="Kilitli parçaları otomatik çapraz/optimal açıyla kesen döngünün maksimum tur sayısı (1-5)",
        default=2, min=1, max=5,
    )
    v9_connector_type: bpy.props.EnumProperty(
        name="Bağlantı Tipi",
        description="CatPin / BambuStudio / kv1-kv4 referanslı kesit bağlantı elemanı tipi",
        items=[
            ('FLOATING_DOWEL', "Ayrı Pim + Çift Yuva (kv2/kv4)", "İki yarıya da yuva açar ve ayrı basılabilir pim üretir"),
            ('TAPERED_CONTOUR_PLUG', "Konik Kontur Tıkaç (kv1/kv3)", "Gerçek kesit konturunu daraltıp eğimli organik geçme üretir"),
            ('DUAL_ANTI_ROTATION', "Çift Anti-Rotasyon Pim (kv2)", "Kesit ana ekseni boyunca dönmeyi engelleyen ikiz pim"),
            ('INTEGRATED_CONE', "Entegre Konik Pim (kv1)", "Tek tarafa sabit konik erkek pim + karşıya dişi yuva"),
            ('HEXAGON', "Altıgen Pim (BambuStudio)", "Dönmeyi önleyen 6 köşeli altıgen geçme"),
            ('DOVETAIL', "Kırlangıç Geçme (Dovetail)", "Kaymalı kırlangıç kuyruğu mekanik kilitleme"),
            ('NONE', "Bağlantısız Düz Kesim", "Yalnızca kesim uygula (bağlantı elemanı ekleme)"),
        ],
        default='FLOATING_DOWEL',
    )
    v9_connector_clearance_mm: bpy.props.FloatProperty(
        name="Bağlantı Boşluğu (mm)",
        description="Erkek-dişi pim/tıkaç/kırlangıç geçme tolerans boşluğu (mm)",
        default=0.25, min=0.10, max=0.80, precision=2,
    )
    v9_cut_kerf_mm: bpy.props.FloatProperty(
        name="Kesim Boşluğu / Kerf (mm)",
        description="Kesim düzlemi boyunca bırakılacak testere/boşluk payı (0.0 = sıfır kayıp)",
        default=0.0, min=0.0, max=0.80, precision=2,
    )
    v9_split_cut_mode: bpy.props.EnumProperty(
        name="Kesim Şekli",
        description="Yeni düzenlenebilir ürün bölme kesiminin geometrisi",
        items=[
            ('PLANE', "Düzlem", "Standart düz kesim düzlemi"),
            ('ANGLED_45', "45° Çapraz / Eğik", "Varsayılan 45° eğimli kol/bilek/kanat kesimi"),
            ('CURVED_ARC', "Eğrisel Yay (kv1)", "Silindirik yay şeklinde organik yüzey kesimi"),
        ],
        default='PLANE',
    )
    v9_split_cut_axis: bpy.props.EnumProperty(
        name="Kesim Ekseni",
        description="Yeni kesim düzleminin ana ekseni",
        items=[
            ('X', "X", "X eksenine dik kesim"),
            ('Y', "Y", "Y eksenine dik kesim"),
            ('Z', "Z", "Z eksenine dik kesim"),
        ],
        default='X',
    )
    v9_split_cut_angle_deg: bpy.props.FloatProperty(
        name="Kesim Açısı (°)",
        description="Kesim düzleminin ek eğim açısı (-85°..+85°)",
        default=0.0, min=-85.0, max=85.0, precision=1,
    )
    # --- v9.2.0: 4-Part Anatomical Split & Single-Material Even-Multiple (2n) Zonal Rigid Mold ---
    v9_auto_split_strategy: bpy.props.EnumProperty(
        name="Otomatik Bölme Planı",
        description="Manuel kesim eklenmediğinde ürünün nasıl bölüneceğini belirler",
        items=[
            ('AUTO_ANATOMICAL_4P', "4-Bölge Anatomik (Kanat+Gövde+Alt)", "Sol Kanat + Sağ Kanat + Üst Gövde/Baş + Alt Pençe/Taban (4 geçmeli parça)"),
            ('AUTO_AXIS', "Tek Eksen 3 Parça", "En uzun eksende 2 kalın kök kesimiyle 3 parça"),
        ],
        default='AUTO_ANATOMICAL_4P',
    )
    v9_zone_max_even_parts: bpy.props.EnumProperty(
        name="Bölge Başına Parça (2n)",
        description="Tek-malzeme sert kalıpta her anatomik bölge (Kanat/Gövde/Alt) için maksimum çift parça sayısı (2 veya katları)",
        items=[
            ('2', "2 Parça / Bölge (Toplam 8p)", "Her bölge 2 parçalı istiridye (toplam ~8 parça)"),
            ('4', "4 Parça / Bölge (Toplam 16-18p)", "Her bölge en fazla 4 parçalı (toplam ~16-18 parça)"),
            ('6', "6 Parça / Bölge (Toplam 24-26p)", "Her bölge en fazla 6 parçalı, Alt Pençe 8p (toplam ~24-26 parça)"),
            ('8', "8 Parça / Bölge (Toplam 32-34p)", "Her bölge en fazla 8 parçalı, derin kilit çözümü (toplam ~32-34 parça)"),
        ],
        default='6',
    )
    # --- v9.4.0: Process-Driven Tolerances, Oblique Cuts, Localized Repair & 16-Gate Manufacturing Controls ---
    v94_printer_preset: bpy.props.EnumProperty(
        name="Üretim Profili (v9.4)",
        description="Tolerans, pim boşluğu ve minimum duvar kalınlığını belirleyen 3B yazıcı süreci",
        items=[
            ('FDM_04', "FDM 0.4 mm (PLA/PETG)", "0.25 mm pim boşluğu, >=2.4 mm duvar"),
            ('FDM_02', "FDM 0.2 mm Hassas", "0.16 mm pim boşluğu, >=1.8 mm duvar"),
            ('SLA_RESIN', "SLA/MSLA Reçine", "0.12 mm pim boşluğu, >=1.6 mm duvar"),
            ('SLS_NYLON', "SLS PA12 Naylon", "0.18 mm pim boşluğu, >=1.8 mm duvar"),
        ],
        default='FDM_04',
    )
    v94_enable_oblique_cuts: bpy.props.BoolProperty(
        name="Eğik / Serbest Açı Kesimler",
        description="Kilitli bölgelerde ±35°/45° eğik ayrım düzlemleri ve çoklu kontur koruması kullan",
        default=True,
    )
    v94_max_repair_iterations: bpy.props.IntProperty(
        name="Yerel Onarım Turu",
        description="Temiz parçaları bozmadan yalnızca çarpışan parçayı düzelten yerel onarım tur limiti (0-6)",
        default=3, min=0, max=6,
    )
    v94_enforce_stl_roundtrip: bpy.props.BoolProperty(
        name="STL Round-Trip Zorunlu",
        description="Her ihraç edilen STL bileşenini diskten geri okuyup hacim/topoloji doğrula",
        default=True,
    )
    v95_enable_silhouette_parting: bpy.props.BoolProperty(
        name="Siluet Eğrisel Ayırma (v9.5)",
        description="Eğrisel kanat/pelerin/gövde siluetini izleyen ve dış kenarı düz pim flanşlı non-planar ayırma yüzeyi oluştur",
        default=True,
    )
    v95_allow_user_approved_repair: bpy.props.BoolProperty(
        name="Onaylı Güvenli Onarım (P0)",
        description="REQUIRES_USER_DECISION hasarlı modellerde yalnızca güvenli onarım kopyasıyla devam et (orijinal mesh değişmez)",
        default=False,
    )
    v9_single_material_mode: bpy.props.EnumProperty(
        name="Kalıp Malzeme Tipi",
        description="Bu ürünler tek malzemeden üretilir: Tam Sert (PLA/PETG/Reçine) veya Tam Esnek (Silikon)",
        items=[
            ('RIGID_ONLY', "Tek Malzeme — Tam Sert Kalıp", "Yalnızca sert çok-parçalı kalıp (karma silikon yama önermez)"),
            ('SOFT_ONLY', "Tek Malzeme — Tam Esnek Silikon", "Tam esnek silikon kalıp + 2-parça dış destek kabuğu"),
        ],
        default='RIGID_ONLY',
    )


_SYNCING_UI_MODE = False


def _on_ui_mode_v9_update(props, context):
    global _SYNCING_UI_MODE
    if _SYNCING_UI_MODE:
        return
    _SYNCING_UI_MODE = True
    try:
        m = str(getattr(props, "ui_mode_v9", "EASY"))
        target_simple = (m != 'ADVANCED')
        if bool(getattr(props, "simple_mode", True)) != target_simple:
            props.simple_mode = target_simple
    finally:
        _SYNCING_UI_MODE = False


def _on_simple_mode_update(props, context):
    global _SYNCING_UI_MODE
    if _SYNCING_UI_MODE:
        return
    _SYNCING_UI_MODE = True
    try:
        sm = bool(getattr(props, "simple_mode", True))
        cur = str(getattr(props, "ui_mode_v9", "EASY"))
        if not sm and cur != 'ADVANCED':
            props.ui_mode_v9 = 'ADVANCED'
        elif sm and cur == 'ADVANCED':
            props.ui_mode_v9 = 'EASY'
    finally:
        _SYNCING_UI_MODE = False


def _on_cpu_profile_update(props, context):
    try:
        from . import native_geometry_bridge as ngb
        res = ngb.apply_cpu_profile(getattr(props, "cpu_safety_profile", "SAFE_2"))
        if context is not None and getattr(context, "scene", None) is not None:
            r = context.scene.render
            if res.get("profile") == "FULL":
                r.threads_mode = 'AUTO'
            else:
                r.threads_mode = 'FIXED'
                r.threads = max(1, int(res.get("threads", 2)))
    except Exception:
        pass


def _on_layer_update(props, context):
    from . import utils
    utils.update_layer_preview(context)


def _get_radius(obj):
    return obj.empty_display_size * max(abs(s) for s in obj.scale) if obj.type == 'EMPTY' else 0.0


def _set_radius(obj, value):
    obj.empty_display_size = value
    obj.scale = (1.0, 1.0, 1.0)


class EasyMoldMechanicalSettings(bpy.types.PropertyGroup):
    """Stage 7 Sealing & Mechanical Safety editable thresholds and material overrides (ESTIMATED_DEFAULT)."""

    # Sealing thresholds
    sealing_gap_warn_mm: bpy.props.FloatProperty(
        name="Sealing Gap Warning (mm)",
        description="Mating surface gap threshold for WARNING (ESTIMATED_DEFAULT: 0.10 mm)",
        default=0.10, min=0.01, max=2.0, precision=3,
    )
    sealing_gap_fail_mm: bpy.props.FloatProperty(
        name="Sealing Gap Fail (mm)",
        description="Mating surface gap threshold for FAIL (ESTIMATED_DEFAULT: 0.20 mm)",
        default=0.20, min=0.02, max=5.0, precision=3,
    )
    surface_roughness_override_um: bpy.props.FloatProperty(
        name="Roughness Override (um)",
        description="Surface roughness estimate in micrometers (-1 = auto half of 3D print layer height)",
        default=-1.0, min=-1.0, max=500.0, precision=1,
    )

    # Clamping pressure distribution settings
    clamp_grid_step_mm: bpy.props.FloatProperty(
        name="Pressure Grid Step (mm)",
        description="Sampling grid spacing on mating surfaces (ESTIMATED_DEFAULT: 2.0 mm)",
        default=2.0, min=0.5, max=20.0, precision=1,
    )
    bolt_diameter_override_mm: bpy.props.FloatProperty(
        name="Bolt Diameter Override (mm)",
        description="Override bolt diameter for clamping distribution (0 = use bolt spec)",
        default=0.0, min=0.0, max=30.0, precision=1,
    )
    bolt_influence_mult: bpy.props.FloatProperty(
        name="Bolt Influence Multiplier",
        description="Gaussian influence radius = bolt diameter * multiplier (ESTIMATED_DEFAULT: 2.0)",
        default=2.0, min=0.5, max=6.0, precision=2,
    )
    clamp_low_pressure_warn_ratio: bpy.props.FloatProperty(
        name="Low Pressure Area Warn Ratio",
        description="Low-pressure area fraction for WARNING (ESTIMATED_DEFAULT: 0.15 = 15%)",
        default=0.15, min=0.01, max=0.95, precision=2,
    )
    clamp_low_pressure_fail_ratio: bpy.props.FloatProperty(
        name="Low Pressure Area Fail Ratio",
        description="Low-pressure area fraction for FAIL (ESTIMATED_DEFAULT: 0.30 = 30%)",
        default=0.30, min=0.02, max=1.0, precision=2,
    )

    # Bending settings
    deflection_limit_ratio: bpy.props.FloatProperty(
        name="Deflection Limit (L / N)",
        description="Allowable beam deflection ratio L/N (ESTIMATED_DEFAULT: 500 -> L/500, Non-FEA)",
        default=500.0, min=50.0, max=5000.0, precision=0,
    )
    bending_risk_warn_threshold: bpy.props.FloatProperty(
        name="Bending Risk Warning",
        description="deflection / limit ratio for WARNING (ESTIMATED_DEFAULT: 0.70)",
        default=0.70, min=0.1, max=2.0, precision=2,
    )
    bending_risk_fail_threshold: bpy.props.FloatProperty(
        name="Bending Risk Fail",
        description="deflection / limit ratio for FAIL (ESTIMATED_DEFAULT: 1.00)",
        default=1.00, min=0.2, max=3.0, precision=2,
    )

    # Channel collision thresholds
    channel_joint_fail_mm: bpy.props.FloatProperty(
        name="Channel-Joint Fail (mm)",
        description="Minimum channel-to-mating-joint distance for FAIL (ESTIMATED_DEFAULT: 1.0 mm)",
        default=1.0, min=0.1, max=10.0, precision=2,
    )
    channel_joint_warn_mm: bpy.props.FloatProperty(
        name="Channel-Joint Warning (mm)",
        description="Minimum channel-to-mating-joint distance for WARNING (ESTIMATED_DEFAULT: 2.0 mm)",
        default=2.0, min=0.2, max=15.0, precision=2,
    )
    channel_bolt_fail_mm: bpy.props.FloatProperty(
        name="Channel-Bolt Fail (mm)",
        description="Minimum channel-to-bolt distance for FAIL (ESTIMATED_DEFAULT: 0.8 mm)",
        default=0.8, min=0.1, max=10.0, precision=2,
    )
    channel_bolt_warn_mm: bpy.props.FloatProperty(
        name="Channel-Bolt Warning (mm)",
        description="Minimum channel-to-bolt distance for WARNING (ESTIMATED_DEFAULT: 1.5 mm)",
        default=1.5, min=0.2, max=15.0, precision=2,
    )

    # Material mechanical overrides (0 = use material_profiles.py ESTIMATED_DEFAULT)
    young_modulus_override_mpa: bpy.props.FloatProperty(
        name="Young's Modulus Override (MPa)",
        description="Override mold material Young's modulus in MPa (0 = ESTIMATED_DEFAULT)",
        default=0.0, min=0.0, max=250000.0, precision=1,
    )
    poisson_ratio_override: bpy.props.FloatProperty(
        name="Poisson Ratio Override",
        description="Override mold material Poisson ratio (0 = ESTIMATED_DEFAULT)",
        default=0.0, min=0.0, max=0.49, precision=3,
    )
    cte_override: bpy.props.FloatProperty(
        name="CTE Override (1/°C)",
        description="Override mold material coefficient of thermal expansion (0 = ESTIMATED_DEFAULT)",
        default=0.0, min=0.0, max=0.001, precision=6,
    )
    max_service_temp_override_c: bpy.props.FloatProperty(
        name="Max Service Temp Override (°C)",
        description="Override mold material max service temp in °C (0 = ESTIMATED_DEFAULT)",
        default=0.0, min=0.0, max=300.0, precision=1,
    )


_SCENE_REPORT_PROPS = (
    "easymold_last_sealing_report",
    "easymold_last_clamp_report",
    "easymold_last_bending_report",
    "easymold_last_channel_collision_report",
    "easymold_wizard_rec_action",
    "easymold_last_leak_report",
    "easymold_last_mech_suite_report",
    "easymold_last_export_gate",
    "easymold_wizard_analysis",
    "easymold_wizard_fit_summary",
    "easymold_draft_heatmap_summary",
    "easymold_wizard_short_status",
    "easymold_wizard_short_advice",
    "easymold_qa_detailed_report_text",
)


class EasyMoldPrintSettings(bpy.types.PropertyGroup):
    """Stage 8 3D Printer Profile & STL Validation Gate settings (ESTIMATED_DEFAULT)."""

    build_volume_mm: bpy.props.FloatVectorProperty(
        name="Build Volume (mm)",
        description="3D printer build volume X/Y/Z in mm (ESTIMATED_DEFAULT: 220x220x250 mm)",
        size=3,
        default=(220.0, 220.0, 250.0),
        min=0.0,
        soft_max=1000.0,
    )
    nozzle_diameter_mm: bpy.props.FloatProperty(
        name="Nozzle Diameter (mm)",
        description="3D printer nozzle diameter in mm (ESTIMATED_DEFAULT: 0.4 mm). WARNING: incorrect nozzle size causes misleading printability validation!",
        default=0.4,
        min=0.0,
        max=5.0,
        precision=2,
    )
    layer_height_mm: bpy.props.FloatProperty(
        name="Print Layer Height (mm)",
        description="Layer height in mm (ESTIMATED_DEFAULT: 0.20 mm)",
        default=0.20,
        min=0.02,
        max=2.0,
        precision=2,
    )
    min_wall_thickness_mm: bpy.props.FloatProperty(
        name="Min Wall Thickness (mm)",
        description="Minimum printable wall thickness (ESTIMATED_DEFAULT: 0.8 mm = nozzle x 2)",
        default=0.8,
        min=0.0,
        max=20.0,
        precision=2,
    )
    min_feature_size_mm: bpy.props.FloatProperty(
        name="Min Feature Size (mm)",
        description="Minimum printable feature size (ESTIMATED_DEFAULT: 0.6 mm = nozzle x 1.5)",
        default=0.6,
        min=0.0,
        max=20.0,
        precision=2,
    )
    check_self_intersection: bpy.props.BoolProperty(
        name="Check Self-Intersection",
        description="Enable approximate BVH self-intersection check (slower on dense meshes; default OFF)",
        default=False,
    )
    self_intersection_max_pairs: bpy.props.IntProperty(
        name="Self-Intersection Max Pairs",
        description="Upper limit of intersecting triangle pairs before returning WARNING (SELF_INTERSECTION_LIMIT)",
        default=50,
        min=1,
        max=5000,
    )
    force_export_reason: bpy.props.StringProperty(
        name="Override Reason",
        description="Reason logged into mold_manifest.json when exporting despite FAIL gate",
        default="",
    )


class EasyMoldReportSettings(bpy.types.PropertyGroup):
    """Stage 9 Engineering Report & Project History settings."""

    output_dir: bpy.props.StringProperty(
        name="Report Folder",
        description="Output directory for HTML/PDF reports, screenshots, and revision history",
        subtype='DIR_PATH',
        default="//easymold_reports",
    )
    language: bpy.props.EnumProperty(
        name="Report Language",
        items=[
            ('TR', "Türkçe", "Türkçe mühendislik raporu"),
            ('EN', "English", "English engineering report"),
        ],
        default='TR',
    )
    include_images: bpy.props.BoolProperty(
        name="Include Images",
        description="Attach captured viewport and cross-section images to HTML report (excluded from determinism hash)",
        default=True,
    )
    embed_images: bpy.props.BoolProperty(
        name="Embed Images (Base64)",
        description="Embed PNGs as base64 inside single-file HTML (disable for smaller HTML with relative paths)",
        default=True,
    )
    pdf_backend: bpy.props.EnumProperty(
        name="PDF Export",
        description="PDF requires external wkhtmltopdf or manual browser Print -> Save as PDF",
        items=[
            ('auto', "Auto (wkhtmltopdf / Manual)", "Use wkhtmltopdf if installed, otherwise honest browser manual fallback"),
            ('none', "HTML Only", "Skip PDF export; generate HTML only"),
        ],
        default='auto',
    )
    max_shot_width: bpy.props.IntProperty(
        name="Max Image Width",
        default=1280, min=160, max=1920,
    )
    max_shot_height: bpy.props.IntProperty(
        name="Max Image Height",
        default=720, min=90, max=1080,
    )
    history_max_count: bpy.props.IntProperty(
        name="History Retention",
        description="Maximum number of revision snapshots kept when pruning",
        default=50, min=5, max=500,
    )
    diff_rev_a: bpy.props.IntProperty(name="Rev A", default=1, min=1)
    diff_rev_b: bpy.props.IntProperty(name="Rev B", default=2, min=1)
    last_html_path: bpy.props.StringProperty(default="")
    last_pdf_status: bpy.props.StringProperty(default="")
    last_diff_summary: bpy.props.StringProperty(default="")


class EasyMoldVariantSettings(bpy.types.PropertyGroup):
    """Stage 10 Multi-Variant Automatic Mold Optimization settings & user-editable weights."""

    w_demold_safety: bpy.props.FloatProperty(name="Demold Safety", default=0.20, min=0.0, max=10.0)
    w_fastening_integrity: bpy.props.FloatProperty(name="Fastening Integrity", default=0.15, min=0.0, max=10.0)
    w_sealing_leak_safety: bpy.props.FloatProperty(name="Sealing & Leak Safety", default=0.18, min=0.0, max=10.0)
    w_material_efficiency: bpy.props.FloatProperty(name="Material Efficiency", default=0.10, min=0.0, max=10.0)
    w_part_count_simplicity: bpy.props.FloatProperty(name="Part Count Simplicity", default=0.12, min=0.0, max=10.0)
    w_wall_printability: bpy.props.FloatProperty(name="Wall & Printability", default=0.10, min=0.0, max=10.0)
    w_bending_clamping_stability: bpy.props.FloatProperty(name="Bending & Clamping", default=0.10, min=0.0, max=10.0)
    w_mesh_gate_readiness: bpy.props.FloatProperty(name="Mesh & Gate Readiness", default=0.05, min=0.0, max=10.0)

    fast_mode: bpy.props.BoolProperty(
        name="Fast Screening Mode",
        description="Disable slow self-intersection check during multi-variant screening",
        default=True,
    )
    timeout_sec: bpy.props.FloatProperty(
        name="Per-Variant Timeout (s)",
        description="Stage-boundary timeout per variant in seconds (not preemptible mid-stage)",
        default=180.0, min=1.0, max=3600.0,
    )
    winner_apply_confirmed: bpy.props.BoolProperty(
        name="Confirm Apply Winner to Scene",
        description="Must be checked before applying the winning mold variant to the active scene (auto-resets after apply)",
        default=False,
    )
    last_winner_id: bpy.props.StringProperty(default="")
    last_pipeline_status: bpy.props.StringProperty(default="")
    semantic_analysis_json: bpy.props.StringProperty(
        name="Semantic Analysis JSON",
        description="Cached Stage 11A semantic topology analysis JSON",
        default="",
    )
    semantic_analysis_summary: bpy.props.StringProperty(
        name="Semantic Analysis Summary",
        description="Human-readable Turkish summary from Stage 11A semantic topology analyzer",
        default="",
    )
    auto_mold_last_report: bpy.props.StringProperty(
        name="Auto Mold Last Report",
        description="Summary of the latest Stage 11B automated mold generation",
        default="",
    )
    merge_joint_mode: bpy.props.EnumProperty(
        name="Birleştirme / Kilit Tipi",
        description="Seçili kalıp parçalarını birleştirme veya birleşim yüzeyine mekanik kilit ekleme yöntemi",
        items=[
            ('UNION', "Gerçek UNION (Tek Parça)", "Seçili parçaları gerçek manifold Boolean UNION ile tek parçada birleştir"),
            ('TONGUE_GROOVE', "Erkek-Dişi Kilit", "Birleşim yüzeyine erkek-dişi geçme kilidi ekle"),
            ('DOVETAIL', "Kırlangıç Geçme", "Birleşim yüzeyine açılı kırlangıç (dovetail) kilidi ekle"),
            ('GLUE_CHANNEL', "Yapıştırıcı Kanalı", "Birleşim yüzeylerine yapıştırıcı kanalı ve boşluğu aç"),
        ],
        default='UNION',
    )
    merge_glue_clearance_mm: bpy.props.FloatProperty(
        name="Kilit / Yapıştırıcı Boşluğu (mm)",
        description="Erkek-dişi kilit, kırlangıç geçme veya yapıştırıcı kanalı için tolerans boşluğu (mm)",
        default=0.25, min=0.05, max=2.0, precision=2,
    )
    confirm_delete_holes: bpy.props.BoolProperty(
        name="Silme İşlemini Onayla",
        description="Eklenen tüm EM_Bolt_, EM_Pin_, EM_Pour_, EM_Vent_ objelerini silmeden önce işaretlenmelidir",
        default=False,
    )
    hole_manager_last_report: bpy.props.StringProperty(
        name="Hole Manager Last Report",
        description="Summary of the latest Stage 11C hole deletion operation",
        default="",
    )
    last_error_report_text: bpy.props.StringProperty(
        name="Last Error Report Text",
        description="Latest formatted Stage 11D error report text",
        default="",
    )
    last_error_report_status: bpy.props.StringProperty(
        name="Last Error Report Status",
        description="Status summary of latest error copy/download/auto-fix action",
        default="",
    )


def register():
    bpy.utils.register_class(EasyMoldProperties)
    bpy.utils.register_class(EasyMoldMechanicalSettings)
    bpy.utils.register_class(EasyMoldPrintSettings)
    bpy.utils.register_class(EasyMoldReportSettings)
    bpy.utils.register_class(EasyMoldVariantSettings)
    bpy.types.Scene.easymold_props = bpy.props.PointerProperty(type=EasyMoldProperties)
    bpy.types.Scene.easymold_mech_settings = bpy.props.PointerProperty(type=EasyMoldMechanicalSettings)
    bpy.types.Scene.easymold_print_settings = bpy.props.PointerProperty(type=EasyMoldPrintSettings)
    bpy.types.Scene.easymold_report_settings = bpy.props.PointerProperty(type=EasyMoldReportSettings)
    bpy.types.Scene.easymold_variant_settings = bpy.props.PointerProperty(type=EasyMoldVariantSettings)
    for rprop in _SCENE_REPORT_PROPS:
        setattr(bpy.types.Scene, rprop, bpy.props.StringProperty(default=""))
    # Size of a layout marker (key, pour hole, vent): its display size times its scale, set in mm in the panel.
    bpy.types.Object.easymold_radius = bpy.props.FloatProperty(
        name="Radius", description="Radius of this element (scaling it with S changes it too)",
        get=_get_radius, set=_set_radius, min=0.1, soft_max=20.0)
    # Progress of the running operation, shown in the panel.
    wm = bpy.types.WindowManager
    wm.easymold_running = bpy.props.BoolProperty(default=False)
    wm.easymold_cancel_requested = bpy.props.BoolProperty(default=False)
    wm.easymold_progress = bpy.props.FloatProperty(default=0.0, min=0.0, max=1.0)
    wm.easymold_status = bpy.props.StringProperty(default="")


def unregister():
    wm = bpy.types.WindowManager
    del wm.easymold_status
    del wm.easymold_progress
    if hasattr(wm, "easymold_cancel_requested"):
        del wm.easymold_cancel_requested
    del wm.easymold_running
    del bpy.types.Object.easymold_radius
    for rprop in _SCENE_REPORT_PROPS:
        if hasattr(bpy.types.Scene, rprop):
            delattr(bpy.types.Scene, rprop)
    del bpy.types.Scene.easymold_variant_settings
    del bpy.types.Scene.easymold_report_settings
    del bpy.types.Scene.easymold_print_settings
    del bpy.types.Scene.easymold_mech_settings
    del bpy.types.Scene.easymold_props
    bpy.utils.unregister_class(EasyMoldVariantSettings)
    bpy.utils.unregister_class(EasyMoldReportSettings)
    bpy.utils.unregister_class(EasyMoldPrintSettings)
    bpy.utils.unregister_class(EasyMoldMechanicalSettings)
    bpy.utils.unregister_class(EasyMoldProperties)
