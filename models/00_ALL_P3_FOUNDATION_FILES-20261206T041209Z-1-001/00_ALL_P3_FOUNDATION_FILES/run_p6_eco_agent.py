import os
import json
from datetime import datetime
from collections import defaultdict

PRED_PATH = os.path.join("P4_Submission_Outputs", "predictions_p4.json")
if not os.path.exists(PRED_PATH):
    print(f"❌ ملف {PRED_PATH} مش موجود! تأكد إنّك شغّلت P4 أولاً.")
    exit()

with open(PRED_PATH, "r", encoding="utf-8") as f:
    p4_data = json.load(f)

# قاعدة معرفة بيئية (Environmental Knowledge Base) لكل فئة نفايات
# الوزن التقديري بالكيلوغرام للقطعة الواحدة، عامل السمية البحرية (1-10)، وقابلية الرسكلة
ECO_KNOWLEDGE_BASE = {
    "Plastic":  {"avg_weight_kg": 0.045, "toxicity_index": 9.2, "recyclable": True,  "bin": "Bac Jaune (Plastique & Emballages)"},
    "Glass":    {"avg_weight_kg": 0.320, "toxicity_index": 6.5, "recyclable": True,  "bin": "Bac Vert (Verre - Danger coupures)"},
    "Metal":    {"avg_weight_kg": 0.035, "toxicity_index": 7.0, "recyclable": True,  "bin": "Bac Jaune (Métaux / Aluminium)"},
    "Cardboar": {"avg_weight_kg": 0.120, "toxicity_index": 2.5, "recyclable": True,  "bin": "Bac Bleu (Papier & Carton)"},
    "Fabrics":  {"avg_weight_kg": 0.250, "toxicity_index": 6.8, "recyclable": False, "bin": "Conteneur Textile / Incinération contrôlée"},
    "Wood":     {"avg_weight_kg": 0.650, "toxicity_index": 2.0, "recyclable": True,  "bin": "Valorisation Bois / Compostage"},
    "Other":    {"avg_weight_kg": 0.150, "toxicity_index": 7.5, "recyclable": False, "bin": "Déchets Ultimes / Tri Manuel"}
}

# 1. مرحلة الإدراك (Perception & Aggregation)
class_counts = defaultdict(int)
class_pixel_area = defaultdict(float)
image_hazard_scores = defaultdict(float)

for ann in p4_data.get("annotations", []):
    cat = ann["category_name"]
    _, _, bw, bh = ann["bbox"]
    area = bw * bh
    class_counts[cat] += 1
    class_pixel_area[cat] += area
    tox = ECO_KNOWLEDGE_BASE.get(cat, {"toxicity_index": 5.0})["toxicity_index"]
    image_hazard_scores[ann["file_name"]] += tox

# 2. مرحلة الاستنتاج البيئي (Reasoning & Impact Estimation)
total_items = sum(class_counts.values())
total_weight_kg = 0.0
recyclable_items = 0
weighted_toxicity = 0.0
breakdown = {}

for cat, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
    kb = ECO_KNOWLEDGE_BASE.get(cat, {"avg_weight_kg": 0.1, "toxicity_index": 5.0, "recyclable": False, "bin": "Tri Général"})
    est_kg = round(count * kb["avg_weight_kg"], 2)
    total_weight_kg += est_kg
    weighted_toxicity += count * kb["toxicity_index"]
    if kb["recyclable"]:
        recyclable_items += count

    breakdown[cat] = {
        "detected_count": count,
        "share_pct": round((count / max(total_items, 1)) * 100, 1),
        "estimated_weight_kg": est_kg,
        "toxicity_score": kb["toxicity_index"],
        "sorting_instruction": kb["bin"]
    }

avg_pollution_index = round(weighted_toxicity / max(total_items, 1), 2)
recyclability_rate = round((recyclable_items / max(total_items, 1)) * 100, 1)

# 3. مرحلة اتخاذ القرار والتخطيط اللوجستي (Autonomous Action Planning)
if avg_pollution_index >= 7.5 or total_items >= 300:
    alert_level = "CRITIQUE (Intervention Urgente < 24h)"
    agents_required = max(6, int(total_weight_kg // 8) + 4)
    vehicle_type = "Camion Benne + Cribleuse de Plage Mécanique"
elif avg_pollution_index >= 5.0 or total_items >= 100:
    alert_level = "ÉLEVÉ (Intervention Planifiée < 72h)"
    agents_required = max(4, int(total_weight_kg // 10) + 2)
    vehicle_type = "Camionnette Municipale 3.5T + Équipe Manuelle"
else:
    alert_level = "MODÉRÉ (Surveillance Routine)"
    agents_required = 2
    vehicle_type = "Quad / Collecte Légère"

# تحديد أكثر 5 صور/نقاط GPS تلوثاً كأولوية تدخل (Hotspots)
top_hotspots = sorted(image_hazard_scores.items(), key=lambda x: x[1], reverse=True)[:5]

action_plan = {
    "agent_system": "Coastal-EcoAgent v1.0 (Autonomous Marine Litter Decision Agent)",
    "timestamp": datetime.now().isoformat(),
    "source_p4_file": PRED_PATH,
    "scanned_frames": p4_data.get("total_images", 0),
    "environmental_diagnosis": {
        "total_debris_detected": total_items,
        "estimated_total_mass_kg": round(total_weight_kg, 2),
        "marine_toxicity_index_10": avg_pollution_index,
        "recyclable_fraction_pct": recyclability_rate,
        "alert_status": alert_level
    },
    "class_impact_analysis": breakdown,
    "municipal_logistics_plan": {
        "recommended_cleaning_crew": f"{agents_required} agents municipaux (équipés de gants anti-coupures pour le verre)",
        "recommended_equipment": vehicle_type,
        "priority_hotspots_frames": [
            {"rank": i + 1, "frame_id": fname, "hazard_score": round(score, 1)}
            for i, (fname, score) in enumerate(top_hotspots)
        ]
    }
}

output_p6 = "P6_EcoAgent_Action_Plan.json"
with open(output_p6, "w", encoding="utf-8") as f:
    json.dump(action_plan, f, indent=2, ensure_ascii=False)

print("\n" + "="*65)
print("🤖 AGENT IA ENVIRONNEMENTAL (P6) — PLAN D'INTERVENTION CÔTIÈRE")
print("="*65)
print(f"🚨 Niveau d'alerte         : {alert_level}")
print(f"🗑️  Déchets identifiés      : {total_items} objets sur {p4_data.get('total_images', 0)} frames UAV")
print(f"⚖️  Masse totale estimée   : {round(total_weight_kg, 2)} kg | Recyclable : {recyclability_rate}%")
print(f"☠️  Indice de toxicité     : {avg_pollution_index} / 10")
print("-" * 65)
print("📊 Répartition & Tri sélectif :")
for cat, info in breakdown.items():
    print(f"   • {cat:<10}: {info['detected_count']:>3} objets ({info['share_pct']:>4}%) | ~{info['estimated_weight_kg']:>5} kg -> {info['sorting_instruction']}")
print("-" * 65)
print("🚛 Recommandation Logistique :")
print(f"   • Équipe   : {agents_required} agents de nettoyage")
print(f"   • Véhicule : {vehicle_type}")
print(f"   • Top Hotspot : {top_hotspots[0][0]} (Score risque: {round(top_hotspots[0][1], 1)})")
print("="*65)
print(f"✅ Rapport décisionnel sauvegardé : {output_p6}")