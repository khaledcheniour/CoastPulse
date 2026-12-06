import json
import os

print("\n" + "="*55)
print("📊 MÉTRIQUES FINALES P3 (SAM 2 + DINOv2)")
print("="*55)

for filename in ["p3_foundation_metrics.json", "p3_deployment_metrics.json"]:
    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"\n📄 Fichier : {filename}")
        for k, v in data.items():
            if isinstance(v, float):
                print(f"   • {k:<25} : {v * 100:.2f}%" if v <= 1.0 else f"   • {k:<25} : {v:.2f}")
            else:
                print(f"   • {k:<25} : {v}")

        # Calcul automatique du F1-Score si Precision et Recall sont présents
        p = data.get("test_precision") or data.get("precision") or data.get("metrics/precision(M)")
        r = data.get("test_recall") or data.get("recall") or data.get("metrics/recall(M)")
        if p and r:
            f1 = 2 * (p * r) / (p + r)
            print(f"   ⚖️  F1-Score (calculé)      : {f1 * 100:.2f}%")

print("\n" + "="*55)