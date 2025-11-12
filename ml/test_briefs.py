# ml/test_briefs.py

import pandas as pd
from ml.llm_category_scenarios import load_llm, generate_scenarios
from ml.llm_recommender import load_embedder, precompute_attribute_embeddings, recommend_from_text

# =========================================================
# 1. Example briefs (you can add your real ones here)
# =========================================================

briefs = [
    {
        "title": "Chalet du Lac",
        "brief": """Chalet rénové depuis 4/5 ans
                    A un site internet et travail avec Booking et autres plateformes
                    Sais que nous oeuvrons sur le référencement de fiche Google mais se pose des question sur référencement de son site. Explication données, je crois qu'il a bien compris.
                    Chalet situé à coté de Briancon
                    IMPORTANT de faire référence à Serre Chevallier
                    Niveau équipement, il a un sauna
                    A mettre en avant :
                    Chalet
                    Ski
                    VTT
                    Randonnées
                    Serre Chevalier
                    Sauna
                    Hébergement
                    famille
                    ....""",
    },
    {
        "title": "__name__",
        "brief": """Présentation de l'outil X faite. Vente en directe pas de bilan.
                Il s'agit d'un restaurant situé à la Salle Les Alpes (Serre Chevalier) dans les Haute Alpes.
                Restaurant au pied des pistes - plats traditionnels (fondue) / burger / Viande et pates
                Ouverture en saison Hiver / été
                Sait qu'il a un besoin de meilleure visibilité - répond peu à ses avis et pas de manière optimale !
                Ski l'hiver / après ski
                Vu le lieu, parler de VTT / vélo pour l'été (route du Col du Lautaret)
                Le patron est plutot un gars sympa - très direct""",
                    }
]

# =========================================================
# 2. Load models (LLM + embeddings)
# =========================================================

print("Loading models...")
llm_pipe = load_llm("HuggingFaceH4/zephyr-7b-alpha")
embedder = load_embedder()

# define a few common attributes manually for testing
sample_attributes = [
    "additionalInfo/Wi-Fi",
    "additionalInfo/Accès fauteuil roulant",
    "additionalInfo/Terrasse",
    "additionalInfo/Menu végétarien",
    "additionalInfo/Adapté aux familles",
    "additionalInfo/Réservations en ligne",
    "additionalInfo/Massage thérapeutique",
    "additionalInfo/Forfaits couples",
]

attr_embeddings = precompute_attribute_embeddings(embedder, sample_attributes)

# =========================================================
# 3. Run tests for each brief
# =========================================================

for b in briefs:
    print("\n" + "=" * 80)
    print(f" Établissement : {b['title']}")
    print("-" * 80)
    print(" Brief :")
    print(b["brief"])

    # ---- LLM Scenario Generation ----
    print("\n Scénarios générés par Zephyr :")
    scenarios = generate_scenarios(b["brief"], llm_pipe)
    if not scenarios:
        print(" Aucun scénario généré.")
    else:
        for s in scenarios:
            if not isinstance(s, dict):
                print(f" Invalid scenario element: {s!r}")
                continue
            print(f"\n Nom : {s.get('name', '')}")
            print(f" Catégorie : {s.get('category', '')}")
            print(f"Stratégie : {s.get('strategy', '')}")
            print(f" Attributs : {', '.join(s.get('attributes', []))}")

    # ---- Text-based Recommendations ----
    print("\n Recommandations d’attributs (basées sur le texte) :")
    recs = recommend_from_text(b["brief"], embedder, attr_embeddings, sample_attributes, top_k=5)
    print(" → ", recs)
