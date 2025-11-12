from ml.llm_category_scenarios import load_llm, generate_scenarios

pipe = load_llm()
text = """Shaker (Restaurant) situé à Ste-Foy, ambiance jeune et festive (burgers, tartares, cocktails).
Ouvert toute l’année, très fort en été et durant les fins de semaine.
Bonne visibilité sur les réseaux sociaux et clientèle étudiante."""
print(generate_scenarios(text, pipe))
