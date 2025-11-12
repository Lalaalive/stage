from ml.llm_category_scenarios import load_llm, generate_scenarios

pipe = load_llm()
text = """Chalet rénové près de Serre-Chevalier avec sauna, parfait pour le ski et les randonnées."""
scenarios = generate_scenarios(text, pipe)
print(scenarios)

