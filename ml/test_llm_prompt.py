from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
import torch, re, json, ast, textwrap

def load_llm(model_name="HuggingFaceH4/zephyr-7b-alpha"):
    print(f"[LLM] Loading model: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        device_map="auto",
        low_cpu_mem_usage=True
    )

    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=800,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

    print("[LLM] Model loaded and ready.")
    return generator

def build_prompt(desc):
    return textwrap.dedent(f"""
    Tu es un expert en marketing touristique francophone.
    Crée 2 scénarios JSON d'identité d'entreprise à partir de ce texte.

    Chaque scénario doit contenir :
    - "name"
    - "category"
    - "strategy"
    - "attributes"

    Texte :
    \"\"\"{desc}\"\"\"

    Réponds uniquement avec une liste JSON valide :
    [
      {{
        "name": "Nom",
        "category": "Catégorie",
        "strategy": "Phrase",
        "attributes": ["att1", "att2"]
      }}
    ]
    """)

def parse_output(output):
    match = re.search(r"\[[\s\S]*\]", output)
    if not match:
        print("[!] No JSON found.\n", output[:800])
        return []
    try:
        return json.loads(match.group(0))
    except Exception:
        try:
            return ast.literal_eval(match.group(0))
        except Exception as e:
            print("Parse error:", e)
            print(output[:800])
            return []

if __name__ == "__main__":
    llm = load_llm()

    brief = """
    Chalet rénové près de Serre-Chevalier avec sauna, parfait pour le ski et les randonnées.
    Convient aux familles et propose des réservations en ligne.
    """

    prompt = build_prompt(brief)
    result = llm(prompt)[0]["generated_text"]

    print("\n--- RAW OUTPUT ---\n")
    print(result[:1500])
    print("\n--- PARSED ---\n")
    print(parse_output(result))
