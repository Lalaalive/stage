# ml/llm_category_scenarios.py
import json, re, logging, os, torch, ast
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline

logger = logging.getLogger(__name__)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class _LLM:
    _instance = None
    
    @classmethod
    def load(cls, model_name):
        if cls._instance is None:
            if DEVICE == "cuda":
                # 4-bit quantization for GPU (saves VRAM)
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16
                )
                
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    quantization_config=bnb_config,
                    device_map="auto",
                    trust_remote_code=True,
                    low_cpu_mem_usage=True
                )
            else:
                # CPU mode (no quantization)
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    device_map="cpu",
                    trust_remote_code=True,
                    torch_dtype=torch.float32
                )
            
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            cls._instance = (model, tokenizer)
        
        return cls._instance


class _LLMManager:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.name = None

    def load(self, model_name: str):
        if self.model is None or self.name != model_name:
            print(f"[LLM] Loading {model_name} on {DEVICE}...")
            try:
                if DEVICE == "cuda":
                    # try efficient 4-bit quant with fp32 CPU offload enabled
                    bnb_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.float16,
                        llm_int8_enable_fp32_cpu_offload=True
                    )
                    # IMPORTANT: disable low_cpu_mem_usage to avoid meta-tensor state_dict issues
                    self.model = AutoModelForCausalLM.from_pretrained(
                        model_name,
                        quantization_config=bnb_config,
                        device_map="auto",
                        trust_remote_code=True,
                        low_cpu_mem_usage=False
                    )
                else:
                    # CPU-only (no quant) fallback
                    self.model = AutoModelForCausalLM.from_pretrained(
                        model_name,
                        device_map={"": "cpu"},
                        trust_remote_code=True,
                        torch_dtype=torch.float32,
                        low_cpu_mem_usage=True
                    )

            except Exception as e:
                # If GPU quantized load fails (OOM / meta tensor errors), fallback to CPU-only load
                print(f"[LLM] Quantized GPU load failed ({type(e).__name__}: {e}). Falling back to CPU-only load (slower).")
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    device_map={"": "cpu"},
                    trust_remote_code=True,
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=True
                )

            # tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.name = model_name
            print(f"[LLM] Model loaded successfully (name={self.name})")

        return (self.model, self.tokenizer)
    
    def unload(self):
        if self.model is not None:
            del self.model
            del self.tokenizer
            self.model = None
            self.tokenizer = None
            self.name = None

_LLM = _LLMManager()

def load_llm(model_name: str):
    return _LLM.load(model_name)

def current_llm_name():
    return _LLM.name

def unload_llm():
    _LLM.unload()

# ---------------- Prompt / generation (unchanged api) ----------------
def build_scenario_prompt(description: str, primary_category: str = None,
                          allowed_categories: list = None,
                          candidate_attrs: list = None,
                          desired_n: int = 3) -> str:
    allowed_categories = allowed_categories or []
    candidate_attrs = candidate_attrs or []

    cat_list_str = ", ".join(allowed_categories[:50]) if allowed_categories else "aucune"
    # give a short list of candidate attrs (pretty names)
    attrs_snippet = ""
    if candidate_attrs:
        # limit length to avoid huge prompt
        sample = candidate_attrs[:120]
        attrs_snippet = "\nAttributs disponibles (exemples) :\n- " + "\n- ".join(sample)

    prompt = f"""Tu es un expert en marketing touristique francophone.
Génère EXACTEMENT {desired_n} scénarios réalistes et différents pour l'établissement décrit.
Réponds UNIQUEMENT avec un tableau JSON valide (pas de texte avant/après).

Contraintes :
- Catégorie principale attendue: "{primary_category}" (catégorie pertinente)(privilégie cette catégorie).
- Les catégories possibles (pour primaire et secondaires) doivent être choisies parmi: {cat_list_str}.
- Les secondary_categories doivent être 0 à 9 catégories choisies dans cette liste.
- Les attributs doivent être choisis UNIQUEMENT parmi la liste d'attributs disponibles fournie (utilise les noms lisibles, ex: 'wifi gratuit', 'terrasse').
- Pour chaque scénario, fournis 3 à 5 attributs pertinents.
- La stratégie marketing DOIT être rédigée en français. N'écris pas en anglais.

Format EXACT (exemple) :
[
  {{
    "name": "Titre court",
    "category": "bar",
    "strategy": "Stratégie marketing (1-2 phrases, en français)",
    "attributes": ["wifi gratuit", "terrasse", "parking"],
    "secondary_categories": ["café"]
  }},
  ...
]

{attrs_snippet}

Texte à analyser:
\"\"\"{description}\"\"\"

JSON:
"""
    return prompt

def normalize_scenario_keys(s: dict):
    """Normalize LLM JSON keys to unified schema."""
    mapping = {
        "name": ["name", "nom", "titre", "title", "scenario", "scénario"],
        "category": ["category", "categorie", "catégorie", "google_category", "type", "primary_category"],
        "strategy": ["strategy", "strategie", "stratégie", "marketing_strategy", "plan", "approche"],
        "attributes": ["attributes", "attributs", "recommandations", "attrs", "features", "tags"],
        "secondary_categories": ["secondary_categories", "secondary_categorie", "secondary", "other_categories", "related_categories"]
    }
    
    new = {}
    
    # Map old keys to new ones
    for key, old_names in mapping.items():
        for old_name in old_names:
            if old_name in s:
                new[key] = s[old_name]
                break
    
    # Defaults if missing
    new.setdefault("name", "Sans nom")
    new.setdefault("category", "—")
    new.setdefault("strategy", "—")
    new.setdefault("attributes", [])
    new.setdefault("secondary_categories", [])
    
    # Clean strategy
    if not isinstance(new["strategy"], str) or new["strategy"].lower() in ["json", "none", ""]:
        new["strategy"] = "—"
    
    # Ensure attributes is list of strings
    if not isinstance(new["attributes"], list):
        new["attributes"] = []
    new["attributes"] = [str(a).strip() for a in new["attributes"] if str(a).strip()]
    
    # Ensure secondary_categories is list of strings
    if not isinstance(new["secondary_categories"], list):
        new["secondary_categories"] = []
    new["secondary_categories"] = [str(a).strip() for a in new["secondary_categories"] if str(a).strip()]
    
    return new

def safe_json_extract(raw_output: str):
    """Extract JSON from LLM output with fallback."""
    try:
        print(f"[DEBUG] Raw LLM output (first 300 chars):\n{raw_output[:300]}")
        
        # Strip markdown code blocks
        cleaned_output = raw_output.strip()
        if cleaned_output.startswith("```json"):
            cleaned_output = cleaned_output[7:]  # Remove ```json
        elif cleaned_output.startswith("```"):
            cleaned_output = cleaned_output[3:]  # Remove ```
        
        if cleaned_output.endswith("```"):
            cleaned_output = cleaned_output[:-3]  # Remove trailing ```
        
        cleaned_output = cleaned_output.strip()
        print(f"[DEBUG] After markdown strip (first 200 chars):\n{cleaned_output[:200]}")
        
        # Strategy 1: Try to find JSON array [...]
        try:
            match = re.search(r"\[\s*\{[\s\S]*?\}\s*(?:,\s*\{[\s\S]*?\}\s*)*\]", cleaned_output)
            if match:
                json_str = match.group(0)
                print(f"[DEBUG] Found array, parsing...")
                scenarios = json.loads(json_str)
                if not isinstance(scenarios, list):
                    scenarios = [scenarios]
                print(f"[DEBUG] Successfully parsed {len(scenarios)} scenarios from array")
                
                # Normalize all scenarios
                cleaned = []
                for s in scenarios:
                    if isinstance(s, dict):
                        normalized = normalize_scenario_keys(s)
                        cleaned.append(normalized)
                
                print(f"[DEBUG] Cleaned {len(cleaned)} scenarios")
                return cleaned
        except Exception as e:
            print(f"[DEBUG] Array parsing failed: {e}")
        
        # Strategy 2: Try to find single JSON object {...}
        # Use a more careful regex that stops at the first complete object
        try:
            # Find the first { and count braces to find matching }
            start_idx = cleaned_output.find('{')
            if start_idx != -1:
                brace_count = 0
                in_string = False
                escape_next = False
                
                for i in range(start_idx, len(cleaned_output)):
                    char = cleaned_output[i]
                    
                    if escape_next:
                        escape_next = False
                        continue
                    
                    if char == '\\':
                        escape_next = True
                        continue
                    
                    if char == '"' and not escape_next:
                        in_string = not in_string
                    
                    if not in_string:
                        if char == '{':
                            brace_count += 1
                        elif char == '}':
                            brace_count -= 1
                            if brace_count == 0:
                                json_str = cleaned_output[start_idx:i+1]
                                print(f"[DEBUG] Found single object, parsing...")
                                scenario = json.loads(json_str)
                                print(f"[DEBUG] Successfully parsed single scenario")
                                
                                normalized = normalize_scenario_keys(scenario)
                                print(f"[DEBUG] Cleaned scenario")
                                return [normalized]
        except Exception as e:
            print(f"[DEBUG] Single object parsing failed: {e}")
        
        print(f"[DEBUG] No valid JSON found in output")
        return []
    
    except Exception as e:
        print(f"[DEBUG] Error: {e}")
        logger.error(f"Error extracting JSON: {e}")
        import traceback
        traceback.print_exc()
        return []

def generate_scenarios(text: str, llm_pipe, max_new_tokens=700, temperature=0.9,
                       desired_n: int = 3, allowed_categories: list = None,
                       candidate_attrs: list = None, max_retries: int = 3,
                       primary_category: str = None):
    """Generate marketing scenarios; request multiple distinct sequences and deduplicate."""
    if not text.strip():
        return []

    attempts = 0
    current_temp = temperature

    # enhance prompt to force distinct scenarios
    base_prompt = build_scenario_prompt(text,
                                       primary_category=primary_category,
                                       allowed_categories=allowed_categories,
                                       candidate_attrs=candidate_attrs,
                                       desired_n=desired_n)
    # make explicit distinctness instruction
    base_prompt += ("\nIMPORTANT: Les scénarios doivent être clairement différents les uns des autres. "
                    "Varie volontairement la stratégie, le public ciblé et les attributs pour chaque scénario.\n")

    while attempts < max_retries:
        attempts += 1
        try:
            print(f"[DEBUG] Generating attempt {attempts}/{max_retries} (temp={current_temp:.2f}) primary={primary_category}")

            pipe = pipeline(
                "text-generation",
                model=llm_pipe[0],
                tokenizer=llm_pipe[1],
                # device is handled by accelerate; do not pass device here
            )

            # request multiple sampled sequences in one call
            outputs = pipe(
                base_prompt,
                max_new_tokens=max_new_tokens,
                temperature=current_temp,
                top_p=0.95,
                top_k=50,
                do_sample=True,
                repetition_penalty=1.2,
                num_return_sequences=desired_n,
                return_full_text=False
            )

            # outputs is a list (one per return sequence)
            collected = []
            seen_keys = set()
            for out in outputs:
                raw = out.get("generated_text", "")
                candidates = safe_json_extract(raw)
                for c in candidates:
                    # create a stable dedup key: normalized name + strategy (fallback to entire JSON)
                    nm = str(c.get("name", "")).strip().lower()
                    stg = str(c.get("strategy", "")).strip().lower()
                    key = (nm, stg) if nm or stg else json.dumps(c, sort_keys=True)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    collected.append(c)
                    if len(collected) >= desired_n:
                        break
                if len(collected) >= desired_n:
                    break

            print(f"[DEBUG] attempt {attempts} -> collected {len(collected)} unique scenarios")
            if len(collected) >= desired_n:
                return collected[:desired_n]

            # not enough distinct outputs, increase diversity and retry
            current_temp = min(1.0, current_temp + 0.15)

        except Exception as e:
            print(f"[DEBUG] Generation error attempt {attempts}: {e}")
            import traceback
            traceback.print_exc()
            current_temp = min(1.0, current_temp + 0.2)

    # final best-effort: return whatever unique scenarios we parsed
    print(f"[DEBUG] Max retries reached. Returning {len(collected) if 'collected' in locals() else 0} scenarios")
    return collected[:desired_n] if 'collected' in locals() else []

def generate_scenarios_with_validation(text, llm_pipe, scenario_builder, max_new_tokens=400):
    """
    Generate scenarios and validate/filter them using ScenarioBuilder.
    """
    if not text.strip():
        return []
    
    # Call existing generation
    raw_scenarios = generate_scenarios(text, llm_pipe, max_new_tokens)
    
    # Validate each one
    validated = []
    for raw_s in (raw_scenarios or []):
        if not isinstance(raw_s, dict):
            continue
        
        built = scenario_builder.build_scenario(
            name=raw_s.get("name", ""),
            primary_category=raw_s.get("category", ""),
            strategy=raw_s.get("strategy", ""),
            attributes=raw_s.get("attributes", [])
        )
        
        if built:
            validated.append(built)
    
    return validated

