# ml/llm_category_scenarios.py

import os
import re
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import time

# =========================================================
# 1. Model Loading
# =========================================================

# def load_llm(model_name: str = "HuggingFaceH4/zephyr-7b-alpha", max_new_tokens: int = 512):
#     """
#     Load an LLM for category scenario generation.
#     """
#     print(f"[LLM] Loading model: {model_name}...")

#     tokenizer = AutoTokenizer.from_pretrained(model_name)

#     try:
#         model = AutoModelForCausalLM.from_pretrained(
#             model_name,
#             torch_dtype=torch.float16,
#             device_map="auto"
#         )
#         print("[LLM] Using accelerate with device_map='auto'.")
#     except Exception as e:
#         print(f"[LLM] Accelerate not available ({e}). Falling back to CPU.")
#         model = AutoModelForCausalLM.from_pretrained(
#             model_name,
#             torch_dtype=torch.float32,
#             device_map=None
#         )

#     llm_pipe = pipeline(
#         "text-generation",
#         model=model,
#         tokenizer=tokenizer,
#         max_new_tokens=max_new_tokens,
#         temperature=0.0,   
#         do_sample=False   
#     )
#     print("[LLM] Model loaded successfully.")
#     return llm_pipe

# from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
# import torch

# def load_llm(model_name="mistralai/Mistral-7B-Instruct-v0.3", max_new_tokens=200):
#     print(f"[LLM] Loading model: {model_name}...")

#     tokenizer = AutoTokenizer.from_pretrained(model_name)

#     # # quantize aggressively for 8GB GPU
#     # bnb_config = BitsAndBytesConfig(
#     #     load_in_4bit=True,
#     #     bnb_4bit_quant_type="nf4",
#     #     bnb_4bit_use_double_quant=True,
#     #     llm_int8_enable_fp32_cpu_offload=True  # allows partial CPU spillover
#     # )

#     # model = AutoModelForCausalLM.from_pretrained(
#     #     model_name,
#     #     device_map="auto",
#     #     quantization_config=bnb_config,
#     #     low_cpu_mem_usage=True
#     # )

#     quantization_config = BitsAndBytesConfig(load_in_4bit=True)
#     model = AutoModelForCausalLM.from_pretrained(..., quantization_config=quantization_config)

#     model = AutoModelForCausalLM.from_pretrained(
#     model_name,
#     torch_dtype=torch.float16,
#     device_map="auto"   
#     )

#     llm_pipe = pipeline(
#         "text-generation",
#         model=model,
#         tokenizer=tokenizer,
#         max_new_tokens=max_new_tokens,
#         temperature=0.2,
#         top_p=0.9,
#         repetition_penalty=1.05,
#         do_sample=False
#     )

#     _ = llm_pipe("Bonjour", max_new_tokens=1)
#     print("[LLM] Model loaded with 4-bit quantization (optimized for 8GB GPU).")
#     print("GPU memory used (MB):", torch.cuda.memory_allocated(0) / 1e6)
#     return llm_pipe


# def load_llm(model_name: str = "HuggingFaceH4/zephyr-7b-alpha", max_new_tokens: int = 512):
#     """
#     Load Zephyr-7B on GPU (float16), without double-assigning device.
#     """
#     print(f"[LLM] Loading model: {model_name}...")

#     tokenizer = AutoTokenizer.from_pretrained(model_name)

#     model = AutoModelForCausalLM.from_pretrained(
#         model_name,
#         torch_dtype=torch.float16,        # fits into 8 GB VRAM
#         device_map="auto",                # let accelerate place it on GPU
#         low_cpu_mem_usage=True
#     )

#     if tokenizer.pad_token is None:
#         tokenizer.pad_token = tokenizer.eos_token

#     # NOTE: no `device` argument here!
#     llm_pipe = pipeline(
#         "text-generation",
#         model=model,
#         tokenizer=tokenizer,
#         max_new_tokens=1024,     
#         temperature=0.8,
#         top_p=0.9,
#         do_sample=True,
#     )


#     print("[LLM] Model loaded successfully with accelerate.")
#     return llm_pipe

# # ml/llm_category_scenarios.py
# import torch
# import logging
# from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
# from accelerate import init_empty_weights, load_checkpoint_and_dispatch

# logger = logging.getLogger(__name__)

# _LLM_CACHE = None  # global singleton

# def load_llm(model_name):
#     """
#     Load an LLM safely on GPU (4-bit quantized) with optional CPU offload if VRAM is tight.
#     Works well on RTX 4070 + 16 GB RAM.
#     """
#     global _LLM_CACHE
#     if _LLM_CACHE is not None and _LLM_CACHE.get("name") == model_name:
#         return _LLM_CACHE["pipe"]

#     import os, torch
#     from transformers import (
#         AutoTokenizer,
#         AutoModelForCausalLM,
#         pipeline,
#         BitsAndBytesConfig,
#     )

#     logger.info(f"[LLM] Loading model: {model_name} ...")

#     quant_config = BitsAndBytesConfig(
#         load_in_4bit=True,
#         bnb_4bit_use_double_quant=True,
#         bnb_4bit_quant_type="nf4",
#         bnb_4bit_compute_dtype=torch.float16,
#     )

#     tokenizer = AutoTokenizer.from_pretrained(model_name)

#     # the clean, compatible way
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name,
#         torch_dtype=torch.float16,
#         quantization_config=quant_config,
#         device_map="auto",
#         trust_remote_code=True,
#         low_cpu_mem_usage=True,
#         offload_folder="./offload",     # optional temp folder for CPU spillover
#     )

#     llm_pipe = pipeline(
#         "text-generation",
#         model=model,
#         tokenizer=tokenizer,
#         max_new_tokens=350,
#         do_sample=True,
#         temperature=0.7,
#         top_p=0.9,
#     )

#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     logger.info(f"[LLM] Model loaded successfully on {device}.")
#     _LLM_CACHE = {"name": model_name, "pipe": llm_pipe}
#     return llm_pipe

# ml/llm_category_scenarios.py
import os
import json
import re
import torch
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig

logger = logging.getLogger(__name__)

# ---------- Smart, simple model cache (1 model at a time) ----------
class _LLMManager:
    def __init__(self):
        self.name = None
        self.pipe = None

    def unload(self):
        if self.pipe is not None:
            try:
                # release references first
                self.pipe = None
                torch.cuda.empty_cache()
            except Exception:
                pass
        self.name = None

    def load(self, model_name: str):
        """Load model only if different from currently loaded one."""
        if self.name == model_name and self.pipe is not None:
            return self.pipe  # already loaded

        self.unload()
        logger.info(f"[LLM] Loading model: {model_name} ...")

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )

        # tokenizer: Mistral/Qwen need sentencepiece installed
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

        # NOTE: keep it simple; 4-bit + device_map="auto" works on RTX 4070
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            quantization_config=quant_config,
            device_map={"": "cuda:0"},               # <— force ALL layers on GPU
            max_memory={"cuda:0": "6GiB", "cpu": "16GiB"},  # <— safe for 8GB VRAM GPUs
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            offload_folder="./offload",  # <— spillover if needed
        )

        gen_kwargs = dict(
            max_new_tokens=350,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            return_full_text=False,
        )

        self.pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, **gen_kwargs)
        self.name = model_name
        logger.info(f"[LLM] Model loaded successfully on {'cuda' if torch.cuda.is_available() else 'cpu'}.")
        return self.pipe

# singleton
_LLM = _LLMManager()

def load_llm(model_name: str):
    """Public entrypoint used by Streamlit."""
    return _LLM.load(model_name)

def current_llm_name() -> str | None:
    return _LLM.name

def unload_llm():
    _LLM.unload()

# def load_llm(model_name="HuggingFaceH4/zephyr-7b-alpha"):
#     global _LLM_CACHE
#     if _LLM_CACHE is not None:
#         return _LLM_CACHE  # already loaded, reuse it immediately

#     logger.info(f"[LLM] Loading model: {model_name} ...")

#     quant_config = BitsAndBytesConfig(
#         load_in_4bit=True,
#         bnb_4bit_compute_dtype=torch.float16,
#         bnb_4bit_use_double_quant=True,
#         bnb_4bit_quant_type="nf4",
#     )

#     tokenizer = AutoTokenizer.from_pretrained(model_name)

#     model = AutoModelForCausalLM.from_pretrained(
#         model_name,
#         device_map="auto",
#         quantization_config=quant_config,
#         torch_dtype=torch.float16,
#         trust_remote_code=True,
#         local_files_only=False,
#     )

#     llm_pipe = pipeline(
#         "text-generation",
#         model=model,
#         tokenizer=tokenizer,
#         max_new_tokens=350,
#         do_sample=True,
#         temperature=0.7,
#         top_p=0.9,
#     )

#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     logger.info(f"[LLM] Model loaded successfully on {device}.")
#     _LLM_CACHE = llm_pipe
#     return llm_pipe

# from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
# import torch

# def load_llm(model_name="HuggingFaceH4/zephyr-7b-alpha", quantized=False):
#     print(f"[INFO] Loading model: {model_name}")
#     dtype = torch.float16 if torch.cuda.is_available() else torch.float32

#     if quantized:
#         pipe = pipeline(
#             "text-generation",
#             model=model_name,
#             torch_dtype=dtype,
#             device_map="auto",
#             load_in_4bit=True,
#         )
#     else:
#         pipe = pipeline(
#             "text-generation",
#             model=model_name,
#             torch_dtype=dtype,
#             device_map="auto",
#         )

#     return pipe

# =========================================================
# 2. Prompt Builder
# =========================================================

def build_scenario_prompt(description: str) -> str:
    return f"""
Tu es un assistant marketing touristique.
À partir du texte ci-dessous, génère 5 scénarios réalistes d'entreprise.
Réponds uniquement au format JSON entre les balises suivantes :

<BEGIN_JSON>
[
  {{
    "name": "Nom du scénario",
    "category": "Catégorie Google Business",
    "strategy": "Courte stratégie (1–2 phrases)",
    "attributes": ["att1", "att2", "att3"]
  }}
]
<END_JSON>

Texte :
\"\"\"{description}\"\"\"
""".strip()


# =========================================================
# 3. Scenario Generation
# =========================================================

import ast

def safe_json_extract(raw_output: str):
    """Try multiple fallback strategies to extract JSON or Python-like lists."""
    # 1️ Try strict JSON block [ ... ]
    match = re.search(r"\[.*\]", raw_output, re.DOTALL)
    if match:
        json_str = match.group(0).strip()
        try:
            scenarios = json.loads(json_str)
        except json.JSONDecodeError:
            # 2️ Try relaxed Python-style list
            try:
                scenarios = ast.literal_eval(json_str)
            except Exception:
                scenarios = []
    else:
        # 3️ Try to find a single dict { ... }
        match = re.search(r"\[[\s\S]*\]|\{[\s\S]*\}", raw_output)
        if match:
            try:
                scenarios = [json.loads(match.group(0))]
            except Exception:
                scenarios = []
        else:
            scenarios = []

    #  Clean up invalid entries (like Ellipsis or placeholders)
    cleaned = []
    for s in scenarios:
        if isinstance(s, dict):
            # Skip if it's just template placeholders
            if "Nom du scénario" in s.get("name", "") or s == {...}:
                continue
            cleaned.append(s)
    return cleaned

import json
import re
import logging

logger = logging.getLogger(__name__)

def generate_scenarios(text, llm_pipe, max_new_tokens=400, temperature=0.5):
    if not text.strip():
        return [{
            "name": "Aucun scénario",
            "category": "—",
            "strategy": "Pas assez d'informations pour générer une stratégie.",
            "attributes": []
        }]
    
    prompt = f"""
Tu es un expert en marketing touristique francophone.
Analyse le texte ci-dessous et produis **uniquement** un tableau JSON valide contenant 2 ou 3 objets.
Chaque objet doit avoir ces champs :
- "name" : un titre court
- "category" : la catégorie Google Business pertinente
- "strategy" : une brève stratégie marketing (1 à 2 phrases)
- "attributes" : une liste de 3 à 5 attributs recommandés

Voici un exemple de format attendu :
[
  {{
    "name": "Nom du lieu",
    "category": "restaurant",
    "strategy": "Mettre en avant la cuisine locale sur Google et les réseaux sociaux.",
    "attributes": ["Terrasse", "Réservations en ligne", "Menu végétarien"]
  }}
]

Texte à analyser :
\"\"\"{text}\"\"\"

Commence ta réponse JSON immédiatement, sans aucune explication, ni texte avant ou après :
"""
    try:
        raw = llm_pipe(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=False,
            return_full_text=False
        )[0]["generated_text"]

        import re, json
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            json_text = match.group(0)
            json_text = re.sub(r",\s*([\]}])", r"\1", json_text)
            scenarios = json.loads(json_text)
            if isinstance(scenarios, list) and scenarios:
                return scenarios

        # Fallback: not JSON — build a minimal scenario
        logger.warning("[LLM] No valid JSON found; using fallback parse.")
        cleaned = raw.strip().split("\n")[:4]
        fallback = " ".join(cleaned).strip()
        return [{
            "name": "Stratégie générique",
            "category": "hébergement",
            "strategy": fallback or "Mettre en avant le sauna, la proximité du lac et les activités de plein air.",
            "attributes": ["Sauna", "Vue sur lac", "Randonnée", "Famille"]
        }]

    except Exception as e:
        logger.warning(f"[LLM] Failed to parse Zephyr output: {e}")
        return [{
            "name": "Stratégie générique",
            "category": "hébergement",
            "strategy": "Mettre en avant le sauna, la proximité du lac et les activités de plein air.",
            "attributes": ["Sauna", "Vue sur lac", "Randonnée", "Famille"]
        }]
    
    # raw = llm_pipe(
    #     prompt,
    #     max_new_tokens=max_new_tokens,
    #     temperature=temperature,
    #     do_sample=False,
    #     return_full_text=False
    # )[0]["generated_text"]

    # try:
    #     match = re.search(r"\[.*\]", raw, re.DOTALL)
    #     if not match:
    #         logger.warning("[LLM] No JSON found in output.")
    #         return []
    #     json_text = match.group(0)
    #     json_text = re.sub(r",\s*([\]}])", r"\1", json_text)
    #     json_text = json_text.strip()
    #     return json.loads(json_text)
    # except Exception as e:
    #     logger.warning("[LLM] Failed to parse JSON. Raw output snippet:\n%s\n", raw[:600])
    #     return []


# def generate_scenarios(description: str, llm_pipe, max_new_tokens: int = 600):
#     if not description or not description.strip():
#         print("[LLM] Empty description provided. No scenarios generated.")
#         return []

#     # Direct access to model and tokenizer
#     model = llm_pipe.model
#     tokenizer = llm_pipe.tokenizer

#     prompt = build_scenario_prompt(description)
#     inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=max_new_tokens,
#             temperature=0.8,
#             top_p=0.9,
#             do_sample=True,
#             eos_token_id=tokenizer.eos_token_id
#         )

#     raw_output = tokenizer.decode(outputs[0], skip_special_tokens=True)

#     # Extract only JSON between markers if present
#     match = re.search(r"<BEGIN_JSON>([\s\S]*?)<END_JSON>", raw_output)
#     if not match:
#         print("[LLM] No JSON detected. Showing snippet:")
#         print(raw_output[:800])
#         return []

#     json_str = match.group(1).strip()

#     try:
#         data = json.loads(json_str)
#     except json.JSONDecodeError:
#         try:
#             data = ast.literal_eval(json_str)
#         except Exception:
#             print("[LLM] Failed to parse JSON.")
#             print(json_str[:600])
#             return []

#     if isinstance(data, dict):
#         data = [data]
#     return [d for d in data if isinstance(d, dict)]


# # =========================================================
# # 4. CLI Test (Optional)
# # =========================================================

# if __name__ == "__main__":
#     # Simple manual test to check the LLM output

#     start = time.time()
#     llm_pipe = load_llm()
#     print(f"Model loaded in {time.time()-start:.2f}s")

#     prompt = build_scenario_prompt("Petit café moderne avec galerie d'art locale.")
#     start = time.time()
#     first_output = llm_pipe(prompt)[0]["generated_text"]
#     print(f"First generation took {time.time()-start:.2f}s")

#     start = time.time()
#     second_output = llm_pipe(prompt)[0]["generated_text"]
#     print(f"Second generation took {time.time()-start:.2f}s")

#     test_description = (
#         "Café-musée moderne qui propose des expositions locales et du café artisanal "
#         "dans une ambiance conviviale."
#     )

#     scenarios = generate_scenarios(test_description, llm_pipe)

#     if not scenarios:
#         print("No scenarios generated.")
#     else:
#         print(f" {len(scenarios)} scenarios generated:\n")
#         for s in scenarios:
#             print(f"Nom: {s.get('name', '')}")
#             print(f"Catégorie: {s.get('category', '')}")
#             print(f"Stratégie: {s.get('strategy', '')}")
#             print(f"Attributs: {s.get('attributes', [])}")
#             print("-" * 40)
