# streamlit_app.py - key changes

import os

import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

os.environ['HF_HOME'] = './cache/huggingface'
os.environ['TRANSFORMERS_CACHE'] = './cache/transformers'
os.environ['TORCH_HOME'] = './cache/torch'

import os
import pandas as pd
import streamlit as st
from difflib import get_close_matches

from ml.category_dict import build_category_attribute_dict
from ml.recommenders_xgb import load_xgb_model, recommend_for_business_shap
from ml.llm_recommender import load_embedder, precompute_attribute_embeddings, recommend_from_text
from ml.llm_category_scenarios import load_llm, generate_scenarios
from ml.scenario_builder import ScenarioBuilder

st.set_page_config(page_title="Recommandation d'attributs et scénarios marketing", layout="centered")
st.title("Recommandation d'attributs et scénarios marketing")

@st.cache_resource(show_spinner=True)
def get_category_gate():
    """Load category mappings (lightweight CSV-based)"""
    cats, bin_cols = build_category_attribute_dict("./data/train_df.parquet", "./category_attributes_final.csv")
    return cats, bin_cols

@st.cache_resource(show_spinner=True)
def get_scenario_builder():
    return ScenarioBuilder("./category_attributes_final.csv")

def format_attributes(attr_list):
    clean = []
    for a in attr_list or []:
        if isinstance(a, str):
            parts = a.split("/")
            clean.append(parts[-1] if parts else a)
    return "\n".join(f"{i+1}. {x}" for i, x in enumerate(clean))

category_allowed, bin_cols = get_category_gate()
scenario_builder = get_scenario_builder()
pretty_attr_map = {a: a.split("/")[-1] for a in bin_cols}

st.sidebar.header("Options de génération")
st.sidebar.info(f" Appareil: **{DEVICE.upper()}**")
disable_llm = st.sidebar.checkbox("Désactiver LLM (plus rapide)", value=False)
disable_text = st.sidebar.checkbox("Désactiver modèle texte", value=False)
speed_mode = st.sidebar.checkbox("Mode rapide: embeddings par catégorie", value=True)

with st.form("input_form"):
    name = st.text_input("Nom de l'établissement")
    category = st.selectbox("Catégorie", sorted(category_allowed.keys()))
    latitude = st.number_input("Latitude", format="%.6f")
    longitude = st.number_input("Longitude", format="%.6f")
    brief = st.text_area("Brief descriptif", height=200)
    
    existing_attrs_labels = st.multiselect(
        "Attributs déjà présents",
        options=list(pretty_attr_map.values()),
        help="Sélectionnez les attributs déjà possédés."
    )
    existing_attrs = [k for k, v in pretty_attr_map.items() if v in existing_attrs_labels]
    
    top_k = st.slider("Nombre d'attributs à recommander", 3, 20, 10)
    submitted = st.form_submit_button("Générer les recommandations")

if submitted:
    sel_cat_norm = (category or "").strip().lower()
    allowed_for_selected = category_allowed.get(sel_cat_norm, [])
    
    row = {
        "title": name,
        "categoryKey": sel_cat_norm,
        "location/lat": latitude,
        "location/lng": longitude,
        "description": brief,
    }
    
    # ========== MODEL 1: XGBoost + SHAP ==========
    st.header("Recommandations par Modèle")
    
    with st.spinner("Chargement XGBoost…"):
        model_path = os.path.join("models", "xgb_model.pkl")
        xgb_model, features, shap_explainer = load_xgb_model(model_path)
        row_full = {**{f: 0.0 for f in features}, **row}
        rec_xgb, _sv = recommend_for_business_shap(pd.Series(row_full), features=features, explainer=shap_explainer)
        if allowed_for_selected:
            rec_xgb = [a for a in rec_xgb if a in allowed_for_selected]
            if len(rec_xgb) < top_k:
                fallback = [c for c in features if c.startswith("additionalInfo/") and c in allowed_for_selected]
                for a in fallback:
                    if a not in rec_xgb:
                        rec_xgb.append(a)
                    if len(rec_xgb) >= top_k:
                        break
        rec_xgb = rec_xgb[:top_k]
    
    st.subheader("XGBoost + SHAP")
    st.text(format_attributes(rec_xgb))
    
    # ========== MODEL 2: Similarity ==========
    with st.spinner("Chargement similarité…"):
        from ml.recommenders_similarity import load_similarity_index, recommend_for_business_similarity
        params = load_similarity_index(os.path.join("models", "similarity_index.faiss"))
        rec_sim = recommend_for_business_similarity(pd.Series(row), params, K=top_k)
    
    st.subheader("Similarité")
    st.text(format_attributes(rec_sim))
    
    # ========== MODEL 3: Text (Sentence Transformers) ==========
    st.subheader("Texte (Sentence Transformers)")
    if disable_text:
        st.info("Modèle texte désactivé (option de vitesse)")
    else:
        try:
            with st.spinner("Encodage texte…"):
                embedder = load_embedder()
                cand_attrs = allowed_for_selected if (speed_mode and allowed_for_selected) else bin_cols
                attr_emb = precompute_attribute_embeddings(embedder, cand_attrs)
                rec_text = recommend_from_text(brief or "", embedder, attr_emb, cand_attrs, known_attrs=existing_attrs, top_k=top_k)
            st.text(format_attributes(rec_text))
        except Exception as e:
            st.warning(f"Recommandation texte indisponible: {e}")
    
    # ========== MODEL 4: LLM Scenarios with Categories ==========
    st.subheader("Scénarios (LLM)")
    if disable_llm:
        st.info("LLM désactivé (option de vitesse)")
    else:
        with st.spinner("Génération des scénarios…"):
            try:
                # load XGBoost once (no stray prints)
                xgb_model, features, shap_explainer = load_xgb_model(os.path.join("models", "xgb_model.pkl"))

                # prepare LLM and constraints (prioritise selected category)
                llm_pipe = load_llm("HuggingFaceH4/zephyr-7b-alpha")
                allowed_cats = [sel_cat_norm] + [c for c in list(category_allowed.keys()) if c != sel_cat_norm][:20]
                # increase candidate examples (LLM will use these names when choosing attributes)
                cand_pretty = [pretty_attr_map[a] for a in category_allowed.get(sel_cat_norm, [])][:250]

                simple_brief = f"Établissement: {sel_cat_norm}. Description: {brief}"
                scenarios = generate_scenarios(simple_brief,
                                               llm_pipe,
                                               max_new_tokens=700,
                                               temperature=0.75,
                                               desired_n=3,
                                               allowed_categories=allowed_cats,
                                               candidate_attrs=cand_pretty,
                                               max_retries=3,
                                               primary_category=sel_cat_norm)

                # load similarity index once
                from ml.recommenders_similarity import load_similarity_index, recommend_for_business_similarity
                sim_params = load_similarity_index(os.path.join("models", "similarity_index.faiss"))

                # embedder if enabled
                embedder = None
                if not disable_text:
                    try:
                        embedder = load_embedder()
                    except Exception as e:
                        st.warning(f"Impossible de charger l'embedder: {e}")
                        embedder = None

                if not scenarios:
                    st.warning("Le LLM n'a pas pu générer de scénarios valides. Vérifiez les logs du terminal.")
                else:
                    for i, raw_s in enumerate(scenarios or []):
                        validated = scenario_builder.build_scenario(
                            name=raw_s.get("name", "Scénario sans nom"),
                            primary_category=raw_s.get("category", sel_cat_norm),
                            strategy=raw_s.get("strategy", "—"),
                            attributes=raw_s.get("attributes", []),
                            secondary_categories=raw_s.get("secondary_categories", [])
                        )

                        if not validated:
                            st.warning(f"Scénario {i+1} non validé (catégorie incompatible ou manquante)")
                            continue

                        primary = validated['primary_category']
                        allowed_for_primary = set(category_allowed.get(primary, []))
                        top_k_scenario = min(top_k, 10)

                        # candidate attrs for recommenders limited by scenario category
                        cand_attrs = list(allowed_for_primary) if allowed_for_primary else bin_cols

                        with st.expander(f"Scénario {i+1}: {validated['name']}"):
                            st.markdown(f"**Catégorie primaire:** `{validated['primary_category']}`")
                            if validated['secondary_categories']:
                                st.markdown(f"**Catégories secondaires:** {', '.join([f'`{c}`' for c in validated['secondary_categories']])}")
                            st.markdown(f"**Stratégie:** {validated['strategy']}")

                            # NOTE: skip showing LLM raw attributes (we rely on the recommenders below)
                            # ===== XGBoost + SHAP recommendations (filtered to category) =====
                            try:
                                row_full = {**{f: 0.0 for f in features}, **row}
                                rec_xgb, _sv = recommend_for_business_shap(pd.Series(row_full), features=features, explainer=shap_explainer)
                                # keep only allowed attributes for this primary category
                                rec_xgb = [a for a in rec_xgb if a in allowed_for_primary][:top_k_scenario]
                            except Exception as e:
                                rec_xgb = []
                                st.write(f"Erreur XGBoost: {e}")

                            st.markdown("**XGBoost + SHAP :**")
                            if rec_xgb:
                                st.text(format_attributes(rec_xgb))
                            else:
                                st.info("Aucun attribut proposé par XGBoost pour cette catégorie")

                            # ===== Similarity recommendations (respect scenario category) =====
                            try:
                                # try to pass candidate attrs to similarity recommender if supported
                                try:
                                    rec_sim = recommend_for_business_similarity(pd.Series(row), sim_params, K=top_k_scenario, candidate_attrs=cand_attrs)
                                except TypeError:
                                    # fallback signature: (row, sim_params, K)
                                    rec_sim = recommend_for_business_similarity(pd.Series(row), sim_params, K=top_k_scenario)
                                # filter to scenario category's allowed attrs
                                rec_sim = [a for a in rec_sim if a in allowed_for_primary][:top_k_scenario]
                            except Exception as e:
                                rec_sim = []
                                st.write(f"Erreur Similarité: {e}")

                            st.markdown("**Similarité :**")
                            if rec_sim:
                                st.text(format_attributes(rec_sim))
                            else:
                                st.info("Aucun attribut proposé par Similarité pour cette catégorie")

                            # ===== Sentence-Transformers recommendations (per scenario; respect category) =====
                            st.markdown("**Texte (Sentence Transformers) :**")
                            if disable_text or embedder is None:
                                st.info("Modèle texte désactivé ou indisponible")
                            else:
                                try:
                                    # compute embeddings for candidates limited to primary category
                                    attr_emb = precompute_attribute_embeddings(embedder, cand_attrs)
                                    # use scenario strategy + original brief as text source
                                    scenario_text = (validated['strategy'] or "") + ". " + brief
                                    rec_text = recommend_from_text(scenario_text, embedder, attr_emb, cand_attrs, known_attrs=existing_attrs, top_k=top_k_scenario)
                                    rec_text = [a for a in rec_text if a in allowed_for_primary][:top_k_scenario]
                                except Exception as e:
                                    rec_text = []
                                    st.write(f"Erreur Texte: {e}")

                                if rec_text:
                                    st.text(format_attributes(rec_text))
                                else:
                                    st.info("Aucun attribut proposé par le modèle texte pour cette catégorie")

            except Exception as e:
                st.error(f"Erreur LLM: {str(e)}")
                import traceback
                st.write(traceback.format_exc())