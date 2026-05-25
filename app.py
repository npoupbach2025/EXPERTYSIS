import streamlit as st
from src.utils import ensure_directories, DATA_DIR, RESULTS_DIR, load_json
from src.dataset_builder import create_dataset
from src.evaluation import evaluate_models
from src.model_selector import choose_best_model, get_model_justification
from src.inference import generate_response
from src.prompt_templates import build_prompt
import pandas as pd
from pathlib import Path
import time


st.set_page_config(page_title="Assistant IA Expertisys", layout="wide")

# CSS minimal pour une apparence propre
st.markdown(
    """
    <style>
    .stApp { background: #f7f7fb }
    .card { padding: 12px; border-radius:8px; background: white; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }
    </style>
    """,
    unsafe_allow_html=True,
)

ensure_directories()

DATA_PATH = Path(DATA_DIR) / "expertisys_dataset.json"
RESULTS_PATH = Path(RESULTS_DIR) / "model_comparison.json"


def simulate_training(log_fn=print):
    """Simulate preparation of data and evaluation. Explanatory only."""
    log_fn("Préparation des données...")
    time.sleep(0.5)
    log_fn("Simulation de la préparation terminée.")
    log_fn("Lancement des tests des modèles (téléchargement possible)...")
    # call evaluation (this will download models if necessary)
    res = evaluate_models()
    log_fn("Évaluation terminée.")
    return res


with st.sidebar:
    st.title("Assistant IA Expertisys")
    st.write("Maquette d’assistant conversationnel pour le support client et la cybersécurité")
    if st.button("Créer le dataset"):
        p = create_dataset()
        st.success(f"Dataset prêt: {p}")

    if st.button("Lancer les tests des modèles"):
        with st.spinner("Évaluation en cours (peut télécharger des modèles)..."):
            res = evaluate_models()
        st.success("Évaluation terminée")

    st.write("---")
    # afficher modèle retenu
    best, justification = choose_best_model(str(RESULTS_PATH))
    st.subheader("Modèle retenu")
    st.write(best)
    st.write(justification)

    st.write("---")
    # choix manuel du modèle
    models_list = ["distilgpt2", "gpt2", "google/flan-t5-small", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"]
    manual_model = st.selectbox("Tester manuellement un modèle", options=models_list, index=2)
    task_choice = st.selectbox("Type de tâche", options=["question_answering", "cybersecurity", "rewriting", "generation", "completion"])

    if st.button("Préparer et évaluer automatiquement"):
        with st.spinner("Préparation et évaluation automatique..."):
            res = simulate_training(log_fn=st.write)
        st.success("Processus automatique terminé")

tabs = st.tabs(["Chat", "Comparaison des modèles", "Dataset", "Explication du projet"])

# --- Onglet Chat ---
with tabs[0]:
    st.header("Chat")
    col1, col2 = st.columns([3, 1])
    with col2:
        st.write("Exemples")
        examples = [
            "Comment créer un mot de passe sécurisé ?",
            "Comment reconnaître un email de phishing ?",
            "Réécris ce message dans un style professionnel : j’ai un problème de connexion.",
            "Complète cette idée : pour améliorer la sécurité des postes utilisateurs, il faut...",
            "Comment contacter le support Expertisys ?",
        ]
        for ex in examples:
            if st.button(ex):
                st.session_state['user_input'] = ex

    with col1:
        user_input = st.text_area("Votre message", value=st.session_state.get('user_input', ""), height=120)
        if st.button("Envoyer"):
            model_to_use = st.session_state.get('selected_model', best)
            # allow manual override
            model_to_use = manual_model if st.checkbox("Utiliser le modèle sélectionné manuellement", value=False) else model_to_use
            with st.spinner("Génération en cours..."):
                resp, elapsed = generate_response(model_to_use, user_input, task_choice)
            st.markdown(f"**Vous :** {user_input}")
            st.markdown(f"**Assistant ({model_to_use}) :** {resp}")
            st.write(f"Temps de réponse: {elapsed:.2f} s")

# --- Onglet Comparaison ---
with tabs[1]:
    st.header("Comparaison des modèles")
    results = load_json(str(RESULTS_PATH))
    if not results or not results.get('models'):
        st.info("Aucun résultat d'évaluation trouvé. Lancez les tests depuis la barre latérale ou utilisez 'Préparer et évaluer automatiquement'.")
    else:
        df = pd.DataFrame(results['models'])
        # Mettre en avant le modèle retenu
        best_name = results.get('best_model')
        if best_name:
            st.success(f"Modèle retenu : {best_name}")
        st.dataframe(df[['name','status','average_response_time','keyword_score','speed_score','length_score','task_score','global_score','decision','justification']])
        # graphique
        score_df = df.set_index('name')['global_score']
        st.bar_chart(score_df)

# --- Onglet Dataset ---
with tabs[2]:
    st.header("Dataset Expertisys")
    data = load_json(str(DATA_PATH))
    if not data:
        st.warning("Dataset absent. Cliquez sur 'Créer le dataset' dans la barre latérale.")
    else:
        df_data = pd.DataFrame(data)
        st.write(f"Nombre d'exemples : {len(df_data)}")
        st.dataframe(df_data)
        st.write("Répartition par tâche :")
        st.bar_chart(df_data['task'].value_counts())

# --- Onglet Explication ---
with tabs[3]:
    st.header("Explication du projet")
    st.markdown("""
    Ce prototype montre qu’un assistant conversationnel peut aider Expertisys à répondre aux questions fréquentes, orienter les utilisateurs, diffuser des bonnes pratiques de cybersécurité et assister la rédaction de messages professionnels. Le modèle retenu est choisi selon un score combinant qualité, rapidité, adaptation aux tâches et facilité d’intégration.

    Qu'est-ce qu'un LLM ? Un large language model (LLM) est un modèle de langage entraîné sur de grands corpus capable de générer et transformer du texte. Dans ce prototype, nous utilisons des modèles pré-entraînés et nous évaluons leur capacité à répondre à des tâches spécifiques.

    Limites : il s'agit d'une maquette pédagogique. Aucun fine-tuning n'est effectué par défaut. Des améliorations incluraient l'annotation d'un vrai dataset client, un entraînement ciblé et des mécanismes de sécurité supplémentaires.
    """)
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.dataset_builder import create_dataset
from src.evaluation import RESULTS_PATH, evaluate_models, simulate_training
from src.inference import FAILURE_MESSAGE, generate_response
from src.model_loader import MODEL_CONFIGS
from src.model_selector import choose_best_model
from src.utils import ensure_directories, load_json

TASK_LABELS = {
    "Question-réponse": "question_answering",
    "Cybersécurité": "cybersecurity",
    "Reformulation": "rewriting",
    "Génération de texte": "generation",
    "Complétion d’idée": "completion",
}

SAMPLE_PROMPTS = [
    "Comment créer un mot de passe sécurisé ?",
    "Comment reconnaître un email de phishing ?",
    "Réécris ce message dans un style professionnel : j’ai un problème de connexion.",
    "Complète cette idée : pour améliorer la sécurité des postes utilisateurs, il faut...",
    "Comment contacter le support Expertisys ?",
]


st.set_page_config(page_title="Assistant IA Expertisys", page_icon="🤖", layout="wide")


# Cette partie définit un style simple pour rendre la maquette plus propre sans la compliquer.
st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #f7f9fc 0%, #eef2f7 100%);
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        .expert-card {
            background: white;
            border: 1px solid #e6e9ef;
            border-radius: 16px;
            padding: 1rem 1.1rem;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.05);
        }
        .stButton > button {
            border-radius: 10px;
            border: 1px solid #c7d2fe;
            background: #1f4acc;
            color: white;
            font-weight: 600;
        }
        .stButton > button:hover {
            background: #173ca8;
            color: white;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _prepare_application() -> None:
    ensure_directories()
    create_dataset()
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = choose_best_model(RESULTS_PATH)[0]
    if "task_label" not in st.session_state:
        st.session_state.task_label = "Question-réponse"
    if "chat_prompt" not in st.session_state:
        st.session_state.chat_prompt = ""


def _read_comparison_data() -> dict[str, Any] | None:
    results = load_json(RESULTS_PATH)
    if isinstance(results, dict):
        return results
    return None


def _read_dataset() -> list[dict[str, Any]]:
    dataset = load_json(Path(create_dataset()))
    return dataset if isinstance(dataset, list) else []


def _set_prompt(sample_text: str) -> None:
    st.session_state.chat_prompt = sample_text


def _evaluate_and_refresh() -> None:
    with st.spinner("Préparation et évaluation des modèles en cours..."):
        with st.expander("Journal de préparation", expanded=True):
            for message in simulate_training():
                st.info(message)
        evaluation = evaluate_models()
    best_model = evaluation.get("best_model") if isinstance(evaluation, dict) else None
    if best_model:
        st.session_state.selected_model = best_model
    st.success("Les modèles ont été évalués et le meilleur modèle a été sélectionné.")


_prepare_application()

st.title("Assistant IA Expertisys")
st.subheader("Maquette d’assistant conversationnel pour le support client et la cybersécurité")

with st.sidebar:
    st.header("Pilotage")
    if st.button("Créer le dataset", use_container_width=True):
        dataset_path = create_dataset()
        st.success(f"Dataset prêt : {dataset_path}")

    if st.button("Lancer les tests des modèles", use_container_width=True):
        with st.spinner("Évaluation des modèles en cours..."):
            evaluation = evaluate_models()
        st.session_state.selected_model = evaluation.get("best_model", st.session_state.selected_model)
        st.success("Comparaison terminée.")

    if st.button("Préparer et évaluer automatiquement", use_container_width=True):
        _evaluate_and_refresh()

    comparison_data = _read_comparison_data()
    best_model_name, best_justification = choose_best_model(RESULTS_PATH)
    st.markdown("### Modèle retenu")
    st.info(best_model_name)
    st.caption(best_justification)

    model_options = list(MODEL_CONFIGS.keys())
    default_index = model_options.index(st.session_state.selected_model) if st.session_state.selected_model in model_options else 0
    st.session_state.selected_model = st.selectbox("Modèle à tester", model_options, index=default_index)

    st.selectbox("Type de tâche", list(TASK_LABELS.keys()), index=list(TASK_LABELS.keys()).index(st.session_state.task_label), key="task_label")

    if comparison_data and comparison_data.get("best_model"):
        st.success(f"Meilleur modèle détecté : {comparison_data['best_model']}")
    else:
        st.warning("Aucun résultat de comparaison disponible pour le moment.")


tab_chat, tab_compare, tab_dataset, tab_project = st.tabs([
    "Chat",
    "Comparaison des modèles",
    "Dataset",
    "Explication du projet",
])

with tab_chat:
    st.markdown("<div class='expert-card'>", unsafe_allow_html=True)
    st.write("Utilise un modèle Expertisys pour tester une question, une reformulation ou une demande de génération.")

    example_cols = st.columns(5)
    for index, (column, example) in enumerate(zip(example_cols, SAMPLE_PROMPTS)):
        with column:
            if st.button(example, key=f"example_{index}"):
                _set_prompt(example)

    with st.form("chat_form", clear_on_submit=False):
        user_prompt = st.text_area("Votre message", value=st.session_state.chat_prompt, height=120, placeholder="Posez votre question ici...")
        submit_button = st.form_submit_button("Envoyer")

    if submit_button and user_prompt.strip():
        task_type = TASK_LABELS[st.session_state.task_label]
        with st.spinner("Génération de la réponse..."):
            response = generate_response(st.session_state.selected_model, user_prompt, task_type)

        st.session_state.chat_history.append(
            {
                "user": user_prompt,
                "assistant": response,
                "model": st.session_state.selected_model,
                "task": st.session_state.task_label,
            }
        )
        st.session_state.chat_prompt = ""
        st.rerun()

    for message in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(message["user"])
        with st.chat_message("assistant"):
            st.write(message["assistant"])
            st.caption(f"Modèle utilisé : {message['model']} | Tâche : {message['task']}")

    if not st.session_state.chat_history:
        st.info("Commence par cliquer sur un exemple ou rédige ton propre message.")
    st.markdown("</div>", unsafe_allow_html=True)

with tab_compare:
    st.markdown("<div class='expert-card'>", unsafe_allow_html=True)
    comparison_data = _read_comparison_data()
    if not comparison_data:
        st.warning("Aucune comparaison n’est disponible. Lance les tests des modèles depuis la barre latérale.")
    else:
        models = comparison_data.get("models", [])
        frame = pd.DataFrame(models)
        if not frame.empty:
            display_columns = [
                "name",
                "status",
                "average_response_time",
                "keyword_score",
                "speed_score",
                "length_score",
                "task_score",
                "global_score",
                "decision",
                "justification",
            ]
            frame = frame[[column for column in display_columns if column in frame.columns]]
            st.dataframe(frame, use_container_width=True, hide_index=True)

            st.markdown("### Scores globaux")
            chart_frame = pd.DataFrame(
                {
                    "modèle": [item["name"] for item in models if "name" in item],
                    "score global": [item.get("global_score", 0) for item in models if "name" in item],
                }
            ).set_index("modèle")
            st.bar_chart(chart_frame)

            best_model = comparison_data.get("best_model")
            if best_model:
                st.success(f"Modèle retenu : {best_model}")
    st.markdown("</div>", unsafe_allow_html=True)

with tab_dataset:
    st.markdown("<div class='expert-card'>", unsafe_allow_html=True)
    dataset = _read_dataset()
    st.metric("Nombre total d’exemples", len(dataset))
    if dataset:
        dataset_frame = pd.DataFrame(dataset)
        st.dataframe(dataset_frame, use_container_width=True, hide_index=True)
        st.markdown("### Répartition par tâche")
        task_counts = dataset_frame["task"].value_counts().rename_axis("tâche").reset_index(name="nombre")
        st.bar_chart(task_counts.set_index("tâche"))
    st.markdown("</div>", unsafe_allow_html=True)

with tab_project:
    st.markdown("<div class='expert-card'>", unsafe_allow_html=True)
    st.markdown(
        """
        Un LLM, ou Large Language Model, est un modèle de langage capable de comprendre une consigne et de produire du texte.
        Dans ce projet, Expertisys veut étudier si un assistant conversationnel peut aider ses clients à répondre aux questions fréquentes,
        orienter les utilisateurs, diffuser des bonnes pratiques de cybersécurité et assister la rédaction de messages professionnels.

        Les besoins identifiés sont simples: répondre aux questions, reformuler des textes, compléter des idées et générer des messages courts.
        Les quatre modèles testés sont DistilGPT2, GPT-2, google/flan-t5-small et TinyLlama/TinyLlama-1.1B-Chat-v1.0.
        Un seul modèle est retenu automatiquement pour garder une solution claire, rapide à présenter et facile à déployer.

        Ce prototype montre qu’un assistant conversationnel peut aider Expertisys à répondre aux questions fréquentes, orienter les utilisateurs,
        diffuser des bonnes pratiques de cybersécurité et assister la rédaction de messages professionnels. Le modèle retenu est choisi selon un score
        combinant qualité, rapidité, adaptation aux tâches et facilité d’intégration.

        Les limites du prototype sont assumées: il n’y a pas de vrai fine-tuning lourd par défaut, le dataset reste petit et l’évaluation est volontairement
        pédagogique. Malgré cela, la faisabilité est bonne pour une démonstration universitaire claire et compréhensible.
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)
