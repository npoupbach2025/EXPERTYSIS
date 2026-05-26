"""Interface Streamlit de la maquette Expertisys."""

from __future__ import annotations

import streamlit as st

from src.model import LLMModel
from src.prompts import build_prompt
from src.utils import get_example_prompts, get_task_label


st.set_page_config(page_title="Assistant IA Expertisys", layout="wide")

st.markdown(
    """
    <style>
        .stApp {
            background: #f6f8fc;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1200px;
        }
        .panel {
            background: white;
            border-radius: 18px;
            padding: 1rem 1.25rem;
            border: 1px solid #e7ecf3;
            box-shadow: 0 8px 28px rgba(16, 24, 40, 0.06);
            margin-bottom: 0.75rem;
        }
        .title-box h1 {
            font-weight: 800;
            letter-spacing: -0.03em;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


TASK_OPTIONS = {
    "Répondre à une question": "question_answering",
    "Générer du texte": "generation",
    "Réécrire avec un style donné": "rewriting",
    "Compléter une idée": "completion",
    "Conseils cybersécurité": "cybersecurity",
    "Support client Expertisys": "support",
}

STYLE_OPTIONS = ["professionnel", "simple", "synthétique", "amical", "formel"]
MODEL_NAME = "google/flan-t5-small"


def init_state() -> None:
    """Initialiser l'historique de conversation et les valeurs par défaut."""
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("task_label", "Répondre à une question")
    st.session_state.setdefault("style_label", "professionnel")
    st.session_state.setdefault("last_prompt", "")


def main() -> None:
    init_state()
    model = LLMModel()

    st.markdown('<div class="title-box"><h1>Assistant IA Expertisys</h1></div>', unsafe_allow_html=True)
    st.subheader("Maquette d’agent conversationnel basé sur un LLM")
    st.write(
        "Cette maquette permet de tester un assistant conversationnel en Python pour Expertisys. "
        "L’agent sait répondre à des questions, générer du texte, reformuler, compléter une idée et donner des conseils simples."
    )

    with st.sidebar:
        st.header("Paramètres")
        st.selectbox("Type de tâche", list(TASK_OPTIONS.keys()), key="task_label")

        current_task = TASK_OPTIONS[st.session_state.task_label]
        if current_task == "rewriting":
            st.selectbox("Style", STYLE_OPTIONS, key="style_label")
        else:
            st.session_state.style_label = "professionnel"

        st.info(f"Modèle utilisé : {MODEL_NAME}")
        st.caption(get_task_label(current_task))

        st.write("---")
        st.write("Exemples")
        for example in get_example_prompts():
            if st.button(example, key=f"example_{example}"):
                st.session_state.last_prompt = example

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    user_text = st.text_area("Votre message", value=st.session_state.last_prompt, height=140)
    send_clicked = st.button("Envoyer")
    st.markdown("</div>", unsafe_allow_html=True)

    if send_clicked and user_text.strip():
        task_type = TASK_OPTIONS[st.session_state.task_label]
        style = st.session_state.style_label if task_type == "rewriting" else None
        response = model.generate(task_type, user_text, style=style)

        st.session_state.messages.append({"role": "user", "content": user_text})
        st.session_state.messages.append({"role": "assistant", "content": response})

    st.markdown("### Historique")
    if not st.session_state.messages:
        st.caption("Aucun message pour le moment. Saisissez une question pour commencer.")
    else:
        for message in st.session_state.messages:
            if message["role"] == "user":
                st.markdown(f'<div class="panel"><strong>Vous :</strong> {message["content"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(
                    f'<div class="panel"><strong>Assistant :</strong> {message["content"]}</div>',
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
