import streamlit as st
from embedding import (
    get_persist_dir_name,
    load_existing_vectorstore,
    index_documents
)
from fonction_rag import(
    ask_llm,
    generate_response_results,
    display_sources
)

# Configuration de la page
# ------------------------------------------------------------------
st.set_page_config(
    page_title="My NotebookLM - RAG",
    page_icon="💬",
    layout="wide",
)


## Initialisation des états de session
# ------------------------------------------------------------------
if "persist_dir" not in st.session_state:
    st.session_state.persist_dir = get_persist_dir_name()

# Historique de la conversation : liste de dicts {"role": ..., "content": ...}
if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

if "llm_enabled" not in st.session_state:
    st.session_state.llm_enabled = False

# Initialisation dans la session : on tente de charger la base locale au démarrage
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = load_existing_vectorstore()



# Barre latérale
# ------------------------------------------------------------------
with st.sidebar:
    st.header("Configuration")

    st.subheader("Documents")
    uploaded_files = st.file_uploader(
        "Déposez vos fichiers ici (PDF, TXT ou MD)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        st.session_state.uploaded_files = uploaded_files
        st.caption(f"{len(uploaded_files)} fichier(s) chargé(s)")

    if st.button("Indexer les documents",use_container_width=True):
        if st.session_state.uploaded_files:
            index_documents(st.session_state.uploaded_files)
            st.success("Indexation terminée !")
        else:
            st.warning("Veuillez d'abord téléverser au moins un fichier.")

    st.divider()

    st.subheader("Modèle de langage")
    st.session_state.llm_enabled = st.toggle(
        "Activer le LLM",
        value=st.session_state.llm_enabled,
    )

    st.divider()

    if st.button("Réinitialiser la conversation", type="primary", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# Zone principale : interface conversationnelle
# ------------------------------------------------------------------
st.title("💬 Assistant conversationnel")
st.caption("Posez une question sur vos documents indexés.")

# Affichage de l'historique
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            display_sources(message.get("sources", []))

# Zone de saisie utilisateur
user_input = st.chat_input("Écrivez votre message ici...")

if user_input:
    # Ajout et affichage du message utilisateur
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Génération et affichage de la réponse
    with st.chat_message("assistant"):
        with st.spinner("Réflexion en cours..."):
            results = generate_response_results(user_input)
            # Si toggle RAG activé
            if st.session_state.llm_enabled:
                response = ask_llm(user_input, results)
            # Si recherche semantique
            else:
                response = f"Résultats pertinents pour : « {user_input} »"
        st.markdown(response)
        display_sources(results)

    st.session_state.messages.append({"role": "assistant", "content": response,  "sources": results})