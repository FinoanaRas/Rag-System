import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" #Modèle multilingue
LLM_MODEL_NAME = "qwen2.5-coder:3b"

# Instancier le model à utiliser. Mis en cache pour ne pas recréer le client à chaque interaction 
@st.cache_resource(show_spinner=False)
def load_llm(model_name: str):
    return OllamaLLM(model=model_name, temperature=0.2)

# Fonction pour concatener les résultats de recherche en afin d'envoyer comme contexte au modèle LLM
def build_context(sources):
    parts = [src.page_content for src in sources]
    return ".".join(parts)

# Fonction servant à construire le prompt via PromptTemplate puis interroger le LLM local
def ask_llm(question: str, sources) -> str:
    PROMPT_TEMPLATE = """Tu es un assistant qui répond uniquement à partir du contexte fourni.
    Si la réponse ne se trouve pas dans le contexte, dis: 'Cette information n'est pas figurée dans vos documents'. 
    Si le sujet n'est pas dans le contexte, dis: 'Cette information n'est pas figurée dans vos documents'.
    Même si tu as une réponse, si elle ne se trouve pas dans le contexte, dis: 'Cette information n'est pas figurée dans vos documents'.
    
    Contexte :
    {context}
    
    Question : {question}
    
    Réponse :"""
    
    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template=PROMPT_TEMPLATE,
    )
    llm = load_llm(LLM_MODEL_NAME)
    chain = prompt_template | llm
    context_str = build_context(sources)
    return chain.invoke({"context": context_str, "question": question})

# Recherche sémantique
def generate_response_results(user_input: str) -> str:
    if st.session_state.vectorstore is None:
        return None
    else:
        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 5})
        results = retriever.invoke(user_input)
        return results

# Affichage des résultats avec fichiers sources
def display_sources(sources):
    if not sources:
        st.info("Aucun extrait correspondant n'a été trouvé. Vous pouvez indexer un document")
    else:
        for i, doc in enumerate(sources, 1):
            source = doc.metadata.get("source", "Source inconnue")
            page = doc.metadata.get("page", None)
            
            # Format du sous-titre selon le type de fichier
            location_str = f" | Page {page + 1}" if page is not None else ""
            
            with st.expander(f"📌 Chunk #{i} | Source : {source}{location_str}"):
                st.write(doc.page_content)
