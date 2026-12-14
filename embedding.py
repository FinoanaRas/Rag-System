import os
import streamlit as st
import tempfile
import uuid
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

CHUNK_SIZE = 1000 #1000 caractères, proche d'un paragraphe 
CHUNK_OVERLAP = 200 #20% de la taille actuelle

# Fonction pour avoir le nom du dossier où garder la base chromaDB, 
# unique à chaque session via uuid et pour éviter que plusieurs sessions streamlit qui tentent d'écrire dans une même base en même temps
def get_persist_dir_name():
    return f"./chroma_db_sessions/chroma_db_{uuid.uuid4().hex}"

# Chargement unique du modèle d'embedding pour éviter de le recharger à chaque clic
@st.cache_resource(show_spinner=False)
def load_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
embedding_model = load_embedding_model()

# Chargement de la base chromaDB existante depuis le disque si le dossier existe et n'est pas vide.
def load_existing_vectorstore():
    persist_dir = st.session_state.persist_dir
    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        return Chroma(persist_directory=persist_dir,embedding_function=embedding_model)
    return None

# Traiter un fichier pour obtenir les chunks
def process_uploaded_file(uploaded_file):
    file_extension = os.path.splitext(uploaded_file.name)[1].lower()

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_filepath = os.path.join(temp_dir, uploaded_file.name)
        
        with open(temp_filepath, "wb") as f:
            f.write(uploaded_file.read())

        if file_extension == ".pdf":
            loader = PyMuPDFLoader(temp_filepath)
        elif file_extension in [".txt", ".md"]:
            loader = TextLoader(temp_filepath, encoding="utf-8")
        else:
            return []
        
        documents = loader.load()

        for doc in documents:
            doc.metadata["source"] = uploaded_file.name

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size = CHUNK_SIZE,
            chunk_overlap = CHUNK_OVERLAP
        )
        return text_splitter.split_documents(documents)

# Indexer les documents
def index_documents(uploaded_files):
    all_chunks = []
    with st.spinner("Traitement et découpage des fichiers..."):
        for file in uploaded_files:
            chunks = process_uploaded_file(file)
            all_chunks.extend(chunks)

    if all_chunks:
        with st.spinner("Génération des embeddings et sauvegarde dans ChromaDB..."):
            # Initialisation / Mise à jour de ChromaDB
            if st.session_state.vectorstore is None:
                st.session_state.vectorstore = Chroma.from_documents(documents=all_chunks, embedding=embedding_model, persist_directory=st.session_state.persist_dir)
            else:
                st.session_state.vectorstore.add_documents(all_chunks)
        st.success(f"✅ Succès ! {len(all_chunks)} chunks créés et indexés.")

