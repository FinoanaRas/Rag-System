# Notebook LLM Clone - TP RAG
- Recherche sémantique 
- Assistant RAG

## Structure du projet

```
.
├── app.py              # Interface Streamlit: programme à lancer
├── embedding.py         # Fonctions liées à l'ingestion 
├── function_rag.py         # Fonctions rag 
├── requirements.txt      # Dépendances Python
```

## Prérequis

- Python 3.11 ou supérieur
- Dépendances dans requirements.txt
- Ollama installé localement


Installer les dépendances :

   ```bash
   pip install -r requirements.txt
   ```

Télécharger et lancer le modèle Ollama utilisé:

   ```bash
   ollama run qwen2.5-coder:3b
   ```


## Pour lancer

```bash
streamlit run app.py
```

`http://localhost:8501`.
