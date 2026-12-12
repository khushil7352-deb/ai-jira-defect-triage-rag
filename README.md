# ai-jira-defect-triage-rag
End-to-end NLP &amp; Semantic RAG microservice using Sentence-Transformers, FAISS vector search, and FastAPI to automatically route Jira defects and retrieve root-cause fixes.
# AI Jira Defect Triage & Semantic RAG Assistant

An end-to-end NLP and Retrieval-Augmented Generation (RAG) microservice that automatically routes incoming enterprise Jira bug reports to the responsible engineering team (**LiveCycle UI, SQL Database, Java Backend, AWS Cloud**), predicts defect priority, and retrieves verified root-cause resolutions from historical ticket logs using **FAISS** vector search.

## Architecture & Tech Stack
* **Semantic Embeddings:** `SentenceTransformers` (`all-MiniLM-L6-v2`, 384-dim normalized vectors)
* **Vector Search (RAG):** `FAISS` (`IndexFlatIP` cosine similarity search over historical resolutions)
* **Classification:** `scikit-learn` Logistic Regression trained on dense Transformer embeddings
* **API Deployment:** `FastAPI` + `Uvicorn` REST microservice with automatic OpenAPI/Swagger documentation

## How to Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Train classifiers and build the FAISS vector index:
   ```bash
   python train_and_index.py
   ```
3. Run the CLI test or launch the FastAPI server:
   ```bash
   python demo_cli.py
   uvicorn app:app --reload
   ```
   Open `http://127.0.0` in your browser to test the `/triage` endpoint interactively.

