import faiss
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

app = FastAPI(
    title="AI Jira Defect Triage & Semantic RAG Assistant",
    description="Routes enterprise Jira defects using Transformer embeddings and retrieves past resolutions via FAISS.",
    version="1.0.0"
)

# Load Models & FAISS Index at Startup
embedder = SentenceTransformer("all-MiniLM-L6-v2")
artifacts = joblib.load("triage_artifacts.joblib")
faiss_index = faiss.read_index("jira_kb.index")

class JiraTicketRequest(BaseModel):
    summary: str
    top_k: int = 2

@app.post("/triage")
def triage_ticket(request: JiraTicketRequest):
    # 1. Embed incoming Jira ticket
    query_vec = embedder.encode([request.summary], normalize_embeddings=True).astype("float32")
    
    # 2. Predict Responsible Team & Priority
    module_pred = artifacts["module_clf"].predict(query_vec)[0]
    module_conf = float(np.max(artifacts["module_clf"].predict_proba(query_vec)))
    priority_pred = artifacts["prio_clf"].predict(query_vec)[0]
    
    # 3. Retrieve Top-K Similar Past Resolved Tickets from FAISS
    scores, indices = faiss_index.search(query_vec, request.top_k)
    similar_cases = []
    for score, idx in zip(scores[0], indices[0]):
        record = artifacts["knowledge_base"][int(idx)]
        similar_cases.append({
            "similarity_score": round(float(score), 4),
            "historical_ticket": record["ticket"],
            "recommended_fix": record["resolution"]
        })
        
    return {
        "input_summary": request.summary,
        "assigned_module": module_pred,
        "routing_confidence": round(module_conf * 100, 2),
        "predicted_priority": priority_pred,
        "similar_resolved_tickets": similar_cases
    }
