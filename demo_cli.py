import faiss
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("all-MiniLM-L6-v2")
artifacts = joblib.load("triage_artifacts.joblib")
faiss_index = faiss.read_index("jira_kb.index")

test_tickets = [
    "SQL trigger failing with null value when caregiver hours switch is empty",
    "Second repeating table in XDP PDF stays blank after XML merge",
    "Lambda function timing out during large batch document export on AWS"
]

for ticket in test_tickets:
    vec = embedder.encode([ticket], normalize_embeddings=True).astype("float32")
    team = artifacts["module_clf"].predict(vec)[0]
    conf = np.max(artifacts["module_clf"].predict_proba(vec)) * 100
    prio = artifacts["prio_clf"].predict(vec)[0]
    scores, idxs = faiss_index.search(vec, 1)
    best_match = artifacts["knowledge_base"][int(idxs[0][0])]

    print("=" * 70)
    print(f"NEW JIRA BUG : {ticket}")
    print(f"ROUTED TEAM  : {team} ({conf:.1f}% confidence) | PRIORITY: {prio}")
    print(f"SIMILAR FIX  : {best_match['recommended_fix']} (Similarity: {scores[0][0]:.2f})")
