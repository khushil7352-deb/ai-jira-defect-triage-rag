import random
import joblib
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# 1. Knowledge Base of Realistic Resolved Jira Tickets (100% NDA-Safe Synthetic Data)
knowledge_base = [
    {
        "module": "LiveCycle_UI",
        "ticket": "Dynamic table row not expanding when caregiver switch is toggled in XDP form",
        "resolution": "Move visibility script to form:ready event and use relative parent path (this.parent.parent) instead of global index."
    },
    {
        "module": "LiveCycle_UI",
        "ticket": "PDF form layout overlapping on page 2 after XML data binding",
        "resolution": "Set parent subform content to Flowed (Top to Bottom) and enable Allow Page Breaks within Content on repeating rows."
    },
    {
        "module": "LiveCycle_UI",
        "ticket": "Repeating table rows staying blank in second section when bound to same XML node",
        "resolution": "Populate secondary repeating table instances via initialize JavaScript loop to avoid one-to-one XML node consumption."
    },
    {
        "module": "SQL_Database",
        "ticket": "SQL trigger throwing null constraint error during batch record insert",
        "resolution": "Add COALESCE/NULLIF check inside AFTER INSERT trigger before writing audit payload to staging table."
    },
    {
        "module": "SQL_Database",
        "ticket": "Database update trigger running slow and locking customer audit table",
        "resolution": "Replace row-by-row cursor inside trigger with set-based join and add composite index on foreign key."
    },
    {
        "module": "SQL_Database",
        "ticket": "Duplicate rows generated after modifying after-update SQL trigger logic",
        "resolution": "Add UPDATE() column guard so trigger executes only when target status column changes."
    },
    {
        "module": "Java_Backend",
        "ticket": "Spring BeanCreationException during service factory startup in Eclipse",
        "resolution": "Verify DAOImpl bean mapping in applicationContext XML and resolve circular dependency via @Lazy injection."
    },
    {
        "module": "Java_Backend",
        "ticket": "NullPointerException in Java backend service while parsing incoming XML payload",
        "resolution": "Add defensive Optional/null-check wrapper around optional XML child nodes before string parsing."
    },
    {
        "module": "Java_Backend",
        "ticket": "REST API endpoint returning 500 error on form submission request",
        "resolution": "Increase payload deserialization buffer limit and validate mandatory schema headers in controller filter."
    },
    {
        "module": "AWS_Cloud",
        "ticket": "AWS Lambda timeout while generating large PDF batch documents",
        "resolution": "Increase Lambda memory allocation to 1024 MB and split batch payload into SQS asynchronous chunks."
    },
    {
        "module": "AWS_Cloud",
        "ticket": "S3 bucket permission denied when uploading rendered template output",
        "resolution": "Update IAM execution role policy to grant s3:PutObject and kms:GenerateDataKey on target output bucket."
    },
    {
        "module": "AWS_Cloud",
        "ticket": "CloudWatch logs showing connection drop between app server and AWS RDS",
        "resolution": "Configure HikariCP connection pool maxLifetime below RDS idle timeout and enable automatic retry."
    }
]

# 2. Generate 1,200 Augmented Training Tickets
random.seed(42)
prefixes = ["", "URGENT: ", "QA Defect - ", "Prod Issue: ", "Regression: "]
suffixes = ["", " in staging env", " during batch run", " blocking release", " intermittently"]

rows = []
for _ in range(1200):
    item = random.choice(knowledge_base)
    text = f"{random.choice(prefixes)}{item['ticket']}{random.choice(suffixes)}".strip()
    priority = "High" if any(k in text.lower() for k in ["urgent", "prod", "blocking", "timeout", "500", "locking", "exception", "denied"]) else "Medium"
    rows.append({"text": text, "module": item["module"], "priority": priority})

df = pd.DataFrame(rows)

# 3. Encode Text with Pretrained Transformer (all-MiniLM-L6-v2)
print("Loading SentenceTransformer embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
X_embeddings = embedder.encode(df["text"].tolist(), normalize_embeddings=True, show_progress_bar=False)

# 4. Train Module Routing Classifier & Priority Classifier on Dense Embeddings
X_train, X_test, y_train, y_test = train_test_split(
    X_embeddings, df["module"], test_size=0.2, random_state=42, stratify=df["module"]
)

module_clf = LogisticRegression(max_iter=1000)
module_clf.fit(X_train, y_train)

print("\n=== Transformer Embedding Routing Accuracy ===")
print(classification_report(y_test, module_clf.predict(X_test)))

prio_clf = LogisticRegression(max_iter=1000)
prio_clf.fit(X_embeddings, df["priority"])

# 5. Build FAISS Vector Index for Semantic Retrieval (RAG) of Past Resolutions
kb_texts = [item["ticket"] for item in knowledge_base]
kb_embeddings = embedder.encode(kb_texts, normalize_embeddings=True).astype("float32")

dimension = kb_embeddings.shape[1]  # 384 dimensions for all-MiniLM-L6-v2
faiss_index = faiss.IndexFlatIP(dimension)  # Inner Product = Cosine Similarity on normalized vectors
faiss_index.add(kb_embeddings)

# 6. Save Artifacts
faiss.write_index(faiss_index, "jira_kb.index")
joblib.dump({
    "module_clf": module_clf,
    "prio_clf": prio_clf,
    "knowledge_base": knowledge_base
}, "triage_artifacts.joblib")

print("Successfully saved FAISS vector index (jira_kb.index) and classifiers (triage_artifacts.joblib)!")
