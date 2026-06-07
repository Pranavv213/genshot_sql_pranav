from pathlib import Path


def init_project():
    base = Path(".")  # current directory

    files = {
        "chat_with_database.py": r'''
import json
import re
import urllib.request
import urllib.error

import faiss
import mysql.connector
import numpy as np

from config import DB_CONFIG, OLLAMA_MODEL, OLLAMA_URL, OLLAMA_EMBED_MODEL, OLLAMA_EMBED_URL, SCHEMAS

RAG_DOCUMENTS = []

def add_schema_to_rag(schema):
    table_name = schema["table_name"]

    content = f"Table: {table_name}\n"

    if schema.get("description"):
        content += f"Purpose: {schema['description']}\n"

    content += "Columns:\n"

    for column in schema["columns"]:
        line = f"- {column['name']} {column['type']}"

        if column.get("primary_key"):
            line += " PRIMARY KEY"

        if column.get("description"):
            line += f". {column['description']}"

        content += line + "\n"

    if schema.get("usage"):
        content += schema["usage"]

    RAG_DOCUMENTS.append({
        "title": f"{table_name} table",
        "content": content.strip()
    })

def add_table_to_rag_documents(table_name, schema_text):
    RAG_DOCUMENTS.append({
        "title": f"{table_name} table",
        "content": schema_text.strip()
    })
    return True

def ask_ollama(prompt):
    data = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
            return result["response"].strip()
    except urllib.error.URLError as e:
        raise Exception(f"Failed to connect to Ollama: {e}")

def clean_json(text):
    text = text.strip()
    text = re.sub(r"^```json", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^```", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    return match.group(0) if match else text

def convert_readable_schema_to_rag_schema(readable_schema):
    prompt = f"""
Convert this user-written database schema into a RAG document.

Return only valid JSON with:
- table_name
- schema

Rules:
- No explanation
- Include all columns
- Must start with Table:
- Include Purpose, Columns, Join rules if any

User schema:
{readable_schema}
"""

    response = clean_json(ask_ollama(prompt))
    converted_schema = json.loads(response)

    return converted_schema["table_name"], converted_schema["schema"]

def add_readable_schema_to_rag_documents(readable_schema):
    table_name, schema = convert_readable_schema_to_rag_schema(readable_schema)
    return add_table_to_rag_documents(table_name, schema)

def get_embedding(text):
    data = {
        "model": OLLAMA_EMBED_MODEL,
        "prompt": text,
    }

    request = urllib.request.Request(
        OLLAMA_EMBED_URL,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
            return result["embedding"]
    except urllib.error.URLError as e:
        raise Exception(f"Failed embedding: {e}")

def normalize_vectors(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)

def build_faiss_index():
    if not RAG_DOCUMENTS:
        return None

    texts = [d["title"] + "\n" + d["content"] for d in RAG_DOCUMENTS]
    embeddings = np.array([get_embedding(t) for t in texts], dtype="float32")
    embeddings = normalize_vectors(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index

FAISS_INDEX = None

def retrieve_context(question, top_k=3):
    global FAISS_INDEX

    if not RAG_DOCUMENTS:
        return "No schema information available."

    if FAISS_INDEX is None:
        FAISS_INDEX = build_faiss_index()

    query_embedding = np.array([get_embedding(question)], dtype="float32")
    query_embedding = normalize_vectors(query_embedding)

    _, indexes = FAISS_INDEX.search(query_embedding, top_k)
    return "\n\n".join(RAG_DOCUMENTS[i]["content"] for i in indexes[0])

def clean_sql(text):
    text = text.strip()
    text = re.sub(r"^```sql", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^```", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    return text.rstrip(";")

def question_to_sql(question):
    context = retrieve_context(question)

    prompt = f"""
You are a MySQL assistant.
Return ONLY SELECT SQL.

Context:
{context}

Question: {question}
"""

    sql = clean_sql(ask_ollama(prompt))

    if not sql.lower().startswith("select"):
        raise ValueError("Only SELECT allowed")

    return sql

def run_query(sql):
    conn = mysql.connector.connect(**DB_CONFIG)
    cursor = conn.cursor()
    cursor.execute(sql)
    rows = cursor.fetchall()
    cols = [c[0] for c in cursor.description]
    conn.close()
    return cols, rows
''',

        "config.py": r'''
# Copy and fill this file

DB_CONFIG = {
    "host": "host_name",
    "user": "user_name",
    "password": "password",
    "database": "database_name",
}

OLLAMA_MODEL = "llama3.2:3b"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

OLLAMA_EMBED_MODEL = "nomic-embed-text"
OLLAMA_EMBED_URL = "http://127.0.0.1:11434/api/embeddings"

SCHEMAS = []
''',

        "requirements.txt": r'''
faiss-cpu
mysql-connector-python
numpy
'''
    }

    for filename, content in files.items():
        path = base / filename

        if path.exists():
            print(f"Skipping {filename} (already exists)")
            continue

        path.write_text(content.strip())

    print("🚀 genshot_sql project created successfully!")