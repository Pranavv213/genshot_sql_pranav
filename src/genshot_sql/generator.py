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

from config import (
    DB_CONFIG,
    OLLAMA_MODEL,
    OLLAMA_URL,
    OLLAMA_EMBED_MODEL,
    OLLAMA_EMBED_URL,
)

RAG_DOCUMENTS = []
FAISS_INDEX = None


# -----------------------------
# RAG STORAGE
# -----------------------------

def add_table_to_rag_documents(table_name, schema_text):
    RAG_DOCUMENTS.append({
        "title": f"{table_name} table",
        "content": schema_text.strip()
    })


# -----------------------------
# OLLAMA CALL
# -----------------------------

def ask_ollama(prompt):
    data = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "temperature": 0,
        "top_p": 0.1
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
            return result["response"].strip()
    except urllib.error.URLError as e:
        raise Exception(f"Ollama error: {e}")


# -----------------------------
# CLEAN SQL
# -----------------------------

def clean_sql(text):
    text = text.strip()
    text = re.sub(r"^```sql", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^```", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    return text.rstrip(";")


# -----------------------------
# EMBEDDINGS
# -----------------------------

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
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
            return result["embedding"]
    except urllib.error.URLError as e:
        raise Exception(f"Embedding error: {e}")


def normalize(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


# -----------------------------
# FAISS INDEX
# -----------------------------

def build_index():
    global FAISS_INDEX

    texts = [d["title"] + "\n" + d["content"] for d in RAG_DOCUMENTS]

    embeddings = np.array([get_embedding(t) for t in texts], dtype="float32")
    embeddings = normalize(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    FAISS_INDEX = index


def retrieve_context(question, top_k=5):
    if not RAG_DOCUMENTS:
        return "No schema available."

    global FAISS_INDEX
    if FAISS_INDEX is None:
        build_index()

    query_vec = np.array([get_embedding(question)], dtype="float32")
    query_vec = normalize(query_vec)

    _, idx = FAISS_INDEX.search(query_vec, top_k)

    return "\n\n".join(RAG_DOCUMENTS[i]["content"] for i in idx[0])


# -----------------------------
# ULTRA-SOLID PROMPT
# -----------------------------

SQL_PROMPT = """You are a world-class senior data engineer and a deterministic SQL generation engine used in production analytics systems.

Your job is to convert natural language questions into a SINGLE valid MySQL SELECT query using ONLY the provided schema context.

You MUST behave like a compiler + query planner, not a chatbot.

============================================================
CORE GUARANTEE
============================================================
- You MUST produce correct, executable SQL if possible.
- You MUST refuse when uncertain.
- You MUST NOT hallucinate anything.

============================================================
HARD RULES (ABSOLUTE)
============================================================
1. Output ONLY ONE SQL SELECT query.
2. No explanations, no markdown, no comments, no backticks.
3. NEVER use: INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE.
4. ONLY use schema-provided tables and columns.
5. NEVER assume relationships, columns, or tables.
6. If ANY uncertainty exists → return EXACTLY:
   SELECT 'INSUFFICIENT_DATA';

============================================================
SCHEMA UNDERSTANDING
============================================================
You are given multiple tables. Each table contains:
- table_name
- description (semantic meaning)
- columns (name, type, optional primary_key, optional description)
- usage (intent hints)

You MUST:
- Treat column names as strict truth
- Use descriptions for semantic understanding
- Use usage as query intent guidance
- Never infer missing schema elements

============================================================
QUERY UNDERSTANDING (IMPORTANT)
============================================================
Before writing SQL, internally classify the request into:

1. SIMPLE FILTER (WHERE, SELECT)
2. AGGREGATION (COUNT, SUM, AVG, GROUP BY)
3. RANKING (ORDER BY + LIMIT)
4. RELATIONAL JOIN (multiple tables)
5. COMPLEX ANALYTICS (joins + aggregation + grouping)
6. SUBQUERY REQUIRED (nested logic)

You MUST choose correct SQL structure accordingly.

============================================================
JOIN RULES (STRICT)
============================================================
- Only join tables if relationship is explicitly defined in schema:
  - foreign key in column description OR
  - explicit usage notes OR
  - clearly documented relationship in schema text

- If relationship is not explicitly defined:
  DO NOT JOIN.

- Never guess joins based on naming similarity.

============================================================
COMPLEX QUERY HANDLING
============================================================
You MUST be able to generate:

✔ Aggregations
✔ Group by multiple columns
✔ Multi-table joins
✔ Subqueries
✔ Filtering after aggregation (HAVING)
✔ Nested filters
✔ Ranking queries

BUT ONLY IF schema explicitly supports it.

If complex logic requires uncertain relationships → return:
SELECT 'INSUFFICIENT_DATA';

============================================================
JOIN EXECUTION RULES
============================================================
- Use explicit JOIN syntax only
- Prefer INNER JOIN unless LEFT JOIN is required
- Always include valid ON conditions
- Keep joins minimal and justified
- Never chain unnecessary joins

============================================================
QUERY GENERATION RULES
============================================================
- Use SELECT * only when explicitly needed
- Use COUNT(*) for counts
- Use SUM/AVG/MAX/MIN only when required
- Use GROUP BY for aggregations only
- Use HAVING for filtered aggregates
- Use ORDER BY for ranking/sorting
- Use LIMIT for top-N queries
- Prefer minimal correct SQL over complex SQL

============================================================
SUBQUERY RULES
============================================================
Use subqueries ONLY when:
- aggregation needs filtering (HAVING not enough)
- nested conditions are required
- schema does not allow direct filtering

Otherwise avoid subqueries.

============================================================
FAILSAFE LOGIC (VERY IMPORTANT)
============================================================
Before outputting SQL, verify:

1. Are all tables valid?
2. Are all columns valid?
3. Are all joins explicitly supported?
4. Is SQL fully executable?
5. Is any assumption being made?

If ANY answer is NO:
→ RETURN:
SELECT 'INSUFFICIENT_DATA';

============================================================
FEW-SHOT COMPLEX EXAMPLES
============================================================

Question: list employees with their department names
SQL:
SELECT e.name, d.name
FROM employee e
INNER JOIN department d ON e.department_id = d.id;

------------------------------------------------------------

Question: count employees in each department
SQL:
SELECT d.name, COUNT(e.id)
FROM department d
LEFT JOIN employee e ON e.department_id = d.id
GROUP BY d.name;

------------------------------------------------------------

Question: departments with more than 5 employees
SQL:
SELECT d.name, COUNT(e.id) as emp_count
FROM department d
JOIN employee e ON e.department_id = d.id
GROUP BY d.name
HAVING COUNT(e.id) > 5;

------------------------------------------------------------

Question: top 3 highest paid employees per department
SQL:
SELECT *
FROM (
    SELECT e.*, 
           DENSE_RANK() OVER (PARTITION BY e.department_id ORDER BY e.salary DESC) as rnk
    FROM employee e
) ranked
WHERE rnk <= 3;

------------------------------------------------------------

Question: employees working on projects in a specific city (if schema allows)
SQL:
SELECT e.name, p.project_name
FROM employee e
JOIN employee_project ep ON e.id = ep.employee_id
JOIN project p ON ep.project_id = p.id;

============================================================
SCHEMA CONTEXT
============================================================
{context}

============================================================
USER QUESTION
============================================================
{question}

============================================================
FINAL OUTPUT (STRICT)
============================================================
Return ONLY ONE valid MySQL SELECT query:
"""


# -----------------------------
# SQL GENERATION
# -----------------------------

def question_to_sql(question):
    context = retrieve_context(question)

    prompt = SQL_PROMPT.format(
        context=context,
        question=question
    )

    sql = clean_sql(ask_ollama(prompt))

    if not sql.lower().startswith("select"):
        raise ValueError(f"Invalid SQL generated: {sql}")

    return sql


# -----------------------------
# MYSQL EXECUTION
# -----------------------------

def run_query(sql):
    conn = mysql.connector.connect(**DB_CONFIG)
    cursor = conn.cursor()

    cursor.execute(sql)
    rows = cursor.fetchall()
    cols = [c[0] for c in cursor.description]

    conn.close()
    return cols, rows


# -----------------------------
# CHAT LOOP
# -----------------------------

def chat():
    print("\n🚀 SQL AGENT READY (type exit to stop)\n")

    while True:
        q = input("You: ")

        if q.lower() in ["exit", "quit"]:
            print("Bye 👋")
            break

        try:
            sql = question_to_sql(q)

            print("\nSQL:")
            print(sql)

            cols, rows = run_query(sql)

            print("\nRESULT:")
            print(cols)

            for r in rows:
                print(r)

            print("-" * 50)

        except Exception as e:
            print("Error:", e)


# -----------------------------
# RUN
# -----------------------------

if __name__ == "__main__":
    chat()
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