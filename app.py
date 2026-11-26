import hmac
import os
import re
import sqlite3
import tempfile

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_experimental.agents import create_pandas_dataframe_agent

load_dotenv()

st.set_page_config(page_title="Chat with your Data", page_icon="📊")
st.title("📊 Chat with your Data")


# ---------------- Password protection ----------------
def get_app_password():
    """Pehle Streamlit secrets dekho, nahi mile to .env / environment se lo."""
    try:
        return st.secrets["APP_PASSWORD"]
    except Exception:
        return os.getenv("APP_PASSWORD")


def check_password():
    app_password = get_app_password()
    if not app_password:
        st.error("APP_PASSWORD set nahi hai. .env ya Streamlit Secrets mein add karein.")
        st.stop()

    if st.session_state.get("auth"):
        return

    pwd = st.text_input("Password", type="password")
    if pwd:
        if hmac.compare_digest(pwd, app_password):
            st.session_state.auth = True
            st.rerun()
        else:
            st.error("Galat password.")
    st.stop()


check_password()

if st.sidebar.button("Logout"):
    st.session_state.auth = False
    st.rerun()


# ---------------- Common helpers ----------------
@st.cache_resource
def get_model():
    return init_chat_model(model="openai/gpt-oss-20b", model_provider="groq")


def load_dataframe(file):
    return pd.read_csv(file) if file.name.endswith(".csv") else pd.read_excel(file)


def reset_on_new_file(key, name):
    """Nayi file aane par us mode ki chat reset karo."""
    if st.session_state.get(f"{key}_file") != name:
        st.session_state[f"{key}_file"] = name
        st.session_state[f"{key}_messages"] = []


# ---------------- Mode 1: Pandas chat ----------------
PANDAS_PREFIX = """You are a Data Analysis Assistant working with a pandas DataFrame called df.
Answer only questions about this data. Give a short, clear answer.
Mention the method used (for example mean, groupby, Z-score).
If the question is unrelated to the data, reply: "I can only answer questions about the uploaded data."
"""


def pandas_mode():
    uploaded = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"], key="pandas_up")
    if not uploaded:
        st.info("Start karne ke liye ek file upload karein.")
        return

    reset_on_new_file("pandas", uploaded.name)
    df = load_dataframe(uploaded)
    st.dataframe(df.head(10))
    st.caption(f"{df.shape[0]} rows × {df.shape[1]} columns")

    agent = create_pandas_dataframe_agent(
        get_model(), df, agent_type="tool-calling",
        prefix=PANDAS_PREFIX, allow_dangerous_code=True, verbose=False,
    )

    for msg in st.session_state.pandas_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask something about your data...", key="pandas_chat")
    if question:
        st.session_state.pandas_messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Analysing..."):
                try:
                    answer = agent.invoke({"input": question})["output"]
                except Exception as e:
                    answer = f"Error: {e}"
            st.markdown(answer)
        st.session_state.pandas_messages.append({"role": "assistant", "content": answer})


# ---------------- Mode 2: Text-to-SQL ----------------
SQL_PROMPT = """You are an expert SQLite analyst. Using the schema below, write ONE SQLite query that answers the user's question.

Rules:
- Return only the SQL. No explanation, no markdown fences.
- Use only the tables and columns in the schema.
- Read-only: the query must be a SELECT (or WITH ... SELECT).
- Add LIMIT 100 unless the query is an aggregate.
- If the question cannot be answered from this schema, return exactly: NOT_POSSIBLE

Schema:
{schema}
"""

BANNED = r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|truncate)\b"


def get_schema(conn):
    tables = pd.read_sql_query(
        "SELECT name FROM sqlite_master WHERE type='table'", conn
    )["name"].tolist()
    lines = []
    for t in tables:
        cols = pd.read_sql_query(f'PRAGMA table_info("{t}")', conn)
        col_text = ", ".join(f"{r['name']} ({r['type']})" for _, r in cols.iterrows())
        lines.append(f"Table {t}: {col_text}")
    return "\n".join(lines)


def is_safe(sql):
    s = sql.strip().rstrip(";").lower()
    return s.startswith(("select", "with")) and ";" not in s and not re.search(BANNED, s)


def make_connection():
    source = st.radio(
        "Data source", ["Use CSV / Excel file", "Upload SQLite (.db) file"], horizontal=True
    )
    if source == "Use CSV / Excel file":
        up = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"], key="sql_up_csv")
        if not up:
            return None, None
        df = load_dataframe(up)
        df.columns = [str(c).strip().replace(" ", "_") for c in df.columns]
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        df.to_sql("data", conn, index=False, if_exists="replace")
        st.caption("Table name: `data`")
        return conn, up.name

    up = st.file_uploader("Upload a SQLite file", type=["db", "sqlite", "sqlite3"], key="sql_up_db")
    if not up:
        return None, None
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
    tmp.write(up.getvalue())
    tmp.close()
    conn = sqlite3.connect(f"file:{tmp.name}?mode=ro", uri=True, check_same_thread=False)
    return conn, up.name


def sql_mode():
    conn, name = make_connection()
    if conn is None:
        st.info("Start karne ke liye data source upload karein.")
        return

    reset_on_new_file("sql", name)
    schema = get_schema(conn)
    with st.expander("Database schema"):
        st.code(schema)

    for msg in st.session_state.sql_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sql"):
                st.code(msg["sql"], language="sql")
            if msg.get("table") is not None:
                st.dataframe(msg["table"])

    question = st.chat_input("Ask a question in plain English...", key="sql_chat")
    if not question:
        return

    st.session_state.sql_messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Writing SQL..."):
            reply = {"role": "assistant", "content": ""}
            try:
                resp = get_model().invoke(
                    [("system", SQL_PROMPT.format(schema=schema)), ("human", question)]
                )
                sql = re.sub(r"```(?:sql)?", "", resp.content).strip()

                if sql == "NOT_POSSIBLE":
                    reply["content"] = "This question can't be answered from the available tables."
                elif not is_safe(sql):
                    reply["content"] = "Blocked: only read-only SELECT queries are allowed."
                    reply["sql"] = sql
                else:
                    result = pd.read_sql_query(sql, conn)
                    reply["content"] = f"Query returned {len(result)} row(s)."
                    reply["sql"] = sql
                    reply["table"] = result
            except Exception as e:
                reply["content"] = f"Error: {e}"

        st.markdown(reply["content"])
        if reply.get("sql"):
            st.code(reply["sql"], language="sql")
        if reply.get("table") is not None:
            st.dataframe(reply["table"])
    st.session_state.sql_messages.append(reply)


# ---------------- Main ----------------
mode = st.sidebar.radio("Mode", ["CSV / Excel chat (pandas)", "Text-to-SQL"])
if mode.startswith("CSV"):
    pandas_mode()
else:
    sql_mode()