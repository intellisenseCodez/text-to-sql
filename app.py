"""
Text-to-SQL — AI-powered natural language database query tool
Supports: Groq (Free) or OpenAI (Paid)
Both use simple direct HTTP calls — no LangChain, no compatibility issues.
"""

import re
import sqlite3
import requests
import gradio as gr

# ── Global state ────────────────────────────────────────────
db_path = None


# ── Database upload ─────────────────────────────────────────
def upload_database(db_file):
    global db_path
    if db_file is None:
        return "⚠️ No file selected."
    db_path = db_file.name
    import os
    filename = os.path.basename(db_path)
    return f"✅ Database '{filename}' uploaded successfully! You can now run queries."


# ── Get DB schema ────────────────────────────────────────────
def get_schema(path):
    conn = sqlite3.connect(path)
    cur  = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [r[0] for r in cur.fetchall()]
    schema_parts = []
    for t in tables:
        cur.execute(f'PRAGMA table_info("{t}")')
        cols = ", ".join(r[1] for r in cur.fetchall())
        schema_parts.append(f'Table "{t}": ({cols})')
    conn.close()
    return "\n".join(schema_parts)


# ── Run SQL against DB ───────────────────────────────────────
def run_sql(path, sql):
    conn = sqlite3.connect(path)
    cur  = conn.cursor()
    cur.execute(sql)
    rows = cur.fetchall()
    cols = [d[0] for d in cur.description] if cur.description else []
    conn.close()
    return cols, rows


# ── Extract SQL from LLM response ───────────────────────────
def extract_sql(text):
    block = re.search(r"```(?:sql)?\s*(SELECT[\s\S]+?)```", text, re.IGNORECASE)
    if block:
        return block.group(1).strip()
    inline = re.search(r"(SELECT[\s\S]+?)(;|$)", text, re.IGNORECASE)
    if inline:
        return inline.group(1).strip().rstrip(";")
    return None


# ── Build prompt ─────────────────────────────────────────────
def build_prompt(schema, question):
    return f"""You are an expert SQL assistant. Given the database schema below, write a single valid SQLite SELECT query that answers the user's question.

DATABASE SCHEMA:
{schema}

RULES:
- Return ONLY the SQL query, nothing else
- Use double quotes around table names that are reserved words (e.g. "Order")
- Do not include any explanation — just the raw SQL query

USER QUESTION: {question}

SQL:"""


# ── Groq API call (Free) ─────────────────────────────────────
def call_groq(prompt, api_key):
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "llama-3.3-70b-versatile",   # fast, free, great at SQL
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 256,
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=30)
    if resp.status_code == 401:
        return None, "⚠️ Invalid Groq API key. Please check and try again."
    if resp.status_code != 200:
        return None, f"❌ Groq API error {resp.status_code}: {resp.text}"
    return resp.json()["choices"][0]["message"]["content"], None


# ── OpenAI API call (Paid) ───────────────────────────────────
def call_openai(prompt, api_key):
    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 256,
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=30)
    if resp.status_code == 401:
        return None, "⚠️ Invalid OpenAI API key. Please check and try again."
    if resp.status_code != 200:
        return None, f"❌ OpenAI API error {resp.status_code}: {resp.text}"
    return resp.json()["choices"][0]["message"]["content"], None


# ── Main query handler ───────────────────────────────────────
def query_sql_db(query, provider, groq_key, openai_key):
    if db_path is None:
        return "⚠️ Please upload an SQLite database file first."
    if not query.strip():
        return "⚠️ Please enter a question."

    try:
        schema = get_schema(db_path)
        prompt = build_prompt(schema, query)

        if provider == "🟢 Groq (Free)":
            if not groq_key.strip():
                return "⚠️ Please enter your Groq API key.\nGet one free at: https://console.groq.com"
            llm_output, err = call_groq(prompt, groq_key.strip())

        elif provider == "🔵 OpenAI (Paid)":
            if not openai_key.strip():
                return "⚠️ Please enter your OpenAI API key."
            llm_output, err = call_openai(prompt, openai_key.strip())
        else:
            return "⚠️ Please select a provider."

        if err:
            return err

        sql = extract_sql(llm_output)
        if not sql:
            return f"⚠️ Could not extract SQL from model response.\n\nModel said:\n{llm_output}"

        cols, rows = run_sql(db_path, sql)

        if not rows:
            return f"✅ Query ran — no rows returned.\n\nSQL Used:\n{sql}"

        col_str  = " | ".join(cols)
        sep      = "-+-".join("-" * max(len(c), 6) for c in cols)
        row_strs = [" | ".join(str(v) for v in row) for row in rows[:50]]
        table    = "\n".join([col_str, sep] + row_strs)
        note     = f"\n\n(Showing 50 of {len(rows)} rows)" if len(rows) > 50 else ""

        return f"SQL Used:\n{sql}\n\nResult:\n{table}{note}"

    except sqlite3.OperationalError as e:
        return f"❌ SQL Error: {str(e)}\n\nTry rephrasing your question."
    except Exception as e:
        return f"❌ Error: {str(e)}"


# ── Dynamic visibility ───────────────────────────────────────
def toggle_provider(provider):
    return (
        gr.update(visible=provider == "🟢 Groq (Free)"),
        gr.update(visible=provider == "🔵 OpenAI (Paid)"),
    )


# ── Custom CSS ───────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=IBM+Plex+Mono:wght@400;500&family=Lato:wght@300;400;700&display=swap');

:root {
    --bg:        #0d0f14;
    --surface:   #161922;
    --surface2:  #1e2330;
    --border:    #2a3044;
    --accent:    #00d4aa;
    --accent2:   #4f8eff;
    --text:      #e8eaf0;
    --muted:     #6b7494;
    --radius:    12px;
}

body, .gradio-container {
    background: var(--bg) !important;
    font-family: 'Lato', sans-serif !important;
    color: var(--text) !important;
}

.app-header {
    text-align: center;
    padding: 36px 20px 10px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 28px;
}

.app-header h1 {
    font-family: 'Syne', sans-serif !important;
    font-weight: 800;
    font-size: 2.4rem;
    letter-spacing: -0.04em;
    background: linear-gradient(135deg, var(--accent) 0%, var(--accent2) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 8px !important;
}

.app-header p { color: var(--muted); font-size: 0.95rem; font-weight: 300; margin: 0 !important; }

.gr-block, .gr-box, .block {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}

label, .gr-form label, span.svelte-1f354aw {
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
}

input, textarea, select, .gr-input, .gr-textarea {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.85rem !important;
    padding: 10px 14px !important;
}

input:focus, textarea:focus {
    border-color: var(--accent) !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(0,212,170,0.12) !important;
}

button.primary, .gr-button-primary {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    border: none !important;
    border-radius: 8px !important;
    color: #0d0f14 !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    padding: 12px 28px !important;
    transition: opacity 0.2s, transform 0.15s !important;
}

button.primary:hover { opacity: 0.88 !important; transform: translateY(-1px) !important; }

button.secondary, .gr-button-secondary {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
}

.output-box textarea {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.88rem !important;
    line-height: 1.7 !important;
    color: var(--accent) !important;
    background: #0a1a15 !important;
    border-color: #1a3d30 !important;
    min-height: 140px !important;
}

.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 12px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
}
"""

# ── UI ───────────────────────────────────────────────────────
with gr.Blocks(css=CSS, title="Text-to-SQL") as app:

    gr.HTML("""
    <div class="app-header">
        <h1>Text-to-SQL</h1>
        <p>Ask questions in plain English — get answers from your database instantly</p>
    </div>
    """)

    with gr.Row():

        # ── Left column: Config ──────────────────────────────
        with gr.Column(scale=1, min_width=300):

            gr.HTML('<div class="section-title">① Upload Database</div>')
            db_file    = gr.File(label="SQLite File (.db / .sqlite)", file_types=[".sqlite", ".db"])
            upload_btn = gr.Button("Upload Database", variant="secondary")
            upload_out = gr.Textbox(label="Status", interactive=False, lines=2)

            gr.HTML('<div class="section-title" style="margin-top:24px">② Choose AI Provider</div>')
            provider = gr.Radio(
                choices=["🟢 Groq (Free)", "🔵 OpenAI (Paid)"],
                value="🟢 Groq (Free)",
                label="Provider",
            )

            groq_key = gr.Textbox(
                label="Groq API Key",
                placeholder="gsk_...",
                type="password",
                visible=True,
            )
            openai_key = gr.Textbox(
                label="OpenAI API Key",
                placeholder="sk-...",
                type="password",
                visible=False,
            )

            gr.HTML("""
            <div style="margin-top:10px; font-size:0.78rem; color:#6b7494; line-height:1.8">
                🟢 <b>Groq (Free):</b> Get key at
                <a href="https://console.groq.com" target="_blank"
                   style="color:#00d4aa">console.groq.com</a>
                — sign up, go to API Keys, create one.<br>
                🔵 <b>OpenAI (Paid):</b> Get key at
                <a href="https://platform.openai.com/api-keys" target="_blank"
                   style="color:#4f8eff">platform.openai.com/api-keys</a>
            </div>
            """)

        # ── Right column: Query ──────────────────────────────
        with gr.Column(scale=2):

            gr.HTML('<div class="section-title">③ Ask Your Database</div>')
            query_input = gr.Textbox(
                label="Your Question",
                placeholder='e.g. "How many customers do we have?" or "Show top 5 products by price"',
                lines=3,
            )
            query_btn = gr.Button("⚡ Run Query", variant="primary")

            gr.HTML('<div class="section-title" style="margin-top:20px">Result</div>')
            query_out = gr.Textbox(
                label="Answer",
                lines=8,
                interactive=False,
                elem_classes=["output-box"],
            )

            with gr.Accordion("💡 Example Questions", open=False):
                gr.HTML("""
                <div style="font-family:'IBM Plex Mono',monospace; font-size:0.82rem;
                            color:#6b7494; line-height:2.2; padding:8px">
                    → How many customers do we have?<br>
                    → What are the top 5 most expensive products?<br>
                    → How many orders were placed in total?<br>
                    → Which country received the most orders?<br>
                    → List all employees and their job titles<br>
                    → Which customer placed the most orders?
                </div>
                """)

    # ── Event handlers ───────────────────────────────────────
    upload_btn.click(fn=upload_database, inputs=db_file, outputs=upload_out)

    provider.change(
        fn=toggle_provider,
        inputs=provider,
        outputs=[groq_key, openai_key],
    )

    query_btn.click(
        fn=query_sql_db,
        inputs=[query_input, provider, groq_key, openai_key],
        outputs=query_out,
    )

    query_input.submit(
        fn=query_sql_db,
        inputs=[query_input, provider, groq_key, openai_key],
        outputs=query_out,
    )


if __name__ == "__main__":
    app.launch(share=False)


# ── Custom CSS ───────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=IBM+Plex+Mono:wght@400;500&family=Lato:wght@300;400;700&display=swap');

:root {
    --bg:        #0d0f14;
    --surface:   #161922;
    --surface2:  #1e2330;
    --border:    #2a3044;
    --accent:    #00d4aa;
    --accent2:   #4f8eff;
    --warn:      #f59e0b;
    --text:      #e8eaf0;
    --muted:     #6b7494;
    --radius:    12px;
}

body, .gradio-container {
    background: var(--bg) !important;
    font-family: 'Lato', sans-serif !important;
    color: var(--text) !important;
}

/* Header */
.app-header {
    text-align: center;
    padding: 36px 20px 10px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 28px;
}

.app-header h1 {
    font-family: 'Syne', sans-serif !important;
    font-weight: 800;
    font-size: 2.4rem;
    letter-spacing: -0.04em;
    background: linear-gradient(135deg, var(--accent) 0%, var(--accent2) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 8px !important;
}

.app-header p {
    color: var(--muted);
    font-size: 0.95rem;
    font-weight: 300;
    margin: 0 !important;
}

/* Blocks */
.gr-block, .gr-box, .block {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}

/* Labels */
label, .gr-form label, span.svelte-1f354aw {
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
}

/* Inputs & textareas */
input, textarea, select, .gr-input, .gr-textarea {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.85rem !important;
    padding: 10px 14px !important;
}

input:focus, textarea:focus {
    border-color: var(--accent) !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(0,212,170,0.12) !important;
}

/* Radio buttons */
.gr-radio-group {
    gap: 10px !important;
}

/* Buttons */
button.primary, .gr-button-primary {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    border: none !important;
    border-radius: 8px !important;
    color: #0d0f14 !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.02em !important;
    padding: 12px 28px !important;
    transition: opacity 0.2s, transform 0.15s !important;
}

button.primary:hover { opacity: 0.88 !important; transform: translateY(-1px) !important; }

button.secondary, .gr-button-secondary {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
}

/* Output box */
.output-box textarea {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.88rem !important;
    line-height: 1.7 !important;
    color: var(--accent) !important;
    background: #0a1a15 !important;
    border-color: #1a3d30 !important;
    min-height: 120px !important;
}

/* Provider badge pills */
.provider-note {
    font-size: 0.78rem;
    padding: 6px 14px;
    border-radius: 100px;
    display: inline-block;
    margin-top: 4px;
}

/* Accordion */
.gr-accordion {
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    background: var(--surface) !important;
}

/* Section dividers */
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 12px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
}
"""

# ── UI ───────────────────────────────────────────────────────
with gr.Blocks(css=CSS, title="Text-to-SQL") as app:

    gr.HTML("""
    <div class="app-header">
        <h1>⚡ Text-to-SQL</h1>
        <p>Ask questions in plain English — get answers from your database instantly</p>
    </div>
    """)

    with gr.Row():

        # ── Left column: Config ──────────────────────────────
        with gr.Column(scale=1, min_width=300):

            gr.HTML('<div class="section-title">① Upload Database</div>')
            db_file     = gr.File(label="SQLite File (.db / .sqlite)", file_types=[".sqlite", ".db"])
            upload_btn  = gr.Button("Upload Database", variant="secondary")
            upload_out  = gr.Textbox(label="Status", interactive=False, lines=2)

            gr.HTML('<div class="section-title" style="margin-top:24px">② Choose AI Provider</div>')
            provider = gr.Radio(
                choices=["🔵 OpenAI (Paid)", "🟢 HuggingFace (Free)"],
                value="🟢 HuggingFace (Free)",
                label="Provider",
            )

            # OpenAI key (hidden by default)
            openai_key = gr.Textbox(
                label="OpenAI API Key",
                placeholder="sk-...",
                type="password",
                visible=False,
            )

            # HuggingFace fields (shown by default)
            hf_token = gr.Textbox(
                label="HuggingFace API Token",
                placeholder="hf_...",
                type="password",
                visible=True,
            )
            hf_model = gr.Textbox(
                label="Model ID (optional)",
                placeholder="google/flan-t5-large (default)",
                visible=True,
            )

            gr.HTML("""
            <div style="margin-top:10px; font-size:0.78rem; color:#6b7494; line-height:1.6">
                🟢 <b>Free:</b> Get HuggingFace token at
                <a href="https://huggingface.co/settings/tokens" target="_blank"
                   style="color:#00d4aa">huggingface.co/settings/tokens</a><br>
                🔵 <b>Paid:</b> Get OpenAI key at
                <a href="https://platform.openai.com/api-keys" target="_blank"
                   style="color:#4f8eff">platform.openai.com/api-keys</a>
            </div>
            """)

        # ── Right column: Query ──────────────────────────────
        with gr.Column(scale=2):

            gr.HTML('<div class="section-title">③ Ask Your Database</div>')
            query_input = gr.Textbox(
                label="Your Question",
                placeholder='e.g. "How many students passed the exam?" or "Show the top 5 sales by region"',
                lines=3,
            )
            query_btn = gr.Button("⚡ Run Query", variant="primary")

            gr.HTML('<div class="section-title" style="margin-top:20px">Result</div>')
            query_out = gr.Textbox(
                label="Answer",
                lines=6,
                interactive=False,
                elem_classes=["output-box"],
            )

            with gr.Accordion("💡 Example Questions", open=False):
                gr.HTML("""
                <div style="font-family:'IBM Plex Mono',monospace; font-size:0.82rem;
                            color:#6b7494; line-height:2; padding:8px">
                    → How many rows are in the students table?<br>
                    → What is the average score per subject?<br>
                    → Show the top 10 highest scoring students<br>
                    → Which department has the most employees?<br>
                    → What is the total revenue in January 2024?<br>
                    → List all products with stock less than 10
                </div>
                """)

    # ── Event handlers ───────────────────────────────────────
    upload_btn.click(fn=upload_database, inputs=db_file, outputs=upload_out)

    provider.change(
        fn=toggle_provider,
        inputs=provider,
        outputs=[openai_key, hf_token, hf_model],
    )

    query_btn.click(
        fn=query_sql_db,
        inputs=[query_input, provider, openai_key, hf_token, hf_model],
        outputs=query_out,
    )

    # Also allow Enter key to trigger query
    query_input.submit(
        fn=query_sql_db,
        inputs=[query_input, provider, openai_key, hf_token, hf_model],
        outputs=query_out,
    )


if __name__ == "__main__":
    app.launch(share=False)
