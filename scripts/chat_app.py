import re
import sys
import uuid
from datetime import datetime, timedelta
from html import escape
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bson import json_util
from bi_assistant import ask, db
from dashboard import render_dashboard

st.set_page_config(page_title="BI Assistant", page_icon=":material/insights:", layout="centered", initial_sidebar_state="expanded")

ACCENT = "#0F6E6E"
INK = "#1C2733"
MUTED = "#5B6775"
LINE = "#D9DEE5"
CHART_COLORS = ["#0F6E6E", "#E0A23A", "#4F7CAC", "#9C5B7A", "#6B8F3A", "#C4673D", "#7A7A9D", "#3E9C9C"]

sessions = db["chat_sessions"]

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
.stApp, .stApp p, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp label, .stApp textarea, .stApp input {{
    font-family: 'IBM Plex Sans', system-ui, sans-serif;
}}
code, pre, .stCode {{ font-family: 'IBM Plex Mono', ui-monospace, monospace !important; }}
h1 {{ font-weight: 600 !important; letter-spacing: -0.015em; color: {INK}; }}
.lede {{ color: {MUTED}; font-size: 1.02rem; line-height: 1.55; margin: -0.6rem 0 1.4rem 0; max-width: 38rem; }}
.evidence {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 0.35rem 0 0.2rem 0; }}
.evidence span {{ font-size: 0.78rem; line-height: 1; padding: 6px 9px; border-radius: 4px;
                  border: 1px solid {LINE}; color: {MUTED}; background: #FFFFFF; }}
.evidence span.kind {{ border-color: {ACCENT}; color: {ACCENT}; font-weight: 500; }}
.evidence span.warn {{ border-color: #C9A227; color: #7A5E00; }}
@keyframes answer-in {{ from {{ opacity: 0; transform: translateY(6px); }} to {{ opacity: 1; transform: none; }} }}
[class*="st-key-fresh_"] {{ animation: answer-in 0.45s ease-out; }}
@media (prefers-reduced-motion: reduce) {{ [class*="st-key-fresh_"] {{ animation: none; }} }}
[data-testid="stSidebarHeader"] {{ position: sticky; top: 0; height: 0; margin: 0; padding: 0 0.6rem 0 0; z-index: 4;
    display: flex; justify-content: flex-end; overflow: visible; }}
[data-testid="stSidebarHeader"] [data-testid="stLogoSpacer"] {{ display: none; }}
[data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"] {{ position: relative; top: 2rem; height: 28px; }}
[data-testid="stSidebarUserContent"] {{ padding-top: 0 !important; padding-bottom: 1rem !important; }}
[data-testid="stLayoutWrapper"]:has(> .st-key-sidebar_top), .st-key-sidebar_top {{ position: sticky; top: 0; z-index: 3; }}
.st-key-sidebar_top {{ background: #EDF1F4; padding-top: 0.9rem; padding-bottom: 0.6rem; }}
.brand {{ font-size: 1.35rem; font-weight: 600; letter-spacing: -0.01em; color: {INK}; margin: 0; line-height: 1.3; white-space: nowrap; }}
.st-key-topnav {{ position: fixed; top: 0; left: 0; right: 0; height: 64px; z-index: 999990; background: #12302F;
    border-bottom: 3px solid {ACCENT}; box-shadow: 0 2px 8px rgba(18,48,47,0.25); padding: 0 2rem; justify-content: center; }}
.st-key-topnav .brand {{ color: #FFFFFF; font-weight: 700; }}
.st-key-topnav button[data-testid^="stBaseButton-primary"] {{ background: #FFFFFF !important; border-color: #FFFFFF !important; }}
.st-key-topnav button[data-testid^="stBaseButton-primary"] p, .st-key-topnav button[data-testid^="stBaseButton-primary"] span {{ color: #12302F !important; font-weight: 600; }}
.st-key-topnav button[data-testid^="stBaseButton-primary"]:hover {{ background: #E3F1EE !important; border-color: #E3F1EE !important; }}
.st-key-topnav button[data-testid^="stBaseButton-secondary"] {{ background: transparent !important; border: 1px solid rgba(255,255,255,0.55) !important; }}
.st-key-topnav button[data-testid^="stBaseButton-secondary"] p, .st-key-topnav button[data-testid^="stBaseButton-secondary"] span {{ color: #FFFFFF !important; }}
.st-key-topnav button[data-testid^="stBaseButton-secondary"]:hover {{ background: rgba(255,255,255,0.12) !important; border-color: #FFFFFF !important; }}
.st-key-topnav [data-testid="stHorizontalBlock"] {{ align-items: center; }}
.st-key-topnav [data-testid="stMarkdownContainer"] p, .st-key-topnav .brand {{ margin-bottom: 0; }}
.st-key-topnav .brand {{ position: relative; top: -8px; }}
[data-testid="stSidebar"] {{ top: 64px !important; height: calc(100vh - 64px) !important; }}
[data-testid="stLayoutWrapper"]:has(> .st-key-topnav) {{ position: absolute; height: 0; }}
[data-stale="true"], .stale-element {{ opacity: 1 !important; transition: none !important; }}
[data-testid="stElementContainer"]:has(style) {{ display: none !important; }}
[data-testid="stSidebarCollapseButton"], [data-testid="stExpandSidebarButton"] {{ display: none !important; }}
[data-testid="stMainBlockContainer"] h1 {{ padding-top: 0; }}
.group {{ font-size: 0.78rem; font-weight: 600; line-height: 1.2; color: {MUTED}; margin: 1.2rem 0 0 0.6rem; padding-bottom: 0.45rem; }}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"]:has(.group),
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.group) {{ margin-bottom: 0 !important; height: auto !important; overflow: visible; }}
[data-testid="stSidebar"] [class*="st-key-chatrow_"], [data-testid="stSidebar"] [class*="st-key-chatcur_"] {{
    border-radius: 6px; padding: 0 2px; gap: 0;
}}
[data-testid="stSidebar"] [class*="st-key-chatrow_"]:hover {{ background: #FFFFFF; }}
[data-testid="stSidebar"] [class*="st-key-chatcur_"] {{ background: #FFFFFF; box-shadow: inset 3px 0 0 {ACCENT}; }}
[data-testid="stSidebar"] [class*="st-key-open_"] button {{
    justify-content: flex-start; text-align: left; border: none; background: transparent; min-height: 2.2rem; overflow: hidden;
}}
[data-testid="stSidebar"] [class*="st-key-open_"] button > div {{ justify-content: flex-start; width: 100%; }}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] {{ gap: 0.2rem; }}
[data-testid="stSidebar"] [class*="st-key-open_"] button p {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
[data-testid="stSidebar"] [class*="st-key-chatcur_"] [class*="st-key-open_"] button p {{ font-weight: 500; color: {INK}; }}
[data-testid="stSidebar"] [class*="st-key-chatrow_"] [data-testid="stPopover"] {{ opacity: 0; transition: opacity 0.12s; }}
[data-testid="stSidebar"] [class*="st-key-chatrow_"]:hover [data-testid="stPopover"],
[data-testid="stSidebar"] [class*="st-key-chatrow_"]:focus-within [data-testid="stPopover"] {{ opacity: 1; }}
[data-testid="stSidebar"] [data-testid="stPopoverButton"] {{ border: none; background: transparent; padding: 0 4px; min-height: 2.2rem; }}
[data-testid="stSidebar"] [data-testid="stPopoverButton"] > div > div[aria-hidden="true"] {{ display: none; }}
[data-testid="stPopoverBody"] {{ width: 210px; min-width: 210px; padding: 6px; border-radius: 10px; }}
[data-testid="stPopoverBody"] [data-testid="stVerticalBlock"] {{ gap: 0; }}
[data-testid="stPopoverBody"] button[data-testid^="stBaseButton"] {{
    justify-content: flex-start; border: none; background: transparent; min-height: 2.25rem; padding: 0 10px; }}
[data-testid="stPopoverBody"] button[data-testid^="stBaseButton"] > div {{ justify-content: flex-start; width: 100%; }}
[data-testid="stPopoverBody"] button[data-testid^="stBaseButton"]:hover {{ background: #F1F4F7; }}
[data-testid="stPopoverBody"] hr {{ margin: 4px 0; }}
button[data-testid^="stBaseButton-primary"] {{ background: {ACCENT} !important; border-color: {ACCENT} !important; color: #FFFFFF !important; }}
button[data-testid^="stBaseButton-primary"]:hover {{ background: #0B5858 !important; border-color: #0B5858 !important; }}
button[data-testid^="stBaseButton-primary"] p {{ color: #FFFFFF !important; }}
button[data-testid^="stBaseButton-secondary"]:hover, button[data-testid^="stBaseButton-secondary"]:focus-visible {{ border-color: {ACCENT} !important; color: {ACCENT} !important; }}
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] > div:focus-within {{ border-color: {LINE} !important; }}
[data-testid="stChatInput"] > div:focus-within {{ border-color: {ACCENT} !important; }}
[data-testid="stTextInputRootElement"]:focus-within {{ border-color: {ACCENT} !important; }}
:root {{ accent-color: {ACCENT}; caret-color: {ACCENT}; }}
[data-testid="stChatMessage"] {{ scroll-margin-top: 1.5rem; }}
[data-testid="InputInstructions"] {{ display: none !important; }}
[data-testid="stElementContainer"]:has(.bi-hidden) {{ display: none !important; }}
[data-testid="stChatInputSubmitButton"]:not(:disabled) {{ background: {ACCENT} !important; color: #FFFFFF !important; }}
[data-testid="stChatInputSubmitButton"]:not(:disabled):hover {{ background: #0B5858 !important; }}
[data-testid="stChatInputSubmitButton"]:not(:disabled) svg {{ fill: #FFFFFF; color: #FFFFFF; }}
[class*="st-key-how_"] button {{ justify-content: flex-start; background: #FFFFFF; border-color: {LINE}; min-height: 2.6rem; }}
[class*="st-key-how_"] button > div {{ justify-content: flex-start; width: 100%; }}
@media (hover: none) {{ [data-testid="stSidebar"] [class*="st-key-chatrow_"] [data-testid="stPopover"] {{ opacity: 1; }} }}
body:has([data-testid="stDialog"]) [data-testid="stPopoverBody"] {{ display: none !important; }}
[data-testid="stHeader"] {{ background: transparent; height: 0; min-height: 0; pointer-events: none; }}
[data-testid="stDecoration"], [data-testid="stMainMenu"], [data-testid="stToolbarActions"],
[data-testid="stStatusWidget"], [data-testid="stAppDeployButton"] {{ display: none !important; }}
[data-testid="stToolbar"] > *:not([data-testid="stExpandSidebarButton"]):not(:has([data-testid="stExpandSidebarButton"])) {{ display: none !important; }}
[data-testid="stToolbar"] {{ background: transparent; }}
[data-testid="stExpandSidebarButton"] {{ pointer-events: auto; position: fixed; top: 80px; left: 16px; z-index: 1000;
    width: 36px; height: 36px; margin: 0; padding: 0; display: flex; align-items: center; justify-content: center;
    background: #FFFFFF; border: 1px solid {LINE}; border-radius: 8px; box-shadow: 0 1px 3px rgba(28,39,51,0.08); color: {MUTED}; }}
[data-testid="stExpandSidebarButton"]:hover {{ border-color: {ACCENT}; color: {ACCENT}; background: #FFFFFF; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 5.5rem; }}
[data-testid="stAppDeployButton"] {{ display: none !important; }}
[class*="st-key-del_"] button, [class*="st-key-del_"] button p {{ color: {ACCENT} !important; }}
[class*="st-key-confirm_delete"] button {{ background: {ACCENT} !important; border-color: {ACCENT} !important; color: #FFFFFF !important; }}
[class*="st-key-confirm_delete"] button p {{ color: #FFFFFF !important; }}
</style>
""", unsafe_allow_html=True)


def save_chat():
    messages = st.session_state.messages
    if not messages:
        return
    first_question = next((m["content"] for m in messages if m["role"] == "user"), "New conversation")
    stored = []
    for m in messages:
        result = m.get("result")
        if result:
            result = {**result, "results": (result.get("results") or [])[:50],
                      "documents": [{"title": d.get("title"), "section": d.get("section")}
                                    for d in result.get("documents") or []]}
        stored.append({"role": m["role"], "content": m["content"],
                       "result_json": json_util.dumps(result) if result else None})
    now = datetime.now()
    sessions.update_one(
        {"_id": st.session_state.chat_id},
        {"$set": {"updated_at": now, "messages": stored},
         "$setOnInsert": {"created_at": now, "title": first_question[:80], "pinned": False}},
        upsert=True,
    )


def load_messages(chat_id):
    doc = sessions.find_one({"_id": chat_id}) or {}
    return doc, [
        {"role": m["role"], "content": m["content"],
         "result": json_util.loads(m["result_json"]) if m.get("result_json") else None}
        for m in doc.get("messages", [])
    ]


def open_chat(chat_id):
    _, messages = load_messages(chat_id)
    st.session_state.chat_id = chat_id
    st.session_state.messages = messages
    st.session_state.view = "chat"
    if messages:
        st.session_state.fresh_answer = len(messages) - 1


def show_view(view):
    if st.session_state.get("view") != view:
        st.session_state.switching = True
    st.session_state.view = view


def start_new_chat():
    st.session_state.chat_id = uuid.uuid4().hex
    st.session_state.messages = []


def recent_chats(limit=40):
    return list(sessions.find({}, {"title": 1, "updated_at": 1, "pinned": 1}).sort("updated_at", -1).limit(limit))


def day_group(when):
    today = datetime.now().date()
    if when.date() == today:
        return "Today"
    if when.date() == today - timedelta(days=1):
        return "Yesterday"
    if when.date() > today - timedelta(days=7):
        return "Previous 7 days"
    return "Older"


def pdf_text(text):
    text = str(text).encode("cp1252", "ignore").decode("cp1252")
    text = escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    lines = [("&bull; " + line.strip()[2:]) if line.strip()[:2] in ("- ", "* ") else line for line in text.splitlines()]
    return "<br/>".join(lines)


def chat_pdf(chat_id):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    doc, messages = load_messages(chat_id)
    title = doc.get("title") or "Conversation"
    teal = colors.HexColor(ACCENT)
    base = getSampleStyleSheet()
    h = ParagraphStyle("h", parent=base["Title"], alignment=0, fontSize=17, textColor=colors.HexColor(INK), spaceAfter=2)
    meta = ParagraphStyle("m", parent=base["Normal"], fontSize=8.5, textColor=colors.HexColor(MUTED), spaceAfter=14)
    q = ParagraphStyle("q", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=10.5, textColor=teal,
                       spaceBefore=10, spaceAfter=4, leading=14)
    a = ParagraphStyle("a", parent=base["Normal"], fontSize=10, leading=14.5, spaceAfter=4)
    src = ParagraphStyle("s", parent=base["Normal"], fontSize=8, textColor=colors.HexColor(MUTED), spaceAfter=6)

    story = [Paragraph(pdf_text(title), h),
             Paragraph(f"BI Assistant conversation, exported {datetime.now():%d %B %Y, %H:%M}", meta)]
    for m in messages:
        if m["role"] == "user":
            story.append(Paragraph(pdf_text(m["content"]), q))
            continue
        result = m.get("result")
        story.append(Paragraph(pdf_text(result["answer"] if result else m["content"]), a))
        if not result:
            continue
        plan = result.get("plan") or {}
        parts = []
        if plan.get("collection") and plan.get("type") in ("database", "both"):
            parts.append(f"database query on {plan['collection']}, {len(result.get('results') or [])} rows")
        parts += [f"{d.get('title')}, {d.get('section')}" for d in result.get("documents") or []]
        if parts:
            story.append(Paragraph("Source: " + pdf_text("; ".join(parts)), src))
        rows = result.get("results") or []
        if 1 < len(rows):
            table = results_table(rows).head(12)
            table = table[list(table.columns)[:5]]
            data = [[c.replace("_", " ") if c != "_id" else "" for c in table.columns]]
            for _, r in table.iterrows():
                data.append([f"{v:,.2f}" if isinstance(v, float) else str(v)[:40] for v in r.tolist()])
            t = Table(data, hAlign="LEFT", colWidths=[min(2.2, 6.8 / len(table.columns)) * inch] * len(table.columns))
            t.setStyle(TableStyle([
                ("FONTSIZE", (0, 0), (-1, -1), 8), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(MUTED)),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor(LINE)),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F7F9")]),
                ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
            story += [t, Spacer(1, 6)]
            if len(rows) > 12:
                story.append(Paragraph(f"Showing 12 of {len(rows)} rows.", src))

    def footer(canvas, d):
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawRightString(letter[0] - 0.8 * inch, 0.55 * inch, f"Page {d.page}")

    buffer = BytesIO()
    SimpleDocTemplate(buffer, pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                      topMargin=0.8 * inch, bottomMargin=0.8 * inch, title=title).build(
        story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()


def pdf_name(title):
    slug = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")[:50] or "chat"
    return f"BI_Assistant_{slug}.pdf"


@st.dialog("Rename conversation")
def rename_dialog(chat_id, title):
    with st.form("rename_form", border=False):
        new_title = st.text_input("Conversation name", value=title, max_chars=80)
        left, right = st.columns(2)
        save = left.form_submit_button("Save", type="primary", width="stretch", key="confirm_rename")
        cancel = right.form_submit_button("Cancel", width="stretch", key="cancel_rename")
    if save:
        sessions.update_one({"_id": chat_id}, {"$set": {"title": new_title.strip() or title}})
        st.rerun()
    if cancel:
        st.rerun()


@st.dialog("Delete conversation?")
def delete_dialog(chat_id, title):
    st.markdown(f"This conversation will be permanently deleted: **{escape(title)}**")
    left, right = st.columns(2)
    if left.button("Delete", width="stretch", key="confirm_delete"):
        sessions.delete_one({"_id": chat_id})
        if chat_id == st.session_state.chat_id:
            start_new_chat()
        st.rerun()
    if right.button("Cancel", width="stretch", key="cancel_delete"):
        st.rerun()


def safe_markdown(text):
    return str(text).replace("$", "\\$")


def results_table(rows):
    clean = []
    for row in rows:
        item = {}
        for key, value in row.items():
            if key == "_id" and isinstance(value, dict):
                item.update(value)
                continue
            if isinstance(value, datetime):
                value = value.strftime("%Y-%m-%d")
            elif isinstance(value, list):
                value = ", ".join(str(v) for v in value)
            elif isinstance(value, dict):
                value = json_util.dumps(value)
            elif not isinstance(value, (str, int, float, bool, type(None))):
                value = str(value)
            item[key] = value
        clean.append(item)
    return pd.DataFrame(clean)


def make_chart(plan, rows):
    chart = (plan or {}).get("chart") or {}
    kind = chart.get("type")
    if kind not in ("bar", "line", "pie") or len(rows) < 2:
        return None
    df = results_table(rows).head(50)
    x, y = chart.get("x"), chart.get("y")
    if x not in df.columns:
        x = "_id" if "_id" in df.columns else next((c for c in df.columns if df[c].dtype == object), None)
    numeric = [c for c in df.columns if c != x and pd.api.types.is_numeric_dtype(df[c])]
    if y not in df.columns or not pd.api.types.is_numeric_dtype(df[y]):
        y = numeric[0] if numeric else None
    if x is None or y is None:
        return None
    df[x] = df[x].astype(str)
    nice = lambda name: "" if name == "_id" else name.replace("_", " ").capitalize()
    labels = {x: nice(x), y: nice(y)}
    title = chart.get("title") or ""
    if kind == "line":
        fig = px.line(df, x=x, y=y, markers=True, title=title, labels=labels, color_discrete_sequence=CHART_COLORS)
    elif kind == "pie":
        fig = px.pie(df, names=x, values=y, title=title, labels=labels, hole=0.45, color_discrete_sequence=CHART_COLORS)
    else:
        fig = px.bar(df, x=x, y=y, title=title, labels=labels, color_discrete_sequence=CHART_COLORS)
    fig.update_layout(template="plotly_white", height=360, font=dict(family="IBM Plex Sans, sans-serif", color=INK, size=13),
                      title=dict(font=dict(size=15)), margin=dict(l=8, r=8, t=48 if title else 16, b=8),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=False, linecolor=LINE)
    fig.update_yaxes(gridcolor="#EDF0F3", zeroline=False)
    return fig


def evidence_tags(result):
    plan = result.get("plan") or {}
    kind = plan.get("type")
    label = {"database": "Database query", "documents": "Document search", "both": "Database and documents",
             "cannot_answer": "Outside the available data"}.get(kind, "Answer")
    tags = [f'<span class="kind">{label}</span>']
    if result.get("seconds") is not None:
        tags.append(f"<span>{result['seconds']} s</span>")
    return f'<div class="evidence">{"".join(tags)}</div>'


def show_answer(result, n):
    st.markdown(safe_markdown(result["answer"]))
    plan = result.get("plan") or {}
    fig = make_chart(plan, result.get("results") or [])
    if fig is not None:
        st.plotly_chart(fig, width="stretch", key=f"chart_{n}", config={"displaylogo": False})
    st.markdown(evidence_tags(result), unsafe_allow_html=True)

    if st.button("How this was answered", icon=":material/manage_search:", key=f"how_{n}", width="stretch"):
        details_dialog(result, n)


@st.dialog("How this was answered", width="large")
def details_dialog(result, n):
    plan = result.get("plan") or {}
    st.markdown(f"**Question:** {safe_markdown(result.get('question', ''))}")
    facts = []
    if plan.get("collection") and plan.get("type") in ("database", "both"):
        facts.append(f"**Collection:** `{plan['collection']}`")
    if result.get("results"):
        facts.append(f"**Rows returned:** {len(result['results'])}")
    if result.get("documents"):
        facts.append(f"**Document sections:** {len(result['documents'])}")
    if result.get("seconds") is not None:
        facts.append(f"**Response time:** {result['seconds']} s")
    if facts:
        st.markdown("  \n".join(facts))
    if plan.get("explanation"):
        st.markdown(f"**What was calculated:** {safe_markdown(plan['explanation'])}")
    if plan.get("pipeline"):
        st.markdown("**MongoDB query**")
        st.code(json_util.dumps(plan["pipeline"], indent=2), language="json")
    if result.get("results"):
        st.markdown(f"**Result rows** ({len(result['results'])})")
        st.dataframe(results_table(result["results"]).head(50), width="stretch", hide_index=True, key=f"rows_{n}")
    if result.get("documents"):
        st.markdown("**Document sections consulted**")
        for d in result["documents"]:
            st.markdown(f"- {d.get('title')}: {d.get('section')}")
    if result.get("error"):
        st.caption(f"The initial query failed and was corrected automatically: {result['error']}")


def run_js(script):
    try:
        st.html(script, unsafe_allow_javascript=True)
    except TypeError:
        components.html(script, height=0)


SCROLL_JS = """
<script>
(function () {
  const win = window.parent || window, doc = win.document;
  const TOP = 88;
  const box = doc.querySelector('[data-testid="stAppScrollToBottomContainer"]');
  if (!box) return;
  const native = Object.getOwnPropertyDescriptor(win.Element.prototype, 'scrollTop');
  if (!box.__biGuard) {
    box.__biGuard = true;
    Object.defineProperty(box, 'scrollTop', {
      configurable: true,
      get: function () { return native.get.call(this); },
      set: function (v) { if (win.__biAllowScroll) native.set.call(this, v); }
    });
  }
  if (!win.__biRoom) {
    win.__biRoom = function () {
      const block = doc.querySelector('[data-testid="stMainBlockContainer"]');
      if (!block) return;
      if (block.dataset.biPad === undefined) {
        block.style.paddingBottom = '';
        block.dataset.biPad = parseFloat(win.getComputedStyle(block).paddingBottom) || 0;
      }
      const basePad = parseFloat(block.dataset.biPad);
      const users = [...doc.querySelectorAll('[data-testid="stChatMessage"]')].filter(function (m) { return m.querySelector('.bi-user-msg'); });
      const view = doc.querySelector('[data-testid="stAppScrollToBottomContainer"]');
      if (!users.length) {
        if (block.style.paddingBottom) block.style.removeProperty('padding-bottom');
        return;
      }
      let pad = basePad;
      if (users.length && view) {
        const q = users[users.length - 1];
        const current = parseFloat(win.getComputedStyle(block).paddingBottom) || basePad;
        const maxScroll = view.scrollHeight - view.clientHeight;
        const needed = native.get.call(view) + q.getBoundingClientRect().top - TOP;
        const keep = current + native.get.call(view) - maxScroll;
        pad = Math.max(basePad, current + needed - maxScroll + 40, keep);
      }
      const want = Math.round(pad) + 'px';
      if (block.style.paddingBottom !== want) block.style.setProperty('padding-bottom', want, 'important');
    };
    const ro = new win.ResizeObserver(function () { win.__biRoom(); });
    const watch = function () {
      const inner = doc.querySelector('[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"]');
      if (inner && inner !== win.__biRoomWatched) { ro.observe(inner); win.__biRoomWatched = inner; }
    };
    watch(); win.setInterval(watch, 1000);
    win.addEventListener('resize', function () { win.__biRoom(); });
  }
  win.__biRoom();
  const target = %s;
  if (target === 'none') return;
  const smooth = %s;
  function question() {
    const msgs = doc.querySelectorAll('[data-testid="stChatMessage"]');
    const users = [...msgs].filter(function (m) { return m.querySelector('.bi-user-msg'); });
    return users.length ? users[users.length - 1] : null;
  }
  let userScrolled = false;
  const stop = function () { userScrolled = true; };
  ['wheel', 'touchstart', 'keydown', 'pointerdown'].forEach(function (ev) { win.addEventListener(ev, stop, {once: true, passive: true, capture: true}); });
  const start = performance.now();
  function step() {
    if (userScrolled || performance.now() - start > 1800) return;
    win.__biRoom();
    const el = question();
    if (el) {
      const delta = el.getBoundingClientRect().top - TOP;
      if (Math.abs(delta) >= 1) {
        const move = smooth ? (Math.abs(delta) < 4 ? delta : delta * 0.16) : delta;
        win.__biAllowScroll = true;
        native.set.call(box, native.get.call(box) + move);
        win.__biAllowScroll = false;
      }
    }
    win.requestAnimationFrame(step);
  }
  win.requestAnimationFrame(step);
})();
</script><span class="bi-hidden"></span><!-- %s -->
"""


def page_scroll(target="none", smooth=False):
    run_js(SCROLL_JS % (repr(target), "true" if smooth else "false", uuid.uuid4().hex))


if "chat_id" not in st.session_state:
    start_new_chat()
if "view" not in st.session_state:
    st.session_state.view = "dashboard"

def chat_row(chat):
    chat_id = chat["_id"]
    title = chat.get("title") or "Untitled conversation"
    current = chat_id == st.session_state.chat_id
    with st.container(key=f"{'chatcur' if current else 'chatrow'}_{chat_id}"):
        name_col, menu_col = st.columns([0.86, 0.14], gap="small", vertical_alignment="center")
        if name_col.button(title, key=f"open_{chat_id}", width="stretch") and (not current or st.session_state.view == "dashboard"):
            open_chat(chat_id)
            st.rerun()
        with menu_col.popover("", icon=":material/more_horiz:"):
            if st.button("Rename", icon=":material/edit:", key=f"ren_{chat_id}", width="stretch"):
                rename_dialog(chat_id, title)
            pinned = chat.get("pinned", False)
            if st.button("Unpin" if pinned else "Pin", icon=":material/push_pin:", key=f"pin_{chat_id}", width="stretch"):
                sessions.update_one({"_id": chat_id}, {"$set": {"pinned": not pinned}})
                st.rerun()
            st.download_button("Download PDF", data=lambda cid=chat_id: chat_pdf(cid), file_name=pdf_name(title),
                               mime="application/pdf", icon=":material/download:", key=f"pdf_{chat_id}", width="stretch")
            if st.button("Delete", icon=":material/delete:", key=f"del_{chat_id}", width="stretch"):
                delete_dialog(chat_id, title)


on_dashboard = st.session_state.view == "dashboard"
with st.container(key="topnav"):
    brand, nav_left, nav_right = st.columns([7, 1.1, 1.1], vertical_alignment="center")
    brand.markdown('<div class="brand">Business Intelligence</div>', unsafe_allow_html=True)
    nav_left.button("Dashboard", type="primary" if on_dashboard else "secondary", icon=":material/dashboard:",
                    width="stretch", key="nav_dashboard", on_click=show_view, args=("dashboard",))
    nav_right.button("BI Assistant", type="secondary" if on_dashboard else "primary", icon=":material/insights:",
                     width="stretch", key="nav_assistant", on_click=show_view, args=("chat",))

if on_dashboard:
    view_css = ('[data-testid="stSidebar"], [data-testid="stMainBlockContainer"] [data-testid="stChatMessage"], '
                '[data-testid="stBottom"] { display: none !important; }')
else:
    view_css = '.st-key-view_dashboard { display: none !important; }'
if st.session_state.pop("switching", False):
    view_css += '[data-testid="stMainBlockContainer"] [data-stale="true"] { display: none !important; }'
st.markdown(f"<style>{view_css}</style>", unsafe_allow_html=True)

if not on_dashboard:
    with st.sidebar:
        with st.container(key="sidebar_top"):
            st.button("New conversation", type="primary", icon=":material/add:", width="stretch",
                      key="new_conversation", on_click=start_new_chat)
        chats = recent_chats()
        pinned_chats = [c for c in chats if c.get("pinned")]
        if pinned_chats:
            st.markdown('<div class="group">Pinned</div>', unsafe_allow_html=True)
            for chat in pinned_chats:
                chat_row(chat)
        current_group = None
        for chat in (c for c in chats if not c.get("pinned")):
            group = day_group(chat["updated_at"])
            if group != current_group:
                st.markdown(f'<div class="group">{group}</div>', unsafe_allow_html=True)
                current_group = group
            chat_row(chat)

if st.session_state.view == "dashboard":
    render_dashboard()
    st.stop()

intro = st.empty()
if not st.session_state.messages:
    with intro.container():
        st.title("Business Intelligence Assistant", anchor=False)
        st.markdown('<p class="lede">Query sales, customer, delivery, payment and review data, as well as company '
                    'policies in plain English. All figures are calculated directly from the database.</p>', unsafe_allow_html=True)

fresh = st.session_state.pop("fresh_answer", None)
AVATARS = {"user": ":material/person:", "assistant": ":material/insights:"}
for n, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        with st.container(key=f"fresh_{n}" if n == fresh else None):
            if message["role"] == "assistant" and message.get("result"):
                show_answer(message["result"], n)
            elif message["role"] == "assistant":
                st.warning(message["content"], icon=":material/error:")
                if n == len(st.session_state.messages) - 1 and n > 0 and \
                        st.button("Try again", icon=":material/refresh:", key=f"retry_{n}"):
                    st.session_state.retry_question = st.session_state.messages[n - 1]["content"]
                    del st.session_state.messages[n - 1:]
                    st.rerun()
            else:
                st.markdown('<span class="bi-user-msg"></span>' + safe_markdown(escape(message["content"])), unsafe_allow_html=True)
page_scroll("question" if fresh is not None else "none")

question = st.chat_input("Ask a question about the business…") or st.session_state.pop("retry_question", None)

if question:
    history = [{"question": m["result"]["question"], "answer": m["result"]["answer"]}
               for m in st.session_state.messages if m["role"] == "assistant" and m.get("result")]
    st.session_state.messages.append({"role": "user", "content": question, "result": None})
    intro.empty()
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown('<span class="bi-user-msg"></span>' + safe_markdown(escape(question)), unsafe_allow_html=True)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        page_scroll("question", smooth=True)
        with st.spinner("Planning the query and calculating…"):
            try:
                result = ask(question, history=history)
            except Exception as error:
                result = None
                text = (str(error) if "Gemini" in str(error)
                        else "No answer could be generated because the AI service did not respond. Please try again in a moment.")
    if result:
        st.session_state.messages.append({"role": "assistant", "content": result["answer"], "result": result})
    else:
        st.session_state.messages.append({"role": "assistant", "content": text, "result": None})
    st.session_state.fresh_answer = len(st.session_state.messages) - 1
    save_chat()
    st.rerun()
