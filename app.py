"""
Streamlit UI for Legal Case Law Discovery & RAG System
Run with: streamlit run app.py
"""

import time
import requests
import streamlit as st
import plotly.graph_objects as go

# ── Config ────────────────────────────────────────────────────────────────────

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Legal Case Law Discovery",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f1117; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1a1d27;
        border-right: 1px solid #2d3142;
    }

    /* Cards */
    .case-card {
        background: #1e2130;
        border: 1px solid #2d3142;
        border-radius: 10px;
        padding: 18px 20px;
        margin-bottom: 14px;
        transition: border-color 0.2s;
    }
    .case-card:hover { border-color: #4a90d9; }

    .case-card.overruled {
        border-left: 4px solid #e74c3c;
        background: #1e1520;
    }

    /* Citation badge */
    .citation-badge {
        display: inline-block;
        background: #1a3a5c;
        color: #4a90d9;
        border: 1px solid #2d5986;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 12px;
        font-weight: 600;
        margin-right: 6px;
    }

    /* Overruled badge */
    .overruled-badge {
        display: inline-block;
        background: #3d1515;
        color: #e74c3c;
        border: 1px solid #8b2020;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 11px;
        font-weight: 700;
        margin-left: 6px;
    }

    /* Score bar */
    .score-bar-container {
        background: #2d3142;
        border-radius: 4px;
        height: 6px;
        margin: 6px 0 2px 0;
        overflow: hidden;
    }
    .score-bar-fill {
        height: 100%;
        border-radius: 4px;
        background: linear-gradient(90deg, #2d5986, #4a90d9);
    }

    /* Answer box */
    .answer-box {
        background: #1a2035;
        border: 1px solid #2d3a5c;
        border-left: 4px solid #4a90d9;
        border-radius: 8px;
        padding: 20px 24px;
        line-height: 1.7;
        font-size: 15px;
        color: #d0d8f0;
    }

    /* Warning box */
    .warning-box {
        background: #2d1a1a;
        border: 1px solid #8b2020;
        border-radius: 8px;
        padding: 12px 16px;
        color: #e74c3c;
        font-size: 13px;
        margin-bottom: 12px;
    }

    /* Confidence pill */
    .conf-high   { color: #2ecc71; font-weight: 700; }
    .conf-medium { color: #f39c12; font-weight: 700; }
    .conf-low    { color: #e74c3c; font-weight: 700; }

    /* Section header */
    .section-header {
        color: #8892b0;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin: 20px 0 10px 0;
        padding-bottom: 6px;
        border-bottom: 1px solid #2d3142;
    }

    /* Expansion chip */
    .expand-chip {
        display: inline-block;
        background: #1a2a1a;
        color: #2ecc71;
        border: 1px solid #1e5c1e;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 11px;
        margin: 2px;
    }

    /* Metric cards */
    .metric-mini {
        background: #1e2130;
        border: 1px solid #2d3142;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
    }
    .metric-value { font-size: 22px; font-weight: 700; color: #4a90d9; }
    .metric-label { font-size: 11px; color: #8892b0; margin-top: 2px; }

    /* Hide streamlit branding */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def api_health():
    try:
        r = requests.get(f"{API_BASE}/health", timeout=3)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def api_search(query, top_k, expand, use_graph):
    try:
        r = requests.post(
            f"{API_BASE}/search",
            json={"query": query, "top_k": top_k, "expand": expand, "use_graph": use_graph},
            timeout=60,
        )
        return r.json() if r.status_code == 200 else {"error": r.text}
    except Exception as e:
        return {"error": str(e)}


def api_expand(query):
    try:
        r = requests.post(f"{API_BASE}/expand", json={"query": query}, timeout=15)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def api_precedents(citation, depth, method):
    try:
        import urllib.parse
        enc = urllib.parse.quote(citation, safe="")
        r = requests.get(
            f"{API_BASE}/graph/precedents/{enc}",
            params={"depth": depth, "method": method},
            timeout=10,
        )
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def api_case(citation):
    try:
        import urllib.parse
        enc = urllib.parse.quote(citation, safe="")
        r = requests.get(f"{API_BASE}/graph/case/{enc}", timeout=10)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def confidence_html(score: float) -> str:
    if score >= 0.75:
        label, cls = "High", "conf-high"
    elif score >= 0.45:
        label, cls = "Medium", "conf-medium"
    else:
        label, cls = "Low", "conf-low"
    pct = int(score * 100)
    return f'<span class="{cls}">{label} ({pct}%)</span>'


def score_bar_html(score: float, max_score: float = 1.0) -> str:
    pct = min(100, int((score / max_score) * 100)) if max_score > 0 else 0
    return f"""
    <div class="score-bar-container">
        <div class="score-bar-fill" style="width:{pct}%"></div>
    </div>
    <span style="font-size:11px;color:#8892b0;">Relevance: {score:.4f}</span>
    """


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚖️ Legal RAG")
    st.markdown("<div style='color:#8892b0;font-size:13px;margin-bottom:20px;'>Case Law Discovery System</div>", unsafe_allow_html=True)

    # Health check
    health = api_health()
    if health:
        status_color = "#2ecc71" if health.get("status") == "ready" else "#e74c3c"
        st.markdown(f"<div style='display:flex;align-items:center;gap:8px;margin-bottom:16px;'>"
                    f"<div style='width:8px;height:8px;border-radius:50%;background:{status_color};'></div>"
                    f"<span style='color:{status_color};font-size:13px;font-weight:600;'>API {health.get('status','unknown').upper()}</span>"
                    f"</div>", unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""<div class="metric-mini">
                <div class="metric-value">{health.get('indexer_vectors', 0):,}</div>
                <div class="metric-label">Vectors</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"""<div class="metric-mini">
                <div class="metric-value">{health.get('graph_nodes', 0):,}</div>
                <div class="metric-label">Cases</div>
            </div>""", unsafe_allow_html=True)

        st.markdown(f"""<div class="metric-mini" style="margin-top:8px;">
            <div class="metric-value">{health.get('graph_edges', 0):,}</div>
            <div class="metric-label">Citation Edges</div>
        </div>""", unsafe_allow_html=True)
    else:
        st.error("API not reachable. Start with `python run_api.py`")

    st.markdown("---")
    st.markdown("<div class='section-header'>Search Settings</div>", unsafe_allow_html=True)

    top_k = st.slider("Results to return", 1, 20, 5)
    expand = st.toggle("Query Expansion", value=True,
                       help="Rewrites query with legal terminology + ontology terms")
    use_graph = st.toggle("Citation Graph Boost", value=True,
                          help="Boosts results from authoritative cases via PageRank")

    st.markdown("---")
    st.markdown("<div class='section-header'>Navigation</div>", unsafe_allow_html=True)
    page = st.radio("", ["🔍 Search", "🕸️ Citation Graph", "📖 Query Expansion"],
                    label_visibility="collapsed")


# ── Page: Search ─────────────────────────────────────────────────────────────

if page == "🔍 Search":
    st.markdown("<h1 style='color:#e8eaf0;font-size:28px;font-weight:700;margin-bottom:4px;'>Legal Case Law Research</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8892b0;margin-bottom:28px;'>Ask any legal question. Get answers grounded in real case law.</p>", unsafe_allow_html=True)

    # Sample queries
    st.markdown("<div class='section-header'>Quick Queries</div>", unsafe_allow_html=True)
    sample_cols = st.columns(3)
    samples = [
        "What are the elements of negligence?",
        "Due process requirements for criminal defendants",
        "Fourth amendment unreasonable search and seizure",
        "Contract breach and damages calculation",
        "First amendment free speech limitations",
        "Habeas corpus and unlawful detention",
    ]
    query_input = ""
    for i, col in enumerate(sample_cols):
        for j in range(2):
            idx = i * 2 + j
            if idx < len(samples):
                if col.button(samples[idx], key=f"sample_{idx}", use_container_width=True):
                    query_input = samples[idx]

    st.markdown("<div class='section-header'>Your Query</div>", unsafe_allow_html=True)
    query = st.text_area(
        "Enter legal research query",
        value=query_input,
        height=90,
        placeholder="e.g. What constitutes excessive force under the Fourth Amendment?",
        label_visibility="collapsed",
    )

    search_btn = st.button("⚖️ Research", type="primary", use_container_width=True)

    if search_btn and query.strip():
        with st.spinner("Searching case law..."):
            t0 = time.time()
            result = api_search(query.strip(), top_k, expand, use_graph)
            elapsed = time.time() - t0

        if "error" in result:
            st.error(f"Error: {result['error']}")
        else:
            # ── Metrics row ──
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Sources Found", len(result.get("retrieved_chunks", [])))
            c2.metric("Response Time", f"{result.get('processing_time_ms', elapsed*1000):.0f}ms")
            conf = result.get("confidence_score", 0)
            c3.metric("Confidence", f"{int(conf*100)}%")
            c4.metric("Citations Used", len(result.get("citations_used", [])))

            # ── Overruled warnings ──
            warnings = result.get("overruled_warnings", [])
            if warnings:
                st.markdown("<div class='section-header'>⚠️ Overruled Case Warnings</div>", unsafe_allow_html=True)
                for w in warnings:
                    st.markdown(f"<div class='warning-box'>⚠️ {w}</div>", unsafe_allow_html=True)

            # ── Answer ──
            st.markdown("<div class='section-header'>Answer</div>", unsafe_allow_html=True)
            answer = result.get("answer", "")
            st.markdown(f"<div class='answer-box'>{answer.replace(chr(10), '<br>')}</div>",
                        unsafe_allow_html=True)

            # ── Expanded query ──
            exp = result.get("expanded_query")
            if exp and expand:
                with st.expander("🔎 Query Expansion Details"):
                    if exp.get("llm_rewritten"):
                        st.markdown(f"**LLM Rewrite:** `{exp['llm_rewritten']}`")
                    if exp.get("ontology_terms"):
                        terms_html = "".join(f"<span class='expand-chip'>{t}</span>" for t in exp["ontology_terms"])
                        st.markdown(f"**Ontology Terms:** {terms_html}", unsafe_allow_html=True)
                    if exp.get("boolean_query"):
                        st.markdown(f"**Boolean Query:** `{exp['boolean_query']}`")

            # ── Retrieved chunks ──
            chunks = result.get("retrieved_chunks", [])
            if chunks:
                st.markdown("<div class='section-header'>Source Cases</div>", unsafe_allow_html=True)
                max_score = max((c["score"] for c in chunks), default=1.0)

                for i, chunk in enumerate(chunks):
                    overruled = chunk.get("is_overruled", False)
                    card_class = "case-card overruled" if overruled else "case-card"
                    overruled_tag = "<span class='overruled-badge'>OVERRULED</span>" if overruled else ""
                    citation = chunk.get("citation", "")
                    pr = chunk.get("pagerank_score", 0)
                    pr_display = f"{pr:.2e}" if pr > 0 else "N/A"

                    st.markdown(f"""
                    <div class="{card_class}">
                        <div style="display:flex;justify-content:space-between;align-items:flex-start;">
                            <div>
                                <span class="citation-badge">{citation}</span>
                                {overruled_tag}
                                <span style="color:#c8d0e8;font-size:14px;font-weight:600;margin-left:6px;">
                                    {chunk.get('case_name','')}
                                </span>
                            </div>
                            <span style="color:#8892b0;font-size:12px;">{chunk.get('decision_date','')}</span>
                        </div>
                        <div style="color:#8892b0;font-size:12px;margin:6px 0;">
                            🏛️ {chunk.get('court','')}
                        </div>
                        {score_bar_html(chunk['score'], max_score)}
                        <div style="color:#a0a8c0;font-size:13px;margin-top:10px;line-height:1.6;border-top:1px solid #2d3142;padding-top:10px;">
                            {chunk.get('text','')[:400]}{'...' if len(chunk.get('text','')) > 400 else ''}
                        </div>
                        <div style="margin-top:8px;font-size:11px;color:#5a6280;">
                            PageRank: {pr_display} &nbsp;|&nbsp; Method: {chunk.get('retrieval_method','')}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            # Store in history
            if "history" not in st.session_state:
                st.session_state.history = []
            st.session_state.history.insert(0, {
                "query": query,
                "confidence": conf,
                "chunks": len(chunks),
            })
            st.session_state.history = st.session_state.history[:10]

    # ── Search History ──
    if "history" in st.session_state and st.session_state.history:
        with st.expander("🕐 Recent Searches"):
            for h in st.session_state.history:
                c = h["confidence"]
                color = "#2ecc71" if c >= 0.75 else "#f39c12" if c >= 0.45 else "#e74c3c"
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;padding:6px 0;"
                    f"border-bottom:1px solid #2d3142;'>"
                    f"<span style='color:#c8d0e8;font-size:13px;'>{h['query'][:70]}</span>"
                    f"<span style='color:{color};font-size:12px;'>{int(c*100)}% conf · {h['chunks']} sources</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )


# ── Page: Citation Graph ──────────────────────────────────────────────────────

elif page == "🕸️ Citation Graph":
    st.markdown("<h1 style='color:#e8eaf0;font-size:28px;font-weight:700;margin-bottom:4px;'>Citation Graph Explorer</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8892b0;margin-bottom:28px;'>Traverse precedent chains and discover authoritative cases.</p>", unsafe_allow_html=True)

    col_input, col_opts = st.columns([3, 1])
    with col_input:
        citation_input = st.text_input(
            "Case Citation",
            placeholder="e.g. 1 D.C. 1",
            label_visibility="collapsed",
        )
    with col_opts:
        depth = st.selectbox("Depth", [1, 2, 3, 4], index=1)

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        method = st.radio("Traversal", ["bfs", "dfs"], horizontal=True)
    with col_m2:
        direction = st.radio("Direction", ["successors", "predecessors"], horizontal=True,
                             help="Successors = cases this one cites. Predecessors = cases that cite this one.")

    go_btn = st.button("🔍 Explore", type="primary")

    if go_btn and citation_input.strip():
        citation = citation_input.strip()

        col_graph, col_info = st.columns([3, 2])

        with col_info:
            # Case info panel
            case_data = api_case(citation)
            if case_data:
                st.markdown("<div class='section-header'>Case Details</div>", unsafe_allow_html=True)
                st.markdown(f"""
                <div class="case-card">
                    <div style="color:#4a90d9;font-size:16px;font-weight:700;">{case_data.get('citation','')}</div>
                    <div style="color:#c8d0e8;font-size:14px;margin:6px 0;">{case_data.get('case_name','')}</div>
                    <div style="color:#8892b0;font-size:12px;">📅 {case_data.get('decision_date','')}</div>
                    <div style="color:#8892b0;font-size:12px;">🏛️ {case_data.get('court','')}</div>
                    <div style="margin-top:10px;display:flex;gap:16px;">
                        <div><span style="color:#4a90d9;font-weight:700;">{case_data.get('in_degree',0)}</span>
                             <span style="color:#8892b0;font-size:12px;"> citing</span></div>
                        <div><span style="color:#4a90d9;font-weight:700;">{case_data.get('out_degree',0)}</span>
                             <span style="color:#8892b0;font-size:12px;"> cited</span></div>
                        <div><span style="color:#4a90d9;font-weight:700;">{case_data.get('pagerank_score',0):.2e}</span>
                             <span style="color:#8892b0;font-size:12px;"> PageRank</span></div>
                    </div>
                    {'<div style="margin-top:8px;color:#e74c3c;font-weight:700;">⚠️ OVERRULED</div>' if case_data.get("is_overruled") else ''}
                </div>
                """, unsafe_allow_html=True)

                # Citing cases
                citing = case_data.get("citing_cases", [])
                if citing:
                    st.markdown("<div class='section-header'>Cited By</div>", unsafe_allow_html=True)
                    for c in citing[:8]:
                        st.markdown(
                            f"<div style='padding:6px 0;border-bottom:1px solid #2d3142;'>"
                            f"<span class='citation-badge'>{c.get('citation','')}</span>"
                            f"<span style='color:#a0a8c0;font-size:12px;'>{c.get('case_name','')[:40]}</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

        with col_graph:
            chain_data = api_precedents(citation, depth, method)
            if chain_data and chain_data.get("chain"):
                chain = chain_data["chain"]
                st.markdown(f"<div class='section-header'>Precedent Chain — {len(chain)} cases ({method.upper()}, depth {depth})</div>",
                            unsafe_allow_html=True)

                # Build Plotly network graph
                nodes = [citation] + [c["citation"] for c in chain]
                node_labels = [citation] + [c["citation"] for c in chain]
                node_colors = []
                node_sizes = []
                pr_vals = [1.0] + [c.get("pagerank_score", 0) * 1e6 + 10 for c in chain]

                for i, c in enumerate([{"citation": citation, "is_overruled": False}] + chain):
                    if c.get("is_overruled"):
                        node_colors.append("#e74c3c")
                    elif i == 0:
                        node_colors.append("#4a90d9")
                    else:
                        node_colors.append("#2ecc71")
                    node_sizes.append(max(12, min(30, pr_vals[i])))

                # Simple circular layout
                import math
                n = len(nodes)
                x_pos = [0.5] + [0.5 + 0.4 * math.cos(2 * math.pi * i / max(1, n-1)) for i in range(n-1)]
                y_pos = [0.5] + [0.5 + 0.4 * math.sin(2 * math.pi * i / max(1, n-1)) for i in range(n-1)]

                edge_x, edge_y = [], []
                edge_x += [x_pos[0], x_pos[1] if len(x_pos) > 1 else x_pos[0], None]
                edge_y += [y_pos[0], y_pos[1] if len(y_pos) > 1 else y_pos[0], None]
                for i in range(2, n):
                    edge_x += [x_pos[i-1], x_pos[i], None]
                    edge_y += [y_pos[i-1], y_pos[i], None]

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=edge_x, y=edge_y,
                    mode="lines",
                    line=dict(color="#2d3a5c", width=1.5),
                    hoverinfo="none",
                ))
                hover_texts = [citation] + [
                    f"{c['citation']}<br>{c.get('case_name','')}<br>{c.get('decision_date','')}"
                    for c in chain
                ]
                fig.add_trace(go.Scatter(
                    x=x_pos, y=y_pos,
                    mode="markers+text",
                    marker=dict(size=node_sizes, color=node_colors,
                                line=dict(color="#0f1117", width=2)),
                    text=[n[:15] + "…" if len(n) > 15 else n for n in node_labels],
                    textposition="top center",
                    textfont=dict(size=9, color="#8892b0"),
                    hovertext=hover_texts,
                    hoverinfo="text",
                ))
                fig.update_layout(
                    paper_bgcolor="#1e2130",
                    plot_bgcolor="#1e2130",
                    showlegend=False,
                    margin=dict(l=20, r=20, t=20, b=20),
                    height=400,
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                )
                st.plotly_chart(fig, use_container_width=True)

                # Chain list
                for c in chain:
                    overruled_tag = " 🚫" if c.get("is_overruled") else ""
                    st.markdown(
                        f"<div style='padding:8px 0;border-bottom:1px solid #2d3142;display:flex;justify-content:space-between;'>"
                        f"<div><span class='citation-badge'>{c['citation']}</span>"
                        f"<span style='color:#a0a8c0;font-size:13px;'>{c.get('case_name','')[:45]}{overruled_tag}</span></div>"
                        f"<span style='color:#8892b0;font-size:12px;'>{c.get('decision_date','')}</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
            elif chain_data:
                st.info(f"No precedent chain found for '{citation}' at depth {depth}.")
            else:
                st.error(f"Citation '{citation}' not found in graph.")


# ── Page: Query Expansion ─────────────────────────────────────────────────────

elif page == "📖 Query Expansion":
    st.markdown("<h1 style='color:#e8eaf0;font-size:28px;font-weight:700;margin-bottom:4px;'>Query Expansion</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8892b0;margin-bottom:28px;'>See how your query is expanded before retrieval.</p>", unsafe_allow_html=True)

    query_exp = st.text_input(
        "Enter query",
        placeholder="e.g. negligence duty of care",
        label_visibility="collapsed",
    )
    expand_btn = st.button("Expand Query", type="primary")

    if expand_btn and query_exp.strip():
        with st.spinner("Expanding..."):
            result = api_expand(query_exp.strip())

        if result:
            st.markdown("<div class='section-header'>Original Query</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='answer-box'>{result.get('original','')}</div>", unsafe_allow_html=True)

            if result.get("llm_rewritten"):
                st.markdown("<div class='section-header'>LLM Rewrite (Groq)</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='answer-box' style='border-left-color:#2ecc71;'>{result['llm_rewritten']}</div>",
                            unsafe_allow_html=True)

            if result.get("ontology_terms"):
                st.markdown("<div class='section-header'>Black's Law Dictionary Expansion</div>", unsafe_allow_html=True)
                chips = "".join(f"<span class='expand-chip'>{t}</span>" for t in result["ontology_terms"])
                st.markdown(chips, unsafe_allow_html=True)

            if result.get("boolean_query"):
                st.markdown("<div class='section-header'>Boolean Query</div>", unsafe_allow_html=True)
                st.code(result["boolean_query"], language=None)

            if result.get("all_terms"):
                st.markdown("<div class='section-header'>All Search Terms</div>", unsafe_allow_html=True)
                all_chips = "".join(f"<span class='citation-badge'>{t}</span>" for t in result["all_terms"][:30])
                st.markdown(all_chips, unsafe_allow_html=True)

            # Explanation
            st.markdown("---")
            st.markdown("""
            <div style='color:#8892b0;font-size:13px;line-height:1.7;'>
            <b style='color:#c8d0e8;'>How expansion works:</b><br>
            1. <b>LLM Rewrite</b> — Groq rewrites your query with precise legal terminology<br>
            2. <b>Ontology</b> — Maps terms to Black's Law Dictionary synonyms and related concepts<br>
            3. <b>Boolean Parser</b> — Parses Westlaw-style operators (/p /s /n AND OR NOT)<br><br>
            All expanded terms are used in both dense (semantic) and sparse (keyword) retrieval.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.error("Expansion failed. Is the API running?")
