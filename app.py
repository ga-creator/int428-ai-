import streamlit as st
from verdict import check_claim, FactCheckResult
import time

st.set_page_config(
    page_title="VeriFact — AI Fact Checker",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=Source+Serif+4:ital,opsz,wght@0,8..60,300;0,8..60,400;1,8..60,300&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Source Serif 4', Georgia, serif; }

.masthead {
    border-bottom: 3px double #1a1a18;
    padding: 16px 0 12px;
    margin-bottom: 28px;
    text-align: center;
}
.masthead h1 {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 3rem;
    font-weight: 700;
    color: #1a1a18;
    margin: 0;
    letter-spacing: -1px;
}
.masthead-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: #8a8a84;
    margin-top: 4px;
}

.section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #8a8a84;
    border-top: 1.5px solid #1a1a18;
    padding-top: 6px;
    margin-bottom: 12px;
}

.verdict-banner {
    padding: 20px 24px;
    margin: 16px 0 24px;
    border-left: 5px solid;
}

.verdict-title {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.7rem;
    color: #1a1a18;
    margin-bottom: 4px;
}
.verdict-sub { font-style: italic; color: #4a4a46; font-size: 0.95rem; }

.conf-bar-outer {
    background: #e8e6e0;
    height: 5px;
    border-radius: 0;
    margin: 14px 0 4px;
    overflow: hidden;
}
.conf-bar-inner { height: 100%; background: #1a1a18; transition: width 0.5s ease; }

.metric-card {
    background: #f5f4f0;
    padding: 14px 16px;
    border-radius: 0;
}
.metric-label { font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; letter-spacing: 0.12em; text-transform: uppercase; color: #8a8a84; }
.metric-value { font-family: 'Playfair Display', serif; font-size: 1.4rem; color: #1a1a18; font-weight: 700; margin-top: 2px; }

.evidence-box {
    border: 1px solid #d4d0c8;
    padding: 14px 16px;
    margin-top: 10px;
    font-size: 0.9rem;
    line-height: 1.7;
    color: #1a1a18;
}
.evidence-url {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: #8a8a84;
    margin-top: 8px;
}

.signal-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 3px 10px;
    border-radius: 2px;
    margin-top: 6px;
}

.history-item {
    border: 1px solid #d4d0c8;
    padding: 10px 12px;
    margin-bottom: 8px;
    cursor: pointer;
    font-size: 0.85rem;
}
.history-verdict {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 3px;
}

.stTextArea textarea {
    font-family: 'Source Serif 4', Georgia, serif !important;
    font-style: italic;
    font-size: 1.05rem !important;
    border: none !important;
    border-bottom: 1px solid #d4d0c8 !important;
    border-radius: 0 !important;
    background: transparent !important;
    color: #1a1a18 !important;
    padding: 8px 0 !important;
    box-shadow: none !important;
}

.stButton>button {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.14em !important;
    text-transform: uppercase !important;
    background: #1a1a18 !important;
    color: #faf9f6 !important;
    border: none !important;
    border-radius: 0 !important;
    padding: 10px 28px !important;
}
.stButton>button:hover { opacity: 0.8 !important; }

[data-testid="stSidebar"] {
    background: #f5f4f0;
    border-right: 1px solid #d4d0c8;
}
</style>
""", unsafe_allow_html=True)


def render_verdict_banner(result: FactCheckResult):
    color = result.color
    bg = result.bg_color
    icons = {'TRUE': '✓', 'FALSE': '✗', 'MIXED': '~', 'UNVERIFIABLE': '?'}
    icon = icons.get(result.verdict, '?')
    conf_pct = int(result.final_confidence * 100)

    st.markdown(f"""
    <div class="verdict-banner" style="background:{bg}; border-color:{color};">
        <div class="section-label" style="color:{color}; border-color:{color};">
            {icon} &nbsp; Verdict
        </div>
        <div class="verdict-title">{result.verdict_label}</div>
        <div class="verdict-sub">{result.verdict_description}</div>
        <div class="conf-bar-outer" style="margin-top:14px;">
            <div class="conf-bar-inner" style="width:{conf_pct}%; background:{color};"></div>
        </div>
        <div style="font-family:'JetBrains Mono',monospace; font-size:0.65rem; color:{color}; margin-top:4px;">
            Confidence: {conf_pct}%
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_metrics(result: FactCheckResult):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">ML Prediction</div>
            <div class="metric-value" style="color:{'#0a5c36' if result.model_prediction else '#c8102e'};">
                {'True' if result.model_prediction else 'False'}
            </div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Model Confidence</div>
            <div class="metric-value">{int(result.model_confidence * 100)}%</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        ev_text = result.evidence_signal.title() if result.evidence_signal else 'None'
        ev_color = '#0a5c36' if result.evidence_signal == 'supports' else '#c8102e' if result.evidence_signal == 'contradicts' else '#8a8a84'
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Evidence Signal</div>
            <div class="metric-value" style="color:{ev_color};">{ev_text}</div>
        </div>""", unsafe_allow_html=True)


def render_evidence(result: FactCheckResult):
    st.markdown('<div class="section-label">Evidence</div>', unsafe_allow_html=True)

    signal_styles = {
        'supports': ('background:#edf7f2; color:#0a5c36;', '↑ Supports claim'),
        'contradicts': ('background:#fdf2f4; color:#c8102e;', '↓ Contradicts claim'),
        None: ('background:#f5f4f0; color:#8a8a84;', '· Contextual'),
    }
    style, label = signal_styles[result.evidence_signal]

    if result.evidence.summary:
        source_link = f'<a href="{result.evidence.url}" target="_blank">{result.evidence.url}</a>' if result.evidence.url else 'Wikipedia'
        st.markdown(f"""
        <div class="evidence-box">
            <span class="signal-badge" style="{style}">{label}</span>
            <div style="margin-top:10px;">{result.evidence.summary}</div>
            <div class="evidence-url">Source: {source_link}</div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="evidence-box" style="color:#8a8a84; font-style:italic;">
            No evidence found for this claim.
        </div>""", unsafe_allow_html=True)

    if result.evidence.web_snippets:
        st.markdown('<div style="margin-top:14px; font-family:\'JetBrains Mono\',monospace; font-size:0.6rem; letter-spacing:0.14em; text-transform:uppercase; color:#8a8a84; border-top:1px solid #d4d0c8; padding-top:10px;">Web results</div>', unsafe_allow_html=True)
        for snippet in result.evidence.web_snippets[:3]:
            title = snippet.get('title', '')
            body = (snippet.get('body', '') or snippet.get('snippet', ''))[:200]
            href = snippet.get('href', '') or snippet.get('url', '')
            if not body:
                continue
            st.markdown(f"""
            <div class="evidence-box" style="margin-top:8px;">
                <div style="font-weight:500; font-size:0.88rem; margin-bottom:4px;">
                    {'<a href="' + href + '" target="_blank" style="color:#1a1a18;">' + title + '</a>' if href else title}
                </div>
                <div style="font-size:0.85rem; color:#4a4a46;">{body}…</div>
            </div>""", unsafe_allow_html=True)


EXAMPLES = [
    "The Great Wall of China is visible from space.",
    "Humans only use 10% of their brain.",
    "Lightning never strikes the same place twice.",
    "Goldfish have a memory of only 3 seconds.",
    "Vaccines cause autism.",
    "Water is composed of hydrogen and oxygen.",
    "Einstein failed mathematics in school.",
    "Bats are completely blind.",
]

# @st.cache_data(show_spinner=False)
def cached_check_claim(claim):
    from verdict import check_claim
    return check_claim(claim)


def main():
    st.markdown("""
    <div class="masthead">
        <h1>VeriFact</h1>
        <div class="masthead-sub">Independent AI-Powered Fact Checking · No External API Required</div>
    </div>
    """, unsafe_allow_html=True)

    if 'history' not in st.session_state:
        st.session_state.history = []
    if 'prefill' not in st.session_state:
        st.session_state.prefill = ''

    with st.sidebar:
        st.markdown('<div class="section-label">Examples</div>', unsafe_allow_html=True)
        for ex in EXAMPLES:
            if st.button(f'"{ex}"', key=ex, use_container_width=True):
                st.session_state.prefill = ex
                st.rerun()

        if st.session_state.history:
            st.markdown('<br>', unsafe_allow_html=True)
            st.markdown('<div class="section-label">Recent Checks</div>', unsafe_allow_html=True)
            for item in reversed(st.session_state.history[-8:]):
                color = {'TRUE': '#0a5c36', 'FALSE': '#c8102e',
                         'MIXED': '#7a4f00', 'UNVERIFIABLE': '#1a3a7c'}[item['verdict']]
                st.markdown(f"""
                <div class="history-item">
                    <div class="history-verdict" style="color:{color};">{item['verdict']}</div>
                    <div style="color:#4a4a46; font-style:italic; font-size:0.8rem;">{item['claim'][:70]}{'…' if len(item['claim'])>70 else ''}</div>
                </div>""", unsafe_allow_html=True)

    col_main, col_side = st.columns([2, 1])

    with col_main:
        st.markdown('<div class="section-label">Submit a claim for verification</div>', unsafe_allow_html=True)

        claim = st.text_area(
            label='claim',
            value=st.session_state.prefill,
            placeholder='Enter any factual claim or statement…',
            max_chars=500,
            height=90,
            label_visibility='collapsed',
        )

        if st.button('Verify Claim →'):
            if not claim.strip():
                st.warning('Please enter a claim to verify.')
            else:
                st.session_state.prefill = ''
                with st.spinner('Analysing claim and retrieving evidence…'):
                    result = cached_check_claim(claim.strip())

                st.session_state.history.append({
                    'claim': claim.strip(),
                    'verdict': result.verdict,
                })

                render_verdict_banner(result)
                render_metrics(result)
                st.markdown('<br>', unsafe_allow_html=True)
                render_evidence(result)

                st.markdown("### 🧠 Explanation")
                st.write(result.explanation)

                st.markdown("### 📊 Confidence Breakdown")

                st.write(f"Model Prediction: {'True' if result.model_prediction else 'False'}")
                st.write(f"Model Confidence: {int(result.model_confidence * 100)}%")

                if result.evidence_signal:
                    st.write(f"Evidence Signal: {result.evidence_signal.title()}")
                else:
                    st.write("Evidence Signal: None")

                st.write(f"Final Confidence: {int(result.final_confidence * 100)}%")

    with col_side:
        st.markdown('<div class="section-label">How it works</div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:0.88rem; color:#4a4a46; line-height:1.8;">
        <p><strong>1. ML Classification</strong><br>A TF-IDF + Logistic Regression model trained on 90+ labelled claims predicts true/false with a confidence score.</p>
        <p><strong>2. Evidence Retrieval</strong><br>The claim is searched on Wikipedia and DuckDuckGo. Relevant passages are extracted and scored for supporting or contradicting signals — including live web results for current events.</p>
        <p><strong>3. Verdict Fusion</strong><br>ML prediction and evidence signals are combined. Agreement boosts confidence; for current-events claims, live web evidence takes priority over the static ML model.</p>
        <p style="margin-top:16px; font-style:italic; color:#8a8a84;">All processing runs locally — no external AI API is used.</p>
        </div>
        """, unsafe_allow_html=True)


if __name__ == '__main__':
    main()
