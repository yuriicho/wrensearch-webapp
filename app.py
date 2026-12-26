"""
Wrensearch
Keep professors.csv in the same folder as this file.
Run:  pip install streamlit pandas scikit-learn
      streamlit run app.py
"""
import base64
import re
import time
from urllib.parse import parse_qsl, urlencode, urlsplit
from urllib.request import urlopen
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Wrensearch", layout="wide")

GREEN, GOLD = "#115740", "#B9975B"

FORM_LINK = "https://forms.gle/eRKzJu31kuAkc9Nf9"
SEARCH_FORM_LINK = "https://docs.google.com/forms/d/e/1FAIpQLSdp5gJvwgy8yFmwkIg33eW1p8_5X7mvnlrUHq5tcGOgAyJxmw/viewform?usp=pp_url&entry.1572500727=INTERESTS&entry.1033697044=SKILLS&entry.868625781=DEPARTMENT" 
CSV_PATH = Path(__file__).with_name("professors.csv")

# How much each CSV column counts toward a match
WEIGHTS = {"Research Areas": 2, "Research Keywords": 3, "Research Methods": 1, "Skills": 1}

# Words that say nothing about a student's topic
STOP_WORDS = list(ENGLISH_STOP_WORDS | {
    "interested", "interest", "interests", "like", "love", "want", "enjoy", "really",
    "research", "study", "studying", "learn", "learning", "work", "working", "things",
})

# Treat short forms and full names as the same thing. Add your own here.
SYNONYMS = {
    r"\bai\b": "ai artificial intelligence",
    r"\bartificial intelligence\b": "artificial intelligence ai",
    r"\bml\b": "machine learning",
    r"\bllms?\b": "llm large language models",
    r"\bnlp\b": "nlp natural language processing",
    r"\bcoding\b": "coding programming",
    r"\benvironmental\b": "environmental environment",
    r"\bpolitics\b": "politics political",
}

STRONG, POSSIBLE = 0.15, 0.05  # score cutoffs: tune these as you test


def normalize(text):
    text = text.lower().replace("machine learning", "machinelearning")
    for pattern, replacement in SYNONYMS.items():
        text = re.sub(pattern, replacement, text)
    # "learning" alone is a stop word, so keep "machine learning" as one token
    return text.replace("machine learning", "machinelearning")


def split_items(cell):
    return [item.strip() for item in re.split(r"[;,]", cell) if item.strip()]


# ---------------------------------------------------------------
# DATA AND MATCHING
# ---------------------------------------------------------------
@st.cache_data
def load_professors(path, modified):  # "modified" reloads the data when the CSV changes
    df = pd.read_csv(path, encoding="utf-8-sig").fillna("")
    df.columns = df.columns.str.strip()
    missing = {"Name", "Email", "Department", *WEIGHTS} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {', '.join(sorted(missing))}")
    df = df.apply(lambda col: col.astype(str).str.strip())
    if "Website" not in df.columns:  # the column is optional
        df["Website"] = ""
    df["Website"] = df["Website"].map(clean_url)
    return df


def clean_url(url):
    """Return a clickable link, or None if the cell doesn't hold a web address."""
    if " " in url or "." not in url:
        return ""  # blank, "N/A", "none yet", etc.
    return url if url.lower().startswith(("http://", "https://")) else f"https://{url}"


def build_index(df):
    docs = [
        normalize(" ; ".join(row[col] for col, w in WEIGHTS.items() for _ in range(w)))
        for _, row in df.iterrows()
    ]
    vec = TfidfVectorizer(stop_words=STOP_WORDS, ngram_range=(1, 2),
                          token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
    return vec, vec.fit_transform(docs)


def explain(row, query_words, analyzer):
    """The professor's own listed topics and skills that overlap the query."""
    found = {}
    for col in WEIGHTS:
        for item in split_items(row[col]):
            if query_words & set(analyzer(normalize(item))):
                found.setdefault(item.lower(), item)
    return list(found.values())[:6]


def match(query, df, vec, matrix, top_n):
    q = vec.transform([normalize(query)])
    sims = cosine_similarity(q, matrix).ravel()
    analyzer = vec.build_analyzer()
    words = set(analyzer(normalize(query)))
    results = []
    for i in sims.argsort()[::-1]:
        if sims[i] <= 0 or len(results) == top_n:
            break
        results.append((int(i), float(sims[i]), explain(df.iloc[i], words, analyzer)))
    return results


try:
    professors = load_professors(str(CSV_PATH), CSV_PATH.stat().st_mtime)
except (FileNotFoundError, ValueError) as e:
    st.error(f"Could not load {CSV_PATH.name}: {e}")
    st.stop()

vectorizer, prof_matrix = build_index(professors)

st.session_state.setdefault("searches", [])

def record_search(interests, skills, department):
    """Send one anonymous response to the searches Google Form."""
    if not SEARCH_FORM_LINK:
        return
    values = {"INTERESTS": interests, "SKILLS": skills, "DEPARTMENT": department}
    link = urlsplit(SEARCH_FORM_LINK)
    fields = {key: values[word] or "none"
              for key, word in parse_qsl(link.query) if word in values}
    if not fields:
        print("SEARCH_FORM_LINK has no INTERESTS, SKILLS or DEPARTMENT fields")
        return
    url = f"https://docs.google.com{link.path.replace('viewform', 'formResponse')}"
    try:
        urlopen(url, data=urlencode(fields).encode(), timeout=5)
    except Exception as error:  # never break a search because saving failed
        print(f"Could not record search: {error!r}")  # shows in Manage app logs


# ---------------------------------------------------------------
# INTERFACE
# ---------------------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600&family=Nunito:wght@400;600;700&display=swap');

.stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button {{
    font-family:'Nunito', sans-serif;}}
.stApp h1, .stApp h2, .stApp h3, .banner .name {{font-family:'Fraunces', Georgia, serif;}}
.block-container {{max-width:860px; padding-top:4rem;}}

.banner {{background:{GREEN}; border-radius:28px 28px 28px 6px;
          padding:2.2rem 2.4rem; margin-bottom:.8rem;}}
.banner .name {{color:#fff; font-size:3rem; line-height:1.1;}}
.banner .tagline {{color:#fff; font-size:1.15rem; margin-top:.4rem;
                  border-bottom:3px solid {GOLD}; display:inline-block; padding-bottom:.3rem;}}

[data-baseweb="textarea"], [data-baseweb="input"], [data-baseweb="select"] > div {{
    border-radius:18px !important;}}
[class*="st-key-card_"] {{border-radius:24px; padding:1.4rem 1.6rem; border-left:6px solid {GOLD};}}
[data-testid="stExpander"] details, [data-testid="stDataFrame"] {{border-radius:18px; overflow:hidden;}}

.stButton button, .stLinkButton a {{background:{GREEN}; color:#fff; border:2px solid {GREEN};
    border-radius:999px; padding:.45rem 1.5rem;}}
.stButton button:hover, .stLinkButton a:hover {{background:{GOLD}; color:#000; border-color:{GOLD};}}

[data-testid="stHeader"] {{background:transparent;}}

/* selected tab in gold instead of red */
button[role="tab"][aria-selected="true"], button[role="tab"][aria-selected="true"] p,
button[role="tab"]:hover p {{color:#8C6D2C !important;}}
[data-baseweb="tab-highlight"], [data-testid="stTabs"] [class*="SelectionIndicator"] {{
    background-color:{GOLD} !important;}}

/* gold headings inside tabs, and gold slider handle and number */
[role="tabpanel"] h3 {{color:#8C6D2C !important;}}
[data-testid="stSlider"] [role="slider"] {{background-color:#8C6D2C !important;}}
[data-testid="stSliderThumbValue"] {{color:#8C6D2C !important;}}
.st-key-dashboard h3 {{color:#000 !important;}}
</style>
<div class="banner">
  <div class="name">Wrensearch</div>
  <div class="tagline">The Research Discovery Platform for William &amp; Mary Students</div>
</div>
""", unsafe_allow_html=True)

# Campus photo background: any image whose name starts with "campus"
here = Path(__file__).parent
photos = [f for f in here.iterdir()
          if f.name.lower().startswith("campus") and f.suffix.lower() in (".jpg", ".jpeg", ".png")]
if photos:
    data = base64.b64encode(photos[0].read_bytes()).decode()
    mime = "png" if photos[0].suffix.lower() == ".png" else "jpeg"
    st.markdown(f"""
    <style>
    [data-testid="stApp"] {{
        background: linear-gradient(rgba(255,255,255,.35), rgba(255,255,255,.50)),
                    url("data:image/{mime};base64,{data}") center 65% / cover fixed !important;
    }}
    [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"] {{
        background: transparent !important;
    }}
    [data-testid="stMainBlockContainer"], .block-container {{
        background: rgba(255,255,255,.90);
        border-radius: 28px;
        padding-bottom: 3rem;
    }}
    @media (max-width: 640px) {{
        [data-testid="stMainBlockContainer"], .block-container {{
            background: rgba(255,255,255,.80);
            width: calc(100% - 28px);
            margin: 4.5rem auto 2rem;
            padding: 1.2rem 1rem 2rem;
        }}
        .banner {{ padding: 1.4rem 1.2rem; }}
        .banner .name {{ font-size: 2.2rem; }}
    }}
    </style>
    """, unsafe_allow_html=True)
else:
    st.warning("Background photo not found. Files next to app.py: "
               + ", ".join(sorted(f.name for f in here.iterdir())))

st.caption("Student prototype. Not an official William & Mary website.")
tab1, tab2 = st.tabs(["Find a professor", "University dashboard"])
departments = sorted(professors["Department"].unique())


def show_professor(row):
    st.subheader(f"{row['Name']} ({row['Department']})")
    st.write(f"**Research areas:** {row['Research Areas']}")
    st.write(f"**Contact:** {row['Email'] or 'No email listed, check the department directory'}")
    url = row["Website"]
    if isinstance(url, str) and url.startswith("http"):
        st.link_button("Visit webpage", url)


with tab1:
    if st.session_state.get("results") is None:  # search view
        interests = st.text_area("What are you interested in?",
                                 placeholder="ex. I like neuroscience and how the brain develops")
        skills = st.text_input("Skills (optional)", placeholder="ex. Python, microscopy, survey design")
        chosen = st.multiselect("Limit to departments (optional)", departments)
        top_n = st.slider("Number of matches", 1, 10, 3)

        if SEARCH_FORM_LINK:
            st.caption("Searches are saved without your name to improve Wrensearch. "
                       "Please don't type personal details.")
        if st.button("Find matches"):
            if not interests.strip():
                st.warning("Tell us about your interests first.")
            else:
                with st.spinner("Finding your professors..."):
                    time.sleep(1.2)  # matching is instant, so pause long enough to see this
                    pool = professors[professors["Department"].isin(chosen or departments)]
                    results = match(f"{interests} {skills}", pool, vectorizer,
                                    prof_matrix[pool.index.to_numpy()], top_n)
                best = results[0][1] if results else 0.0
                st.session_state.searches.append({
                    "query": interests,
                    "top_department": pool.iloc[results[0][0]]["Department"] if best >= POSSIBLE else None,
                    "score": best,
                })
                record_search(interests, skills,
                              st.session_state.searches[-1]["top_department"] or "No strong match")
                st.session_state.results = [(pool.iloc[i].to_dict(), score, why)
                                            for i, score, why in results]
                st.rerun()
    else:  # results view
        if st.button("New search"):
            st.session_state.results = None
            st.rerun()
        if not st.session_state.results:
            st.info("No overlap found. Try naming specific topics, methods or skills.")
        for n, (row, score, why) in enumerate(st.session_state.results):
            with st.container(border=True, key=f"card_{n}"):
                show_professor(row)
                label = "Strong" if score >= STRONG else "Possible" if score >= POSSIBLE else "Weak"
                st.write(f"**Match:** {label}")
                if why:
                    st.write("**Why:** " + ", ".join(why))
                with st.expander("Methods and skills"):
                    st.write(f"**Methods:** {row['Research Methods']}")
                    st.write(f"**Skills:** {row['Skills'] or 'Not listed'}")

    if FORM_LINK:
        st.divider()
        st.write("Help us improve Wrensearch. The form takes about a minute.")
        st.link_button("Give feedback", FORM_LINK)


with tab2, st.container(key="dashboard"):
    st.caption("Preview: shows searches from your current session only.")
    log = pd.DataFrame(st.session_state.searches)
    m1, m2, m3 = st.columns(3)
    m1.metric("Faculty listed", len(professors))
    m2.metric("Searches this session", len(log))
    m3.metric("Unmatched searches",
              0 if log.empty else int((log["score"] < POSSIBLE).sum()))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Faculty listed by department")
        st.bar_chart(professors["Department"].value_counts())
    with c2:
        st.subheader("Student demand by department")
        if log.empty or log["top_department"].dropna().empty:
            st.info("Run a few searches to populate this.")
        else:
            st.bar_chart(log["top_department"].value_counts())

    st.subheader("Unmatched demand")
    st.write("This will give administrators insight into which departments "
             "and resources may be lacking.")
    if not log.empty and (log["score"] < POSSIBLE).any():
        st.dataframe(log[log["score"] < POSSIBLE][["query", "score"]], hide_index=True)
