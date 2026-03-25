import os
import csv
import json
import functools
from flask import Flask, request, jsonify, render_template, session, redirect, url_for
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv(".env", override=True)
OPENAI_KEY = os.getenv("OPENAI_API_KEY")

DB_DIR       = "vector_db"
PROJECT_ROOT = "archives/projects"
METADATA_CSV = "data/metadata.csv"

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

app = Flask(__name__)
CORS(app)

app.secret_key = os.getenv("SECRET_KEY", "marcom-copilot-secret-2026-change-me")

# ── Users — passwords loaded from .env (never hardcoded) ──────────────────────
USERS = {
    "admin": {
        "password": os.getenv("PASS_ADMIN",          "changeme"),
        "name":     "Administrator",
        "role":     "Admin"
    },
    "marketing_lead": {
        "password": os.getenv("PASS_MARKETING_LEAD", "changeme"),
        "name":     "Marketing Lead",
        "role":     "Marketing Lead"
    },
    "analyst": {
        "password": os.getenv("PASS_ANALYST",        "changeme"),
        "name":     "Data Analyst",
        "role":     "Analyst"
    },
}
# Add to your .env:
#   PASS_ADMIN=marcom@123
#   PASS_MARKETING_LEAD=Market#123
#   PASS_ANALYST=Analyst@99

# ── Load metadata CSV ──────────────────────────────────────────────────────────

def normalise(name: str) -> str:
    return " ".join(name.lower().strip().split())


def load_metadata_lookup(csv_path: str):
    by_project  = {}
    by_client   = {}
    by_industry = {}
    all_rows    = []

    if not os.path.exists(csv_path):
        return by_project, by_client, by_industry, all_rows

    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pname = row.get("Project Name", "").strip()
            cname = row.get("Client",       "").strip()
            iname = row.get("Industry",     "").strip()
            entry = {
                "project_id":   row.get("Project ID",    ""),
                "project_name": pname,
                "client":       cname,
                "industry":     iname,
                "country":      row.get("Country",        ""),
                "study_type":   row.get("Study Type",     ""),
                "methodology":  row.get("Methodology",    ""),
                "doc_types":    row.get("Document Types", ""),
                "deliverables": row.get("Deliverables",   ""),
                "year":         row.get("Year",           ""),
                "keywords":     row.get("Keywords",       ""),
            }
            if pname:
                by_project[normalise(pname)] = entry
            if cname:
                by_client.setdefault(normalise(cname), []).append(entry)
            if iname:
                for part in iname.split("/"):
                    by_industry.setdefault(normalise(part.strip()), []).append(entry)
            all_rows.append(entry)

    return by_project, by_client, by_industry, all_rows


META_BY_PROJECT, META_BY_CLIENT, META_BY_INDUSTRY, ALL_META_ROWS = load_metadata_lookup(METADATA_CSV)

ROOT_META_CSV = "metadata.csv"
if os.path.exists(ROOT_META_CSV):
    root_by_project, root_by_client, _, root_rows = load_metadata_lookup(ROOT_META_CSV)
    for row in ALL_META_ROWS:
        if not row.get("client", "").strip():
            key      = normalise(row.get("project_name", ""))
            root_row = root_by_project.get(key)
            if root_row and root_row.get("client", "").strip():
                row["client"] = root_row["client"]
    META_BY_CLIENT = {}
    for row in ALL_META_ROWS:
        cname = row.get("client", "").strip()
        if cname:
            META_BY_CLIENT.setdefault(normalise(cname), []).append(row)
    for ckey, rows in root_by_client.items():
        if ckey not in META_BY_CLIENT:
            META_BY_CLIENT[ckey] = rows

print("Loading archive database...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db         = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
print("Database loaded.")


def login_required(f):
    @functools.wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("user"):
            return redirect(url_for("login_page"))
        return f(*args, **kwargs)
    return decorated


# ── Helpers ───────────────────────────────────────────────────────────────────

def list_projects() -> list:
    if not os.path.exists(PROJECT_ROOT):
        return []
    return sorted([
        p for p in os.listdir(PROJECT_ROOT)
        if os.path.isdir(os.path.join(PROJECT_ROOT, p))
    ])


def detect_project_in_query(query: str):
    q_lower  = query.lower()
    projects = list_projects()

    for project in projects:
        if project.lower() in q_lower:
            meta = META_BY_PROJECT.get(normalise(project))
            return project, meta

    for csv_key, meta in META_BY_PROJECT.items():
        if csv_key in q_lower:
            best_folder = None
            for folder in projects:
                if normalise(folder) == csv_key or csv_key in normalise(folder):
                    best_folder = folder
                    break
            return best_folder, meta

    for client_key, entries in META_BY_CLIENT.items():
        if client_key in q_lower:
            entry = entries[0]
            best_folder = None
            for folder in projects:
                if normalise(folder) in normalise(entry["project_name"]) or \
                   normalise(entry["project_name"]) in normalise(folder):
                    best_folder = folder
                    break
            return best_folder, entry

    import re as _re
    def _wm(w, text):
        return bool(_re.search(r'(?<![a-z])' + _re.escape(w) + r'(?![a-z])', text))

    best_folder, best_score = None, 0.0
    for project in projects:
        words      = [w for w in project.lower().split() if len(w) > 2]
        if not words:
            continue
        match_frac = sum(1 for w in words if _wm(w, q_lower)) / len(words)
        if match_frac >= 0.75 and match_frac > best_score:
            best_score  = match_frac
            best_folder = project
    if best_folder:
        meta = META_BY_PROJECT.get(normalise(best_folder))
        return best_folder, meta

    return None, None


def _word_match(word: str, text: str) -> bool:
    import re
    return bool(re.search(r'(?<![a-z])' + re.escape(word) + r'(?![a-z])', text))


def detect_industries_in_query(query: str) -> list:
    q_lower = query.lower()
    matched = []
    seen    = set()

    INDUSTRY_GROUPS = [
        {
            "triggers": ["healthcare", "health care", "medical", "clinical",
                         "pharma", "pharmaceutical", "drug", "medicine", "hospital",
                         "diagnostics", "wellness", "therapy", "therapeutic"],
            "filters":  ["healthcare", "pharma", "medical"],
        },
        {
            "triggers": ["insurance", "insurer", "insured", "underwriting",
                         "life insurance", "general insurance", "health insurance",
                         "motor insurance", "bima"],
            "filters":  ["insurance"],
        },
        {
            "triggers": ["banking", "bfsi", "financial services", "fintech",
                         "bank", "microfinance", "nbfc", "lending", "credit card",
                         "payments", "remittance", "gold finance"],
            "filters":  ["banking", "financial services", "bfsi", "fintech", "gold finance",
                         "remittance", "housing finance"],
        },
        {
            "triggers": ["fmcg", "consumer goods", "packaged goods", "packaged",
                         "personal care", "household", "food and beverage",
                         "food & beverage", "beverages", "confectionery", "dairy",
                         "nutrition", "hygiene", "baby care", "hair care", "skincare"],
            "filters":  ["fmcg"],
        },
        {
            "triggers": ["food", "snack", "beverage", "drink", "restaurant",
                         "cafe", "coffee", "tea", "chocolate", "candy",
                         "packaged food", "rte", "ready to eat"],
            "filters":  ["food", "beverage", "confectionery", "dairy"],
        },
        {
            "triggers": ["telecom", "telecommunication", "mobile network",
                         "internet service", "broadband", "wireless"],
            "filters":  ["telecom"],
        },
        {
            "triggers": ["ecommerce", "e-commerce", "online shopping", "online retail",
                         "quick commerce", "q-commerce", "marketplace", "online grocery"],
            "filters":  ["e-commerce", "ecommerce", "logistics / e-commerce"],
        },
        {
            "triggers": ["automotive", "automobile", "tyre", "tire", "car", "vehicle",
                         "two wheeler", "bike", "truck", "commercial vehicle"],
            "filters":  ["automotive", "automobile"],
        },
        {
            "triggers": ["real estate", "property", "housing", "realty",
                         "construction", "infrastructure", "co-living"],
            "filters":  ["real estate", "housing", "co-living"],
        },
        {
            "triggers": ["fashion", "apparel", "clothing", "garment", "lifestyle",
                         "sportswear", "jewellery", "jewelry", "accessories", "watches"],
            "filters":  ["fashion", "retail", "jewel", "watches", "lifestyle"],
        },
        {
            "triggers": ["media", "entertainment", "television", "broadcast",
                         "ott", "streaming", "film", "movies", "sports media",
                         "ipl", "cricket"],
            "filters":  ["media", "entertainment", "sports"],
        },
        {
            "triggers": ["advertising", "ad testing", "creative testing",
                         "marketing", "brand building", "campaign"],
            "filters":  ["advertising", "marketing"],
        },
        {
            "triggers": ["paint", "paints", "coating", "wood coating"],
            "filters":  ["paint"],
        },
        {
            "triggers": ["dairy", "milk", "cheese", "yogurt", "butter"],
            "filters":  ["dairy"],
        },
        {
            "triggers": ["logistics", "warehouse", "supply chain", "delivery",
                         "courier", "shipping", "freight"],
            "filters":  ["logistics", "delivery"],
        },
        {
            "triggers": ["technology", "tech", "software", "saas", "cloud",
                         "data", "ai", "artificial intelligence", "wearable"],
            "filters":  ["technology", "tech", "cloud", "data"],
        },
        {
            "triggers": ["edtech", "ed-tech", "education technology", "e-learning",
                         "elearning", "education", "school", "college", "university",
                         "learning", "training", "upskilling"],
            "filters":  ["edtech", "education", "ed-tech"],
        },
        {
            "triggers": ["aviation", "airline", "airport", "travel", "tourism",
                         "hospitality", "hotel", "leisure"],
            "filters":  ["aviation", "travel", "tourism", "hospitality"],
        },
        {
            "triggers": ["packaging", "dispenser", "container", "bottle", "pack design"],
            "filters":  ["packaging"],
        },
        {
            "triggers": ["sustainability", "eco", "biodegradable", "green",
                         "environment", "organic", "waste"],
            "filters":  ["sustainability"],
        },
        {
            "triggers": ["gaming", "sports", "esports", "fantasy sports"],
            "filters":  ["gaming", "sports"],
        },
        {
            "triggers": ["beauty", "salon", "grooming", "cosmetic", "skincare",
                         "makeup", "personal care"],
            "filters":  ["beauty", "personal care", "skincare", "cosmetic"],
        },
    ]

    for group in INDUSTRY_GROUPS:
        query_matched = any(_word_match(t, q_lower) for t in group["triggers"])
        if not query_matched:
            continue
        for row in ALL_META_ROWS:
            ind_norm = normalise(row.get("industry", ""))
            kw_norm  = normalise(row.get("keywords",  ""))
            combined = ind_norm + " " + kw_norm
            row_matched = any(f in combined for f in group["filters"])
            if row_matched:
                pid = row["project_id"]
                if pid not in seen:
                    seen.add(pid)
                    matched.append(row)

    return matched


def retrieve_docs(query: str, matched_project=None, broad=False) -> list:
    if matched_project:
        SCORE_THRESHOLD = 1.1
        k               = 8
        results = db.similarity_search_with_score(
            query, k=k, filter={"project": matched_project}
        )
        filtered = [(doc, score) for doc, score in results if score <= SCORE_THRESHOLD]
        if not filtered and results:
            filtered = sorted(results, key=lambda x: x[1])[:min(5, len(results))]
    else:
        SCORE_THRESHOLD = 1.4 if broad else 1.2
        k               = 15  if broad else 8
        results  = db.similarity_search_with_score(query, k=k)
        filtered = [(doc, score) for doc, score in results if score <= SCORE_THRESHOLD]
        if not filtered:
            filtered = sorted(results, key=lambda x: x[1])[:5]

    filtered = sorted(filtered, key=lambda x: x[1])
    return [doc for doc, _ in filtered[:k]]


def clean_context(docs: list) -> str:
    chunks = []
    for d in docs:
        m      = d.metadata
        parts  = [
            f"Project : {m.get('project', 'Unknown')}",
            f"Section : {m.get('section', '')}",
            f"File    : {m.get('file', '')}",
        ]
        for field in ("client", "industry", "country", "study_type",
                      "methodology", "deliverables", "year", "keywords"):
            val = m.get(field, "")
            if val:
                parts.append(f"{field.replace('_', ' ').title()}: {val}")
        header = "\n".join(parts)
        chunks.append(f"[CHUNK]\n{header}\n\n{d.page_content.strip()}\n[/CHUNK]")
    return "\n\n".join(chunks)


def extract_sources(docs: list, max_per_project: int = 2) -> list:
    sources        = []
    seen_files     = set()
    project_counts = {}

    for d in docs:
        m       = d.metadata
        project = m.get("project", "")
        section = m.get("section", "")
        file    = m.get("file",    "")

        proj_count = project_counts.get(project, 0)
        if proj_count >= max_per_project:
            continue

        src_id = f"{project}/{section}/{file}" if file else f"{project}/{section}"
        if src_id and src_id not in seen_files:
            seen_files.add(src_id)
            project_counts[project] = proj_count + 1
            if file:
                display = f"{project} › {section} › {file}" if section else f"{project} › {file}"
            else:
                display = project
            sources.append({
                "project":     project,
                "section":     section,
                "file":        file,
                "display":     display,
                "client":      m.get("client",      ""),
                "industry":    m.get("industry",    ""),
                "country":     m.get("country",     ""),
                "study_type":  m.get("study_type",  ""),
                "methodology": m.get("methodology", ""),
                "year":        m.get("year",        ""),
                "keywords":    m.get("keywords",    ""),
            })
    return sources


def build_metadata_context(meta: dict) -> str:
    if not meta:
        return ""
    lines = []
    for field in ("project_name", "client", "industry", "country",
                  "study_type", "methodology", "deliverables", "year", "keywords"):
        val = meta.get(field, "")
        if val:
            lines.append(f"  {field.replace('_', ' ').title()}: {val}")
    if not lines:
        return ""
    return "PROJECT METADATA (from archive catalogue):\n" + "\n".join(lines)


def format_project_rows(rows: list) -> str:
    lines = []
    for r in rows:
        lines.append(
            f"- **{r['project_name']}** | Client: {r['client']} | "
            f"Industry: {r['industry']} | Country: {r['country']} | "
            f"Type: {r['study_type']} | Year: {r['year']}"
        )
    return "\n".join(lines)


def get_llm():
    return ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=OPENAI_KEY)


# ══════════════════════════════════════════════════════════════════════════════
#  SEMANTIC QUERY UNDERSTANDING  (Router 0)
# ══════════════════════════════════════════════════════════════════════════════

_CATALOGUE_CACHE = ""

def _build_catalogue_snapshot() -> str:
    global _CATALOGUE_CACHE
    if _CATALOGUE_CACHE:
        return _CATALOGUE_CACHE

    industries = sorted({r.get("industry", "").strip()
                         for r in ALL_META_ROWS if r.get("industry")})
    clients    = sorted({r.get("client", "").strip()
                         for r in ALL_META_ROWS if r.get("client")})
    keywords   = sorted({kw.strip()
                         for r in ALL_META_ROWS
                         for kw in r.get("keywords", "").split(",")
                         if kw.strip()})

    _CATALOGUE_CACHE = (
        f"INDUSTRIES ({len(industries)}): " + ", ".join(industries[:80]) + "\n"
        f"CLIENTS ({len(clients)}): "        + ", ".join(clients[:80])   + "\n"
        f"KEYWORDS: "                        + ", ".join(keywords[:80])
    )
    return _CATALOGUE_CACHE


def semantic_understand_query(query: str) -> dict:
    if not OPENAI_KEY:
        return {}

    catalogue = _build_catalogue_snapshot()
    system = f"""You are a query parser for a market research project archive.
Given a user's question, extract a JSON object with these fields (all optional):
  intent          : one of "listing", "summary", "count", "rag"
  industry_keywords: list of ALL industry/sector strings the user is asking about.
                     IMPORTANT: If user mentions multiple sectors, include ALL of them.
                     Map business language to likely industries. Examples:
                     "quick commerce" → ["E-commerce","Food Tech / Delivery","Logistics"]
                     "travel and leisure" → ["Travel / Tourism","Aviation","Hospitality"]
                     "banking, insurance, and financial services" → ["Banking","Insurance","Financial Services","FinTech"]
                     "fintech startup" → ["FinTech","Banking","Insurance"]
                     "healthcare and pharma" → ["Healthcare","Pharma","Medical"]
                     Always err on the side of including MORE industry keywords, not fewer.
  client_keywords  : list of likely client/company name fragments
  country          : country name if mentioned
  year             : integer year if mentioned
  study_type       : study type if mentioned
  free_text        : the core topic/theme in 3-5 words

ARCHIVE CATALOGUE (use this to pick correct values):
{catalogue}

Return ONLY valid JSON. No markdown, no explanation.
Example: {{"intent":"summary","industry_keywords":["Banking","Insurance","FinTech"],"free_text":"banking insurance credentials"}}
"""
    try:
        from openai import OpenAI as _OAI
        _client = _OAI(api_key=OPENAI_KEY)
        r = _client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": query},
            ],
            temperature=0,
            max_tokens=300,
        )
        raw = r.choices[0].message.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)
    except Exception as e:
        print(f"[semantic_understand] LLM error: {e}")
        return {}


def semantic_filter_metadata(understood: dict) -> list:
    import re as _re

    industry_kws = [k.lower() for k in understood.get("industry_keywords", [])]
    client_kws   = [k.lower() for k in understood.get("client_keywords", [])]
    country      = (understood.get("country") or "").lower()
    year         = understood.get("year")
    study_type   = (understood.get("study_type") or "").lower()

    if not any([industry_kws, client_kws, country, year, study_type]):
        return []

    matched = []
    seen    = set()

    for row in ALL_META_ROWS:
        pid      = row.get("project_id", row.get("project_name", ""))
        if pid in seen:
            continue

        ind_str   = (row.get("industry",     "") or "").lower()
        kw_str    = (row.get("keywords",     "") or "").lower()
        cli_str   = (row.get("client",       "") or "").lower()
        proj_str  = (row.get("project_name", "") or "").lower()
        ctry_str  = (row.get("country",      "") or "").lower()
        stype_str = (row.get("study_type",   "") or "").lower()
        combined  = f"{ind_str} {kw_str} {proj_str}"

        score = 0

        for kw in industry_kws:
            words = [w for w in kw.split() if len(w) > 2]
            if words and all(w in combined for w in words):
                score += 2
            elif kw in combined:
                score += 2

        for kw in client_kws:
            if kw in cli_str or kw in proj_str:
                score += 3

        if country and country in ctry_str:
            score += 1
        if year and str(year) == str(row.get("year", "")):
            score += 1
        if study_type and study_type in stype_str:
            score += 1

        if score > 0:
            seen.add(pid)
            matched.append((score, row))

    matched.sort(key=lambda x: -x[0])
    return [row for _, row in matched]


def is_broad_semantic_query(query: str) -> bool:
    q = query.lower()
    broad_signals = [
        "proposal", "pitch", "working on", "preparing", "background",
        "overview of projects", "projects we have done", "studies we have done",
        "work we have done", "what have we done", "experience in",
        "expertise in", "portfolio", "credential", "relevant projects",
        "similar projects", "past work", "historical", "give me a",
        "can you give", "detailed overview", "summary of projects",
        "tell me about our", "what projects", "which projects did",
        "have we worked", "companies in", "sector", "space", "vertical",
    ]
    return any(s in q for s in broad_signals) or len(query.split()) >= 10


def _not_found_message(query: str) -> str:
    q = query.strip().rstrip("?.")
    for prefix in [
        "can you give me a detailed overview of", "can you give me detailed overview of",
        "can you give me an overview of", "can you give me overview of",
        "can you give me a summary of", "can you give me summary of",
        "can you give me", "give me a detailed overview of",
        "give me detailed overview of", "give me an overview of",
        "give me overview of", "give me a summary of",
        "give me summary of", "give me", "what is", "what are",
        "tell me about", "summarize the", "summarise the",
        "summarize", "summarise", "detailed overview of",
        "overview of", "summary of", "information about",
        "details about", "any information on", "anything about",
        "info on", "info about",
    ]:
        if q.lower().startswith(prefix):
            q = q[len(prefix):].strip()
            break
    import re as _re
    q = _re.sub(r'\b(project|projects|study|studies|data|information)\s*$', '', q, flags=_re.IGNORECASE).strip()
    q = _re.sub(r'^(the|a|an)\s+', '', q, flags=_re.IGNORECASE).strip()
    entity = q[:1].upper() + q[1:] if q else query
    return (
        f"I'm sorry, but there is no information available about **{entity}** "
        f"in the archive. We haven't worked on any projects related to {entity} yet. "
        f"If you have any other projects or need information on a different topic, "
        f"feel free to ask!"
    )


def clean_response(answer: str, sources: list, query: str = "") -> tuple:
    NO_SOURCE_PHRASES = [
        "don't have sufficient information", "do not have sufficient information",
        "couldn't find relevant", "could not find relevant",
        "no relevant information", "not enough information",
        "insufficient information", "no information available",
        "there is no information", "no data available",
        "haven't worked on", "have not worked on",
        "not in the archive", "not available in", "no project",
        "we_have_no_data", "i don't have that detail",
        "i do not have that detail", "don't have that detail",
        "i'm sorry, but there is no", "i am sorry, but there is no",
        "sorry, i couldn't find", "sorry, i could not find",
        "unfortunately, there is no", "unfortunately, i could not",
        "no information about", "cannot find any information",
        "can't find any information",
    ]
    answer_lower = answer.lower()
    if any(p in answer_lower for p in NO_SOURCE_PHRASES):
        if query:
            return _not_found_message(query), []
        return answer, []
    return answer, sources


def is_structured_extraction_query(query: str) -> bool:
    q = query.lower()
    triggers = [
        "sample size", "repetitive stud", "repeated stud", "multiple projects analyzed",
        "projects_summary", "overview_repeated_studies", "structured output",
        "return only structured output", "sector + year", "country + year", "sector + country",
        "information extraction and synthesis engine for research studies",
    ]
    return any(t in q for t in triggers)


def extract_year_from_query(query: str):
    import re
    m = re.search(r"\b(19|20)\d{2}\b", query)
    return m.group(0) if m else None


def extract_country_from_query(query: str):
    q = query.lower()
    countries = sorted({
        (row.get("country") or "").strip()
        for row in ALL_META_ROWS if (row.get("country") or "").strip()
    }, key=lambda x: -len(x))
    for c in countries:
        if c.lower() in q:
            return c
    return None


def filter_rows_by_query_constraints(query: str):
    year = extract_year_from_query(query)
    country = extract_country_from_query(query)
    industry_rows = detect_industries_in_query(query)
    industry_project_ids = {
        r.get("project_id") or r.get("project_name")
        for r in industry_rows
    }
    requires_industry = bool(industry_project_ids)

    filtered = []
    for row in ALL_META_ROWS:
        if year and str(row.get("year", "")).strip() != str(year):
            continue
        if country and country.lower() not in (row.get("country", "") or "").lower():
            continue
        if requires_industry:
            pid = row.get("project_id") or row.get("project_name")
            if pid not in industry_project_ids:
                continue
        filtered.append(row)

    return filtered, {"year": year, "country": country, "requires_industry": requires_industry}


def build_not_found_structured_payload() -> dict:
    return {
        "sample_size": ["Sample size: Not reported"],
        "repeated_studies": {
            "exists": "NO",
            "count": 0,
            "studies": []
        },
        "overview_repeated_studies": "No repeated studies found",
        "projects_summary": {
            "multiple_projects": "NO",
            "count": 0,
            "projects": []
        },
        "methodology": "Not available",
        "key_findings": "No studies found for given filters",
        "sources": []
    }


# ── Auth Routes ───────────────────────────────────────────────────────────────

@app.route("/login")
def login_page():
    if session.get("user"):
        return redirect(url_for("index"))
    return render_template("login.html")


@app.route("/api/login", methods=["POST"])
def api_login():
    data     = request.get_json(force=True)
    username = (data.get("username") or "").strip().lower()
    password = (data.get("password") or "").strip()

    if not username or not password:
        return jsonify({"success": False, "error": "Username and password are required."}), 400

    user = USERS.get(username)
    if not user or user["password"] != password:
        return jsonify({"success": False, "error": "Invalid username or password."}), 401

    session["user"] = {
        "username": username,
        "name":     user["name"],
        "role":     user["role"]
    }
    return jsonify({
        "success":  True,
        "name":     user["name"],
        "role":     user["role"],
        "redirect": url_for("index")
    })


@app.route("/api/logout", methods=["POST", "GET"])
def api_logout():
    session.clear()
    return redirect(url_for("login_page"))


@app.route("/api/me", methods=["GET"])
@login_required
def api_me():
    return jsonify(session["user"])


@app.route("/")
@login_required
def index():
    return render_template("index.html")


@app.route("/api/projects", methods=["GET"])
@login_required
def get_projects():
    projects = list_projects()
    enriched = []
    for p in projects:
        meta = META_BY_PROJECT.get(normalise(p), {})
        enriched.append({
            "folder":   p,
            "client":   meta.get("client",   ""),
            "industry": meta.get("industry", ""),
            "year":     meta.get("year",     ""),
            "keywords": meta.get("keywords", ""),
        })
    return jsonify({"projects": projects, "projects_meta": enriched})


@app.route("/api/chat", methods=["POST"])
@login_required
def chat():
    if not OPENAI_KEY:
        return jsonify({"error": "OPENAI_API_KEY missing in .env"}), 500

    data    = request.get_json()
    query   = data.get("query",   "").strip()
    history = data.get("history", [])

    if not query:
        return jsonify({"error": "Empty query"}), 400

    q = query.lower()

    # ══════════════════════════════════════════════════════════════════════
    # STRICT STRUCTURED EXTRACTION MODE
    # Returns a JSON-only response for research-study extraction queries.
    # ══════════════════════════════════════════════════════════════════════
    if is_structured_extraction_query(query):
        filtered_rows, filter_meta = filter_rows_by_query_constraints(query)
        if not filtered_rows and any([
            filter_meta.get("year"),
            filter_meta.get("country"),
            filter_meta.get("requires_industry"),
        ]):
            payload = build_not_found_structured_payload()
            return jsonify({"answer": json.dumps(payload, ensure_ascii=False, indent=2), "sources": []})

        allowed_projects = sorted({
            (r.get("project_name") or "").strip()
            for r in filtered_rows if (r.get("project_name") or "").strip()
        })
        if not allowed_projects:
            payload = build_not_found_structured_payload()
            return jsonify({"answer": json.dumps(payload, ensure_ascii=False, indent=2), "sources": []})

        docs = retrieve_docs(query, broad=True)
        if allowed_projects:
            allowed_set = {p.lower() for p in allowed_projects}
            docs = [d for d in docs if (d.metadata.get("project", "") or "").strip().lower() in allowed_set]
        context = clean_context(docs[:20]) if docs else ""
        sources = extract_sources(docs[:20], max_per_project=2)

        study_lines = []
        for r in filtered_rows[:200]:
            study_lines.append(
                f"- {r.get('project_name','')} | Client: {r.get('client','')} | Industry: {r.get('industry','')} | "
                f"Country: {r.get('country','')} | Methodology: {r.get('methodology','')} | Year: {r.get('year','')}"
            )

        system_prompt = """You are an information extraction and synthesis engine for research studies.
Follow these rules exactly:
1) Extract ONLY explicit sample sizes. If unavailable -> "Sample size: Not reported". Never infer.
2) Detect repetitive studies by same title OR authors+year OR same dataset/source.
3) If repeated studies exist, summarize differences (methodology/geography/year updates). Else "No repeated studies found".
4) Project coverage must be exactly YES/NO with count and project list.
5) Filters are strict (sector+year, country+year, sector+country). If no match -> "No studies found for given filters".
6) Output must be valid JSON with this schema:
{
  "sample_size": [...],
  "repeated_studies": {"exists":"YES/NO","count":0,"studies":[...]},
  "overview_repeated_studies":"...",
  "projects_summary":{"multiple_projects":"YES/NO","count":0,"projects":[...]},
  "methodology":"...",
  "key_findings":"...",
  "sources":[...]
}
7) Missing fields => "Not available". Keep concise. No markdown. JSON only."""

        user_prompt = (
            f"USER QUERY:\n{query}\n\n"
            f"FILTERED PROJECT ROWS (authoritative):\n" + "\n".join(study_lines) + "\n\n"
            f"RETRIEVED CONTEXT CHUNKS:\n{context}\n\n"
            "Use FILTERED PROJECT ROWS as the source of truth for project coverage and filters. "
            "Use retrieved chunks only for sample-size/methodology/findings if explicitly present. "
            "If nothing explicit is found, say Not available."
        )

        try:
            from openai import OpenAI as _OAI_struct
            client = _OAI_struct(api_key=OPENAI_KEY)
            r = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                max_tokens=900,
            )
            raw = (r.choices[0].message.content or "").strip()
            raw = raw.replace("```json", "").replace("```", "").strip()
            payload = json.loads(raw)
        except Exception:
            payload = build_not_found_structured_payload()

        if not isinstance(payload, dict):
            payload = build_not_found_structured_payload()

        payload.setdefault("sample_size", ["Sample size: Not reported"])
        payload.setdefault("repeated_studies", {"exists": "NO", "count": 0, "studies": []})
        payload.setdefault("overview_repeated_studies", "No repeated studies found")
        payload.setdefault("projects_summary", {
            "multiple_projects": "YES" if len(allowed_projects) > 1 else "NO",
            "count": len(allowed_projects),
            "projects": allowed_projects,
        })
        payload.setdefault("methodology", "Not available")
        payload.setdefault("key_findings", "Not available")
        payload["sources"] = list(dict.fromkeys([s.get("display", "") for s in sources if s.get("display")]))[:12]

        return jsonify({"answer": json.dumps(payload, ensure_ascii=False, indent=2), "sources": sources})

    # ── last_ai: ONLY the immediately preceding assistant message ─────────
    # Using reversed(history) would scan too far back and pick up project
    # names from 5 turns ago. We only want the LAST assistant message.
    last_ai = ""
    if history:
        last_msg = history[-1]
        if last_msg["role"] == "assistant":
            last_ai = last_msg["content"]
        elif len(history) >= 2 and history[-2]["role"] == "assistant":
            last_ai = history[-2]["content"]

    # ══════════════════════════════════════════════════════════════════════
    # HARD INTERCEPT — "Unique or total?" clarification queries
    # e.g. "275 clients are unique or total?", "all these clients are unique?"
    # These match none of the routers and fall to RAG, which attaches
    # irrelevant sources. Answer directly from metadata — no vector search.
    # ══════════════════════════════════════════════════════════════════════
    _CLARIFY_UNIQUE_TRIGGERS = [
        "unique or total", "total or unique", "are unique", "is unique",
        "are they unique", "is it unique", "are these unique", "are all unique",
        "all these clients are", "all clients are", "these are unique",
        "is 275 unique", "is that unique", "are unique or", "unique?",
    ]
    if any(t in q for t in _CLARIFY_UNIQUE_TRIGGERS):
        unique_clients = {
            row.get("client", "").strip()
            for row in ALL_META_ROWS
            if row.get("client", "").strip()
        }
        return jsonify({
            "answer": (
                f"Yes — the **{len(unique_clients)} clients** are unique. "
                f"Duplicates are already removed; each client name appears only once in this list."
            ),
            "sources": []
        })

    # ══════════════════════════════════════════════════════════════════════
    # HARD INTERCEPT — Sample size (runs before EVERYTHING else)
    # "what is the sample size?" contains "what is" which triggers
    # is_followup=True, which sends it to Router 7, which does broad RAG
    # and returns MPL. By intercepting here we bypass that entirely.
    # ══════════════════════════════════════════════════════════════════════
    _SAMPLE_TRIGGERS = [
        "sample size", "respondents", "n=", "number of respondent",
        "total sample", "sample of ", "how many respondent",
        "how many participant", "how many people were",
    ]
    if any(t in q for t in _SAMPLE_TRIGGERS):
        import re as _re_sp

        # Step 1: find which project the user is asking about
        _sp, _ = detect_project_in_query(query)
        if not _sp and last_ai:
            _all_p = list_projects()
            _cands = [p for p in _all_p if p.lower() in last_ai.lower()]
            _cands = list(dict.fromkeys(_cands))
            if len(_cands) == 1:
                _sp = _cands[0]
            elif len(_cands) > 1:
                _sp = max(_cands, key=lambda p: last_ai.lower().rfind(p.lower()))

        if not _sp:
            # No project context — archive-wide aggregate, can't answer
            return jsonify({
                "answer": (
                    f"**Sample size** is not stored as a metadata column, so I can't compute "
                    f"the lowest/highest across all **{len(ALL_META_ROWS)} projects**.\n\n"
                    f"**To fix this:** add a **Sample Size** column to `data/metadata.csv` and re-run `ingest.py`.\n\n"
                    f"**Right now**, ask about a specific project — e.g. "
                    f"*\"What was the sample size for the Flipkart BBD study?\"*"
                ),
                "sources": []
            })

        # Step 2: fetch all chunks for this project using sample-focused query
        _results = db.similarity_search_with_score(
            "sample size respondents total n=",
            k=30,
            filter={"project": _sp}
        )
        _all_chunks = [doc for doc, _ in _results]

        # Step 3: regex scan every chunk for numeric sample size patterns
        _PATS = [
            r'[Nn]\s*=\s*(\d[\d,]*)',
            r'sample\s+(?:size|of)\s*[=:]?\s*(\d[\d,]*)',
            r'(\d[\d,]*)\s+respondents?',
            r'(\d[\d,]*)\s+participants?',
            r'total\s+(?:sample|respondents?)\s*[=:]?\s*(\d[\d,]*)',
            r'base\s*[=:]\s*(\d[\d,]*)',
        ]
        _found, _relevant = [], []
        for _doc in _all_chunks:
            for _pat in _PATS:
                for _m in _re_sp.findall(_pat, _doc.page_content, _re_sp.IGNORECASE):
                    _v = _m.replace(",", "")
                    if _v.isdigit() and 5 <= int(_v) <= 500000:
                        _found.append(int(_v))
                        if _doc not in _relevant:
                            _relevant.append(_doc)

        _ctx_docs = _relevant if _relevant else _all_chunks[:8]
        _context  = clean_context(_ctx_docs) if _ctx_docs else ""
        _sources  = extract_sources(_ctx_docs)
        _meta_ctx = build_metadata_context(META_BY_PROJECT.get(normalise(_sp), {}))
        _hint     = ""
        if _found:
            _u    = sorted(set(_found))
            _hint = f"\n\nREGEX EXTRACTED from documents: {', '.join(str(s) for s in _u)} respondents"

        # Step 4: GPT-4o answers from chunks only, never from training memory
        from openai import OpenAI as _OAI_sp
        _r = _OAI_sp(api_key=OPENAI_KEY).chat.completions.create(
            model="gpt-4o",
            messages=[{
                "role": "system",
                "content": (
                    f"ALLOWED PROJECT: {_sp}\n"
                    f"Answer ONLY about {_sp} using ONLY the data below. "
                    f"NEVER mention any other project name.\n"
                    f"If the REGEX EXTRACTED line shows numbers, use those as your primary answer.\n"
                    f"If multiple sizes exist (phases/regions), list all.\n"
                    f"If not found anywhere, say: "
                    f"'The sample size for {_sp} is not documented in the archive files.'\n\n"
                    f"{_meta_ctx}{_hint}\n\nDOCUMENT CHUNKS:\n{_context}"
                )
            }, {"role": "user", "content": query}],
            temperature=0, max_tokens=400,
        )
        _ans = _r.choices[0].message.content.strip()

        # Step 5: hallucination guard — reject if another project name appears
        _pnames   = [p.lower() for p in list_projects()]
        _safe_w   = {"in","on","at","a","is","it","be","or","and","the","of","to","by","for","an","up","us"}
        _leaked   = [
            p for p in _pnames
            if p != _sp.lower() and len(p) >= 3 and p not in _safe_w
            and _re_sp.search(r'\b' + _re_sp.escape(p) + r'\b', _ans.lower())
        ]
        if _leaked:
            if _found:
                _u = sorted(set(_found))
                return jsonify({
                    "answer": f"Based on the archive documents, the sample size for **{_sp}** is: **{', '.join(str(s) for s in _u)} respondents**.",
                    "sources": _sources
                })
            return jsonify({
                "answer": f"The sample size for **{_sp}** is not explicitly documented in the archive files.",
                "sources": []
            })

        _a, _s = clean_response(_ans, _sources, query)
        return jsonify({"answer": _a, "sources": _s})

    # ══════════════════════════════════════════════════════════════════════
    # HARD INTERCEPT — Unique client count / deduplicate client queries
    # Queries like "unique number of clients", "remove duplicates from client
    # list", "how many unique clients" contain follow-up keywords ("can you",
    # "tell me") that cause them to be swallowed by Router 7, which then does
    # broad RAG and produces a nonsensical _not_found_message response.
    # By intercepting here we bypass is_followup entirely.
    # ══════════════════════════════════════════════════════════════════════
    # ══════════════════════════════════════════════════════════════════════
    # HARD INTERCEPT — Repeated / multi-project client queries
    # "how many clients are repeated", "which clients have more than one project"
    # These contain "how many" which fires Router 3 and falls through to the
    # generic archive overview. Intercept here before any router runs.
    # ══════════════════════════════════════════════════════════════════════
    _REPEATED_CLIENT_TRIGGERS = [
        "repeated client", "repeat client", "clients repeated",
        "clients appear more than", "clients with more than one",
        "clients with multiple", "multiple project", "more than one project",
        "clients more than once", "client more than once",
        "how many times", "appear more than once",
        "clients who appear", "clients that appear",
        "worked with more than once", "worked more than once",
    ]
    if any(t in q for t in _REPEATED_CLIENT_TRIGGERS):
        client_counts = {}
        for row in ALL_META_ROWS:
            c = row.get("client", "").strip()
            if c:
                client_counts[c] = client_counts.get(c, 0) + 1
        repeated = {c: n for c, n in client_counts.items() if n > 1}
        if repeated:
            repeated_sorted = sorted(repeated.items(), key=lambda x: -x[1])
            lines = "\n".join(f"- **{c}** ({n} projects)" for c, n in repeated_sorted)
            return jsonify({
                "answer": (
                    f"**{len(repeated)} clients** have worked with us on more than one project:\n\n"
                    f"{lines}"
                ),
                "sources": []
            })
        return jsonify({
            "answer": "No repeated clients found — every client appears only once in the archive.",
            "sources": []
        })

    # Count-only signals — user just wants the number, not the full list
    _COUNT_ONLY_SIGNALS = [
        "how many", "what is the count", "what's the count", "total number",
        "count of", "number of", "how much", "what number", "what count",
        "is it unique", "is 275", "is that unique", "unique or total",
        "total or unique", "unique no", "unique number",
    ]

    _UNIQUE_CLIENT_TRIGGERS = [
        "unique client", "unique number of client", "unique no of client",
        "remove duplicate", "without duplicate", "deduplicate",
        "distinct client", "distinct number of client",
        "how many unique", "non-duplicate", "non duplicate",
        "only unique", "count unique",
    ]
    if any(t in q for t in _UNIQUE_CLIENT_TRIGGERS):
        unique_clients = {}
        for row in ALL_META_ROWS:
            c = row.get("client", "").strip()
            i = row.get("industry", "").strip()
            if c and c not in unique_clients:
                unique_clients[c] = i
        if unique_clients:
            wants_count_only = any(s in q for s in _COUNT_ONLY_SIGNALS)
            if wants_count_only:
                return jsonify({
                    "answer": (
                        f"Yes, **{len(unique_clients)}** is the unique count — "
                        f"duplicates have already been removed. "
                        f"Ask me to *list all clients* if you'd like to see the full list."
                    ),
                    "sources": []
                })
            lines = "\n".join(
                f"- **{c}** ({ind})" if ind else f"- **{c}**"
                for c, ind in sorted(unique_clients.items())
            )
            return jsonify({
                "answer": (
                    f"After removing duplicates, we have worked with "
                    f"**{len(unique_clients)} unique clients** across the archive:\n\n{lines}"
                ),
                "sources": []
            })
        return jsonify({
            "answer": "No client data found in the metadata CSV.",
            "sources": []
        })

    is_followup = (
        len(query.split()) <= 25 and
        not detect_project_in_query(query)[0] and
        len(history) >= 2 and
        any(w in q for w in [
            "more", "details", "elaborate", "expand", "also", "additionally",
            "tell me", "what about", "how about", "give me", "can you",
            "this project", "that project", "same project",
            "key findings", "summarize", "summary", "brief", "short",
            "overview of these", "overview of those", "overview of all",
            "overview of the above", "overview of each",
            "these projects", "these studies", "all of these",
            "each of these", "for each", "all these", "those projects",
            "those studies", "all those",
            "write", "draft", "create", "generate", "blog", "post",
            "linkedin", "article", "email", "caption", "proposal",
            "pitch deck", "credentials", "capability", "meta title",
            "meta description", "focus keyword", "hashtag",
            "what was", "what is", "what are", "what were",
            "how many", "how was", "how did", "how does",
            "who was", "who is", "when was", "when did",
            "where was", "where did", "why was", "why did",
            "which methodology", "which country", "which year",
            "sample size", "methodology", "objective", "finding",
            "about this", "on this", "for this", "based on this",
            "from this", "using this", "with this",
        ])
    )

    def build_history_context(hist, max_turns=4):
        recent = [m for m in hist[-(max_turns * 2):]]
        if not recent:
            return ""
        lines = []
        for m in recent:
            role = "User" if m["role"] == "user" else "Assistant"
            lines.append(f"{role}: {m['content'][:400]}")
        return "CONVERSATION HISTORY (for context):\n" + "\n".join(lines)

    import re as _re2
    _year_in_query = _re2.search(r'\b(20\d{2}|19\d{2})\b', q)

    # ── ROUTER 1: Greeting ────────────────────────────────────────────────
    greetings = ["hi", "hello", "hey", "good morning", "good evening"]
    if q in greetings:
        user_name = session.get("user", {}).get("name", "there")
        reply = (
            f"Hello, {user_name}! 👋 I'm your **Project Archive Assistant**.\n\n"
            "You can ask me things like:\n"
            "- **List all projects**\n"
            "- **Summarize the Airtel study**\n"
            "- **Which projects are in the healthcare industry?**\n"
            "- **How many studies have we done?**\n"
            "- **What clients have we worked with?**\n"
            "- **Compare Bhima Jewellers and Bhima Chennai studies**"
        )
        return jsonify({"answer": reply, "sources": []})

    # ── ROUTER 1.5: Most recent / latest project queries ──────────────────
    # Runs BEFORE Router 0 — long recency queries would trigger is_broad_semantic_query
    RECENCY_TRIGGERS = [
        "most recent", "latest", "newest", "last project",
        "recent project", "recent study", "recent work",
        "which one is the recent", "what is the recent",
        "recently done", "recently completed", "done recently",
        "new project", "new study", "latest project",
        "latest study", "recent in", "latest in",
        "what alll are the recent", "what all are the recent",
    ]
    if any(t in q for t in RECENCY_TRIGGERS):
        def _safe_year(r):
            try: return int(str(r.get("year", "0")).strip())
            except: return 0

        candidate_rows = [r for r in ALL_META_ROWS if _safe_year(r) > 0]
        industry_filter_rows = detect_industries_in_query(query)
        if industry_filter_rows:
            filter_ids = {r.get("project_id", "") for r in industry_filter_rows}
            candidate_rows = [r for r in candidate_rows
                              if r.get("project_id", "") in filter_ids]

        if not candidate_rows:
            return jsonify({
                "answer": "I couldn't find any projects with a known year in the archive.",
                "sources": []
            })

        candidate_rows.sort(key=_safe_year, reverse=True)
        max_year = _safe_year(candidate_rows[0])
        top_rows = [r for r in candidate_rows if _safe_year(r) == max_year]
        rows_text   = format_project_rows(top_rows)
        sector_note = ""
        if industry_filter_rows:
            ind = industry_filter_rows[0].get("industry", "")
            sector_note = f" in the **{ind}** sector" if ind else ""

        return jsonify({
            "answer": (
                f"The most recent project(s){sector_note} are from **{max_year}**:\n\n"
                f"{rows_text}\n\nAsk me to *summarize* any of these for more details."
            ),
            "sources": []
        })

    # ── ROUTER 0: Semantic understanding ─────────────────────────────────
    if is_broad_semantic_query(query):
        understood = semantic_understand_query(query)
        sem_rows   = semantic_filter_metadata(understood) if understood else []

        if sem_rows:
            intent = understood.get("intent", "summary")

            if intent == "count":
                rows_text = format_project_rows(sem_rows)
                return jsonify({
                    "answer": (
                        f"Found **{len(sem_rows)} project(s)** matching your query:\n\n"
                        f"{rows_text}\n\nAsk me to *summarize* any of these for more details."
                    ),
                    "sources": []
                })

            if intent == "listing":
                rows_text = format_project_rows(sem_rows)
                return jsonify({
                    "answer": (
                        f"Here are **{len(sem_rows)} project(s)** matching your query:\n\n"
                        f"{rows_text}\n\nAsk me to *summarize* any of these for more details."
                    ),
                    "sources": []
                })

            # Summary / RAG / General
            catalogue_lines = []
            for row in sem_rows:
                parts = [f"**{row.get('project_name','')}**"]
                if row.get('client'):       parts.append(f"Client: {row['client']}")
                if row.get('industry'):     parts.append(f"Industry: {row['industry']}")
                if row.get('country'):      parts.append(f"Country: {row['country']}")
                if row.get('study_type'):   parts.append(f"Type: {row['study_type']}")
                if row.get('methodology'):  parts.append(f"Method: {row['methodology']}")
                if row.get('year'):         parts.append(f"Year: {row['year']}")
                if row.get('deliverables'): parts.append(f"Deliverables: {row['deliverables']}")
                if row.get('keywords'):     parts.append(f"Keywords: {row['keywords']}")
                catalogue_lines.append(" | ".join(parts))
            full_catalogue = "\n".join(catalogue_lines)

            top_folders = [r.get("project_name", "") for r in sem_rows[:12]]
            all_docs = []
            for folder in top_folders:
                docs = retrieve_docs(query, folder)
                all_docs.extend(docs)
            seen_src = set()
            unique_docs = []
            for d in all_docs:
                sid = d.metadata.get("source_id", "")
                if sid not in seen_src:
                    seen_src.add(sid)
                    unique_docs.append(d)
            context = clean_context(unique_docs) if unique_docs else "(No document chunks available)"
            sources = extract_sources(unique_docs)

            from openai import OpenAI as _OAI
            _oai = _OAI(api_key=OPENAI_KEY)

            system_prompt = f"""You are a senior project archive analyst for Markelytics, a market research company.
Your job is to give rich, comprehensive, NARRATIVE answers — NOT bullet-point summaries.

STRICT GROUNDING RULES (violating these is the worst possible mistake):
- Use ONLY information explicitly present in the FULL PROJECT CATALOGUE and DOCUMENT CHUNKS below.
- Do NOT use your training knowledge to add facts, findings, or details not present in the provided data.
- If specific details are missing for a project, state what IS available — do not invent.
- Metadata is for listing/identification. DOCUMENT CHUNKS are for detailed claims and findings.

WHAT "COMPREHENSIVE" MEANS:
- Cover ALL {len(sem_rows)} matched projects from the FULL CATALOGUE below.
- Write in flowing paragraphs grouped by theme, industry sub-sector, or client type.
- For each group: client names, what was studied, methodology, key findings/objectives, year.
- Use specific numbers and facts ONLY from the document chunks.
- For proposal context: frame as "our experience" and "our capability".
- Total response: 4-8 paragraphs depending on project count.

FULL PROJECT CATALOGUE ({len(sem_rows)} projects):
{full_catalogue}

DOCUMENT CHUNKS (use for factual details only):
{context}
"""
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": query},
            ]
            r = _oai.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                temperature=0.2,
                max_tokens=3000,
            )
            answer = r.choices[0].message.content
            ans, src = clean_response(answer, sources, query)
            return jsonify({"answer": ans, "sources": src})

    # ── ROUTER 2: List all projects ───────────────────────────────────────
    LIST_TRIGGERS = ["list all project", "show all project", "all project",
                     "list the project", "list project", "show project",
                     "show me all project", "show me the project",
                     "what are all", "what are the project"]
    if any(k in q for k in LIST_TRIGGERS) and not _year_in_query:
        projects = list_projects()
        if not projects:
            return jsonify({"answer": "No projects found in the archive.", "sources": []})
        project_list = "\n".join(f"- **{p}**" for p in projects)
        return jsonify({
            "answer": f"Here are **{len(projects)} projects** in your archive:\n\n{project_list}",
            "sources": []
        })

    # ── ROUTER 3: Count queries ───────────────────────────────────────────
    COUNT_TRIGGERS = ["how many", "total number", "count of", "number of studies",
                      "number of projects", "how much study", "how much project"]
    if any(t in q for t in COUNT_TRIGGERS):
        if _year_in_query:
            year_val  = int(_year_in_query.group(1))
            year_rows = [r for r in ALL_META_ROWS
                         if str(r.get("year", "")).strip() == str(year_val)]
            if year_rows:
                rows_text = format_project_rows(year_rows)
                return jsonify({
                    "answer": (
                        f"We did **{len(year_rows)} project(s)** in **{year_val}**:\n\n"
                        f"{rows_text}\n\nAsk me to *summarize* any of these for more details."
                    ),
                    "sources": []
                })
            else:
                return jsonify({
                    "answer": f"No projects found for the year **{year_val}** in the archive.",
                    "sources": []
                })

        client_match = None
        for ckey, rows in META_BY_CLIENT.items():
            if ckey in q:
                client_match = (ckey, rows)
                break
        if client_match:
            ckey, rows = client_match
            client_name = rows[0].get("client", ckey.title())
            proj_lines  = "\n".join(
                f"- **{r['project_name']}** ({r.get('year','Unknown')})"
                for r in rows
            )
            return jsonify({
                "answer": (
                    f"We have done **{len(rows)} project(s)** for **{client_name}**:\n\n"
                    f"{proj_lines}"
                ),
                "sources": []
            })

        all_folders     = list_projects()
        partial_matches = [
            p for p in all_folders
            if p.lower() in q or q.split("for")[-1].strip() in p.lower()
        ]
        if not partial_matches:
            words = q.split()
            for length in range(len(words), 2, -1):
                for start in range(len(words) - length + 1):
                    phrase = " ".join(words[start:start + length])
                    hits   = [p for p in all_folders if phrase in p.lower()]
                    if hits:
                        partial_matches = hits
                        break
                if partial_matches:
                    break

        if partial_matches:
            if len(partial_matches) == 1:
                folder = partial_matches[0]
                meta   = META_BY_PROJECT.get(normalise(folder), {})
                client = meta.get("client", "").strip()
                year   = meta.get("year",   "Unknown")
                client_display = f"Client: {client}" if client else "Client: Not specified in metadata"
                return jsonify({
                    "answer": (
                        f"**{folder}** exists as **1 project** in the archive.\n\n"
                        f"- **{folder}** | {client_display} | Year: {year}"
                    ),
                    "sources": []
                })
            else:
                lines = []
                for folder in partial_matches:
                    meta   = META_BY_PROJECT.get(normalise(folder), {})
                    client = meta.get("client", "").strip()
                    year   = meta.get("year",   "Unknown")
                    client_display = client if client else "Not specified"
                    lines.append(f"- **{folder}** | Client: {client_display} | Year: {year}")
                return jsonify({
                    "answer": (
                        f"We found **{len(partial_matches)} project(s)** matching that name:\n\n"
                        + "\n".join(lines)
                    ),
                    "sources": []
                })

        folder_count    = len(list_projects())
        display_count   = folder_count if folder_count > 0 else len(ALL_META_ROWS)
        industry_counts = {}
        for row in ALL_META_ROWS:
            for part in row.get("industry", "").split("/"):
                key = part.strip()
                if key:
                    industry_counts[key] = industry_counts.get(key, 0) + 1
        top_industries = sorted(industry_counts.items(), key=lambda x: -x[1])[:8]
        industry_lines = "\n".join(f"  - {ind}: **{cnt}**" for ind, cnt in top_industries)
        country_counts = {}
        for row in ALL_META_ROWS:
            c = row.get("country", "").strip()
            if c:
                country_counts[c] = country_counts.get(c, 0) + 1
        top_countries = sorted(country_counts.items(), key=lambda x: -x[1])[:5]
        country_lines = "\n".join(f"  - {c}: **{n}**" for c, n in top_countries)
        answer = (
            f"## Archive Overview\n\n"
            f"We have a total of **{display_count} projects** in the archive.\n\n"
            f"**By Industry:**\n{industry_lines}\n\n"
            f"**By Country:**\n{country_lines}\n\n"
            f"Ask me to *list all projects* or filter by industry, client, or country for more detail."
        )
        return jsonify({"answer": answer, "sources": []})

    # ── ROUTER 3.5: Year filter ───────────────────────────────────────────
    YEAR_TRIGGERS = ["from 20", "from 19", "in 20", "in 19",
                     "projects from", "studies from", "done in 20", "done in 19",
                     "year 20", "year 19", "projects in 20", "projects in 19"]
    if _year_in_query and any(t in q for t in YEAR_TRIGGERS):
        year_val  = int(_year_in_query.group(1))
        year_rows = [r for r in ALL_META_ROWS
                     if str(r.get("year", "")).strip() == str(year_val)]
        if year_rows:
            rows_text = format_project_rows(year_rows)
            return jsonify({
                "answer": (
                    f"We found **{len(year_rows)} project(s)** conducted in **{year_val}**:\n\n"
                    f"{rows_text}\n\nAsk me to *summarize* any of these for more details."
                ),
                "sources": []
            })
        else:
            return jsonify({
                "answer": f"No projects found for the year **{year_val}** in the archive.",
                "sources": []
            })

    # ── ROUTER 4: Client list ─────────────────────────────────────────────
    CLIENT_TRIGGERS = ["what client", "which client", "clients we", "clients have",
                       "all client", "list client", "who have we worked",
                       "client list", "our clients", "list of client",
                       "clients worked", "clients you have"]
    if any(t in q for t in CLIENT_TRIGGERS):
        unique_clients = {}
        for row in ALL_META_ROWS:
            c = row.get("client", "").strip()
            i = row.get("industry", "").strip()
            if c and c not in unique_clients:
                unique_clients[c] = i
        if unique_clients:
            # If user only wants the count, skip the full list
            wants_count_only = any(s in q for s in _COUNT_ONLY_SIGNALS)
            if wants_count_only:
                return jsonify({
                    "answer": (
                        f"We have worked with **{len(unique_clients)} unique clients** in total. "
                        f"Ask me to *list all clients* if you'd like to see the full list."
                    ),
                    "sources": []
                })
            lines = "\n".join(
                f"- **{c}** ({ind})" if ind else f"- **{c}**"
                for c, ind in sorted(unique_clients.items())
            )
            return jsonify({
                "answer": (
                    f"We have worked with **{len(unique_clients)} unique clients** "
                    f"across the archive (duplicates removed):\n\n{lines}"
                ),
                "sources": []
            })
        else:
            projects   = list_projects()
            proj_lines = "\n".join(f"- **{p}**" for p in projects)
            return jsonify({
                "answer": (
                    f"The client field is not populated in the metadata CSV.\n\n"
                    f"Here are all **{len(projects)} projects** instead:\n\n{proj_lines}"
                ),
                "sources": []
            })

    # ── ROUTER 5.5: Country filter ────────────────────────────────────────
    COUNTRY_TRIGGERS = ["in india", "india project", "projects in", "studies in",
                        "work in", "done in", "conducted in", "from india",
                        "in canada", "in uae", "in singapore", "in malaysia",
                        "in saudi", "in global", "in usa", "in uk",
                        "projects from", "studies from", "show me projects from",
                        "from the usa", "from the uk", "from canada",
                        "from singapore", "from malaysia", "from australia"]
    KNOWN_COUNTRIES  = ["india", "canada", "uae", "singapore", "malaysia",
                        "saudi arabia", "global", "usa", "uk", "australia",
                        "indonesia", "china", "japan", "germany", "gcc", "south korea"]

    if any(t in q for t in COUNTRY_TRIGGERS):
        matched_country = next((c for c in KNOWN_COUNTRIES if c in q), None)
        if matched_country:
            country_rows = [
                r for r in ALL_META_ROWS
                if matched_country.lower() in r.get("country", "").lower()
            ]
            if country_rows:
                country_label = (
                    matched_country.upper()
                    if matched_country in ["usa","uae","uk","gcc"]
                    else matched_country.title()
                )
                # Detect inline overview intent
                INLINE_OVERVIEW_SIGNALS = [
                    "overview", "brief", "summarize", "summarise", "tell me about",
                    "details", "what did we do", "what were", "describe each"
                ]
                wants_overview = any(s in q for s in INLINE_OVERVIEW_SIGNALS)

                if wants_overview and len(country_rows) <= 15:
                    from openai import OpenAI as _OAI
                    _oai = _OAI(api_key=OPENAI_KEY)
                    catalogue  = format_project_rows(country_rows)
                    meta_lines = []
                    for row in country_rows[:12]:
                        meta = META_BY_PROJECT.get(normalise(row.get("project_name","")), {})
                        if meta:
                            mc = build_metadata_context(meta)
                            if mc: meta_lines.append(mc)
                    meta_context = "\n\n".join(meta_lines)

                    system_prompt = f"""You are an expert project archive assistant.
The user wants a brief overview of ALL {len(country_rows)} projects from {country_label}.

STRICT GROUNDING RULES:
- Use ONLY information from the PROJECT METADATA below.
- Do NOT add facts, findings, or details not present in the provided metadata.
- If a field is missing for a project, skip it rather than guessing.

For each project write a short paragraph (3-5 sentences) covering:
- What the project was about (objectives)
- Client name, methodology used, year
- Key findings or deliverables if available in metadata

Use bold project names as headings. Cover every project.

PROJECTS:
{catalogue}

PROJECT METADATA:
{meta_context}
"""
                    r = _oai.chat.completions.create(
                        model="gpt-4o",
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user",   "content": query},
                        ],
                        temperature=0.3, max_tokens=3000,
                    )
                    return jsonify({"answer": r.choices[0].message.content, "sources": []})

                rows_text = format_project_rows(country_rows)
                return jsonify({
                    "answer": (
                        f"We found **{len(country_rows)} project(s)** conducted in **{country_label}**:\n\n"
                        f"{rows_text}\n\nAsk me to *summarize* any of these for more details."
                    ),
                    "sources": []
                })

    # ── ROUTER 6: Comparison queries ──────────────────────────────────────
    COMPARE_TRIGGERS = ["compare", "comparison", "difference between",
                        "vs ", "versus", "both studies", "both project"]
    if any(t in q for t in COMPARE_TRIGGERS):
        projects        = list_projects()
        matched_folders = [p for p in projects if p.lower() in q]
        if len(matched_folders) < 2:
            for p in projects:
                if p not in matched_folders:
                    words      = [w for w in p.lower().split() if len(w) > 2]
                    match_frac = sum(1 for w in words if w in q) / max(len(words), 1)
                    if match_frac >= 0.7:
                        matched_folders.append(p)
        if len(matched_folders) >= 2:
            docs_a   = retrieve_docs(query, matched_folders[0])
            docs_b   = retrieve_docs(query, matched_folders[1])
            all_docs = docs_a + docs_b
            context  = clean_context(all_docs)
            sources  = [s for s in extract_sources(all_docs)
                        if s["project"] in matched_folders]
            meta_a   = META_BY_PROJECT.get(normalise(matched_folders[0]), {})
            meta_b   = META_BY_PROJECT.get(normalise(matched_folders[1]), {})
            meta_context = build_metadata_context(meta_a) + "\n\n" + build_metadata_context(meta_b)
            prompt = ChatPromptTemplate.from_template("""
You are an expert research analyst. Compare the two projects below.
Structure your comparison as:
1. **Overview** 2. **Objectives** 3. **Methodology** 4. **Key Differences** 5. **Similarities**
STRICT RULE: Use ONLY the metadata and document chunks provided. Do NOT add external knowledge.
If a project folder name differs from the brand studied, clarify this in the Overview.
{meta_context}
DOCUMENT CHUNKS: {context}
QUESTION: {question}
""")
            answer = (prompt | get_llm() | StrOutputParser()).invoke({
                "meta_context": meta_context, "context": context, "question": query
            })
            ans, src = clean_response(answer, sources, query)
            return jsonify({"answer": ans, "sources": src})

    # ── ROUTER 5: Industry / sector queries ───────────────────────────────
    SUMMARIZE_INTENTS = ["summarize", "summarise", "summary", "key findings",
                         "tell me about", "what did", "what does", "explain",
                         "overview of", "details of", "describe"]
    is_summarize_intent = any(t in q for t in SUMMARIZE_INTENTS)

    SECTOR_TRIGGERS = ["sector", "industry", "studies on", "projects on",
                       "work on", "worked on", "research on", "done any",
                       "do we have", "have we done", "any project", "any study",
                       "any work", "show me all", "show all", "find all",
                       "get all", "all studies"]
    has_sector_trigger = any(t in q for t in SECTOR_TRIGGERS)

    if has_sector_trigger and not is_summarize_intent:
        matched_rows = detect_industries_in_query(query)
        if matched_rows:
            rows_text = format_project_rows(matched_rows)
            return jsonify({
                "answer": (
                    f"Yes! We found **{len(matched_rows)} project(s)** matching your query:\n\n"
                    f"{rows_text}\n\nAsk me to *summarize* any of these for more details."
                ),
                "sources": []
            })

    if not is_summarize_intent and not has_sector_trigger and len(query.split()) <= 6:
        industry_direct = detect_industries_in_query(query)
        if industry_direct:
            rows_text = format_project_rows(industry_direct)
            return jsonify({
                "answer": (
                    f"Yes! We found **{len(industry_direct)} project(s)** matching your query:\n\n"
                    f"{rows_text}\n\nAsk me to *summarize* any of these for more details."
                ),
                "sources": []
            })

    # ── ROUTER 7: Follow-up queries ───────────────────────────────────────
    if is_followup and last_ai:
        projects      = list_projects()
        prev_projects = [p for p in projects if p.lower() in last_ai.lower()]
        prev_projects = list(dict.fromkeys(prev_projects))  # dedup, preserve order

        # Content generation follow-up
        CONTENT_GEN_SIGNALS = [
            "write", "draft", "create", "generate", "blog", "post",
            "linkedin", "article", "email", "caption", "proposal",
            "pitch", "deck", "credentials", "meta title", "meta description",
            "focus keyword", "hashtag", "seo", "content",
        ]
        is_content_gen = any(s in q for s in CONTENT_GEN_SIGNALS)

        if is_content_gen:
            from openai import OpenAI as _OAI
            _oai = _OAI(api_key=OPENAI_KEY)
            system_prompt = """You are a senior marketing content writer for Markelytics.
Create content based ONLY on the PREVIOUS ANSWER below.

CRITICAL RULES:
- Use ONLY information from the previous answer — no external knowledge.
- You MUST reference specific client names (e.g. Almarai, Diageo) — not vague phrases like "leading brands".
- Include specific facts, numbers, years, and findings from the previous answer wherever available.
- Do NOT invent or add anything not present in the previous answer.

FORMAT BY CONTENT TYPE:
- Blog post: Strong headline, intro, 3-5 themed sections with subheadings and specific client examples, conclusion + CTA. Min 500 words.
- LinkedIn post: Hook first line, 3-5 bullets with specific client/finding callouts, CTA, 5-8 hashtags.
- Meta title: Under 60 chars with primary keyword.
- Meta description: Under 160 chars, specific and compelling.
- Focus keywords: 5-8 high-ranking keywords relevant to the topic.
- Proposal/pitch: Frame as "our experience" — name specific clients, methodologies, outcomes."""
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": f"PREVIOUS ANSWER (your ONLY source):\n{last_ai[:4000]}\n\nUSER REQUEST:\n{query}"},
            ]
            r = _oai.chat.completions.create(
                model="gpt-4o", messages=messages, temperature=0.4, max_tokens=2500,
            )
            return jsonify({"answer": r.choices[0].message.content, "sources": []})

        # Multi-project overview follow-up
        MULTI_OVERVIEW_SIGNALS = [
            "overview of these", "overview of those", "overview of all",
            "overview of the above", "overview of each",
            "these projects", "these studies", "all of these",
            "each of these", "for each", "all these", "those projects",
            "those studies", "all those",
        ]
        is_multi_overview = any(s in q for s in MULTI_OVERVIEW_SIGNALS) and len(prev_projects) >= 2

        if is_multi_overview:
            all_docs = []
            for folder in prev_projects:
                docs = retrieve_docs(query, folder)
                all_docs.extend(docs)
            seen_src = set()
            unique_docs = []
            for d in all_docs:
                sid = d.metadata.get("source_id", "")
                if sid not in seen_src:
                    seen_src.add(sid)
                    unique_docs.append(d)
            context    = clean_context(unique_docs) if unique_docs else ""
            meta_lines = []
            for folder in prev_projects:
                meta = META_BY_PROJECT.get(normalise(folder), {})
                if meta:
                    mc = build_metadata_context(meta)
                    if mc: meta_lines.append(mc)
            meta_context = "\n\n".join(meta_lines)
            sources      = extract_sources(unique_docs)

            from openai import OpenAI as _OAI
            _oai = _OAI(api_key=OPENAI_KEY)
            system_prompt = f"""You are an expert project archive assistant.
The user wants an overview of ALL {len(prev_projects)} projects listed below.
Cover EVERY project. For each write: bold name heading, client/industry/country/year,
objectives, methodology, key findings or deliverables.
STRICT RULE: Use ONLY the PROJECT METADATA and DOCUMENT CHUNKS below. No external knowledge.
PROJECTS TO COVER: {', '.join(prev_projects)}
PROJECT METADATA:\n{meta_context}
DOCUMENT CHUNKS:\n{context}
"""
            r = _oai.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": query},
                ],
                temperature=0.3, max_tokens=2500,
            )
            ans, src = clean_response(r.choices[0].message.content, sources, query)
            return jsonify({"answer": ans, "sources": src})

        # Standard single/multi project follow-up
        if len(prev_projects) >= 2:
            docs_a = retrieve_docs(query, prev_projects[0])
            docs_b = retrieve_docs(query, prev_projects[1])
            docs   = docs_a + docs_b
            meta   = {}
            matched_project = None
        elif len(prev_projects) == 1:
            matched_project = prev_projects[0]
            meta = META_BY_PROJECT.get(normalise(matched_project), {})
            docs = retrieve_docs(query, matched_project)
        else:
            matched_project = None
            meta = {}
            docs = retrieve_docs(query, None, broad=True)

        sources      = [s for s in extract_sources(docs)
                        if not prev_projects or s["project"] in prev_projects]
        context      = clean_context(docs) if docs else "(No document chunks available)"
        meta_context = build_metadata_context(meta) if meta else ""
        hist_context = build_history_context(history)

        project_note = ""
        if len(prev_projects) >= 2:
            project_note = f"The user is following up on: {', '.join(prev_projects)}. Answer ONLY from those projects."
        elif len(prev_projects) == 1:
            project_note = f"The user is following up on: {prev_projects[0]}. Answer ONLY from that project."

        # Use GPT-4o directly for strict instruction-following
        from openai import OpenAI as _OAI
        _oai = _OAI(api_key=OPENAI_KEY)

        allowed_projects_str = ", ".join(prev_projects) if prev_projects else "none specified"
        system_prompt = f"""You are an expert project archive assistant answering a follow-up question.

ALLOWED PROJECTS: {allowed_projects_str}

ABSOLUTE RULES — violating these is the worst possible mistake:
1. You may ONLY use information explicitly present in the DOCUMENT CHUNKS or PROJECT METADATA below.
2. You may ONLY discuss the ALLOWED PROJECTS listed above. NEVER mention any other project.
3. If the requested detail is NOT present in the chunks or metadata, respond ONLY with: "DETAIL_NOT_IN_ARCHIVE"
4. Do NOT use training knowledge to fill gaps. Do NOT guess. Do NOT infer from similar projects.
5. If your answer mentions ANY project NOT in ALLOWED PROJECTS, respond with "DETAIL_NOT_IN_ARCHIVE" instead.

PROJECT METADATA:
{meta_context}

DOCUMENT CHUNKS:
{context}

CONVERSATION CONTEXT:
{hist_context}"""

        r = _oai.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": query},
            ],
            temperature=0,
            max_tokens=1000,
        )
        answer = r.choices[0].message.content.strip()

        # Post-generation hallucination guard using word-boundary matching
        if prev_projects:
            import re as _re_guard
            all_proj_names = [p.lower() for p in list_projects()]
            answer_lower   = answer.lower()
            allowed_lower  = [x.lower() for x in prev_projects]
            leaked_projects = [
                p for p in all_proj_names
                if p not in allowed_lower
                and len(p) >= 2
                and _re_guard.search(r'\b' + _re_guard.escape(p) + r'\b', answer_lower)
            ]
            if leaked_projects:
                answer = "DETAIL_NOT_IN_ARCHIVE"

        if "DETAIL_NOT_IN_ARCHIVE" in answer or "WE_HAVE_NO_DATA" in answer:
            project_name = prev_projects[0] if len(prev_projects) == 1 else ", ".join(prev_projects)
            return jsonify({
                "answer": (
                    f"The specific detail you asked about is not available in the archive documents "
                    f"for **{project_name}**. The project exists in our archive but this information "
                    f"may not have been captured in the ingested documents. "
                    f"Try asking me to *summarize* the project for what IS available."
                ),
                "sources": []
            })

        ans, src = clean_response(answer, sources, query)
        return jsonify({"answer": ans, "sources": src})

    # ── ROUTER 8: Specific project metadata queries ───────────────────────
    META_KEYWORDS = ["methodology", "deliverable", "study type", "what type",
                     "which country", "when was", "which year", "what year"]
    if any(kw in q for kw in META_KEYWORDS):
        matched_project, meta = detect_project_in_query(query)
        if meta:
            meta_summary = build_metadata_context(meta)
            docs         = retrieve_docs(query, matched_project)
            context      = clean_context(docs) if docs else "(No document chunks retrieved)"
            sources      = [s for s in extract_sources(docs)
                            if not matched_project or s["project"] == matched_project]
            prompt = ChatPromptTemplate.from_template("""
You are an expert assistant for a project archive.
STRICT RULE: Use ONLY the PROJECT METADATA and DOCUMENT CHUNKS below. No external knowledge.
Prioritise PROJECT METADATA for factual fields (methodology, country, year, study type).
If the project folder name differs from the brand studied, clearly state this distinction.
If neither metadata nor chunks contain the answer, say: "I don't have sufficient information about this."
{meta_context}
DOCUMENT CHUNKS: {context}
QUESTION: {question}
Answer clearly and concisely:
""")
            answer = (prompt | get_llm() | StrOutputParser()).invoke({
                "meta_context": meta_summary, "context": context, "question": query
            })
            ans, src = clean_response(answer, sources, query)
            return jsonify({"answer": ans, "sources": src})

    # ── ROUTER 9: Standard RAG ────────────────────────────────────────────
    matched_project, meta = detect_project_in_query(query)
    broad = (matched_project is None)
    docs  = retrieve_docs(query, matched_project, broad=broad)

    if not docs:
        matched_rows = detect_industries_in_query(query)
        if matched_rows:
            return jsonify({
                "answer": (
                    "I couldn't find detailed document content, but based on our archive catalogue "
                    f"here are related projects:\n\n{format_project_rows(matched_rows)}"
                ),
                "sources": []
            })
        return jsonify({"answer": _not_found_message(query), "sources": []})

    context  = clean_context(docs)
    all_srcs = extract_sources(docs)
    sources  = ([s for s in all_srcs if s["project"] == matched_project]
                if matched_project else all_srcs)
    if not sources:
        sources = all_srcs

    if matched_project:
        chunk_projects = {d.metadata.get("project", "") for d in docs}
        if matched_project not in chunk_projects:
            return jsonify({"answer": _not_found_message(query), "sources": []})

    meta_context = build_metadata_context(meta) if meta else ""
    hist_context = build_history_context(history) if history else ""

    prompt = ChatPromptTemplate.from_template("""
You are an expert assistant for a market research project archive.
STRICT RULE: Answer using ONLY the PROJECT METADATA and DOCUMENT CHUNKS provided below.
Do NOT use external knowledge or training data to fill in gaps.
If the project folder name differs from the brand studied, explicitly state this distinction.
If the chunks do NOT contain information about the project asked about, respond ONLY with: "WE_HAVE_NO_DATA"
Do NOT make up information or use chunks from unrelated projects.
Always mention the project name in your answer.
For summarise requests: Project Overview, Objectives, Methodology, Key Findings, Deliverables.
{hist_context}
{meta_context}
DOCUMENT CHUNKS: {context}
QUESTION: {question}
Answer in a clear, structured format:
""")
    answer = (prompt | get_llm() | StrOutputParser()).invoke({
        "hist_context": hist_context, "meta_context": meta_context,
        "context": context, "question": query
    })

    if "WE_HAVE_NO_DATA" in answer:
        return jsonify({"answer": _not_found_message(query), "sources": []})

    ans, src = clean_response(answer, sources, query)
    return jsonify({"answer": ans, "sources": src})


# ── File serving ──────────────────────────────────────────────────────────────

@app.route("/api/file/<path:filepath>")
@login_required
def serve_file(filepath):
    import mimetypes
    from flask import send_file, abort

    full_path = os.path.join(PROJECT_ROOT, filepath)
    real_root = os.path.realpath(PROJECT_ROOT)
    real_path = os.path.realpath(full_path)
    if not real_path.startswith(real_root):
        abort(403)
    if not os.path.isfile(real_path):
        abort(404)
    mime, _ = mimetypes.guess_type(real_path)
    mime     = mime or "application/octet-stream"
    return send_file(real_path, mimetype=mime, as_attachment=False,
                     download_name=os.path.basename(real_path))


# ── Project details ───────────────────────────────────────────────────────────

@app.route("/api/project-details/<path:project_name>")
@login_required
def project_details(project_name):
    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
    VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".3gp", ".webm", ".wmv"}
    ZIP_EXTS   = {".zip", ".rar", ".7z", ".tar", ".gz"}
    DOC_EXTS   = {".pdf", ".docx", ".doc", ".pptx", ".ppt",
                  ".xlsx", ".xls", ".txt", ".csv", ".pptm"}

    project_path = os.path.join(PROJECT_ROOT, project_name)
    if not os.path.isdir(project_path):
        return jsonify({"error": "Project not found"}), 404

    real_root = os.path.realpath(PROJECT_ROOT)
    real_path = os.path.realpath(project_path)
    if not real_path.startswith(real_root):
        return jsonify({"error": "Access denied"}), 403

    images, videos, zips, docs, sections = [], [], [], [], []

    for entry in sorted(os.listdir(project_path)):
        if os.path.isdir(os.path.join(project_path, entry)):
            sections.append(entry)

    for dirpath, dirnames, filenames in os.walk(project_path):
        dirnames.sort()
        for fname in sorted(filenames):
            fp  = os.path.join(dirpath, fname)
            ext = os.path.splitext(fname)[1].lower()
            try:
                size = os.path.getsize(fp)
            except OSError:
                continue
            rel_to_project = os.path.relpath(fp, project_path)
            rel_url        = rel_to_project.replace("\\", "/")
            url            = f"/api/file/{project_name}/{rel_url}"
            parts          = rel_to_project.replace("\\", "/").split("/")
            section        = parts[0] if len(parts) > 1 else ""
            item = {"name": fname, "url": url, "section": section,
                    "path": rel_url, "size": size, "ext": ext}
            if ext in IMAGE_EXTS:   images.append(item)
            elif ext in VIDEO_EXTS: videos.append(item)
            elif ext in ZIP_EXTS:   zips.append(item)
            elif ext in DOC_EXTS:   docs.append(item)

    meta = META_BY_PROJECT.get(normalise(project_name), {})
    return jsonify({
        "project":  project_name,
        "meta":     meta,
        "sections": sections,
        "images":   images[:60],
        "videos":   videos[:30],
        "zips":     zips[:30],
        "docs":     docs[:100],
        "counts": {
            "images": len(images),
            "videos": len(videos),
            "zips":   len(zips),
            "docs":   len(docs),
        }
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
