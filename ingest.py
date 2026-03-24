"""
ingest.py — Project Archive AI  (High-Performance Edition)
===========================================================
Fixes vs previous version:
  - Removed show_progress_bar from encode_kwargs (caused TypeError)
  - Relaxed Excel text-ratio filter (0.25 → 0.05) so fewer files skipped
  - Increased EXCEL_MAX_TEXT_ROWS (30 → 100) to read more content per sheet
  - Kept all other optimisations: dedup, min-length, batch embedding, ProcessPool
"""

import os
import csv
import time
import shutil
import hashlib
from concurrent.futures import ProcessPoolExecutor, TimeoutError, as_completed

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# ── Config ─────────────────────────────────────────────────────────────────────
ROOT_FOLDER      = r"archives/projects"
DB_DIR           = "vector_db"
METADATA_CSV     = r"data/metadata.csv"

FILE_TIMEOUT     = 90       # seconds per file before kill
MAX_WORKERS      = 10       # parallel loader processes
EMBED_BATCH_SIZE = 512      # chunks embedded per batch
DB_BATCH_SIZE    = 500      # chunks inserted into ChromaDB per batch

CHUNK_SIZE       = 1500
CHUNK_OVERLAP    = 100
MIN_CHUNK_LEN    = 80       # drop chunks shorter than this

# Excel settings — relaxed to avoid skipping valid files
EXCEL_MAX_TEXT_ROWS  = 100  # read up to 100 rows per sheet
EXCEL_MIN_TEXT_RATIO = 0.05 # only skip if <5% text cells (pure numeric tables)


# ══════════════════════════════════════════════════════════════════════════════
#  PURE-PYTHON LOADERS
# ══════════════════════════════════════════════════════════════════════════════

def _load_pdf(path: str) -> list:
    from pypdf import PdfReader
    reader = PdfReader(path)
    docs   = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if len(text) >= MIN_CHUNK_LEN:
            docs.append(Document(page_content=text, metadata={"page": i + 1}))
    return docs


def _load_docx(path: str) -> list:
    import docx
    doc  = docx.Document(path)
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    if len(text.strip()) < MIN_CHUNK_LEN:
        return []
    return [Document(page_content=text.strip(), metadata={})]


def _load_pptx(path: str) -> list:
    """Whole presentation as ONE document — avoids tiny per-slide chunks."""
    from pptx import Presentation
    prs   = Presentation(path)
    parts = []
    for i, slide in enumerate(prs.slides, 1):
        slide_text = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                slide_text.append(shape.text.strip())
        if slide_text:
            parts.append(f"[Slide {i}]\n" + "\n".join(slide_text))
    full_text = "\n\n".join(parts)
    if len(full_text) < MIN_CHUNK_LEN:
        return []
    return [Document(page_content=full_text, metadata={})]


def _load_xlsx(path: str) -> list:
    """
    Smart Excel loader:
    - Reads up to EXCEL_MAX_TEXT_ROWS rows per sheet
    - Only skips sheets where <5% cells are text (pure numeric data dumps)
    - Joins header + text rows into readable content
    """
    import openpyxl
    wb   = openpyxl.load_workbook(path, read_only=True, data_only=True)
    docs = []

    for sheet_name in wb.sheetnames:
        ws   = wb[sheet_name]
        rows = []
        for row in ws.iter_rows(max_row=EXCEL_MAX_TEXT_ROWS, values_only=True):
            cells = [c for c in row if c is not None]
            if cells:
                rows.append(cells)

        if not rows:
            continue

        # Calculate text-cell ratio
        all_cells  = [c for row in rows for c in row]
        text_cells = [c for c in all_cells
                      if isinstance(c, str) and c.strip()]
        ratio = len(text_cells) / max(len(all_cells), 1)

        # Only skip if almost entirely numeric (raw data dump)
        if ratio < EXCEL_MIN_TEXT_RATIO:
            continue

        # Build readable content
        header    = "  |  ".join(str(c) for c in rows[0])
        data_rows = []
        for row in rows[1:]:
            row_text = "  |  ".join(
                str(c) for c in row if c is not None and str(c).strip()
            )
            if row_text.strip():
                data_rows.append(row_text)

        content = f"Sheet: {sheet_name}\nHeaders: {header}"
        if data_rows:
            content += "\n" + "\n".join(data_rows)

        if len(content) >= MIN_CHUNK_LEN:
            docs.append(Document(page_content=content,
                                 metadata={"sheet": sheet_name}))
    wb.close()
    return docs


def _load_txt(path: str) -> list:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            with open(path, encoding=enc) as f:
                text = f.read().strip()
            if len(text) >= MIN_CHUNK_LEN:
                return [Document(page_content=text, metadata={})]
            return []
        except UnicodeDecodeError:
            continue
    return []


def load_file(path: str) -> list:
    """Top-level picklable loader for ProcessPoolExecutor."""
    ext = path.lower()
    if   ext.endswith(".pdf"):                    return _load_pdf(path)
    elif ext.endswith(".docx"):                   return _load_docx(path)
    elif ext.endswith(".pptx"):                   return _load_pptx(path)
    elif ext.endswith(".xlsx") or \
         ext.endswith(".xls"):                    return _load_xlsx(path)
    elif ext.endswith(".txt"):                    return _load_txt(path)
    return []


# ══════════════════════════════════════════════════════════════════════════════
#  METADATA CSV
# ══════════════════════════════════════════════════════════════════════════════

def normalise(name: str) -> str:
    return " ".join(name.lower().strip().split())


def load_metadata_lookup(csv_path: str) -> dict:
    lookup = {}
    if not os.path.exists(csv_path):
        print(f"⚠  metadata.csv not found at {csv_path} — skipping enrichment")
        return lookup
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            pname = row.get("Project Name", "").strip()
            if pname:
                lookup[normalise(pname)] = {
                    "project_id":   row.get("Project ID",    ""),
                    "client":       row.get("Client",         ""),
                    "industry":     row.get("Industry",       ""),
                    "country":      row.get("Country",        ""),
                    "study_type":   row.get("Study Type",     ""),
                    "methodology":  row.get("Methodology",    ""),
                    "doc_types":    row.get("Document Types", ""),
                    "deliverables": row.get("Deliverables",   ""),
                    "year":         row.get("Year",           ""),
                    "keywords":     row.get("Keywords",       ""),
                }
    print(f"✅ Loaded metadata for {len(lookup)} projects")
    return lookup


def enrich_metadata(doc_meta: dict, project_folder: str,
                    meta_lookup: dict) -> dict:
    fn       = normalise(project_folder)
    csv_meta = meta_lookup.get(fn)
    if not csv_meta:
        for k, v in meta_lookup.items():
            if k in fn or fn in k:
                csv_meta = v
                break
    if csv_meta:
        doc_meta.update(csv_meta)
    return doc_meta


# ══════════════════════════════════════════════════════════════════════════════
#  FILE COLLECTION
# ══════════════════════════════════════════════════════════════════════════════

def collect_files(root: str) -> list:
    SUPPORTED = {".pdf", ".docx", ".pptx", ".xlsx", ".xls", ".txt"}
    tasks = []
    if not os.path.isdir(root):
        print(f"❌  Archive root not found: {root}")
        return tasks
    for project in sorted(os.listdir(root)):
        pp = os.path.join(root, project)
        if not os.path.isdir(pp):
            continue
        for section in sorted(os.listdir(pp)):
            sp = os.path.join(pp, section)
            if not os.path.isdir(sp):
                continue
            for fname in sorted(os.listdir(sp)):
                if os.path.splitext(fname)[1].lower() not in SUPPORTED:
                    continue
                tasks.append((project, section, fname,
                               os.path.join(sp, fname)))
    return tasks


# ══════════════════════════════════════════════════════════════════════════════
#  PARALLEL FILE LOADING
# ══════════════════════════════════════════════════════════════════════════════

def ingest_archive(root: str, meta_lookup: dict) -> list:
    tasks = collect_files(root)
    if not tasks:
        print("⚠  No files found under", root)
        return []

    total = len(tasks)
    print(f"📂 Found {total} files — {MAX_WORKERS} workers, "
          f"{FILE_TIMEOUT}s timeout\n")

    all_docs  = []
    succeeded = failed = skipped = 0
    t0        = time.time()

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        ordered = [
            (pool.submit(load_file, fp), proj, sec, fn)
            for proj, sec, fn, fp in tasks
        ]

        for idx, (fut, project, section, fname) in enumerate(ordered, 1):
            pct = idx / total * 100
            try:
                docs = fut.result(timeout=FILE_TIMEOUT)
                if not docs:
                    skipped += 1
                    print(f"  [{idx:>4}/{total} {pct:4.0f}%] "
                          f"⚪ EMPTY    {project}/{section}/{fname}")
                    continue

                for d in docs:
                    d.metadata.update({
                        "project":   project,
                        "section":   section,
                        "file":      fname,
                        "source_id": f"{project}/{section}/{fname}",
                    })
                    enrich_metadata(d.metadata, project, meta_lookup)

                all_docs.extend(docs)
                succeeded += 1
                print(f"  [{idx:>4}/{total} {pct:4.0f}%] "
                      f"✅ OK ({len(docs):>3} pages)  "
                      f"{project}/{section}/{fname}")

            except TimeoutError:
                failed += 1
                fut.cancel()
                print(f"  [{idx:>4}/{total} {pct:4.0f}%] "
                      f"⏱  TIMEOUT  {project}/{section}/{fname}")
            except Exception as e:
                failed += 1
                print(f"  [{idx:>4}/{total} {pct:4.0f}%] "
                      f"❌ ERROR    {project}/{section}/{fname}  — {e}")

    elapsed = time.time() - t0
    print(f"\n{'─'*62}")
    print(f"  Loaded  : {succeeded} files  ({len(all_docs)} pages)")
    print(f"  Skipped : {skipped} empty")
    print(f"  Failed  : {failed} (error/timeout)")
    print(f"  Time    : {elapsed:.1f}s")
    print(f"{'─'*62}\n")
    return all_docs


# ══════════════════════════════════════════════════════════════════════════════
#  CHUNKING + DEDUPLICATION
# ══════════════════════════════════════════════════════════════════════════════

def _chunk_hash(text: str) -> str:
    normalised = " ".join(text.lower().split())
    return hashlib.md5(normalised.encode()).hexdigest()


def split_and_deduplicate(docs: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    raw_chunks = splitter.split_documents(docs)
    print(f"✂  Split into {len(raw_chunks)} raw chunks")

    # 1 — min-length filter
    long_chunks   = [c for c in raw_chunks
                     if len(c.page_content.strip()) >= MIN_CHUNK_LEN]
    dropped_short = len(raw_chunks) - len(long_chunks)

    # 2 — hash deduplication
    seen   = set()
    unique = []
    for c in long_chunks:
        h = _chunk_hash(c.page_content)
        if h not in seen:
            seen.add(h)
            unique.append(c)
    dropped_dup = len(long_chunks) - len(unique)

    print(f"  Dropped {dropped_short:>6} short chunks  (< {MIN_CHUNK_LEN} chars)")
    print(f"  Dropped {dropped_dup:>6} duplicate chunks")
    print(f"  Final   {len(unique):>6} chunks  ✅\n")
    return unique


# ══════════════════════════════════════════════════════════════════════════════
#  VECTOR DB BUILD
# ══════════════════════════════════════════════════════════════════════════════

def build_vector_db(chunks: list, db_dir: str, embeddings):
    if os.path.exists(db_dir):
        print(f"🗑  Removing old vector DB ...")
        shutil.rmtree(db_dir)

    total_batches = (len(chunks) + DB_BATCH_SIZE - 1) // DB_BATCH_SIZE
    print(f"🧠 Building vector DB — {len(chunks)} chunks "
          f"in {total_batches} batches of {DB_BATCH_SIZE} ...")

    db = None
    t0 = time.time()

    for i in range(0, len(chunks), DB_BATCH_SIZE):
        batch     = chunks[i : i + DB_BATCH_SIZE]
        batch_num = i // DB_BATCH_SIZE + 1
        pct       = min((i + DB_BATCH_SIZE) / len(chunks) * 100, 100)

        if db is None:
            db = Chroma.from_documents(
                batch, embeddings,
                persist_directory=db_dir
            )
        else:
            db.add_documents(batch)

        elapsed = time.time() - t0
        rate    = (i + len(batch)) / max(elapsed, 1)
        eta     = (len(chunks) - i - len(batch)) / max(rate, 1)
        print(f"  Batch {batch_num:>4}/{total_batches}"
              f"  ({pct:5.1f}%)"
              f"  +{len(batch)} chunks"
              f"  | {rate:5.0f} chunks/s"
              f"  | ETA {eta/60:.1f} min")

    db.persist()
    elapsed = time.time() - t0
    print(f"\n✅ Vector DB saved — {elapsed/60:.1f} min total\n")
    return db


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()

    print("=" * 62)
    print("  Project Archive AI — High-Performance Ingestion")
    print("=" * 62 + "\n")

    t_total = time.time()

    # 1 — Metadata
    meta_lookup = load_metadata_lookup(METADATA_CSV)

    # 2 — Load files in parallel
    docs = ingest_archive(ROOT_FOLDER, meta_lookup)
    if not docs:
        print("❌ No documents loaded.")
        raise SystemExit(1)

    # 3 — Chunk + deduplicate
    chunks = split_and_deduplicate(docs)

    # 4 — Embedding model
    # ✅ FIX: removed show_progress_bar from encode_kwargs
    #    (caused TypeError — LangChain passes it internally already)
    print("⚙  Loading embedding model ...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"batch_size": EMBED_BATCH_SIZE},
    )
    print("✅ Embedding model ready\n")

    # 5 — Build DB
    build_vector_db(chunks, DB_DIR, embeddings)

    total_mins = (time.time() - t_total) / 60
    print(f"🎉 Done in {total_mins:.1f} minutes total!")
    print("   Run  python backend.py  to start the server.")