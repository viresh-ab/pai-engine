# Project Archive Intelligence Architecture

## 1. File Storage & Data Sources
- `archives/projects/project_files`: Stores all project documents  
- `data/metadata.csv`: Contains structured metadata (client, industry, year, etc.)  
- `templates/`: Frontend UI (index.html, login.html)  
- `.env`: Stores API keys and environment variables  
- `requirements.txt`: Lists all dependencies  

## 2. Ingestion Pipeline (`ingest.py`)
- Reads project documents  
- Splits content into chunks  
- Converts text into embeddings using MiniLM (`sentence-transformers/all-MiniLM-L6-v2`)  
- Stores embeddings in Chroma Vector Database  

## 3. Vector Database (Chroma)
- Stored in: `vector_db/chroma.sqlite`  
- Stores vector embeddings of all document chunks  
- Used for semantic similarity search during queries  

## 4. Backend (`backend.py`)
- Flask-based API (Frontend Chat window with login dashboard)  
- Handles authentication and user sessions  
- Main endpoint: `/api/chat`  
- Contains router logic to decide how to process queries  

## 5. Router Logic
The router determines how to handle user queries. It supports:
- Semantic Understanding  
- List Projects  
- Count Queries  
- Year Filter  
- Client List  
- Country Filter  
- Comparison Queries  
- Industry/Sector Queries  
- Follow-up Queries  
- Specific Project Metadata Queries  

## 6. Query Processing Flow
1. User sends query  
2. `backend.py` receives request  
3. Router classifies query type  
4. GPT-4o-mini parses intent (semantic understanding)  
5. Metadata filtering (CSV)  
6. Vector search in Chroma DB  
7. Context building from retrieved chunks  
8. GPT-4o generates final answer  
9. Response returned with sources  

## 7. Models Used
- **Embeddings Model:** `sentence-transformers/all-MiniLM-L6-v2`  
- **Query Understanding:** GPT-4o-mini  
- **Answer Generation:** GPT-4o  