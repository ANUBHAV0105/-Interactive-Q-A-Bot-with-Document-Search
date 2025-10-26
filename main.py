import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import config
import rag_core

# --- 1. Load Configuration and Models (on startup) ---

# Check for API key
if not config.GOOGLE_API_KEY:
    raise EnvironmentError("GOOGLE_API_KEY not found in environment variables. Please set it in your .env file.")


# Initialize FastAPI app
app = FastAPI(
    title="Interactive Q&A Bot",
    description="A RAG-based Q&A bot using FastAPI, FAISS, and Gemini.",
    version="1.0.0"
)

# Global variables to hold models (loaded once on startup)
rag_chain = None

@app.on_event("startup")
async def startup_event():
    """
    Load all models and initialize the RAG chain on application startup.
    This ensures models are not reloaded on every request.
    """
    global rag_chain

    print("Loading models and vector store...")

    # Check for FAISS index
    if not os.path.exists(config.DB_FAISS_PATH):
        raise FileNotFoundError(f"FAISS index not found at {config.DB_FAISS_PATH}. Please run `data_processor.py` first.")
    
    try:
        # 1. Load the foundational components
        embeddings = rag_core.load_embeddings()
        llm = rag_core.load_llm()
        retriever = rag_core.load_retriever(embeddings)

        # 2. Create the RAG chain
        rag_chain = rag_core.create_rag_chain(llm, retriever)
        print("Models and RAG chain loaded successfully.")
    except Exception as e:
        print(f"Error during startup: {e}")
        # This will prevent the app from starting if models fail to load
        raise RuntimeError("Failed to initialize the RAG chain.") from e


# --- 3. Define API Endpoints ---

class Query(BaseModel):
    """Pydantic model for the incoming question."""
    question: str

class Answer(BaseModel):
    """Pydantic model for the outgoing answer."""
    answer: str

@app.get("/")
async def read_root():
    """Root endpoint to check if the API is running."""
    return {"message": "RAG Q&A Bot API is running. Go to /docs for the API documentation."}


@app.post("/ask", response_model=Answer)
async def ask_question(query: Query):
    """
    Main endpoint to ask a question.
    It takes a user's question, runs it through the RAG chain,
    and returns the generated answer.
    """
    if not rag_chain:
        raise HTTPException(status_code=503, detail="RAG chain is not initialized. Please wait a moment and try again.")
    
    try:
        # The .invoke() method runs the entire chain
        answer_text = rag_chain.invoke(query.question)
        return Answer(answer=answer_text)
    
    except Exception as e:
        print(f"Error during RAG chain invocation: {e}")
        raise HTTPException(status_code=500, detail="Internal server error while processing the question.")

# To run this app:
# 1. Make sure you have run `data_processor.py` to create the `faiss_index`.
# 2. Set your `GOOGLE_API_KEY` in a `.env` file.
# 3. Run: `uvicorn main:app --reload`
