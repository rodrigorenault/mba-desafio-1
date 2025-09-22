#!/usr/bin/env python3
import os
import sys
import logging
import hashlib
import argparse
from typing import List, Optional
from dotenv import load_dotenv

# LangChain imports as specified in requirements
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector
from langchain.schema import Document

# Load environment variables
load_dotenv()

# Configuration from environment
PDF_PATH = os.getenv("PDF_PATH", "document.pdf")
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "openai").lower()
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/rag")

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_file_hash(file_path: str) -> str:
    """Calculate SHA256 hash of a file."""
    hash_sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_sha256.update(chunk)
    return hash_sha256.hexdigest()


def check_document_exists(vector_store: PGVector, file_hash: str) -> bool:
    """Check if a document with the given hash already exists in the vector store."""
    try:
        # Search for documents with the specific file hash
        results = vector_store.similarity_search(
            query="", 
            k=1, 
            filter={"file_hash": file_hash}
        )
        return len(results) > 0
    except Exception as e:
        logger.warning(f"Could not check for existing documents: {e}")
        return False


def clear_document_by_hash(vector_store: PGVector, file_hash: str) -> bool:
    """Clear all documents with the given hash from the vector store."""
    try:
        # This would require direct database access since PGVector doesn't expose delete by filter
        # For now, we'll log a warning that manual cleanup may be needed
        logger.warning(f"To remove duplicates with hash {file_hash}, manual database cleanup may be required")
        return False
    except Exception as e:
        logger.error(f"Could not clear documents: {e}")
        return False


def get_embeddings():
    if EMBEDDING_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required for OpenAI provider")
        logger.info("Using OpenAI embeddings: text-embedding-3-small")
        return OpenAIEmbeddings(
            openai_api_key=OPENAI_API_KEY,
            model="text-embedding-3-small"
        )
    elif EMBEDDING_PROVIDER == "gemini":
        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is required for Gemini provider")
        logger.info("Using Gemini embeddings: models/embedding-001")
        return GoogleGenerativeAIEmbeddings(
            google_api_key=GOOGLE_API_KEY,
            model="models/embedding-001"
        )
    else:
        raise ValueError(f"Unsupported embedding provider: {EMBEDDING_PROVIDER}")


def ingest_pdf(force_reingest: bool = False):
    try:
        # Validate PDF file exists
        if not os.path.exists(PDF_PATH):
            raise FileNotFoundError(f"PDF file not found: {PDF_PATH}")
        
        logger.info(f"Starting PDF ingestion: {PDF_PATH}")
        
        # Step 1: Calculate file hash for duplicate detection
        logger.info("Calculating file hash...")
        file_hash = calculate_file_hash(PDF_PATH)
        logger.info(f"File hash: {file_hash[:16]}...")
        
        # Initialize embeddings and vector store early for duplicate check
        logger.info("Initializing embeddings...")
        embeddings = get_embeddings()
        
        vector_store = PGVector(
            embeddings=embeddings,
            collection_name="documents",
            connection=DATABASE_URL,
            use_jsonb=True,
        )
        
        # Check if document already exists (unless forcing re-ingestion)
        if not force_reingest and check_document_exists(vector_store, file_hash):
            logger.info("Document already exists in database (duplicate detected)")
            print(f"Document already ingested: {PDF_PATH}")
            print("Skipping ingestion to avoid duplicates.")
            print(f"File hash: {file_hash}")
            print("Use --force to re-ingest anyway.")
            return
        elif force_reingest:
            logger.info("Force re-ingestion enabled, proceeding with ingestion")
        
        # Step 2: Load PDF using PyPDFLoader (as required)
        logger.info("Loading PDF document...")
        loader = PyPDFLoader(PDF_PATH)
        documents = loader.load()
        logger.info(f"Loaded {len(documents)} pages from PDF")
        
        # Step 2: Split into chunks - exactly 1000 characters with 150 overlap
        logger.info("Splitting documents into chunks (1000 chars, 150 overlap)...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
            length_function=len,
        )
        chunks = text_splitter.split_documents(documents)
        logger.info(f"Created {len(chunks)} chunks")
        
        # Add file hash metadata to all chunks
        for chunk in chunks:
            if not chunk.metadata:
                chunk.metadata = {}
            chunk.metadata.update({
                "file_hash": file_hash,
                "file_path": PDF_PATH,
                "file_name": os.path.basename(PDF_PATH)
            })
        
        # Step 3: Store in PostgreSQL with pgVector (vector_store already initialized)
        logger.info("Storing chunks in PostgreSQL with pgVector...")
        
        # Add documents to vector store
        vector_store.add_documents(chunks)
        
        logger.info(f"PDF ingestion completed successfully!")
        logger.info(f"Processed {len(documents)} pages into {len(chunks)} chunks")
        print(f"PDF ingestion completed: {PDF_PATH}")
        print(f"{len(chunks)} chunks stored in database")
        
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        print(f"Error: {e}")
        sys.exit(1)
    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        print(f"Configuration Error: {e}")
        print("Please check your environment variables in .env file")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        print(f"Ingestion failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest PDF documents into vector database")
    parser.add_argument(
        "--force", 
        action="store_true", 
        help="Force re-ingestion even if document already exists"
    )
    args = parser.parse_args()
    
    ingest_pdf(force_reingest=args.force)