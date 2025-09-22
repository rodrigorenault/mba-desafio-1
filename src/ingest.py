#!/usr/bin/env python3
"""
PDF Ingestion Script for Semantic Search System.
Follows the exact requirements from desafio-requirements.md
"""

import os
import sys
import logging
from typing import List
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


def get_embeddings():
    """Initialize embeddings based on provider configuration."""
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


def ingest_pdf():
    """
    Complete PDF ingestion pipeline following exact requirements:
    1. Load PDF using PyPDFLoader
    2. Split into chunks of 1000 characters with 150 overlap
    3. Generate embeddings
    4. Store in PostgreSQL with pgVector
    """
    try:
        # Validate PDF file exists
        if not os.path.exists(PDF_PATH):
            raise FileNotFoundError(f"PDF file not found: {PDF_PATH}")
        
        logger.info(f"Starting PDF ingestion: {PDF_PATH}")
        
        # Step 1: Load PDF using PyPDFLoader (as required)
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
        
        # Step 3: Initialize embeddings
        logger.info("Initializing embeddings...")
        embeddings = get_embeddings()
        
        # Step 4: Store in PostgreSQL with pgVector
        logger.info("Storing chunks in PostgreSQL with pgVector...")
        vector_store = PGVector(
            embeddings=embeddings,
            collection_name="documents",
            connection=DATABASE_URL,
            use_jsonb=True,
        )
        
        # Add documents to vector store
        vector_store.add_documents(chunks)
        
        logger.info(f"✅ PDF ingestion completed successfully!")
        logger.info(f"📊 Processed {len(documents)} pages into {len(chunks)} chunks")
        print(f"✅ PDF ingestion completed: {PDF_PATH}")
        print(f"📊 {len(chunks)} chunks stored in database")
        
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        print(f"❌ Error: {e}")
        sys.exit(1)
    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        print(f"❌ Configuration Error: {e}")
        print("Please check your environment variables in .env file")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        print(f"❌ Ingestion failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    ingest_pdf()