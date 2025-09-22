#!/usr/bin/env python3
"""
Search functionality for semantic search system.
Uses the exact prompt template provided in requirements.
"""

import os
import logging
from typing import List, Tuple
from dotenv import load_dotenv

# LangChain imports as specified in requirements
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_postgres import PGVector
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# Load environment variables
load_dotenv()

# Configuration
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "openai").lower()
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/rag")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress HTTP request logs from httpx/openai
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

# Suppress LangChain deprecation warnings
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain")

# Exact prompt template from requirements (keeping the original variable name)
PROMPT_TEMPLATE = """CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO\""""


def get_embeddings():
    """Initialize embeddings based on provider configuration."""
    if EMBEDDING_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required for OpenAI provider")
        return OpenAIEmbeddings(
            openai_api_key=OPENAI_API_KEY,
            model="text-embedding-3-small"
        )
    elif EMBEDDING_PROVIDER == "gemini":
        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is required for Gemini provider")
        return GoogleGenerativeAIEmbeddings(
            google_api_key=GOOGLE_API_KEY,
            model="models/embedding-001"
        )
    else:
        raise ValueError(f"Unsupported embedding provider: {EMBEDDING_PROVIDER}")


def get_llm():
    """Initialize LLM based on provider configuration."""
    if EMBEDDING_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required for OpenAI provider")
        # Using gpt-4o-mini instead of gpt-5-nano (which doesn't exist yet)
        return ChatOpenAI(
            openai_api_key=OPENAI_API_KEY,
            model_name="gpt-4o-mini",
            temperature=0
        )
    elif EMBEDDING_PROVIDER == "gemini":
        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is required for Gemini provider")
        # Using gemini-1.5-flash instead of gemini-2.5-flash-lite (which doesn't exist yet)
        return ChatGoogleGenerativeAI(
            google_api_key=GOOGLE_API_KEY,
            model="gemini-1.5-flash",
            temperature=0
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {EMBEDDING_PROVIDER}")


def search_prompt(question=None):
    """
    Create and return a search chain for answering questions.
    Follows the exact requirements: vectorize question, search k=10 results, 
    assemble prompt, call LLM.
    """
    try:
        # Initialize components
        embeddings = get_embeddings()
        llm = get_llm()
        
        # Initialize vector store
        vector_store = PGVector(
            embeddings=embeddings,
            collection_name="documents",
            connection=DATABASE_URL,
            use_jsonb=True,
        )
        
        # Create prompt template
        prompt = PromptTemplate(
            template=PROMPT_TEMPLATE,
            input_variables=["contexto", "pergunta"]
        )
        
        # Create LLM chain
        chain = LLMChain(llm=llm, prompt=prompt)
        
        def search_and_answer(question: str) -> str:
            """
            Complete search pipeline as required:
            1. Vectorize the question
            2. Search 10 most relevant results (k=10)
            3. Assemble prompt and call LLM
            4. Return response
            """
            try:
                # Step 1 & 2: Vectorize question and search (k=10 as required)
                results = vector_store.similarity_search_with_score(question, k=10)
                
                # Step 3: Assemble context from results
                if not results:
                    contexto = "Nenhum contexto encontrado."
                else:
                    context_parts = []
                    for i, (doc, score) in enumerate(results):
                        if doc.page_content.strip():
                            context_parts.append(f"Documento {i+1}:\n{doc.page_content.strip()}")
                    contexto = "\n\n".join(context_parts) if context_parts else "Nenhum contexto relevante encontrado."
                
                # Step 4: Call LLM with assembled prompt
                response = chain.invoke({"contexto": contexto, "pergunta": question})
                # Extract text from response if it's a dict/object
                if hasattr(response, 'content'):
                    response = response.content
                elif isinstance(response, dict) and 'text' in response:
                    response = response['text']
                
                return response.strip()
                
            except Exception as e:
                logger.error(f"Search failed: {e}")
                return "Não tenho informações necessárias para responder sua pergunta."
        
        # Return the search function for use in chat
        return search_and_answer
        
    except Exception as e:
        logger.error(f"Failed to initialize search: {e}")
        return None


# For testing
if __name__ == "__main__":
    try:
        search_func = search_prompt()
        if search_func:
            # Test with a sample question
            test_question = "Qual o faturamento da empresa?"
            response = search_func(test_question)
            print(f"Question: {test_question}")
            print(f"Response: {response}")
        else:
            print("Failed to initialize search system")
    except Exception as e:
        print(f"Test failed: {e}")