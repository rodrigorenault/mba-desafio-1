#!/usr/bin/env python3
"""
CLI Chat Interface for Semantic Search System.
Follows the exact requirements for interactive CLI.
"""

import sys
import logging
from search import search_prompt

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """
    Main CLI chat interface following the exact requirements.
    Provides interactive question-answer loop.
    """
    print("🚀 Inicializando sistema de busca semântica...")
    
    # Initialize search chain
    chain = search_prompt()

    if not chain:
        print("❌ Não foi possível iniciar o chat. Verifique os erros de inicialização.")
        print("Verifique se:")
        print("- O banco de dados está rodando (docker compose up -d)")
        print("- As variáveis de ambiente estão configuradas (.env)")
        print("- O PDF foi ingerido (python src/ingest.py)")
        return
    
    print("✅ Sistema inicializado com sucesso!")
    print("\n" + "="*60)
    print("🔍 SISTEMA DE BUSCA SEMÂNTICA COM LANGCHAIN")
    print("="*60)
    print()
    print("📖 Como usar:")
    print("  • Digite sua pergunta sobre o documento PDF")
    print("  • Digite 'sair', 'quit' ou 'exit' para encerrar")
    print("  • Digite 'help' para ver esta mensagem novamente")
    print()
    print("💡 Dica: Faça perguntas específicas sobre o conteúdo do documento")
    print("="*60)
    print()
    
    # Main chat loop
    while True:
        try:
            # Get user input
            user_input = input("💬 Faça sua pergunta: ").strip()
            
            # Handle empty input
            if not user_input:
                print("⚠️  Por favor, digite uma pergunta.")
                continue
            
            # Handle exit commands
            if user_input.lower() in ['sair', 'quit', 'exit', 'q']:
                print("\n👋 Obrigado por usar o sistema de busca semântica!")
                break
            
            # Handle help command
            if user_input.lower() in ['help', 'ajuda', 'h']:
                print("\n📋 AJUDA - SISTEMA DE BUSCA SEMÂNTICA")
                print("-" * 40)
                print("Comandos disponíveis:")
                print("  • help      - Mostra esta mensagem de ajuda")
                print("  • sair      - Encerra o programa")
                print("  • quit      - Encerra o programa")
                print("  • exit      - Encerra o programa")
                print()
                print("Como fazer perguntas:")
                print("  • Seja específico sobre o que deseja saber")
                print("  • Use linguagem natural")
                print("  • Exemplo: 'Qual o faturamento da empresa em 2024?'")
                print("-" * 40)
                continue
            
            # Process question
            print("🔍 Buscando informações...")
            
            try:
                # Get response from search chain
                response = chain(user_input)
                
                # Display formatted response
                print("\n" + "-" * 60)
                print(f"❓ PERGUNTA: {user_input}")
                print(f"💡 RESPOSTA: {response}")
                print("-" * 60)
                print()
                
            except Exception as e:
                logger.error(f"Error processing question: {e}")
                print("\n" + "-" * 60)
                print(f"❓ PERGUNTA: {user_input}")
                print(f"💡 RESPOSTA: Não tenho informações necessárias para responder sua pergunta.")
                print("-" * 60)
                print()
            
        except KeyboardInterrupt:
            print("\n\n👋 Encerrando sistema...")
            break
        except EOFError:
            print("\n\n👋 Encerrando sistema...")
            break
        except Exception as e:
            logger.error(f"Unexpected error in chat loop: {e}")
            print("❌ Erro inesperado. Tente novamente ou digite 'sair' para encerrar.")


if __name__ == "__main__":
    main()