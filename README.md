# Desafio MBA Engenharia de Software com IA - Full Cycle

## Ingestão e Busca Semântica com LangChain e PostgreSQL

### 🎯 Objetivo

Este software é capaz de:

1. **Ingestão:** Ler um arquivo PDF e salvar suas informações em um banco de dados PostgreSQL com extensão **pgVector**.
2. **Busca:** Permitir que o usuário faça perguntas via **linha de comando (CLI)** e receba respostas baseadas apenas no conteúdo do PDF.

### 📋 Pré-requisitos

- Python 3.8 ou superior
- Docker e Docker Compose
- Chave da API OpenAI ou Google AI

### 🚀 Como executar a solução

#### 1. Configuração do Ambiente

```bash
# Criar e ativar ambiente virtual
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate     # Windows

# Instalar dependências
pip install -r requirements.txt
```

#### 2. Configurar Variáveis de Ambiente

```bash
# Copiar arquivo de exemplo
cp .env.example .env

# Editar arquivo .env com suas chaves de API
nano .env  # ou seu editor preferido
```

Configurações necessárias no arquivo `.env`:

```bash
# Escolha o provedor: 'openai' ou 'gemini'
EMBEDDING_PROVIDER=openai

# Para OpenAI
OPENAI_API_KEY=sua_chave_openai_aqui

# Para Gemini (alternativo)
GOOGLE_API_KEY=sua_chave_google_aqui

# Caminho do PDF
PDF_PATH=document.pdf

# URL do banco de dados
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/rag
```

#### 3. Subir o banco de dados

```bash
docker compose up -d
```

Aguarde o banco de dados inicializar completamente (cerca de 30 segundos).

#### 4. Executar ingestão do PDF

```bash
python src/ingest.py
```

Este comando irá:
- Calcular hash SHA256 do arquivo PDF para detecção de duplicatas
- Verificar se o documento já foi processado anteriormente
- Carregar o arquivo PDF especificado em `PDF_PATH` (se não for duplicata)
- Dividir o texto em chunks de 1000 caracteres com overlap de 150
- Gerar embeddings usando o modelo configurado
- Armazenar os vetores no PostgreSQL com pgVector

**Prevenção de Duplicatas:**
O sistema automaticamente detecta se um PDF já foi processado e pula a ingestão para evitar dados duplicados.

```bash
# Forçar re-ingestão mesmo se o arquivo já foi processado
python src/ingest.py --force
```

**Opções disponíveis:**
- `--force`: Força a re-ingestão mesmo se o documento já existir no banco

#### 5. Rodar o chat

```bash
python src/chat.py
```

### 💬 Exemplos de Uso

```
💬 Faça sua pergunta: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: O faturamento foi de 10 milhões de reais.

---

💬 Faça sua pergunta: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
```

### 🔧 Comandos Disponíveis no Chat

- `help` - Mostra ajuda
- `sair`, `quit`, `exit` - Encerra o programa
- Qualquer pergunta em linguagem natural sobre o documento

### Configuração de Provedores

#### OpenAI (Recomendado)
- **Embeddings:** `text-embedding-3-small`
- **LLM:** `gpt-4o-mini`

#### Google Gemini (Alternativo)
- **Embeddings:** `models/embedding-001`
- **LLM:** `gemini-1.5-flash`

### Tecnologias Utilizadas

- **Linguagem:** Python
- **Framework:** LangChain
- **Banco de dados:** PostgreSQL + pgVector
- **Containerização:** Docker & Docker Compose
- **Processamento de PDF:** PyPDFLoader
- **Chunking:** RecursiveCharacterTextSplitter (1000 chars, 150 overlap)
- **Busca:** similarity_search_with_score (k=10)

### Estrutura do Projeto

```
├── docker-compose.yml    # Configuração PostgreSQL + pgVector
├── requirements.txt      # Dependências Python
├── .env.example         # Template de variáveis de ambiente
├── src/
│   ├── ingest.py        # Script de ingestão do PDF
│   ├── search.py        # Script de busca semântica
│   └── chat.py          # Interface CLI para usuário
├── document.pdf         # PDF para ingestão
└── README.md           # Este arquivo
```

### 🐛 Solução de Problemas

#### Erro de conexão com banco de dados
```bash
# Verificar se o banco está rodando
docker compose ps

# Reiniciar o banco
docker compose down
docker compose up -d
```

#### Erro de API Key
- Verifique se a chave está correta no arquivo `.env`
- Certifique-se de que a chave tem permissões adequadas
- Verifique se o provedor está configurado corretamente

#### Erro no processamento do PDF
- Verifique se o arquivo `document.pdf` existe
- Certifique-se de que o PDF não está corrompido
- Tente com um PDF diferente

#### Problemas de memória com PDFs grandes
- Reduza o `chunk_size` no código
- Processe o PDF em seções menores
- Aumente a memória disponível para o Docker

### Funcionamento Técnico

1. **Ingestão:**
   - Calcula hash SHA256 do arquivo PDF
   - Verifica duplicatas no banco de dados
   - Carrega PDF com PyPDFLoader (se não for duplicata)
   - Divide em chunks de 1000 caracteres (overlap 150)
   - Adiciona metadata (hash, caminho, nome do arquivo) a cada chunk
   - Gera embeddings com modelo configurado
   - Armazena no PostgreSQL com pgVector

2. **Prevenção de Duplicatas:**
   - Cada arquivo é identificado por seu hash SHA256
   - Sistema verifica automaticamente se já foi processado
   - Pula ingestão se duplicata for detectada
   - Opção `--force` permite re-ingestão forçada

3. **Busca:**
   - Vetoriza a pergunta do usuário
   - Busca 10 resultados mais similares (k=10)
   - Monta contexto com os resultados
   - Gera resposta usando LLM com prompt específico

4. **Regras de Resposta:**
   - Responde apenas com base no contexto fornecido
   - Para perguntas fora do contexto: "Não tenho informações necessárias para responder sua pergunta."
   - Nunca inventa informações ou usa conhecimento externo

### 📝 Logs e Debugging

Para ver logs detalhados:
```bash
# Definir nível de log
export LOG_LEVEL=DEBUG

# Executar com logs
python src/chat.py 2>&1 | tee app.log
```

### 🔄 Ordem de Execução (Resumo)

1. `docker compose up -d` - Subir banco de dados
2. `python src/ingest.py` - Executar ingestão
3. `python src/chat.py` - Iniciar chat

---

**Desenvolvido seguindo as especificações exatas do desafio MBA IA - Full Cycle**
