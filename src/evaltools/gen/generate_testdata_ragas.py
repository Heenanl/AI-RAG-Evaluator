"""
Generate test QA pairs from your Azure Search index using RAGAS TestsetGenerator.

Requirements (install once):
    pip install ragas langchain-openai langchain-core

Usage:
    python generate_testdata_ragas.py

Output:
    example_input/qa_ragas.jsonl  ({"question": "...", "truth": "..."} per line)

Environment variables (from .env):
    AZURE_OPENAI_ENDPOINT           - your Azure OpenAI endpoint
    AZURE_OPENAI_EVAL_DEPLOYMENT    - your chat model deployment (e.g. gpt-4.1)
    AZURE_OPENAI_KEY                - (optional) API key; omit to use azd CLI credentials
    AZURE_OPENAI_TENANT_ID          - tenant for azd CLI login (e.g. 8a3ec319-...)
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT - embedding model deployment (e.g. text-embedding-ada-002)
    AZURE_SEARCH_ENDPOINT           - your Azure Search endpoint (https://xxx.search.windows.net)
    AZURE_SEARCH_INDEX              - your index name
    AZURE_SEARCH_KEY                - your search API key
"""

import json
import logging
import os
from pathlib import Path

import dotenv
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient

dotenv.load_dotenv(override=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("ragas-gen")

# ── Config ──────────────────────────────────────────────────────────────────

SEARCH_FILTER = "bron eq 'wbvsv'"   # Change or set to None for no filter
MAX_DOCS = 200                        # Max documents to pull from search
TESTSET_SIZE = 50                     # Number of QA pairs to generate
OUTPUT_FILE = Path("example_input/qa_ragas.jsonl")
API_VERSION = "2024-02-01"            # Azure OpenAI API version


# ── Step 1: Build Azure OpenAI LLM and Embeddings for RAGAS ─────────────────

def build_llm_and_embeddings():
    from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    azure_endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
    chat_deployment = os.environ["AZURE_OPENAI_EVAL_DEPLOYMENT"]
    embed_deployment = os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-ada-002")
    api_key = os.environ.get("AZURE_OPENAI_KEY") or None

    if api_key:
        logger.info("Using Azure OpenAI with API key")
        llm = AzureChatOpenAI(
            azure_endpoint=azure_endpoint,
            azure_deployment=chat_deployment,
            api_key=api_key,
            api_version=API_VERSION,
        )
        embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=azure_endpoint,
            azure_deployment=embed_deployment,
            api_key=api_key,
            api_version=API_VERSION,
        )
    else:
        from azure.identity import AzureDeveloperCliCredential, get_bearer_token_provider
        logger.info("Using Azure Developer CLI Credential for OpenAI auth")
        tenant_id = os.environ.get("AZURE_OPENAI_TENANT_ID")
        credential = AzureDeveloperCliCredential(tenant_id=tenant_id, process_timeout=60)
        token_provider = get_bearer_token_provider(credential, "https://cognitiveservices.azure.com/.default")
        llm = AzureChatOpenAI(
            azure_endpoint=azure_endpoint,
            azure_deployment=chat_deployment,
            azure_ad_token_provider=token_provider,
            api_version=API_VERSION,
        )
        embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=azure_endpoint,
            azure_deployment=embed_deployment,
            azure_ad_token_provider=token_provider,
            api_version=API_VERSION,
        )

    return LangchainLLMWrapper(llm), LangchainEmbeddingsWrapper(embeddings)


# ── Step 2: Pull document chunks from Azure Search ───────────────────────────

def load_chunks_from_search() -> list:
    from langchain_core.documents import Document

    logger.info("Connecting to Azure Search index '%s'", os.environ.get("AZURE_SEARCH_INDEX"))
    search_client = SearchClient(
        endpoint=os.environ["AZURE_SEARCH_ENDPOINT"],
        index_name=os.environ["AZURE_SEARCH_INDEX"],
        credential=AzureKeyCredential(os.environ["AZURE_SEARCH_KEY"]),
    )

    chunks = []
    results = search_client.search(
        search_text="*",
        filter=SEARCH_FILTER,
        select=["id", "content", "titel", "bron", "url"],
        top=MAX_DOCS,
    )

    for doc in results:
        content = doc.get("content", "").strip()
        if not content:
            continue
        chunks.append(
            Document(
                page_content=content,
                metadata={
                    "source": doc.get("url") or doc.get("titel") or doc.get("id", ""),
                    "titel": doc.get("titel", ""),
                    "bron": doc.get("bron", ""),
                },
            )
        )

    logger.info("Loaded %d document chunks from Azure Search", len(chunks))
    return chunks


# ── Step 3: Generate QA pairs with RAGAS ─────────────────────────────────────

def generate_testset(llm, embeddings, chunks: list) -> list[dict]:
    from ragas.testset.synthesizers.generate import TestsetGenerator

    logger.info("Initialising RAGAS TestsetGenerator")
    generator = TestsetGenerator(llm=llm, embedding_model=embeddings)

    logger.info("Generating %d QA pairs from %d chunks...", TESTSET_SIZE, len(chunks))
    testset = generator.generate_with_chunks(chunks=chunks, testset_size=TESTSET_SIZE)

    df = testset.to_pandas()
    logger.info("Generated %d QA pairs", len(df))

    qa_pairs = []
    for _, row in df.iterrows():
        question = str(row.get("user_input", "")).strip()
        truth = str(row.get("reference", "")).strip()
        if question and truth:
            qa_pairs.append({"question": question, "truth": truth})

    return qa_pairs


# ── Step 4: Save to JSONL ─────────────────────────────────────────────────────

def save_jsonl(qa_pairs: list[dict], output_file: Path):
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        for item in qa_pairs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logger.info("Saved %d QA pairs to %s", len(qa_pairs), output_file)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("=== RAGAS Testset Generation ===")

    llm, embeddings = build_llm_and_embeddings()
    chunks = load_chunks_from_search()

    if not chunks:
        logger.error("No chunks loaded — check AZURE_SEARCH_ENDPOINT, AZURE_SEARCH_INDEX, SEARCH_FILTER")
        raise SystemExit(1)

    qa_pairs = generate_testset(llm, embeddings, chunks)
    save_jsonl(qa_pairs, OUTPUT_FILE)

    logger.info("Done! Use this file in your eval config:")
    logger.info('  "testdata_path": "%s"', OUTPUT_FILE)
