"""Interroger un dossier de PDF avec LlamaIndex et Cohere.

Installation :
    py -m pip install llama-index-core llama-index-readers-file pypdf llama-index-llms-cohere llama-index-embeddings-cohere llama-index-postprocessor-cohere-rerank

Definir COHERE_API_KEY dans l'environnement avant de lancer le script.
Les textes des documents et la question sont transmis a Cohere.
"""

import argparse
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dossier", type=Path, help="Dossier contenant les PDF")
    parser.add_argument("question", nargs="?", default="What exactly is DSPy?")
    parser.add_argument("--modele", default="command-a-03-2025",
                        help="Identifiant du modele de generation Cohere")
    args = parser.parse_args()

    if not args.dossier.is_dir():
        parser.error(f"Dossier introuvable : {args.dossier}")
    pdfs = sorted(p for p in args.dossier.rglob("*")
                  if p.is_file() and p.suffix.lower() == ".pdf")
    if not pdfs:
        parser.error("Aucun fichier PDF dans ce dossier ou ses sous-dossiers.")
    key = os.environ.get("COHERE_API_KEY", "").strip()
    if not key:
        parser.error("La variable COHERE_API_KEY doit contenir votre cle Cohere.")

    from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
    from llama_index.core import get_response_synthesizer
    from llama_index.core.schema import QueryBundle
    from llama_index.embeddings.cohere import CohereEmbedding
    from llama_index.llms.cohere import Cohere
    from llama_index.postprocessor.cohere_rerank import CohereRerank

    docs = SimpleDirectoryReader(input_files=pdfs, raise_on_error=True).load_data()
    if not any(doc.text.strip() for doc in docs):
        parser.error("Aucun texte lisible dans les PDF. Verifiez si un OCR est necessaire.")

    embed = CohereEmbedding(cohere_api_key=key, model_name="embed-english-v3.0")
    index = VectorStoreIndex.from_documents(docs, embed_model=embed, show_progress=True)
    query = QueryBundle(args.question)
    nodes = index.as_retriever(similarity_top_k=20).retrieve(query)
    if not nodes:
        parser.exit(1, "Aucun passage trouve.\n")

    for model in ("rerank-v3.5", "rerank-english-v3.0"):
        try:
            reranker = CohereRerank(api_key=key, model=model, top_n=10)
            nodes = reranker.postprocess_nodes(nodes, query_bundle=query)
            break
        except Exception as exc:
            print(f"Reclassement {model} indisponible ({type(exc).__name__}).",
                  file=sys.stderr)
    else:
        print("Utilisation des passages sans reclassement.", file=sys.stderr)
        nodes = nodes[:10]

    for model in dict.fromkeys((args.modele, "command-r-08-2024")):
        try:
            llm = Cohere(api_key=key, model=model, max_tokens=1000)
            response = get_response_synthesizer(llm=llm).synthesize(query, nodes=nodes)
            print(response)
            return
        except Exception as exc:
            print(f"Generation avec {model} impossible ({type(exc).__name__}).",
                  file=sys.stderr)
    parser.exit(1, "Verifiez la connexion, le quota et les modeles accessibles avec votre cle.\n")


if __name__ == "__main__":
    main()
