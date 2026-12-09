"""Interface locale : py -3.12 -m streamlit run app.py"""
import hashlib
import os
from io import BytesIO
from pathlib import Path

import streamlit as st


def build_engine(data, key):
    # The bundled cache can be owned by the installer on Streamlit Cloud.
    cache = Path(os.environ.setdefault("NLTK_DATA", str(Path.home() / "nltk_data")))
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)

    from llama_index.core import Document, PromptTemplate, VectorStoreIndex
    from llama_index.embeddings.cohere import CohereEmbedding
    from llama_index.llms.cohere import Cohere
    from llama_index.postprocessor.cohere_rerank import CohereRerank
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(data))
    docs = []
    for number, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(Document(text=text, metadata={"page": number}))
    if not docs:
        raise NoTextError
    embedding = CohereEmbedding(cohere_api_key=key, model_name="embed-multilingual-v3.0")
    index = VectorStoreIndex.from_documents(docs, embed_model=embedding)
    return index.as_query_engine(
        llm=Cohere(api_key=key, model="command-a-03-2025"),
        similarity_top_k=12,
        node_postprocessors=[CohereRerank(api_key=key, model="rerank-v3.5", top_n=4)],
        response_mode="compact",
        text_qa_template=PromptTemplate(
            "Réponds en français uniquement avec les extraits suivants. "
            "Cite les pages disponibles. Si la réponse manque, dis-le.\n"
            "{context_str}\nQuestion : {query_str}\nRéponse :"
        ),
    )


class NoTextError(ValueError):
    pass


def render(message):
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        if message.get("sources"):
            with st.expander("Vérifier les passages du PDF"):
                for page, excerpt in message["sources"]:
                    st.caption(f"PAGE {page}")
                    st.text(excerpt)


TITLE = "Chat with your document by boaz"
st.set_page_config(page_title=TITLE, layout="centered")
key = os.getenv("COHERE_API_KEY", "").strip()
if not key:
    try:
        key = st.secrets["COHERE_API_KEY"].strip()
    except (FileNotFoundError, KeyError):
        st.error("Le service documentaire n’est pas configuré sur ce serveur.")
        st.stop()
state = st.session_state
with st.sidebar:
    st.header("Votre document")
    uploaded = st.file_uploader("Choisir un PDF", type=["pdf"])
    data = uploaded.getvalue() if uploaded is not None else b""
    identity = (hashlib.sha256(data).digest(), hashlib.sha256(key.encode()).digest())
    if state.get("identity") != identity:
        state.update(identity=identity, engine=None, messages=[])
    st.caption("Analyser envoie le texte du PDF à Cohere. Vos questions lui seront aussi transmises.")
    if st.button("Analyser le PDF", type="primary", disabled=not (key and data) or state.engine is not None):
        try:
            with st.spinner("Lecture et indexation du PDF…"):
                state.engine = build_engine(data, key)
        except NoTextError:
            st.error("Aucun texte lisible. Utilisez un PDF avec du texte sélectionnable.")
        except Exception as exc:
            st.error(f"Analyse impossible ({type(exc).__name__}). Vérifiez le PDF, la clé et le quota Cohere.")
    if state.engine is not None:
        st.success("Document prêt.")
        if st.button("Effacer la conversation"):
            state.messages = []

st.title(TITLE)
st.write("Interrogez un document et retrouvez les passages qui étayent chaque réponse.")
if state.engine is None:
    st.info("Choisissez votre PDF dans la barre latérale, puis cliquez sur « Analyser le PDF ».")
else:
    st.caption(f"Document actif : {uploaded.name}")
for message in state.messages:
    render(message)

if question := st.chat_input("Votre question sur le PDF", disabled=state.engine is None):
    message = {"role": "user", "text": question}
    state.messages.append(message)
    render(message)
    try:
        with st.spinner("Recherche des passages et rédaction…"):
            answer = state.engine.query(question)
        message = {"role": "assistant", "text": str(answer), "sources": [
            (source.node.metadata["page"], source.node.get_content())
            for source in answer.source_nodes
        ]}
        state.messages.append(message)
        render(message)
    except Exception as exc:
        st.error(f"Réponse indisponible ({type(exc).__name__}). Vérifiez votre connexion et votre quota.")
