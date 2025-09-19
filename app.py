import os
import streamlit as st
from dotenv import load_dotenv  
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq

# =========================
# 🔑 Load API Keys from .env
# =========================
load_dotenv()  # Reads .env file in project directory

HF_TOKEN = os.getenv("HF_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not HF_TOKEN or not GROQ_API_KEY:
    st.error("⚠️ Missing HF_TOKEN or GROQ_API_KEY in your .env file.")
    st.stop()

# =========================
# ⚙️ Settings
# =========================
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PERSIST_DIR = "db"

# =========================
# 📚 Load Vector DB
# =========================
@st.cache_resource
def load_vectordb():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"token": HF_TOKEN}
    )
    vectordb = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings
    )
    return vectordb

# =========================
# 🤖 Setup LLM with Groq
# =========================
def load_llm():
    return ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model="llama-3.1-8b-instant"
    )

# =========================
# 🔎 Create RetrievalQA
# =========================
def create_qa_chain(vectordb):
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})

    prompt_template = """
    You are an AI assistant 🤖. Use the following context to answer the question.
    If you don’t know the answer, just say “I don’t know” honestly.

    Context:
    {context}

    Question: {question}

    Answer:
    """

    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    llm = load_llm()
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": PROMPT}
    )
    return qa_chain

# =========================
# 🎨 Streamlit UI
# =========================
st.set_page_config(page_title="AI Knowledge Q&A", page_icon="🤖")
st.title("🤖 AI Knowledge Base Chatbot")
st.write("Ask me anything about **AI, ML, NLP, Groq, HuggingFace, or Streamlit**!")

# Load DB + QA Chain
try:
    vectordb = load_vectordb()
    qa_chain = create_qa_chain(vectordb)
except Exception as e:
    st.error("⚠️ Failed to load vector DB or embeddings. Check HF_TOKEN in .env.")
    st.stop()

# User Input
user_q = st.text_input("💬 Ask a question:", "")

if user_q:
    with st.spinner("🤔 Thinking..."):
        try:
            response = qa_chain.invoke(user_q)
            st.success("✅ Answer:")
            st.write(response["result"])
        except Exception as e:
            st.error(f"⚠️ Error while generating answer: {str(e)}")