import streamlit as st
import os
import time
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.embeddings import FastEmbedEmbeddings  # ⚡ lightweight and reliable
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# -------------------- Load environment variables --------------------
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# -------------------- Initialize Groq LLM --------------------
llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama-3.3-70b-versatile"  # ✅ latest stable Groq model
)

# -------------------- Prompt Template --------------------
prompt = ChatPromptTemplate.from_template("""
Answer the following question accurately using the provided context.

<context>
{context}
</context>

Question: {input}
""")

# -------------------- Vector Embedding Function --------------------
def create_vector_embedding():
    if "vectors" not in st.session_state:
        # Create folder if missing
        if not os.path.exists("research_paper"):
            os.makedirs("research_paper")
            st.warning("📂 Created empty folder 'research_paper'. Please add PDF files and rerun.")
            return

        # Initialize embeddings (no heavy dependencies)
        st.session_state.embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")

        # Load and process PDFs
        st.session_state.loader = PyPDFDirectoryLoader("research_paper")
        st.session_state.docs = st.session_state.loader.load()

        if not st.session_state.docs:
            st.error("❌ No PDFs found in 'research_paper' folder.")
            return

        # Split text into chunks
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        st.session_state.final_doc = st.session_state.text_splitter.split_documents(st.session_state.docs)

        # Create FAISS vector store
        st.session_state.vectors = FAISS.from_documents(
            st.session_state.final_doc,
            st.session_state.embeddings
        )
        st.success("✅ Vector database created successfully!")

# -------------------- Streamlit UI --------------------
st.set_page_config(page_title="Research Paper Q&A", page_icon="📄", layout="centered")
st.title("📄 Research Paper Q&A with Groq + LangChain")

st.markdown("""
Welcome to the **AI Research Paper Assistant**!  
Upload your research papers (PDFs) into the `research_paper/` folder, create embeddings,  
and then ask any question to get context-aware answers.
""")

# User input
user_prompt = st.text_input("💬 Ask a question about your research papers:")

# Embedding button
if st.button("🚀 Create Vector Embeddings"):
    with st.spinner("Building vector database..."):
        create_vector_embedding()

# Process query
if user_prompt:
    if "vectors" not in st.session_state:
        st.warning("⚠️ Please create vector embeddings first!")
    else:
        document_chain = create_stuff_documents_chain(llm, prompt)
        retriever = st.session_state.vectors.as_retriever(search_kwargs={"k": 3})
        retrieval_chain = create_retrieval_chain(retriever, document_chain)

        with st.spinner("🤔 Thinking..."):
            start = time.process_time()
            response = retrieval_chain.invoke({'input': user_prompt})
            end = time.process_time()

        st.write("⏱️ **Response time:**", round(end - start, 2), "seconds")
        st.subheader("🧠 **Answer:**")
        st.write(response.get('answer', 'No answer generated.'))

        # Show matched context
        with st.expander("📚 View Retrieved Documents"):
            context_docs = response.get('context', [])
            if not context_docs:
                st.info("No context documents retrieved.")
            else:
                for i, doc in enumerate(context_docs):
                    st.markdown(f"**Document {i+1}:**")
                    st.write(doc.page_content[:1000])  # show only first 1000 chars
                    st.write("---")
