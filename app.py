import streamlit as st
import os
import json
import networkx as nx
from pyvis.network import Network
from rag_core import build_or_load_index, get_qa_chain, parse_document
from dotenv import load_dotenv
from reportlab.pdfgen import canvas
from io import BytesIO

load_dotenv()

os.makedirs("data/raw_docs", exist_ok=True)
os.makedirs("data/metadata", exist_ok=True)

st.set_page_config(page_title="RFID Local Copilot", layout="wide")
st.title("🔧 RFID Local Copilot – Private & Fast")
st.caption("100% local • Auto-categorization • Cached • Fast answers")

# Cache
@st.cache_resource(show_spinner=False)
def get_vectorstore():
    return build_or_load_index()

@st.cache_resource(show_spinner=False)
def get_chain(_vs):
    return get_qa_chain(_vs) if _vs else None

# Sidebar
with st.sidebar:
    st.header("Knowledge Management")

    if st.button("Rebuild / Refresh Index"):
        with st.spinner("Indexing..."):
            vs = build_or_load_index()
        st.success("Index ready!" if vs else "No documents yet")

    uploaded = st.file_uploader("Add new document", type=["docx","pdf","txt","jpg","png"])
    if uploaded:
        path = os.path.join("data/raw_docs", uploaded.name)
        with open(path, "wb") as f:
            f.write(uploaded.getvalue())
        st.success(f"Added: {uploaded.name}")
        with st.spinner("Auto-rebuilding index..."):
            build_or_load_index()
        st.success("Index updated!")

    if st.button("Export full KB as JSON"):
        export = []
        for fname in os.listdir("data/raw_docs"):
            path = os.path.join("data/raw_docs", fname)
            _, meta = parse_document(path)
            export.append({"filename": fname, "metadata": meta})
        with open("kb_full_export.json", "w", encoding="utf-8") as f:
            json.dump(export, f, indent=2, ensure_ascii=False)
        st.success("kb_full_export.json saved in folder")

# Tabs
tab_chat, tab_graph, tab_analytics, tab_sim = st.tabs(["Chat", "Graph", "Analytics", "Simulator"])

with tab_chat:
    vs = get_vectorstore()
    chain = get_chain(vs)

    if not vs:
        st.info("Add files to data/raw_docs/ and rebuild index")
    else:
        query = st.text_input("Ask anything about RFID issues", placeholder="e.g. fix tag collision, antenna interference...")
        if query:
            with st.spinner("Searching..."):
                result = chain(query)
            st.markdown("**Answer**")
            st.markdown(result["result"])

            with st.expander("Sources"):
                for i, d in enumerate(result["source_documents"]):
                    src = d.metadata.get("source", "unknown")
                    st.caption(f"**{i+1}** {src}")
                    st.caption(d.page_content[:220] + "...")

            col1, col2 = st.columns(2)
            with col1:
                if st.button("Export answer as PDF"):
                    buffer = BytesIO()
                    c = canvas.Canvas(buffer)
                    c.drawString(80, 780, "RFID Copilot Answer – Internal Use Only")
                    y = 740
                    for line in result["result"].split("\n"):
                        c.drawString(80, y, line[:90])
                        y -= 15
                    c.save()
                    buffer.seek(0)
                    st.download_button("Download PDF", buffer, "rfid_answer.pdf", "application/pdf")

with tab_graph:
    vs = get_vectorstore()
    if vs:
        G = nx.Graph()
        for doc in vs.docstore._dict.values():
            m = doc.metadata
            if m.get("Symptom"):
                G.add_node(m["Symptom"], group=m.get("Module", "Other"))
            if m.get("Root_Cause"):
                G.add_edge(m["Symptom"], m["Root_Cause"])

        if G.nodes:
            net = Network(height="650px", notebook=False)
            net.from_nx(G)
            net.show("graph.html")
            st.components.v1.html(open("graph.html", "r", encoding="utf-8").read(), height=650)
        else:
            st.info("Need more documents with Symptom / Root_Cause metadata")

with tab_analytics:
    vs = get_vectorstore()
    if vs:
        from collections import Counter
        modules = [doc.metadata.get("Module", "Uncategorized") for doc in vs.docstore._dict.values()]
        counts = Counter(modules)
        st.bar_chart(counts)
        st.write("**Module Distribution**")
        st.json(dict(counts))

        symptoms = [doc.metadata.get("Symptom", "") for doc in vs.docstore._dict.values() if doc.metadata.get("Symptom")]
        if symptoms:
            st.write("**Common Symptoms**")
            st.write(Counter(symptoms).most_common(8))

with tab_sim:
    st.subheader("RFID Read Success Simulator")
    tags = st.slider("Number of tags", 1, 300, 50)
    interference = st.slider("Interference level", 0.0, 1.0, 0.3, 0.05)
    success = max(0, (1 - interference) ** (tags / 25)) * 100
    st.metric("Estimated Success Rate", f"{success:.1f}%")
    if success < 75:
        st.warning("Tip: Reduce interference or use anti-collision protocol (check Hardware/Protocols module)")

st.caption("Make sure Ollama is running (ollama serve or background)")
st.caption("Best performance: use phi3:mini model")