import os
import json
import re
from dotenv import load_dotenv
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from PIL import Image
import pytesseract

load_dotenv()

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"  # adjust path if needed

embeddings = HuggingFaceEmbeddings(model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
llm = OllamaLLM(model=os.getenv("OLLAMA_MODEL", "phi3:mini"))

DB_PATH = "faiss_index"

# Simple mapping rules (you can expand this a lot)
MODULE_MAPPING = {
    "Hardware": ["antenna", "reader", "tag", "cable", "connector", "metal", "interference"],
    "Software": ["protocol", "firmware", "middleware", "sdk", "api"],
    "Protocols": ["epc gen2", "iso 18000", "uhf", "hf", "nfc"],
    "Deployment": ["warehouse", "shopfloor", "outdoor", "installation"],
}

def simple_mapping_fallback(text: str) -> dict:
    text_lower = text.lower()
    result = {}
    for module, keywords in MODULE_MAPPING.items():
        if any(kw in text_lower for kw in keywords):
            result["Module"] = module
            break
    return result

def infer_structured_metadata(text: str) -> dict:
    if not text.strip():
        return {}

    prompt = f"""From this RFID engineering text extract structured JSON only:
{{
  "Module": "Hardware|Software|Protocols|Deployment|Integrations|Use Cases|Environments|Other",
  "Submodule": "Readers|Antennas|Tags|Gateways|WMS|ERP|... or unknown",
  "Device": "Reader-X100|GateReader-900|... or unknown",
  "Firmware": "v1.2.3 or unknown",
  "Error_Code": "0xA020 or unknown",
  "Symptom": "tag not reading|interference|collision|... or unknown",
  "Root_Cause": "... or unknown",
  "Resolution": "... or unknown",
  "Status": "Resolved|Open|Pending|Validated|Other"
}}

Text:
{text[:2200]}

Return ONLY valid JSON. No other text."""

    try:
        raw = llm.invoke(prompt).strip()
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()
        inferred = json.loads(raw)
    except:
        inferred = {}

    # Regex fallback for common patterns
    error_match = re.search(r"0x[A-Fa-f0-9]{4}", text)
    if error_match:
        inferred["Error_Code"] = error_match.group(0)

    fw_match = re.search(r"v\d+\.\d+(\.\d+)?", text)
    if fw_match:
        inferred["Firmware"] = fw_match.group(0)

    # Simple rule-based fallback if LLM missed
    fallback = simple_mapping_fallback(text)
    inferred.update(fallback)

    return inferred

def parse_document(file_path: str):
    ext = os.path.splitext(file_path)[1].lower()
    text = ""

    if ext == ".docx":
        text = Docx2txtLoader(file_path).load()[0].page_content
    elif ext == ".pdf":
        text = "\n".join(page.page_content for page in PyPDFLoader(file_path).load())
    elif ext in [".jpg", ".png"]:
        text = pytesseract.image_to_string(Image.open(file_path))
    elif ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

    meta = {"source": file_path, "filename": os.path.basename(file_path)}

    if text.strip():
        inferred = infer_structured_metadata(text)
        meta.update(inferred)

    return text, meta

def build_or_load_index():
    if os.path.exists(DB_PATH):
        return FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)

    docs = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)

    for root, _, files in os.walk("data/raw_docs"):
        for file in files:
            path = os.path.join(root, file)
            text, meta = parse_document(path)
            if text.strip():
                chunks = splitter.split_text(text)
                for chunk in chunks:
                    docs.append({"page_content": chunk, "metadata": meta})

    if not docs:
        print("No documents found.")
        return None

    vectorstore = FAISS.from_texts(
        [d["page_content"] for d in docs],
        embeddings,
        metadatas=[d["metadata"] for d in docs]
    )
    vectorstore.save_local(DB_PATH)
    print(f"Index built with {len(docs)} chunks.")
    return vectorstore

def get_qa_chain(vectorstore):
    prompt = PromptTemplate.from_template(
        """You are an expert RFID engineer assistant. Answer ONLY using the provided context from the company's knowledge base.
Do NOT add external knowledge. If not in context, say: "Not found in KB - please add the solution."

Context:
{context}

Question: {question}

Answer in clear engineer-friendly format:
• Symptom / Issue:
• Root Cause:
• Resolution Steps:
• Related Modules / Links:"""
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    chain = (
        {"context": retriever | (lambda docs: "\n\n".join(d.page_content for d in docs)),
         "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    def query_func(q):
        answer = chain.invoke(q)
        sources = retriever.invoke(q)
        return {"result": answer, "source_documents": sources}

    return query_func