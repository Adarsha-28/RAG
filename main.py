import re
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline



# 1. Load models
print("Loading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

print("Loading answer generation model...")
answer_model = pipeline(
    "text2text-generation",
    model="google/flan-t5-base"
)


# 2. Upload PDF in Colab
print("Upload your PDF:")
uploaded = files.upload()

pdf_path = next(iter(uploaded))
print("Uploaded file:", pdf_path)


# 3. Read PDF
def read_pdf(pdf_path):
    reader = PdfReader(pdf_path)

    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""

    if not text.strip():
        raise ValueError("No readable text found. The PDF may be scanned.")

    return text


# 4. Split text into chunks
def split_text(text, chunk_size=500, overlap=50):
    text = re.sub(r"\s+", " ", text).strip()

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


# 5. Create embeddings
def create_embeddings(chunks):
    return embedding_model.encode(chunks)


# 6. Retrieve chunks using cosine similarity
def retrieve_chunks(question, chunks, chunk_embeddings, top_k=3):
    question_embedding = embedding_model.encode([question])

    similarities = cosine_similarity(
        question_embedding,
        chunk_embeddings
    )[0]

    best_indices = np.argsort(similarities)[::-1][:top_k]

    return [chunks[index] for index in best_indices]


# 7. Generate answer from retrieved chunks
def generate_answer(question, retrieved_chunks):
    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
Answer the question using only the context below.
If the answer is not found in the context, say you could not find it in the PDF.

Context:
{context}

Question:
{question}

Answer:
"""

    result = answer_model(
        prompt,
        max_new_tokens=150,
        do_sample=False
    )

    return result[0]["generated_text"]


# 8. Run the RAG pipeline
print("\nReading PDF...")
text = read_pdf(pdf_path)

print("Splitting text into chunks...")
chunks = split_text(text)
print("Number of chunks:", len(chunks))

print("Creating embeddings...")
chunk_embeddings = create_embeddings(chunks)

print("\nPDF is ready. Ask questions about it.")
print("Type 'exit' to stop.\n")

while True:
    question = input("Your question: ")

    if question.lower().strip() == "exit":
        print("Finished.")
        break

    retrieved_chunks = retrieve_chunks(
        question,
        chunks,
        chunk_embeddings
    )

    answer = generate_answer(question, retrieved_chunks)

    print("\nAnswer:")
    print(answer)
    print("\n" + "-" * 50)