import faiss
import numpy as np

# model is loaded only when first needed, not at server startup
_model = None

def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


# convert text chunks into vectors and store in a searchable index
def create_search_index(chunks):
    model = get_model()
    embeddings = model.encode(chunks, show_progress_bar=False)
    embeddings = np.array(embeddings).astype("float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    return index


# find the most relevant chunks for a given question
def find_relevant_chunks(question, chunks, index, top_k=10):
    model = get_model()
    question_vector = model.encode([question])
    question_vector = np.array(question_vector).astype("float32")

    top_k = min(top_k, len(chunks))
    _, indices = index.search(question_vector, top_k)

    results = []
    for i in indices[0]:
        if i < len(chunks):
            results.append(chunks[i])

    return results
