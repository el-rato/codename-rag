import os, time
from dotenv import load_dotenv
import pymupdf
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


load_dotenv()


#pdf parsing

pdf_path = "data/raw/---.pdf"
doc = pymupdf.open(pdf_path)
print(f"[pdf]{doc.page_count} pages")
print(f"[pdf] page 1 preview: {doc[0].get_text()[:200]!r}")

#Embeddings

t = time.time()
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
texts = ["Revenue grew 12% year on year.",
         "The board declared a final dividend.",
         "Sales increased compared to last year."]
emb = model.encode(texts, normalize_embeddings=True)
print(f"[embed] shape={emb.shape}, time={time.time()-t:.1f}s")

#Vector search
index = faiss.IndexFlatIP(emb.shape[1])
index.add(emb.astype(np.float32))
q = model.encode(["How much did revenue go up?"], normalize_embeddings=True)
scores, ids = index.search(q.astype(np.float32), k=3)

for s, i in zip(scores[0], ids[0]):
    print(f"[faiss]{s:.3f} {texts[i]}")


#LLM Call

from groq import Groq

client = Groq(api_key=os.environ["GROQ_API_KEY"])
resp = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": "Reply with exactly: LLM OK"}],
)
print(f"[llm]{resp.choices[0].message.content}")