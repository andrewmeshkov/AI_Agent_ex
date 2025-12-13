from sentence_transformers import SentenceTransformer
from huggingface_hub import login

"""Для использования этого варианта следует написать свой токен в функцию выше, для доступа к модели"""

model = SentenceTransformer("google/embeddinggemma-300m")

def get_embedding_from_gemma(text):
    return model.encode_query(text)

def get_match_n_best(embedding, texts, n=1):
    return list(sorted(texts, key=lambda text: model.similarity(embedding, get_embedding_from_gemma(text)).item(), reverse=True))[:n] # Тут считается косинусное рассотояние
