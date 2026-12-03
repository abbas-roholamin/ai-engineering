import dotenv
from sentence_transformers import SentenceTransformer, util

dotenv.load_dotenv()

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

sentences = [
    "That is a happy person",
    "That is a happy dog",
    "That is a very happy person",
    "Today is a sunny day"
]


def main():
    user_input = input("Share you filling: ")

    sentences_embeddings = model.encode(sentences)
    query_embeddings = model.encode(user_input)

    result = util.semantic_search(query_embeddings,sentences_embeddings, top_k=1)

    print(sentences[result[0][0]['corpus_id']])

if __name__ == "__main__":
    main()