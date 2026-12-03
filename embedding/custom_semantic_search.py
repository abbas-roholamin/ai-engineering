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

def find_closest(query):
    closest_index = 0
    closest_score = -1

    sentences_embeddings = model.encode(sentences)
    query_embeddings = model.encode(query)

    for index, vector in enumerate(sentences_embeddings):
        similarity = util.cos_sim(vector, query_embeddings).item()

        if similarity > closest_score:
            closest_index = index
            closest_score = similarity


    return sentences[closest_index]


def main():
    user_input = input("Share you filling: ")
    result = find_closest(user_input)
    print(result)

if __name__ == "__main__":
    main()