from transformers import pipeline

class Analyzer:
    def __init__(self):
        self.pipe = pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")

    def analyze(self, text):
        labels = ['positive','negative','neutral']
        result =  self.pipe(text, candidate_labels=labels)

        return result

def main():
    analyzer = Analyzer()

    user_input = input("Share your comment: ")
    sentiment = analyzer.analyze(user_input)
    print(sentiment)

if __name__ == "__main__":
    main()
