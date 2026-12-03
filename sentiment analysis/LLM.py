import dotenv
import os
from openai import OpenAI

dotenv.load_dotenv()


class Analyzer:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("API_KEY"),
            base_url=os.getenv("GROQ_BASE_URL")
        )

        self.model_name = os.getenv("MODEL_NAME")
        self.model_stream = bool(os.getenv("MODEL_STREAM"))

        self.messages = [
            {
                'role':'system',
                'content': "Classify the sentiment of the text as positive, negative, or neutral"
            },
            {
                'role':'user',
                'content':'I love the move'
            },
            {
                'role':'assistant',
                'content':'sentiment: positive'
            },
            {
                'role':'user',
                'content':'Game was so bad'
            },
            {
                'role':'assistant',
                'content':'sentiment: negative'
            },
        ]

    def analyze(self, text):
        response = self.llm.chat.completions.create(
            model=self.model_name,
            messages=[
                *self.messages,
                {
                    'role':'user',
                    'content':text
                }
            ],
            temperature=float(os.getenv("MODEL_TEMPERATURE")),
            max_completion_tokens=int(os.getenv("MODEL_MAX_TOKEN")),
            top_p=int(os.getenv("MODEL_TOP")),
            reasoning_effort=str(os.getenv("MODEL_REASONING_EFFORT")),
            stream=self.model_stream,
            stop=os.getenv("MODEL_STOP")

        )

        return response.choices[0].message.content

def main():
    analyzer = Analyzer()

    user_input = input("Share your comment: ")
    sentiment = analyzer.analyze(user_input)
    print(sentiment)

if __name__ == "__main__":
    main()
