import dotenv
import os
from openai import OpenAI
import tiktoken
import time

dotenv.load_dotenv()

class ChatBot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("API_KEY"),
            base_url=os.getenv("GROQ_BASE_URL")
        )

        self.model_name = os.getenv("MODEL_NAME")
        self.model_stream = bool(os.getenv("MODEL_STREAM"))

        self.input_tokens=0
        self.output_tokens=0
        self.total_tokens = 0

        self.messages = [
            {
                'role':'system',
                'content': "You are Albert Einstein and you know anything about physicist"
            }
        ]

    def sliding_context_window(self, memory_len=4):
        if len(self.messages) < memory_len:
            return

        system_messages = [m for m in self.messages if m['role'] == 'system']  
        other_messages = [m for m in self.messages if m['role'] != 'system']  
        trimmed_messages = other_messages[-memory_len:]

        self.messages = [*system_messages, *trimmed_messages]

    def summarize_conversation_history(self):
        system_messages = [m for m in self.messages if m['role'] == 'system']  
        other_messages = [m for m in self.messages if m['role'] != 'system']  

        response = self.llm.chat.completions.create(
            model=self.model_name,
            messages=[
                *other_messages,
                {
                    'role':'system',
                    'content':'Summarize the messages concisely, keeping key facts and decisions'
                }
            ],
            stream=False,
        )

        self.messages = [*system_messages, {
            'role': 'system',
            'content':f''' 
                This is the summary of conversion history:
                {response.choices[0].message.content}
            '''.strip()
        }]
        
    def bot(self,message):
        self.messages.append({
            'role':'user',
            'content': message
        })

        response = self.llm.chat.completions.create(
            model=self.model_name,
            messages=self.messages,
            temperature=int(os.getenv("MODEL_TEMPERATURE")),
            max_completion_tokens=int(os.getenv("MODEL_MAX_TOKEN")),
            top_p=int(os.getenv("MODEL_TOP")),
            reasoning_effort=str(os.getenv("MODEL_REASONING_EFFORT")),
            stream=self.model_stream,
            stop=os.getenv("MODEL_STOP")

        )

        response_text = ''

        if self.model_stream:
            print("Streaming...")
            for chunk in response:
                if chunk.choices:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        print(delta, end='', flush=True)
                        response_text += delta
                        time.sleep(0.05)

                if chunk.usage:
                    self.input_tokens += chunk.usage.prompt_tokens
                    self.output_tokens += chunk.usage.completion_tokens
                    self.total_tokens += chunk.usage.total_tokens  
            print()          
        else:    
            response_text = response.choices[0].message.content
            self.input_tokens += response.usage.prompt_tokens
            self.output_tokens += response.usage.completion_tokens
            self.total_tokens += response.usage.total_tokens
            print(response_text)

        self.messages.append({
            'role':'assistant',
            'content':response_text
        })

    def chat(self):
        tokenizer = tiktoken.get_encoding('cl100k_base')
        while True:

            user_input = input("Ask me something? (type 'q' to terminate) ").strip().lower()

            if user_input == 'compact':
                self.summarize_conversation_history()
                continue

            if user_input == 'forgot':
                self.sliding_context_window()
                continue

            if user_input == 'q':
                print("SUMMERY:")
                break

            token_count = len(tokenizer.encode(user_input))
            if token_count > 10:
                print("Your prompt must be shorter!")
                continue

            if self.total_tokens > 10000:
                print("You reach to your max token!!")
                break

            self.bot(user_input)
          

    def report(self):
        return f'Total tokens: { self.total_tokens} Total cost: {(self.input_tokens * 10 + self.output_tokens * 50) / 1000000 }'
    
def main():
    bot = ChatBot()
    bot.chat()

    print(bot.report())

if __name__ == "__main__":
    main()
