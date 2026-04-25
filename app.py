from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import HumanMessage, AIMessage, SystemMessage

# Load environment variables from .env file
load_dotenv()
# Initialize the Google Generative AI model
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash",seed=6)
# Example usage: Generate a response to a prompt
resp1 = llm.invoke("We are building an AI system for processing medical insurance claims.")
# print(resp1.content)

resp2 = llm.invoke("What are the main risks in this system?")
print(resp2.content)

#The second response is inconsitent to the first one, as the llm doesnt have any context of the first question while answering the second one
print("\n\n##################################################")
messages = [
    SystemMessage(content="You are a senior AI architect reviewing production systems."),
    HumanMessage(content="We are building an AI system for processing medical insurance claims."),
    HumanMessage(content="What are the main risks in this system?")
]
resp3 = llm.invoke(messages)
print(resp3.content)

"""
Reflection:

1. Why did string-based invocation fail?
Ans: String-based invocation failed because the language model does not have any context of the previous interactions. Each invocation is treated as an independent request, and without the history of messages, the model cannot understand the flow of the conversation or the specific details mentioned in earlier prompts. This leads to inconsistent or irrelevant responses when subsequent questions are asked without providing the necessary context.
2. Why does message-based invocation work?
Ans: Message-based invocation works because it provides the language model with the entire conversation history, including system instructions and previous human messages. This allows the model to understand the context, follow the flow of the conversation, and generate responses that are relevant and consistent with the information provided in earlier messages. By maintaining a history of interactions, the model can make informed decisions and provide more accurate and coherent responses.
3. What would break in a production AI system if we ignore message history?
Ans: Ignoring message history in a production AI system could lead to several issues, including inconsistent responses, loss of context, and potential misunderstandings. This could result in incorrect or irrelevant outputs, reduced user satisfaction, and potential operational risks, especially in critical applications like medical insurance claims processing.
"""