import openai
from langsmith import traceable
from langsmith.wrappers import wrap_openai
from dotenv import load_dotenv
import os
load_dotenv()
os.environ['LANGCHAIN_PROJECT']='ShowTraces'



client = wrap_openai(openai.Client())



#the problem with demo.py was it was able to trace only the chain and not the pdf loader,splitting etc part, to solve this we can add decorator to func we want to trace 

@traceable(run_type="tool", name="Retrieve Context")
def my_tool(question: str) -> str:
  return "During this morning's meeting, we solved all world conflict."

@traceable(name="Chat Pipeline")
def chat_pipeline(question: str):
  context = my_tool(question)
  messages = [
      { "role": "system", "content": "You are a helpful assistant. Please respond to the user's request only based on the given context." },
      { "role": "user", "content": f"Question: {question}\nContext: {context}"}
  ]
  chat_completion = client.chat.completions.create(
      model="gpt-5.2", messages=messages
  )
  return chat_completion.choices[0].message.content

chat_pipeline("Can you summarize this morning's meetings?")