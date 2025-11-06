'''from transformers import pipeline
classifier=pipeline (task="sentiment-analysis",
          model="distilbert-base-uncased-finetuned-sst-2-english")
while True:
    userinput=input("Enter text to analyze sentiment (or 'exit' to quit): ").strip()
    if userinput.lower() == 'exit':
        break
    result=classifier(userinput)
    label = result[0]['label']
    score = result[0]['score']
    print(f"Sentiment: {label} (Confidence: {score:.2f})")
    print("-" * 50)'''
from transformers import pipeline
import streamlit as st

chatbot=pipeline("text2text-generation",
model="facebook/blenderbot-400M-distill")
st.title("chatbot model build by Eisa Afridi")
st.write("Type your message and get a response from the chatbot.")
user_input = st.text_input("You: ", "")
if user_input:
    response = chatbot(user_input)
    st.write(f"Bot: {response[0]['generated_text']}")
    st.write("-" * 50)
    
