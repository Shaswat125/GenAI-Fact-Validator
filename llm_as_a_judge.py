import json
from typing import Dict
from constants import *
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from constants import GEMINI_CHAT_MODEL

load_dotenv()

client = genai.Client()

def generate_response(user_prompt: str, system_prompt: str, temperature: float) -> str:
    try:
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            response_mime_type="application/json"
        )
        
        response = client.models.generate_content(
            model=GEMINI_CHAT_MODEL, 
            contents=user_prompt,
            config=config 
        )
        
        return response.text
        
    except Exception as e:
        print(f"Error: {e}")
        return ""




def llm_judge( question: str, context: str, answer: str) -> Dict:

    user_prompt = f"""QUESTION

                {question}

                -------------------------------------

                REFERENCE CONTEXT

                {context}

                -------------------------------------

                AI ANSWER

                {answer}

                Evaluate the answer using the rubric.

                Return JSON only.
"""

    response = generate_response(user_prompt=user_prompt, system_prompt=SYSTEM_PROMPT, temperature=0.1, )

    return json.loads(response)


if __name__ == "__main__":

    question = "What is Retrieval-Augmented Generation?"
    
    context = """Retrieval-Augmented Generation (RAG) is a technique where relevant documents are retrieved from a knowledge base and
provided to an LLM during generation to improve factual accuracy."""

    answer = """RAG retrieves relevant documents from an external knowledge
base before generating an answer, helping reduce hallucinations and improve factual grounding.
"""

    result = llm_judge(
        question=question,
        context=context,
        answer=answer,
    )


    print(json.dumps(result, indent=4))
