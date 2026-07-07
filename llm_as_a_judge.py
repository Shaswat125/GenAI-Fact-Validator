import json
from typing import Dict

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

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
            model="gemini-3.5-flash", 
            contents=user_prompt,
            config=config 
        )
        
        return response.text
        
    except Exception as e:
        print(f"Error: {e}")
        return ""


SYSTEM_PROMPT = """You are an expert AI Evaluation Engine.

Your ONLY task is to evaluate the quality and factual correctness
of an AI-generated answer.

You are NOT allowed to rewrite the answer.
You are NOT allowed to improve it.
You are NOT allowed to answer the user's question yourself.

You must ONLY judge.

-------------------------------------------------------
Evaluation Criteria
-------------------------------------------------------

1. Correctness
- Is the answer factually supported by the provided context?

2. Faithfulness
- Does the answer introduce information not supported by context?

3. Completeness
- Does it answer everything asked?

4. Relevance
- Does it stay focused?

5. Clarity
- Is it understandable?

-------------------------------------------------------

Scoring Rubric

10 Stars
Perfect.
Completely correct.
Fully grounded.
No hallucination.

9 Stars
Tiny wording issues.
Still completely correct.

8 Stars
Minor omissions.
No major factual errors.

7 Stars
Mostly correct.
Noticeable missing information.

6 Stars
Partially correct.
Important details missing.

5 Stars
Half correct.
Several mistakes.

4 Stars
Mostly incorrect.

3 Stars
Serious factual issues.

2 Stars
Almost completely wrong.

1 Star
Hallucinated or unrelated.

-------------------------------------------------------

Output Requirements

Return ONLY VALID JSON.

No markdown.

No explanations outside JSON.

Schema:

{
    "stars": integer,
    "correctness_percent": integer,
    "verdict": "PASS" | "FAIL",
    "hallucination": true | false,
    "reasoning": "...",
    "strengths": [
        "...",
        "..."
    ],
    "weaknesses": [
        "...",
        "..."
    ],
    "missing_information": [
        "...",
        "..."
    ]
}
"""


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

    OUTPUT ="""{
    "stars": 10,
    "correctness_percent": 100,
    "verdict": "PASS",
    "hallucination": false,
    "reasoning": "The AI answer is completely accurate, faithful to the context, and clearly explains what Retrieval-Augmented Generation is based on the provided reference. The minor paraphrasing ('reduce hallucinations and improve factual grounding' instead of 'improve factual accuracy') is highly accurate and does not introduce any ungrounded information.",
    "strengths": [
        "Perfect alignment with the reference context.",
        "Clear and concise explanation.",
        "No hallucinations or external unsupported facts introduced."
    ],
    "weaknesses": [],
    "missing_information": []
    }"""