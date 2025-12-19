import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def generate_answer(context_chunks, user_question):
    context_text = ""

    for i, c in enumerate(context_chunks):
        if isinstance(c, dict):
            context_text += f"[{c['source']}]\n{c['text']}\n\n"
        else:
            context_text += f"[Chunk {i}]\n{c}\n\n"

    prompt = f"""
You are an AI tutor and research assistant.

INSTRUCTIONS:
- Explain in SIMPLE, student-friendly language.
- Use CLEAR BULLET POINTS.
- Explain step-by-step.
- Highlight important terms using **bold**.
- Avoid unnecessary jargon.
- Keep sentences short and clear.
- Cite sources in [Chunk X] format.
- If the answer is not in the context, say:
  "The paper does not provide this information."

Context:
{context_text}

Question:
{user_question}

Answer (point-wise, easy to understand):
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    # ✅ CORRECT extraction for new OpenAI SDK
    return response.choices[0].message.content
