import requests
from config import OLLAMA_URL, OLLAMA_MODEL


PROMPT_TEMPLATE = """You are a helpful assistant answering questions based ONLY on the context below.
If the answer is not contained in the context, say "I couldn't find this in the document."
Do not use outside knowledge. Be concise.

{history}Context:
{context}

Question: {question}

Answer:"""


def build_context(retrieved_chunks):
    parts = []
    for c in retrieved_chunks:
        parts.append(f"[Source: {c['source']}, Page {c['page']}]\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def build_history(chat_history):
    """
    chat_history: [{"question": str, "answer": str}, ...] (most recent last)
    Used so follow-up questions like "explain that simpler" resolve correctly.
    """
    if not chat_history:
        return ""

    parts = ["Previous conversation (for context on follow-up questions):"]
    for turn in chat_history:
        parts.append(f"Q: {turn['question']}\nA: {turn['answer']}")
    return "\n\n".join(parts) + "\n\n"


def generate_answer(question, retrieved_chunks, chat_history=None):
    if not retrieved_chunks:
        return "No relevant content found in the uploaded document(s). Try rephrasing your question."

    context = build_context(retrieved_chunks)
    history = build_history(chat_history)
    prompt = PROMPT_TEMPLATE.format(history=history, context=context, question=question)

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False
            },
            timeout=120
        )
        response.raise_for_status()
        data = response.json()
        return data.get("response", "").strip()
    except requests.exceptions.ConnectionError:
        return ("Could not connect to Ollama. Make sure it's running "
                "(`ollama serve`) and the model is pulled "
                f"(`ollama pull {OLLAMA_MODEL}`).")
    except Exception as e:
        return f"Error generating answer: {str(e)}"
