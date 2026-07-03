import os
from flask import Flask, request, jsonify, render_template, session

from config import UPLOAD_FOLDER, ALLOWED_EXTENSIONS, TOP_K, MAX_HISTORY_TURNS, SECRET_KEY
from utils.document_loader import load_document
from utils.chunking import chunk_document
from utils.vector_store import get_vector_store
from utils.llm import generate_answer

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.secret_key = SECRET_KEY


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    store = get_vector_store()
    doc_count = len(set(c["source"] for c in store.metadata))
    return render_template("index.html", doc_count=doc_count, chunk_count=len(store.metadata))


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Use PDF, DOCX, or TXT."}), 400

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    try:
        pages = load_document(filepath)
        chunks = chunk_document(pages, source_name=file.filename)

        store = get_vector_store()
        store.build_or_update(chunks)

        return jsonify({
            "message": f"Indexed '{file.filename}' successfully.",
            "chunks_added": len(chunks)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    question = (data or {}).get("question", "").strip()

    if not question:
        return jsonify({"error": "Question cannot be empty"}), 400

    store = get_vector_store()
    if store.is_empty():
        return jsonify({"error": "No documents indexed yet. Upload a document first."}), 400

    chat_history = session.get("chat_history", [])

    retrieved = store.search(question, top_k=TOP_K)
    answer = generate_answer(question, retrieved, chat_history=chat_history)

    # update session history (keep only the last MAX_HISTORY_TURNS turns)
    chat_history.append({"question": question, "answer": answer})
    session["chat_history"] = chat_history[-MAX_HISTORY_TURNS:]

    sources = [{"source": r["source"], "page": r["page"], "score": round(r["score"], 3)}
               for r in retrieved]

    return jsonify({"answer": answer, "sources": sources})


@app.route("/reset", methods=["POST"])
def reset():
    store = get_vector_store()
    store.clear()
    session.pop("chat_history", None)
    return jsonify({"message": "Index cleared."})


@app.route("/reset-chat", methods=["POST"])
def reset_chat():
    """Clears conversation memory only, keeps the document index intact."""
    session.pop("chat_history", None)
    return jsonify({"message": "Chat history cleared."})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
