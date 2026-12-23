
import json
import os
import re
import numpy as np

from sentence_transformers import SentenceTransformer
from tqdm import tqdm


# ==========================================
# CONFIGURATION
# ==========================================

SOURCE_FILE = "permenkes-no-10-tahun-2024.pdf"
OUTPUT_FILE = "instruction_dataset.json"

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

TOP_K = 5
MIN_SIMILARITY = 0.20

model = None
knowledge_base = []
embeddings = None


# ==========================================
# 1. LOAD DOCUMENTS
# ==========================================


import fitz
import json
import os
import re


def extract_pdf(path):
    """Extract text from PDF document."""

    text_pages = []

    with fitz.open(path) as pdf:
        for page_number, page in enumerate(pdf):
            text = page.get_text("text")

            if text.strip():
                text_pages.append(text)

    return "\n".join(text_pages)


def extract_txt(path):
    with open(path, "r", encoding="utf-8") as file:
        return file.read()


def extract_json(path):
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    # Mendukung JSON berisi daftar dokumen
    if isinstance(data, list):
        return "\n\n".join(
            item.get("input", "")
            for item in data
            if isinstance(item, dict)
        )

    raise ValueError("Format JSON tidak didukung.")


def clean_document(text):
    """Basic PDF text cleaning."""

    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)

    # Hapus nomor halaman sederhana seperti -3-
    text = re.sub(
        r"(?m)^\s*-\s*\d+\s*-\s*$",
        "",
        text
    )

    # Rapikan baris kosong
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def split_into_chunks(text, max_chars=1200):
    """
    Split regulation by article headings.
    Keep article boundaries whenever possible.
    """

    article_pattern = (
        r"(?im)^[ \t]*Pasal[ \t]+\d+[A-Z]?[ \t]*$"
    )

    parts = re.split(
        f"({article_pattern})",
        text
    )

    articles = []
    current_article = ""

    for part in parts:
        if not part.strip():
            continue

        if re.match(article_pattern, part.strip()):
            if current_article.strip():
                articles.append(current_article.strip())

            current_article = part.strip()

        else:
            current_article += "\n" + part

    if current_article.strip():
        articles.append(current_article.strip())

    chunks = []

    for article in articles:

        match = re.search(
            r"(?i)Pasal\s+(\d+[A-Z]?)",
            article
        )

        article_name = (
            f"Pasal {match.group(1)}"
            if match else "Bagian lainnya"
        )

        # Jika satu pasal cukup pendek, pertahankan utuh.
        if len(article) <= max_chars:
            chunks.append({
                "text": article,
                "article": article_name
            })
            continue

        # Jika terlalu panjang, pecah berdasarkan paragraf.
        paragraphs = article.split("\n\n")
        current_chunk = ""

        for paragraph in paragraphs:
            candidate = (
                current_chunk + "\n\n" + paragraph
                if current_chunk else paragraph
            )

            if len(candidate) > max_chars and current_chunk:
                chunks.append({
                    "text": current_chunk,
                    "article": article_name
                })

                current_chunk = paragraph
            else:
                current_chunk = candidate

        if current_chunk.strip():
            chunks.append({
                "text": current_chunk,
                "article": article_name
            })

    return chunks


def load_documents(path):

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    extension = os.path.splitext(path)[1].lower()

    print(f"Extracting document: {path}")

    if extension == ".pdf":
        text = extract_pdf(path)

    elif extension == ".txt":
        text = extract_txt(path)

    elif extension == ".json":
        text = extract_json(path)

    else:
        raise ValueError(
            f"Format file tidak didukung: {extension}"
        )

    print("Cleaning document...")

    text = clean_document(text)

    print("Splitting document into chunks...")

    chunks = split_into_chunks(text)

    for index, chunk in enumerate(chunks):
        chunk["source_index"] = index
        chunk["source_file"] = os.path.basename(path)

    print(f"Total chunks: {len(chunks)}")

    return chunks


# ==========================================
# 2. INITIALIZE RETRIEVAL
# ==========================================

def initialize_retrieval():
    global model, knowledge_base, embeddings

    print("\n[1] Loading documents...")

    knowledge_base = load_documents(SOURCE_FILE)

    if not knowledge_base:
        raise ValueError("Tidak ada dokumen yang berhasil dimuat.")

    print(f"Total chunks: {len(knowledge_base)}")

    print("\n[2] Loading embedding model...")

    model = SentenceTransformer(EMBEDDING_MODEL)

    print("\n[3] Generating embeddings...")

    texts = [item["text"] for item in knowledge_base]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    print("\nRetrieval system ready!")


# ==========================================
# 3. RETRIEVAL
# ==========================================

def retrieve_context(instruction, top_k=TOP_K):
    query_embedding = model.encode(
        [instruction],
        normalize_embeddings=True
    )[0]

    # Cosine similarity karena embedding sudah dinormalisasi.
    scores = np.dot(embeddings, query_embedding)

    indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in indices:
        score = float(scores[index])

        if score < MIN_SIMILARITY:
            continue

        result = knowledge_base[index].copy()
        result["similarity"] = score

        results.append(result)

    return results


# ==========================================
# 4. MANUAL ANNOTATION
# ==========================================

def write_multiline_answer():
    print("\nTuliskan jawaban berdasarkan konteks.")
    print("Ketik END pada baris baru untuk selesai.")
    print("Ketik CANCEL untuk membatalkan.\n")

    lines = []

    while True:
        line = input()

        if line.strip().upper() == "END":
            break

        if line.strip().upper() == "CANCEL":
            return None

        lines.append(line)

    answer = "\n".join(lines).strip()

    return answer if answer else None


# ==========================================
# 5. SAVE DATASET
# ==========================================

def save_dataset(record):
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r", encoding="utf-8") as file:
            dataset = json.load(file)
    else:
        dataset = []

    dataset.append(record)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            dataset,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"\nDataset berhasil disimpan!")
    print(f"Total dataset: {len(dataset)}")


# ==========================================
# 6. DATASET BUILDER
# ==========================================

def create_dataset():
    print("\n====================================")
    print("       DATASET ANNOTATION TOOL")
    print("====================================")

    while True:
        print("\nMasukkan instruction (atau EXIT):")

        instruction = input("> ").strip()

        if instruction.upper() == "EXIT":
            break

        if not instruction:
            print("Instruction tidak boleh kosong.")
            continue

        # Retrieval
        print("\nSearching relevant context...")

        results = retrieve_context(instruction)

        if not results:
            print("Tidak ditemukan konteks yang cukup relevan.")
            continue

        # Display retrieval
        print("\n========== RETRIEVED CONTEXT ==========")

        for i, result in enumerate(results, start=1):
            print(f"\n[{i}] {result['article']}")
            print(f"Similarity: {result['similarity']:.4f}")
            print("-" * 50)
            print(result["text"])

        print("\n======================================")

        selection = input(
            "\nPilih context (contoh: 1,2 atau ALL): "
        ).strip().upper()

        if selection == "ALL":
            selected = results
        else:
            try:
                selected_indices = [
                    int(x.strip()) - 1
                    for x in selection.split(",")
                ]

                selected = [
                    results[i]
                    for i in selected_indices
                    if 0 <= i < len(results)
                ]

            except ValueError:
                print("Pilihan tidak valid.")
                continue

        if not selected:
            print("Tidak ada context yang dipilih.")
            continue

        context = "\n\n".join(
            item["text"] for item in selected
        )

        print("\n========== FINAL INPUT ==========")
        print(context)

        # Manual answer
        answer = write_multiline_answer()

        if answer is None:
            print("Annotation dibatalkan.")
            continue

        # Save
        record = {
            "instruction": instruction,
            "input": context,
            "output": answer
        }

        save_dataset(record)

        another = input("\nBuat dataset berikutnya? (y/n): ")

        if another.lower() != "y":
            break


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    initialize_retrieval()
    create_dataset()
