import json
import math
import os
import re
import sys
from collections import Counter

import fitz
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer


# ==========================================
# CONFIGURATION
# ==========================================

SOURCE_FILE = "permenkes-no-10-tahun-2024.pdf"
OUTPUT_FILE = "iinstruction_dataset.json"

# E5 membaca sampai 512 token. MiniLM lama memotong teks di 128 token.
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"  # unduhan pertama sekitar 2,3 GB

TOP_K = 5
CANDIDATES = 20     # kandidat per metode sebelum rerank
MIN_SCORE = 0.02    # ambang skor reranker (0-1), sesuaikan dengan data Anda
MAX_CHARS = 1200

model = None
reranker = None
knowledge_base = []
embeddings = None
term_counts = []


# ==========================================
# 1. LOAD DOCUMENTS
# ==========================================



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

    text = text.replace("\x00", " ").replace("\xa0", " ")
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


ARTICLE_RE = re.compile(r"(?m)^[ \t]*Pasal[ \t]+(\d+[A-Z]?)[ \t]*$")
AYAT_RE = re.compile(r"(?m)^[ \t]*\((\d+)\)(?=\s)")
SECTION_RE = re.compile(
    r"(?m)^[ \t]*(?:BAB[ \t]+[IVXLC]+|Bagian[ \t]+Ke\w+|Paragraf[ \t]+\d+)[ \t]*$"
)
BAB_RE = re.compile(
    r"(?ms)^[ \t]*(BAB[ \t]+[IVXLC]+.*?)(?=^[ \t]*(?:Bagian|Paragraf)\b|\Z)"
)
CLOSING_RE = re.compile(
    r"(?m)^[ \t]*(?:Agar setiap orang mengetahuinya|LAMPIRAN[ \t]*$)"
)


def split_long(text):
    """Potong teks panjang di batas baris atau kalimat."""
    current = ""

    for piece in re.split(r"(?<=\n)|(?<=[.;] )", text):
        if current and len(current) + len(piece) > MAX_CHARS:
            yield current.strip()
            current = ""
        current += piece

    if current.strip():
        yield current.strip()


def split_ayat(article_text):
    """Kembalikan daftar (nomor_ayat, teks)."""
    starts = []

    for match in AYAT_RE.finditer(article_text):
        before = article_text[:match.start()].rstrip()
        # Abaikan rujukan "ayat\n(2)" yang kebetulan ada di awal baris.
        # Tidak mensyaratkan titik: header halaman PDF bisa menyela.
        is_reference = re.search(r"(?:\b(?:ayat|dan|atau|dengan)|,)$", before)

        if int(match.group(1)) == len(starts) + 1 and not is_reference:
            starts.append(match.start())

    if not starts:
        return [(None, article_text)]

    bounds = [0] + starts[1:] + [len(article_text)]

    return [
        (number, article_text[bounds[number - 1]:bounds[number]])
        for number in range(1, len(bounds))
    ]


def make_chunks(units, article, bab):
    """Gabungkan ayat berurutan selama muat dalam MAX_CHARS."""
    groups = []

    for number, unit in units:
        for piece in split_long(unit):
            if groups and len(groups[-1][0]) + len(piece) < MAX_CHARS:
                groups[-1][0] += "\n" + piece
            else:
                groups.append([piece, []])

            if number and number not in groups[-1][1]:
                groups[-1][1].append(number)

    chunks = []

    for text, ayat in groups:
        label = f"Pasal {article}" if article else bab or "Bagian lainnya"

        if article and ayat and len(groups) > 1:
            label += f" Ayat ({ayat[0]})"
            if len(ayat) > 1:
                label += f"-({ayat[-1]})"

        heading = f"{bab}\n{label}" if article and bab else label

        chunks.append({
            "text": text,
            "article": article,
            "ayat": ayat,
            "label": label,
            "search_text": f"{heading}\n{text}"
        })

    return chunks


def split_into_chunks(text):
    """Chunk per Pasal; Pasal panjang dipecah per Ayat."""
    closing = CLOSING_RE.search(text)
    tail = text[closing.start():] if closing else ""
    body = text[:closing.start()] if closing else text

    # [pembukaan, nomor, isi, nomor, isi, ...]
    parts = ARTICLE_RE.split(body)
    chunks = []
    bab = ""

    for article, content in zip([None] + parts[1::2], parts[0::2]):
        # Judul BAB di akhir sebuah pasal milik pasal berikutnya.
        section = SECTION_RE.search(content)
        headings = content[section.start():] if section else ""
        content = content[:section.start()] if section else content

        if content.strip():
            if article:
                units = split_ayat(f"Pasal {article}\n{content.strip()}")
            else:
                units = [(None, content)]

            chunks += make_chunks(
                units, article, bab if article else "Pembukaan"
            )

        new_bab = BAB_RE.search(headings)
        if new_bab:
            bab = " ".join(new_bab.group(1).split())

    if tail:
        chunks += make_chunks([(None, tail)], None, "Penutup/Lampiran")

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
    global model, reranker, knowledge_base, embeddings, term_counts

    print("\n[1] Loading documents...")

    knowledge_base = load_documents(SOURCE_FILE)

    if not knowledge_base:
        raise ValueError("Tidak ada dokumen yang berhasil dimuat.")

    print("\n[2] Loading embedding and reranker models...")

    model = SentenceTransformer(EMBEDDING_MODEL)
    reranker = CrossEncoder(RERANKER_MODEL, max_length=512)

    print("\n[3] Building index...")

    texts = [item["search_text"] for item in knowledge_base]

    term_counts = [Counter(tokenize(text)) for text in texts]

    embeddings = model.encode(
        [f"passage: {text}" for text in texts],
        normalize_embeddings=True,
        show_progress_bar=True
    )

    print("\nRetrieval system ready!")


# ==========================================
# 3. RETRIEVAL
# ==========================================

def tokenize(text):
    return re.findall(r"\w+", text.lower())


def bm25_scores(query, k1=1.5, b=0.75):
    """Pencocokan kata kunci (istilah, singkatan, angka)."""
    lengths = np.array([sum(c.values()) for c in term_counts])
    norm = k1 * (1 - b + b * lengths / lengths.mean())
    scores = np.zeros(len(term_counts))

    for term in set(tokenize(query)):
        tf = np.array([c[term] for c in term_counts])
        found = np.count_nonzero(tf)
        idf = math.log(1 + (len(tf) - found + 0.5) / (found + 0.5))
        scores += idf * tf * (k1 + 1) / (tf + norm)

    return scores


def direct_lookup(query):
    """Indeks chunk untuk Pasal/Ayat yang disebut di query."""
    hits = []

    for article, ayat in re.findall(
        r"(?i)\bpasal\s+(\d+[a-z]?)\b(?:\s+ayat\s*\(?(\d+)\)?)?", query
    ):
        matches = [
            i for i, chunk in enumerate(knowledge_base)
            if chunk["article"] == article.upper()
        ]

        if ayat:
            exact = [
                i for i in matches
                if int(ayat) in knowledge_base[i]["ayat"]
            ]
            matches = exact or matches

        hits += [i for i in matches if i not in hits]

    return hits


def fuse(score_lists):
    """Reciprocal Rank Fusion: gabungkan peringkat, bukan skor mentah."""
    fused = Counter()

    for scores in score_lists:
        for rank, index in enumerate(np.argsort(scores)[::-1][:CANDIDATES]):
            if scores[index] > 0:
                fused[int(index)] += 1 / (60 + rank)

    return [index for index, _ in fused.most_common(CANDIDATES)]


def retrieve_context(instruction, top_k=TOP_K):
    query_embedding = model.encode(
        [f"query: {instruction}"],
        normalize_embeddings=True
    )[0]

    dense = np.dot(embeddings, query_embedding)

    direct = direct_lookup(instruction)
    candidates = [
        i for i in fuse([dense, bm25_scores(instruction)])
        if i not in direct
    ]
    indices = direct + candidates

    if not indices:
        return []

    scores = reranker.predict([
        (instruction, knowledge_base[i]["search_text"])
        for i in indices
    ])

    results = [
        {**knowledge_base[i], "score": float(score)}
        for i, score in zip(indices, scores)
    ]

    # Pasal yang disebut eksplisit selalu ikut; sisanya disaring skor.
    explicit = results[:len(direct)]
    others = sorted(
        (r for r in results[len(direct):] if r["score"] >= MIN_SCORE),
        key=lambda r: r["score"],
        reverse=True
    )

    return explicit + others[:max(0, top_k - len(explicit))]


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
            print(f"\n[{i}] {result['label']}")
            print(f"Skor relevansi: {result['score']:.4f}")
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

        # Label ikut disimpan agar model bisa menyitir Pasal/Ayat.
        context = "\n\n".join(
            f"[{item['label']}]\n{item['text']}" for item in selected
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

def self_check():
    """Uji chunking dan pencarian tanpa model: --selftest"""
    global knowledge_base, term_counts

    filler = "kata " * 150
    sample = (
        "Mengingat: Pasal 17 ayat (3) UUD;\n"
        "BAB I\nKETENTUAN UMUM\n"
        f"Pasal 1\n(1) Satu {filler}sesuai ayat\n(2) berikut.\n"
        f"(2) Dua {filler}.\n"
        "BAB II\nPENGELOLAAN\n"
        "Pasal 2\nAnggota JDIH wajib melapor.\n"
        "Agar setiap orang mengetahuinya, diundangkan."
    )
    knowledge_base = split_into_chunks(sample)
    term_counts = [Counter(tokenize(c["search_text"])) for c in knowledge_base]

    labels = [c["label"] for c in knowledge_base]
    assert labels == [
        "Pembukaan", "Pasal 1 Ayat (1)", "Pasal 1 Ayat (2)",
        "Pasal 2", "Penutup/Lampiran"
    ], labels
    assert "BAB II" not in knowledge_base[2]["text"]
    assert "BAB II PENGELOLAAN" in knowledge_base[3]["search_text"]
    assert direct_lookup("isi pasal 1 ayat (2)?") == [2]
    assert int(np.argmax(bm25_scores("JDIH melapor"))) == 3
    print("Self-check OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        self_check()
        sys.exit()

    initialize_retrieval()
    create_dataset()
