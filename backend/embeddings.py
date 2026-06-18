from sentence_transformers import SentenceTransformer

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def create_embeddings(chunks, repo_id: str):
    texts = [chunk["content"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embedded_chunks = []

    for index, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        chunk_index = chunk.get("chunk_index", index)

        embedded_chunks.append({
            "id": f'{repo_id}::{chunk["file_path"]}::chunk_{chunk_index}',
            "content": chunk["content"],
            "embedding": embedding.tolist(),
            "metadata": {
                "repo": repo_id,
                "file_path": chunk["file_path"],
                "chunk_type": chunk.get("chunk_type", "unknown"),
                "chunk_index": chunk_index,
                "start_line": chunk.get("start_line"),
                "end_line": chunk.get("end_line")
            }
        })

    return embedded_chunks