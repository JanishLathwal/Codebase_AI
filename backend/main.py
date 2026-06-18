from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
import os
from tree_sitter_language_pack import get_parser
import requests
from urllib.parse import urlparse
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer
import chromadb

load_dotenv()

app=FastAPI()
GITHUB_TOKEN=os.getenv("GITHUB_TOKEN")

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="repo_chunks"
)

HEADERS = {
    "Authorization": f"Bearer {GITHUB_TOKEN}",
    "Accept": "application/vnd.github+json"
}

# pydantic model
class RepoRequest(BaseModel):
    repo_url: str

ALLOWED_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx",
    ".java", ".cpp", ".c", ".go",
    ".md", ".json", ".yml", ".yaml",
    ".html", ".css"
}

IGNORED_DIRS = {
    "node_modules", ".git", "dist", "build",
    "coverage", "__pycache__", ".next", ".venv"
}

def parse_github_url(repo_url:str):
    parsed=urlparse(repo_url)
    parts=parsed.path.strip("/").split("/")

    if len(parts) < 2:
        raise ValueError("Invalid GitHub repository URL")

    owner=parts[0]
    repo=parts[1].replace(".git","")

    return owner,repo

def is_allowed_file(path:str):
    if any(ignored in path.split("/") for ignored in IGNORED_DIRS):
        return False
    _, ext = os.path.splitext(path)
    return ext in ALLOWED_EXTENSIONS

def fetch_repo_tree(owner:str , repo:str):
    # api for github
    url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/HEAD?recursive=1"
    # this shows the every folder in this github repo ... recursive=1 means go inside every folder too

    # make requset to github
    response=requests.get(url,headers=HEADERS)

    # checking errors
    if response.status_code !=200:  # means error
        raise HTTPException(
            status_code=response.status_code,
            detail=response.json()
        )

    tree=response.json().get("tree",[])

    # extracting files from the tree:- type = blob:file and tree:repository
    files = [
        item for item in tree
        if item["type"] == "blob" and is_allowed_file(item["path"])
    ]

    return files

def fetch_file_content(owner: str, repo: str, path: str):
    url = f"https://raw.githubusercontent.com/{owner}/{repo}/HEAD/{path}"
    # api request
    response = requests.get(url)

    if response.status_code != 200:
        return None

    return response.text



CODE_LANGUAGES = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".java": "java",
    ".cpp": "cpp",
    ".c": "c",
    ".go": "go",
    ".rs": "rust"
}

# this helps when we are chunking the texts files like readme 
def recursive_chunk(file_path, content):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
    chunks = splitter.split_text(content)
    result = []

    for index, chunk in enumerate(chunks):
        result.append({
            "file_path": file_path,
            "chunk_type": "text",
            "chunk_index": index,
            "content": chunk})
        
    return result

#  for code bases and all
# traversing the tree recursively 
def traverse_tree(node, content, file_path, chunks):
    semantic_nodes = {"class_definition","function_definition","method_definition"}
    if node.type in semantic_nodes:
        chunk_content = content[node.start_byte:node.end_byte]
        chunks.append({
            "file_path": file_path,
            "chunk_type": node.type,
            "content": chunk_content
        })

    for child in node.children:
        traverse_tree(child,content,file_path,chunks)

# semantic chunking on the basis of the nodes : {"class_definition","function_definition","method_definition"}
def semantic_chunk(file_path, content, language):
    parser = get_parser(language)
    tree = parser.parse(bytes(content, "utf8"))
    chunks = []
    traverse_tree(tree.root_node,content,file_path,chunks)
    return chunks


# chunking all the files 
def chunk_file(file_path, content):
    _, extension = os.path.splitext(file_path)
    extension = extension.lower()
    try:
        if extension in CODE_LANGUAGES:
            language = CODE_LANGUAGES[extension]
            chunks = semantic_chunk(file_path,content,language)
            if len(chunks) > 0:
                return chunks
        return recursive_chunk(file_path,content)
    except Exception:
        return recursive_chunk(file_path,content)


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
# 384 dimentional embeddings :because of the model i have used !

def store_chunks_in_chroma(embedded_chunks):
    if not embedded_chunks:
        return
    
    collection.upsert(
        ids=[chunk["id"] for chunk in embedded_chunks],
        documents=[chunk["content"] for chunk in embedded_chunks],
        embeddings=[chunk["embedding"] for chunk in embedded_chunks],
        metadatas=[chunk["metadata"] for chunk in embedded_chunks]
    )


@app.post("/repo/index")
def index_repo(request: RepoRequest):
    owner, repo = parse_github_url(request.repo_url)
    files = fetch_repo_tree(owner, repo)

    repo_id = f"{owner}/{repo}"
    
    result = []
    all_embedded_chunks = []

    for file in files[:30]:
        content = fetch_file_content(owner, repo, file["path"])

        if content:
            chunks= chunk_file(file["path"],content)
            embedded_chunks=create_embeddings(chunks,repo_id)

        if content:
            result.append({
                "path": file["path"],
                "size": file.get("size"),
                "chunk_count": len(chunks),
                "chunks": chunks[:3]
            })

    store_chunks_in_chroma(embedded_chunks)

    return {
        "repo": repo_id,
        "files_indexed": len(files[:30]),
        "chunks_created": len(all_embedded_chunks),
        "status": "indexed"
    }


class ChatRequest(BaseModel):
    repo_id:str
    question:str

@app.post("/chat")

def chat_with_repo(request=ChatRequest):
    question=request.question
    repo_id=request.repo_id

    return {
        "repo_id": repo_id,
        "question": question
    }








