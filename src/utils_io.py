import os
import hashlib

def text_hash(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
