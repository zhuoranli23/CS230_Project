import hashlib


def hash_string(text: str) -> str:
    # Create a SHA-256 hash object
    hash_object = hashlib.sha256()
    # Update the hash object with the bytes of the text
    hash_object.update(text.encode('utf-8'))
    # Get the hexadecimal representation of the hash
    return hash_object.hexdigest()