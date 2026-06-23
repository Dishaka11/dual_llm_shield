from cryptography.fernet import Fernet, InvalidToken

from app.config import settings


def _get_fernet() -> Fernet | None:
    key = settings.AUDIT_ENCRYPTION_KEY.strip()
    if not key:
        return None
    return Fernet(key.encode("utf-8"))


def encrypt_text(plaintext: str) -> str:
    fernet = _get_fernet()
    if fernet is None:
        return plaintext
    return fernet.encrypt(plaintext.encode("utf-8")).decode("utf-8")


def decrypt_text(ciphertext: str) -> str:
    fernet = _get_fernet()
    if fernet is None:
        return ciphertext
    try:
        return fernet.decrypt(ciphertext.encode("utf-8")).decode("utf-8")
    except InvalidToken:
        return ciphertext
