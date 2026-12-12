"""Decryptable authenticated encryption for restricted address fields (SPEC §8.1)."""

from __future__ import annotations

from cryptography.fernet import Fernet, InvalidToken

from ecommerce_customer_agent.config import Settings

CIPHERTEXT_PREFIX = "enc:v1:"


class AddressCipherError(ValueError):
    """Raised when restricted address encryption or decryption fails."""


class AddressCipher:
    """Encrypts and decrypts restricted shipping/default addresses via Fernet.

    Uses a dedicated key (``ADDRESS_ENCRYPTION_KEY``) separate from database
    credentials and JWT signing secrets.
    """

    def __init__(self, key: str | bytes) -> None:
        raw_key = key.encode("utf-8") if isinstance(key, str) else key
        try:
            self._fernet = Fernet(raw_key)
        except Exception as exc:
            raise AddressCipherError("Invalid ADDRESS_ENCRYPTION_KEY format") from exc

    @classmethod
    def from_settings(cls, settings: Settings) -> AddressCipher:
        """Build an AddressCipher from application settings."""
        return cls(settings.address_encryption_key.get_secret_value())

    @staticmethod
    def is_encrypted(value: str) -> bool:
        """Return True when ``value`` carries the versioned ciphertext prefix."""
        return value.startswith(CIPHERTEXT_PREFIX)

    def encrypt(self, plaintext: str) -> str:
        """Encrypt a non-empty restricted address into ``enc:v1:<token>``."""
        stripped = plaintext.strip()
        if not stripped:
            raise AddressCipherError("Restricted address plaintext must not be empty")
        token = self._fernet.encrypt(stripped.encode("utf-8")).decode("ascii")
        return f"{CIPHERTEXT_PREFIX}{token}"

    def decrypt(self, ciphertext: str) -> str:
        """Decrypt an ``enc:v1:<token>`` value back to UTF-8 plaintext."""
        if not self.is_encrypted(ciphertext):
            raise AddressCipherError("Restricted address value is not encrypted")
        token = ciphertext.removeprefix(CIPHERTEXT_PREFIX).encode("ascii")
        try:
            return self._fernet.decrypt(token).decode("utf-8")
        except InvalidToken as exc:
            raise AddressCipherError("Restricted address decryption failed") from exc
