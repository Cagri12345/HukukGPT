"""Pydantic kullanarak API isteklerinin doğrulanmasını (validation) sağlayan modül.

Kullanıcıdan gelen mesajların ve oturum kimliklerinin (session ID)
veri bütünlüğünü ve güvenliğini sağlar.
"""

from pydantic import BaseModel, Field, validator


class ChatRequest(BaseModel):
    """Chat endpoint'i için gelen istekleri doğrulayan veri modeli."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Kullanıcının gönderdiği mesaj içeriği"
    )
    session_id: str = Field(
        ...,
        min_length=3,
        max_length=100,
        description="Kullanıcı oturumunu tanımlayan benzersiz ID"
    )

    @validator('message')
    def validate_message(cls, value: str) -> str:
        """Mesaj içeriğini temizler ve spam kontrolü yapar."""
        value = value.strip()

        if not value:
            raise ValueError("Mesaj boş olamaz.")

        # Spam tespiti: Tek bir karakter toplam metnin %50'sini aşamaz
        if any(value.count(char) > len(value) * 0.5 for char in set(value)):
            raise ValueError("Geçersiz veya spam mesaj formatı.")

        return value

    @validator('session_id')
    def validate_session_id(cls, value: str) -> str:
        """Session ID'nin sadece güvenli karakterler içerdiğini doğrular."""
        if not all(c.isalnum() or c in '_-' for c in value):
            raise ValueError(
                "Session ID sadece alfanumerik, alt çizgi (_) veya tire (-) içerebilir."
            )
        return value

    class Config:
        json_schema_extra = {
            "example": {
                "message": "İşten çıkarılma tazminatı nedir?",
                "session_id": "user_abc123"
            }
        }


class ClearHistoryRequest(BaseModel):
    """Sohbet geçmişini temizleme isteği için veri modeli."""

    session_id: str = Field(..., min_length=3, max_length=100)

    @validator('session_id')
    def validate_session_id(cls, value: str) -> str:
        """Session ID'nin sadece güvenli karakterler içerdiğini doğrular."""
        if not all(c.isalnum() or c in '_-' for c in value):
            raise ValueError(
                "Session ID sadece alfanumerik, alt çizgi (_) veya tire (-) içerebilir."
            )
        return value


