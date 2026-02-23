"""HukukGPT için loglama yapılandırması ve yardımcı araçlar.

Üretim (production) ortamı için JSON formatlı, dosya döngülü (rotation)
ve çoklu log seviyeli yapılandırılmış (structured) loglama sağlar.
"""

import uuid
import logging
import logging.config
import json
from pathlib import Path
from datetime import datetime
from typing import Optional


def generate_request_id() -> str:
    """İstekleri takip edebilmek için 8 haneli benzersiz bir ID üretir."""
    return uuid.uuid4().hex[:8].upper()


class JSONFormatter(logging.Formatter):
    """Log kayıtlarını makine okumasına uygun JSON formatına dönüştürür."""

    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            'timestamp': datetime.utcnow().isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }

        # extra={...} ile gönderilen özel alanları JSON'a ekle
        standard_keys = {
            'name', 'msg', 'args', 'levelname', 'levelno', 'pathname',
            'filename', 'module', 'exc_info', 'exc_text', 'stack_info',
            'lineno', 'funcName', 'created', 'msecs', 'relativeCreated',
            'thread', 'threadName', 'processName', 'process', 'message',
            'taskName'
        }
        for key, value in record.__dict__.items():
            if key not in standard_keys and not key.startswith('_'):
                log_data[key] = value

        return json.dumps(log_data, ensure_ascii=False, default=str)


class RequestSummaryFormatter(logging.Formatter):
    """Logları tek satırlık özetler halinde biçimlendirir."""

    def format(self, record: logging.LogRecord) -> str:
        return record.getMessage()


def setup_logging(log_dir: str = "./logs", level: str = "INFO") -> logging.Logger:
    """Loglama sistemini dosya döngüsü (rotation) ile yapılandırır."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    logging_config = {
        'version': 1,
        'disable_existing_loggers': False,
        'formatters': {
            'detailed': {
                'format': '%(asctime)s [%(levelname)s] %(name)s - %(message)s',
                'datefmt': '%Y-%m-%d %H:%M:%S'
            },
            'json': {
                '()': JSONFormatter
            },
            'request_summary': {
                '()': RequestSummaryFormatter
            }
        },
        'handlers': {
            'console': {
                'class': 'logging.StreamHandler',
                'level': 'INFO',
                'formatter': 'detailed',
                'stream': 'ext://sys.stdout'
            },
            'file': {
                'class': 'logging.handlers.RotatingFileHandler',
                'level': level,
                'formatter': 'detailed',
                'filename': f'{log_dir}/hukukgpt.log',
                'maxBytes': 10485760,  # 10MB limit
                'backupCount': 5,
                'encoding': 'utf-8'
            },
            'error_file': {
                'class': 'logging.handlers.RotatingFileHandler',
                'level': 'ERROR',
                'formatter': 'detailed',
                'filename': f'{log_dir}/errors.log',
                'maxBytes': 10485760,
                'backupCount': 3,
                'encoding': 'utf-8'
            },
            'json_file': {
                'class': 'logging.handlers.RotatingFileHandler',
                'level': level,
                'formatter': 'json',
                'filename': f'{log_dir}/hukukgpt.json',
                'maxBytes': 10485760,
                'backupCount': 5,
                'encoding': 'utf-8'
            },
            'requests_file': {
                'class': 'logging.handlers.RotatingFileHandler',
                'level': 'INFO',
                'formatter': 'request_summary',
                'filename': f'{log_dir}/requests.log',
                'maxBytes': 10485760,
                'backupCount': 5,
                'encoding': 'utf-8'
            }
        },
        'loggers': {
            '': {
                'level': level,
                'handlers': ['console', 'file', 'error_file', 'json_file']
            },
            'core': {
                'level': level,
                'handlers': ['console', 'file', 'json_file'],
                'propagate': False
            },
            'hukukgpt.requests': {
                'level': 'INFO',
                'handlers': ['requests_file'],
                'propagate': False
            }
        }
    }

    logging.config.dictConfig(logging_config)
    logger = logging.getLogger(__name__)
    logger.info("Logging sistemi başlatıldı | log_dir=%s | level=%s", log_dir, level)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Belirtilen modül için logger nesnesi döndürür."""
    return logging.getLogger(name)


def get_request_logger() -> logging.Logger:
    """Sadece istek özetlerini yazan özel logger'ı döndürür."""
    return logging.getLogger('hukukgpt.requests')


def log_request(logger: logging.Logger, req_id: str, session_id: str, question: str, ip: Optional[str] = None) -> None:
    """Gelen bir kullanıcı sorusunu (request) metrikleriyle loglar."""
    question_preview = question[:60].replace('\n', ' ')
    if len(question) > 60:
        question_preview += '...'

    ip_part = f" | ip={ip}" if ip else ""
    logger.info(
        "[%s] Soru alındı | session=%s | uzunluk=%d karakter%s | soru=\"%s\"",
        req_id, session_id, len(question), ip_part, question_preview,
        extra={
            'req_id': req_id,
            'session_id': session_id,
            'question_length': len(question),
            'ip': ip,
            'event': 'request_received'
        }
    )


def log_response(logger: logging.Logger, req_id: str, session_id: str, response: str, total_s: float, retrieval_s: float = 0.0, llm_s: float = 0.0, status: str = "BASARILI") -> None:
    """Tamamlanan bir yanıtı, süre kırılımlarıyla (retrieval vs llm) birlikte loglar."""
    chars = len(response)

    logger.info(
        "[%s] Cevap üretildi | süre=%.1fs | retrieval=%.1fs | llm=%.1fs | chars=%d",
        req_id, total_s, retrieval_s, llm_s, chars,
        extra={
            'req_id': req_id,
            'session_id': session_id,
            'total_duration_s': round(total_s, 3),
            'retrieval_duration_s': round(retrieval_s, 3),
            'llm_duration_s': round(llm_s, 3),
            'response_chars': chars,
            'status': status,
            'event': 'response_done'
        }
    )

    req_logger = get_request_logger()
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    req_logger.info(
        "%s | %s | session=%-12s | süre=%5.1fs | retrieval=%4.1fs | llm=%5.1fs | chars=%4d | %s",
        ts, req_id, session_id, total_s, retrieval_s, llm_s, chars, status
    )


def log_error(logger: logging.Logger, req_id: str, session_id: str, error: Exception, phase: str, total_s: float = 0.0) -> None:
    """Sistemde oluşan hataları, hangi aşamada (phase) olduğunu belirterek loglar."""
    logger.error(
        "[%s] HATA | aşama=%s | süre=%.1fs | %s: %s",
        req_id, phase, total_s, type(error).__name__, str(error),
        extra={
            'req_id': req_id,
            'session_id': session_id,
            'error_phase': phase,
            'error_type': type(error).__name__,
            'total_duration_s': round(total_s, 3),
            'event': 'error'
        },
        exc_info=True
    )

    req_logger = get_request_logger()
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    req_logger.info(
        "%s | %s | session=%-12s | süre=%5.1fs | retrieval= N/A | llm=  N/A | chars=   0 | HATA [%s] %s",
        ts, req_id, session_id, total_s, phase, type(error).__name__
    )