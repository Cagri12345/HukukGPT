"""HukukGPT için Flask web sunucusu ve REST API."""

import gc
import time
import torch
from threading import Thread, Event
from typing import Dict, Any, Iterator

from flask import Flask, render_template, request, Response, stream_with_context
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from pydantic import ValidationError

from main import get_chain
from utils.logger import setup_logging, get_logger, generate_request_id, log_request, log_response, log_error
from utils.validation import ChatRequest, ClearHistoryRequest

setup_logging(log_dir="./logs", level="INFO")
logger = get_logger(__name__)

app = Flask(__name__)

limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=["200 per hour"],
    storage_uri="memory://"
)

logger.info("Model yükleniyor...")
chain = get_chain()
logger.info("Model hazır!")

REQUEST_TIMEOUT = 120


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/chat', methods=['POST'])
@limiter.limit("30 per minute")
def chat() -> Response:
    req_id = generate_request_id()
    client_ip = request.remote_addr

    try:
        chat_req = ChatRequest(**request.json)
        user_message = chat_req.message
        session_id = chat_req.session_id

        log_request(logger, req_id=req_id, session_id=session_id, question=user_message, ip=client_ip)

    except ValidationError as e:
        logger.warning("[%s] Validation hatasi: %s", req_id, e)
        return Response(f"Gecersiz istek: {str(e)}", mimetype='text/plain', status=400)
    except Exception as e:
        logger.error("[%s] Istek parse hatasi: %s", req_id, e)
        return Response("Gecersiz istek formati", mimetype='text/plain', status=400)

    def generate() -> Iterator[str]:
        request_start = time.time()
        result = {'response': None, 'error': None, 'llm_duration': 0.0}
        done_event = Event()

        def run_chain():
            try:
                response = ""
                llm_start = time.time()
                for chunk in chain.ask_stream(user_message, session_id, req_id=req_id):
                    response += chunk
                result['response'] = response
                result['llm_duration'] = time.time() - llm_start
            except Exception as e:
                result['error'] = e
            finally:
                done_event.set()

        thread = Thread(target=run_chain)
        thread.daemon = True
        thread.start()

        if not done_event.wait(timeout=REQUEST_TIMEOUT):
            elapsed = time.time() - request_start
            logger.error("[%s] TIMEOUT | sure=%.1fs | session=%s", req_id, elapsed, session_id)
            yield "\n\nÜzgünüm, cevap üretmek çok uzun sürdü. Lütfen sorunuzu basitleştirin."
            return

        if result['error']:
            elapsed = time.time() - request_start
            log_error(logger, req_id=req_id, session_id=session_id, error=result['error'], phase='chain',
                      total_s=elapsed)
            yield f"\n\nSistem Hatası: {result['error']}"
            return

        if not result['response']:
            logger.warning("[%s] Bos cevap | session=%s", req_id, session_id)
            yield "\n\nCevap üretilemedi. Lütfen soruyu farklı şekilde sormayı deneyin."
            return

        try:
            full_response = result['response']
            buffer = ""
            total_chars = 0

            for char in full_response:
                buffer += char
                total_chars += 1

                if char in ['.', '!', '?', '\n'] or len(buffer) >= 50:
                    yield buffer
                    buffer = ""
                    time.sleep(0.01)

            if buffer and buffer.strip():
                yield buffer

            if total_chars < 10:
                logger.warning("[%s] Cok kisa cevap: %d karakter", req_id, total_chars)
                yield "\n\nCevap üretilemedi. Lütfen soruyu farklı şekilde sormayı deneyin."

            total_elapsed = time.time() - request_start
            log_response(
                logger,
                req_id=req_id,
                session_id=session_id,
                response=full_response,
                total_s=total_elapsed,
                llm_s=result.get('llm_duration', 0.0),
                status="BASARILI"
            )

        except Exception as e:
            elapsed = time.time() - request_start
            log_error(logger, req_id=req_id, session_id=session_id, error=e, phase='stream', total_s=elapsed)
            yield f"\n\nCevap işlenirken hata oluştu: {str(e)}"

        finally:
            try:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    logger.debug("[%s] VRAM temizlendi", req_id)
            except Exception as e:
                logger.warning("[%s] VRAM temizleme hatasi: %s", req_id, e)

    return Response(stream_with_context(generate()), mimetype='text/plain')


@app.route('/clear', methods=['POST'])
@limiter.limit("10 per minute")
def clear_history() -> Dict[str, str]:
    try:
        clear_req = ClearHistoryRequest(**request.json)
        session_id = clear_req.session_id

        logger.info("Geçmiş temizleniyor", extra={'session_id': session_id})
        chain.clear_history(session_id)

        return {'status': 'success', 'message': 'Sohbet geçmişi temizlendi'}
    except ValidationError as e:
        logger.warning("Validation hatası: %s", e)
        return {'status': 'error', 'message': f'Geçersiz istek: {str(e)}'}, 400
    except Exception as e:
        logger.error("Geçmiş temizleme hatası: %s", e)
        return {'status': 'error', 'message': str(e)}, 500


@app.route('/health', methods=['GET'])
def health_check() -> Dict[str, Any]:
    try:
        stats = chain.get_stats()
        return {'status': 'healthy', 'model': stats['llm_model'], 'uptime': time.time()}
    except Exception as e:
        logger.error("Health check hatası: %s", e)
        return {'status': 'unhealthy', 'error': str(e)}, 500


if __name__ == '__main__':
    logger.info("HukukGPT Web Sunucusu Başlatılıyor (Port: 5000)")
    app.run(debug=True, use_reloader=False, port=5000, threaded=True)