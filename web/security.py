"""
공개 배포용 보호 장치: 관리자 인증, 요청 횟수 제한, 동시 실행 제한.

카운터는 프로세스 메모리에 있으므로 uvicorn worker 1개를 전제로 한다.
"""

import hmac
import logging
import os
import threading
import time
import traceback
from collections import OrderedDict, deque
from contextlib import contextmanager
from typing import Deque, Optional

from fastapi import Header, HTTPException, Request

MIN_ADMIN_TOKEN_LENGTH = 24
MAX_TRACKED_CLIENTS = 10_000


logger = logging.getLogger(__name__)


def log_failure(what: str, exc: BaseException) -> None:
    """오류의 종류와 위치만 남긴다. 메시지에는 방문자 질문이나 키가 섞일 수 있다."""
    frames = " > ".join(
        f"{os.path.basename(f.filename)}:{f.lineno}" for f in traceback.extract_tb(exc.__traceback__)[-6:]
    )
    logger.error("%s: %s at %s", what, type(exc).__name__, frames or "unknown")


def is_admin(token: Optional[str]) -> bool:
    expected = os.getenv("ADMIN_TOKEN", "").strip()
    if len(expected) < MIN_ADMIN_TOKEN_LENGTH:
        return False
    return hmac.compare_digest(str(token or "").encode("utf-8"), expected.encode("utf-8"))


def require_admin(x_admin_token: Optional[str] = Header(default=None)) -> None:
    """ADMIN_TOKEN이 없거나 너무 짧으면 관리자 기능은 항상 거부된다."""
    if not is_admin(x_admin_token):
        raise HTTPException(status_code=403, detail="관리자 권한이 필요합니다.")


def client_ip(request: Request) -> str:
    """X-Forwarded-For는 위조할 수 있으므로 신뢰하는 프록시 수를 지정했을 때만 쓴다."""
    hops = int(os.getenv("TRUSTED_PROXY_HOPS", "0"))
    if hops > 0:
        forwarded = ",".join(request.headers.getlist("x-forwarded-for"))
        parts = [p.strip() for p in forwarded.split(",") if p.strip()]
        if len(parts) >= hops:
            return parts[-hops]
    return request.client.host if request.client else "unknown"


class RateLimiter:
    """IP별 분당 한도와, IP를 바꿔도 넘을 수 없는 서버 전체 24시간 한도."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._per_client: "OrderedDict[str, Deque[float]]" = OrderedDict()
        self._total: Deque[float] = deque()

    def reset(self) -> None:
        with self._lock:
            self._per_client.clear()
            self._total.clear()

    def check(self, client: str, now: Optional[float] = None) -> None:
        per_minute = int(os.getenv("RATE_LIMIT_PER_MINUTE", "6"))
        per_day = int(os.getenv("RATE_LIMIT_PER_DAY_TOTAL", "300"))
        now = time.monotonic() if now is None else now
        with self._lock:
            while self._total and now - self._total[0] >= 86400:
                self._total.popleft()
            hits = self._per_client.setdefault(client, deque())
            self._per_client.move_to_end(client)
            while len(self._per_client) > MAX_TRACKED_CLIENTS:
                self._per_client.popitem(last=False)
            while hits and now - hits[0] >= 60:
                hits.popleft()

            if len(hits) >= per_minute:
                raise HTTPException(
                    status_code=429,
                    detail="요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.",
                    headers={"Retry-After": str(max(1, int(60 - (now - hits[0])) + 1))},
                )
            if len(self._total) >= per_day:
                raise HTTPException(status_code=429, detail="오늘의 데모 사용 한도를 모두 사용했습니다.")
            hits.append(now)
            self._total.append(now)


rate_limiter = RateLimiter()
_work_slots = threading.BoundedSemaphore(max(1, int(os.getenv("MAX_CONCURRENT_REQUESTS", "1"))))


def enforce_rate_limit(request: Request) -> None:
    rate_limiter.check(client_ip(request))


@contextmanager
def work_slot():
    """모델 추론을 한 번에 정해진 수만 실행한다. 오래 기다리면 503."""
    wait = float(os.getenv("WORK_SLOT_WAIT_SECONDS", "30"))
    if not _work_slots.acquire(timeout=wait):
        raise HTTPException(status_code=503, detail="다른 요청을 처리 중입니다. 잠시 후 다시 시도해 주세요.")
    try:
        yield
    finally:
        _work_slots.release()
