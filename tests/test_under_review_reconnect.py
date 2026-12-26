"""Observed-behavior test for Step 5: UNDER_REVIEW mid-exam.

No production code is changed here — this documents what happens today when
a proctor upholds a non-terminating flag while a student is mid-exam:

1. While the student's WebSocket remains open, the server keeps accepting
   and acking telemetry frames even after ``ExamSession.status`` becomes
   ``UNDER_REVIEW``.
2. The moment the student's connection drops and reconnects with the same
   valid token, the handshake closes with code ``4003`` and reason
   ``"Session not found or in terminal state."`` — locking the student out
   mid-exam without distinguishing ``UNDER_REVIEW`` from a missing or
   terminated session.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from starlette.websockets import WebSocketDisconnect

from proctoring_engine.models import (
    ExamSession,
    Flag,
    FlagSeverity,
    SessionStatus,
)
from tests.test_auto_termination import _build_env, _env_light


def test_under_review_mid_exam_live_socket_vs_reconnect() -> None:
    engine, _SessionLocal, db, exam_session, learner_token, proctor_token, client = _build_env()
    sub = ["proctoring-v1", f"proctoring-v1.{learner_token}"]
    try:
        # 1. Student connects mid-exam (PENDING -> ACTIVE).
        with client.websocket_connect("/ws", subprotocols=sub) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            assert ready["payload"]["status"] == "active"

            # Send a normal frame before review.
            ws.send_json(_env_light(str(exam_session.id), face_count=1))
            pre_ack = ws.receive_json()
            assert pre_ack["type"] == "ack"

            # Seed a non-terminating MEDIUM flag on the active session.
            flag = Flag(
                exam_session_id=exam_session.id,
                policy_config_id=exam_session.policy_config_id,
                rule_code="gaze_warning",
                severity=FlagSeverity.MEDIUM,
                confidence_score=0.8,
                confidence_lower=0.7,
                confidence_upper=0.9,
                triggered_termination=False,
                detail={},
            )
            db.add(flag)
            db.commit()
            db.refresh(flag)

            # 2. Reviewer upholds the flag while the student is still connected.
            resp = client.post(
                f"/admin/flags/{flag.id}/review",
                headers={"Authorization": f"Bearer {proctor_token}"},
                json={"decision": "upheld", "notes": "confirmed mid-exam"},
            )
            assert resp.status_code == 201
            body = resp.json()
            assert body["session_status"] == "under_review"

            db.expire_all()
            mid_status = db.get(ExamSession, exam_session.id).status.value
            assert mid_status == "under_review"

            # 3. On the still-open socket, telemetry is still accepted and acked.
            ws.send_json(_env_light(str(exam_session.id), face_count=1))
            post_ack = ws.receive_json()
            assert post_ack["type"] == "ack"

            print(
                f"UNDER_REVIEW_LIVE_SOCKET | review_http={resp.status_code} "
                f"| review_session_status={body['session_status']} "
                f"| db_status={mid_status} | post_review_ack={post_ack}"
            )

        # 4. Connection drops and student tries to reconnect with the same token.
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect("/ws", subprotocols=sub) as ws2:
                ws2.receive_json()

        print(
            f"UNDER_REVIEW_RECONNECT | close_code={exc_info.value.code} "
            f"| close_reason={exc_info.value.reason!r}"
        )
        assert exc_info.value.code == 4003
        assert exc_info.value.reason == "Session not found or in terminal state."

        # Verify no transition exists out of UNDER_REVIEW (stays locked out).
        db.expire_all()
        assert db.get(ExamSession, exam_session.id).status == SessionStatus.UNDER_REVIEW
    finally:
        db.close()
        engine.dispose()
