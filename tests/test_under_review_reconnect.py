"""Regression test for Step 5 fix: upholding a flag mid-exam keeps ACTIVE.

``ACTIVE -> UNDER_REVIEW`` was removed from the state machine because moving
an active session to terminal ``UNDER_REVIEW`` both locked out reconnecting
students and disabled zero-tolerance automatic termination for the rest of
the exam.
"""

from __future__ import annotations

from proctoring_engine.models import (
    ExamSession,
    Flag,
    FlagSeverity,
    SessionStatus,
)
from tests.test_auto_termination import _build_env, _env_light, _wait_for_flags


def test_upheld_review_mid_exam_keeps_active_allows_reconnect_and_still_terminates() -> None:
    engine, _SessionLocal, db, exam_session, learner_token, proctor_token, client = _build_env()
    sub = ["proctoring-v1", f"proctoring-v1.{learner_token}"]
    try:
        # 1. Student connects mid-exam (PENDING -> ACTIVE).
        with client.websocket_connect("/ws", subprotocols=sub) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            assert ready["payload"]["status"] == "active"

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

            # 2. Reviewer upholds the non-terminating flag mid-exam.
            resp = client.post(
                f"/admin/flags/{flag.id}/review",
                headers={"Authorization": f"Bearer {proctor_token}"},
                json={"decision": "upheld", "notes": "confirmed mid-exam"},
            )
            assert resp.status_code == 201
            assert resp.json()["session_status"] == "active"

            db.expire_all()
            assert db.get(ExamSession, exam_session.id).status == SessionStatus.ACTIVE

        # 3. Student reconnects after a drop and resumes cleanly.
        with client.websocket_connect("/ws", subprotocols=sub) as ws2:
            ready2 = ws2.receive_json()
            assert ready2["type"] == "session_ready"
            assert ready2["payload"]["status"] == "active"

            # 4. Zero-tolerance termination still works after the upheld MEDIUM flag.
            for _ in range(3):
                ws2.send_json(_env_light(str(exam_session.id), face_count=2))
                assert ws2.receive_json()["type"] == "ack"

            flags = _wait_for_flags(db, exam_session.id, min_count=2)
            assert len(flags) == 2
            ks = ws2.receive_json()
            assert ks["type"] == "kill_switch"
            assert ks["payload"]["reason"] == "second_person"

        db.expire_all()
        assert db.get(ExamSession, exam_session.id).status == SessionStatus.TERMINATED
    finally:
        db.close()
        engine.dispose()
