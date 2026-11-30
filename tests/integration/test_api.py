"""REST API workflow."""

import pytest
from fastapi.testclient import TestClient
from fixtures.fake_llm import ScriptedLLM, final, tool_call

from app.container import build_container
from app.main import create_app


def incident_script():
    return [
        tool_call("get_service_status", service_name="orders-db"),
        tool_call(
            "create_incident",
            title="orders-db degraded",
            description="Replica lag 40s, errors 3%",
            severity="SEV2",
        ),
        final("Incident created."),
    ]


@pytest.fixture
def client(settings):
    with TestClient(create_app(build_container(settings, llm=ScriptedLLM(incident_script())))) as c:
        yield c


def test_full_workflow_with_approval(client):
    r = client.post("/runs", json={"objective": "orders-db is slow, open an incident"})
    assert r.status_code == 200, r.text
    run = r.json()
    assert run["status"] == "WAITING_APPROVAL"
    approval = run["pending_approval"]
    assert approval["tool"] == "create_incident" and approval["arguments"]["severity"] == "SEV2"

    url = f"/runs/{run['id']}/approvals/{approval['id']}"
    r = client.post(url, json={"decision": "approve", "reason": "confirmed"})
    assert r.status_code == 200 and r.json()["status"] == "COMPLETED"
    assert client.post(url, json={"decision": "reject"}).status_code == 409  # already resolved

    run = client.get(f"/runs/{run['id']}").json()
    assert run["final_answer"] == "Incident created." and run["tool_calls"] == 2
    trace = client.get(f"/runs/{run['id']}/trace").json()
    assert {"approval_requested", "approval_resolved", "final_answer"} <= {e["type"] for e in trace["steps"]}
    assert [m["role"] for m in trace["messages"]][:2] == ["user", "assistant"]


def test_reject_over_api(client):
    run = client.post("/runs", json={"objective": "open an incident"}).json()
    r = client.post(
        f"/runs/{run['id']}/approvals/{run['pending_approval']['id']}", json={"decision": "reject"}
    )
    assert r.json()["status"] == "REJECTED"


def test_request_validation_and_not_found(client):
    assert client.post("/runs", json={"objective": ""}).status_code == 422
    assert client.post("/runs/x/approvals/y", json={"decision": "maybe"}).status_code == 422
    assert client.get("/runs/exec_missing").status_code == 404
