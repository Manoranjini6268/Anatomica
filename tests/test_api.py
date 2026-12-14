import json

import pytest
from fastapi.testclient import TestClient

from anatomica.api import create_app

from .conftest import PATCH_CFG


@pytest.fixture()
def client(settings):
    app = create_app(settings, isolated_worker=False)
    with TestClient(app) as c:
        yield c


def test_models_and_load(client):
    models = client.get("/models").json()["models"]
    ids = {m["id"] for m in models}
    assert {"gpt2-small", "fixture-tiny", "pythia-70m-deduped"} <= ids
    gpt2 = next(m for m in models if m["id"] == "gpt2-small")
    for key in ("revision", "license", "n_layers", "estimated_ram_mb", "capabilities"):
        assert gpt2[key]
    job = client.post("/models/load", json={"model": "fixture-tiny"}).json()
    events = client.get(f"/jobs/{job['id']}/events").text
    assert "event: end" in events
    final = client.get(f"/jobs/{job['id']}").json()
    assert final["status"] == "completed"
    assert len(final["result"]["model_hash"]) == 64
    loaded = next(m for m in client.get("/models").json()["models"] if m["id"] == "fixture-tiny")
    assert loaded["loaded"] and loaded["model_hash"]


def test_unknown_model_rejected(client):
    r = client.post("/models/load", json={"model": "evil/model"})
    assert r.status_code == 404


def test_interactive_endpoints(client):
    body = {"model": "fixture-tiny", "prompt": "the capital of France is", "top_k": 3}
    toks = client.post("/tokenize", json=body).json()["tokens"]
    assert toks[0]["text"] == "<bos>" and len(toks) == 6
    fwd = client.post("/forward", json=body).json()
    assert len(fwd["top_k"]) == 3
    lens = client.post("/logit-lens", json=body).json()
    assert len(lens["labels"]) == 3 and lens["top_ids"][-1][-1][0] == fwd["top_k"][0]["id"]
    att = client.post("/attention", json={**body, "layer": 1, "head": 0}).json()
    assert len(att["pattern"]) == 6 and att["pattern"][0][1] == 0
    again = client.post("/attention", json={**body, "layer": 1}).json()
    assert again["cached"] is True and len(again["pattern"]) == 4
    dec = client.post("/decode", json={"model": "fixture-tiny", "ids": [2, 14]}).json()
    assert dec["tokens"] == ["the", "Paris"]


def test_multi_token_target_returns_422(client):
    exp = client.post("/experiments", json={**PATCH_CFG, "target": "New York"}).json()
    job = client.post(f"/experiments/{exp['id']}/run").json()
    client.get(f"/jobs/{job['id']}/events")
    j = client.get(f"/jobs/{job['id']}").json()
    assert j["status"] == "failed" and j["error"]["code"] == "invalid_input"
    assert client.get(f"/experiments/{exp['id']}").json()["status"] == "failed"


def test_invalid_config_rejected(client):
    r = client.post("/experiments", json={"kind": "patching", "model": "fixture-tiny"})
    assert r.status_code == 422


def test_experiment_flow_export_tensor_compare(client):
    ids = []
    for _ in range(2):
        exp = client.post("/experiments", json=PATCH_CFG).json()
        job = client.post(f"/experiments/{exp['id']}/run").json()
        stream = client.get(f"/jobs/{job['id']}/events").text
        assert "event: progress" in stream
        exp = client.get(f"/experiments/{exp['id']}").json()
        assert exp["status"] == "completed"
        ids.append((exp["id"], exp["runs"][0]["id"]))
    (eid, rid), (_, rid2) = ids

    run = client.get(f"/runs/{rid}").json()
    assert run["summary"]["alignment"][4]["differs"] is True
    delta = client.get(f"/runs/{rid}/tensor", params={"name": "delta"}).json()
    assert delta["shape"] == [2, 6]
    row = client.get(f"/runs/{rid}/tensor", params={"name": "top_ids", "layer": 1}).json()
    assert row["shape"] == [6, 10]
    att = client.get(f"/runs/{rid}/tensor", params={"name": "attention", "layer": 0}).json()
    assert len(att["pattern"]) == 4

    export = client.get(f"/experiments/{eid}/export")
    assert export.headers["content-type"] == "application/zip" and len(export.content) > 100

    cmp = client.get("/compare", params={"a": rid, "b": rid2}).json()
    assert cmp["status"] == "reproduced"

    listed = client.get("/experiments").json()["experiments"]
    assert listed[0]["latest_run_id"]
    assert client.post(f"/experiments/{eid}/pin").json()["pinned"] is True


def test_settings_and_system(client):
    s = client.put("/settings", json={"max_seq_len": 32}).json()
    assert s["max_seq_len"] == 32
    r = client.post("/tokenize", json={"model": "fixture-tiny", "prompt": " ".join(["the"] * 40)})
    assert r.status_code == 413
    system = client.get("/system").json()
    assert "cpu" in system["devices"] and system["worker"]["cache_budget_bytes"] > 0
    assert client.put("/settings", json={"device": "quantum"}).status_code == 422
    assert "artifact_bytes" in client.post("/cleanup").json()


def test_inspect_experiment(client):
    cfg = {"kind": "inspect", "model": "fixture-tiny", "prompt": "the capital of France is",
           "target": "Paris", "alternative": "Rome"}
    exp = client.post("/experiments", json=cfg).json()
    job = client.post(f"/experiments/{exp['id']}/run").json()
    client.get(f"/jobs/{job['id']}/events")
    exp = client.get(f"/experiments/{exp['id']}").json()
    run = client.get(f"/runs/{exp['runs'][0]['id']}").json()
    assert len(run["summary"]["lens_metric"]) == 3
    assert run["summary"]["lens_metric"][-1] == pytest.approx(run["baseline_metric"], abs=1e-4)
    json.dumps(run)


CIRCUIT_CFG = {**PATCH_CFG, "kind": "circuit", "top_heads": 3, "max_edges": 4}


def _run(client, cfg):
    exp = client.post("/experiments", json=cfg).json()
    job = client.post(f"/experiments/{exp['id']}/run").json()
    client.get(f"/jobs/{job['id']}/events")
    return client.get(f"/experiments/{exp['id']}").json(), job


def test_circuit_experiment(client):
    exp, job = _run(client, CIRCUIT_CFG)
    assert exp["status"] == "completed", client.get(f"/jobs/{job['id']}").json()["error"]
    run = client.get(f"/runs/{exp['runs'][0]['id']}").json()
    s = run["summary"]
    assert len(s["head_delta"]) == 2 and len(s["head_delta"][0]) == 4
    assert len(s["heads"]) == 3 and s["selection"].startswith("top 3")
    # Selected heads are the three largest |head patching delta|.
    flat = sorted(((abs(v), (l, h)) for l, row in enumerate(s["head_delta"]) for h, v in enumerate(row)),
                  reverse=True)
    assert sorted(map(tuple, s["heads"])) == sorted(h for _, h in flat[:3])
    assert s["joint"]["mode"] == "patch" and len(s["joint"]["leave_one_out"]) == 3
    for e in s["edges"]:
        assert e["sender"][0] < e["receiver"][0] and "path_delta" in e
    assert "None of this establishes a circuit" in s["caveat"]
    hd = client.get(f"/runs/{run['id']}/tensor", params={"name": "composition_v"}).json()
    assert hd["shape"] == [2, 4, 2, 4]
    paths = [i for i in client.get(f"/runs/{run['id']}/interventions").json()["interventions"]
             if i["hook"].startswith("path:")]
    assert len(paths) == len(s["edges"])


def test_circuit_with_user_heads_and_zero_mode(client):
    exp, _ = _run(client, {**CIRCUIT_CFG, "heads": [[0, 1], [1, 2]], "joint_mode": "zero"})
    s = client.get(f"/runs/{exp['runs'][0]['id']}").json()["summary"]
    assert s["selection"] == "user" and s["heads"] == [[0, 1], [1, 2]]
    assert s["joint"]["mode"] == "zero"
    bad, job = _run(client, {**CIRCUIT_CFG, "heads": [[9, 0]]})
    assert bad["status"] == "failed" and bad["error"]["code"] == "invalid_input"


def test_annotations_roundtrip_and_export(client):
    import io
    import zipfile

    exp, _ = _run(client, CIRCUIT_CFG)
    rid = exp["runs"][0]["id"]
    url = f"/experiments/{exp['id']}/annotations"
    a = client.post(url, json={"text": "L1H2 may move the country", "label": "hypothesis",
                               "run_id": rid, "target": {"kind": "head", "layer": 1, "head": 2}})
    assert a.status_code == 201
    client.post(url, json={"text": "check with more prompts", "label": "todo"})
    notes = client.get(url).json()["annotations"]
    assert [n["label"] for n in notes] == ["hypothesis", "todo"]
    assert notes[0]["target"] == {"kind": "head", "layer": 1, "head": 2}
    assert client.post(url, json={"text": "", "label": "todo"}).status_code == 422
    assert client.post(url, json={"text": "x", "label": "proof"}).status_code == 422

    data = client.get(f"/experiments/{exp['id']}/export").content
    manifest = json.loads(zipfile.ZipFile(io.BytesIO(data)).read("manifest.json"))
    assert [n["text"] for n in manifest["annotations"]][0] == "L1H2 may move the country"

    assert client.delete(f"/annotations/{notes[1]['id']}").status_code == 200
    assert len(client.get(url).json()["annotations"]) == 1
    assert client.delete(f"/annotations/{notes[1]['id']}").status_code == 404


SUITE = {
    "name": "api-suite",
    "defaults": {"kind": "patching", "model": "fixture-tiny", "hook": "resid_pre", "seed": 0},
    "cases": [
        {"name": "France", "clean_prompt": "the capital of France is", "corrupt_prompt": "the capital of Italy is",
         "target": "Paris", "alternative": "Rome", "expect": {"clean_gt_corrupt": True}},
        {"clean_prompt": "the capital of Japan is", "corrupt_prompt": "the capital of Egypt is",
         "target": "Tokyo", "alternative": "Cairo"},
        {"name": "bad target", "clean_prompt": "the capital of France is", "corrupt_prompt": "the capital of Italy is",
         "target": "New York", "alternative": "Rome"},
    ],
}


def _wait_suite(client, sid, timeout=120):
    import time

    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get(f"/suites/{sid}").json()
        if s["status"] != "running":
            return s
        time.sleep(0.2)
    raise AssertionError("suite did not finish")


def test_suite_runs_links_runs_and_aggregates(client):
    started = client.post("/suites", json=SUITE)
    assert started.status_code == 201
    s = _wait_suite(client, started.json()["id"])
    assert s["status"] == "completed"
    names = [c["name"] for c in s["cases"]]
    assert names == ["France", "api-suite #2", "bad target"]
    ok, ok2, bad = s["cases"]
    assert ok["status"] == ok2["status"] == "ok"
    # Each case is an ordinary run with its own evidence.
    run = client.get(f"/runs/{ok['run_id']}").json()
    assert run["experiment_id"] == ok["experiment_id"]
    assert run["baseline_metric"] == pytest.approx(ok["baseline"])
    assert run["summary"]["source_metric"] == pytest.approx(ok["source"])
    assert ok["check_result"] == ("pass" if ok["source"] > ok["baseline"] else "fail")
    assert ok2["check_result"] is None
    # A failing case is recorded as an error without a run and does not stop the suite.
    assert bad["status"] == "error" and bad["run_id"] is None
    assert bad["error"]["code"] == "invalid_input"
    agg = s["aggregate"]
    assert (agg["n_cases"], agg["n_ok"], agg["n_errors"]) == (3, 2, 1)
    gaps = sorted(c["source"] - c["baseline"] for c in (ok, ok2))
    assert agg["clean_minus_corrupt_gap"]["min"] == pytest.approx(gaps[0])
    assert agg["clean_minus_corrupt_gap"]["max"] == pytest.approx(gaps[1])
    listed = client.get("/suites").json()
    assert listed["suites"][0]["id"] == s["id"] and listed["suites"][0]["n_ok"] == 2
    assert client.delete(f"/suites/{s['id']}").status_code == 200
    assert client.get(f"/suites/{s['id']}").status_code == 404
    # Deleting a suite keeps the experiments it created.
    assert client.get(f"/experiments/{ok['experiment_id']}").status_code == 200


def test_suite_validates_every_case_before_running(client):
    bad = {**SUITE, "cases": SUITE["cases"] + [{"clean_prompt": "x", "kind": "nonsense"}]}
    r = client.post("/suites", json=bad)
    assert r.status_code == 422
    assert "Case 4" in r.json()["error"]["message"]
    assert client.get("/suites").json()["suites"] == []
    r = client.post("/suites", json={**SUITE, "cases": [{**SUITE["cases"][0], "expect": {"magic": 1}}]})
    assert r.status_code == 422 and "unknown expectation" in r.json()["error"]["message"]
    assert client.post("/suites", json={"name": "empty", "cases": []}).status_code == 422


def test_suite_cancel_marks_remaining_cases(client):
    many = {**SUITE, "cases": [SUITE["cases"][0]] * 30}
    sid = client.post("/suites", json=many).json()["id"]
    assert client.post("/suites", json=SUITE).status_code == 422  # one suite at a time
    client.post(f"/suites/{sid}/cancel")
    s = _wait_suite(client, sid)
    assert s["status"] == "cancelled"
    statuses = {c["status"] for c in s["cases"]}
    assert statuses <= {"ok", "cancelled"} and "cancelled" in statuses
    assert all(c["run_id"] for c in s["cases"] if c["status"] == "ok")
    assert all(c["run_id"] is None for c in s["cases"] if c["status"] == "cancelled")


def test_example_suites_listed(client):
    ex = client.get("/suites/examples").json()["examples"]
    files = {e["file"] for e in ex}
    assert {"fixture_sanity.json", "gpt2_capitals.json"} <= files
    gpt2 = next(e for e in ex if e["file"] == "gpt2_capitals.json")
    assert gpt2["n_cases"] == 25
