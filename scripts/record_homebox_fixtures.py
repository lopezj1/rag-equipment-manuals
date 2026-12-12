"""Record Homebox API responses for the ``respx`` unit tests in ``tests/test_homebox_http.py``.

Run against a throwaway Homebox (never your real one: it registers a user and creates data):

    docker run -d --name hb-fixtures -p 127.0.0.1:37745:7745 \
        -e HBOX_OPTIONS_ALLOW_REGISTRATION=true \
        -e HBOX_AUTH_API_KEY_PEPPER=$(openssl rand -hex 32) \
        ghcr.io/sysadminsmedia/homebox:0.27.1
    uv run python scripts/record_homebox_fixtures.py http://localhost:37745
    docker rm -f hb-fixtures

Writes ``tests/fixtures/homebox/*.json`` (tokens are replaced by placeholders).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "homebox"
EMAIL = "fixtures@example.test"
PASSWORD = "fixture-password-1"
PDF = b"%PDF-1.4\n% generator manual\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"


def save(name: str, r: httpx.Response, scrub: dict[str, str] | None = None) -> dict:
    body = r.json() if r.content else None
    text = json.dumps({"status": r.status_code, "json": body}, indent=2)
    for secret, placeholder in (scrub or {}).items():
        text = text.replace(secret, placeholder)
    (OUT / f"{name}.json").write_text(text + "\n")
    print(f"{name}: {r.request.method} {r.request.url.path} -> {r.status_code}")
    return body


def main(base: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    c = httpx.Client(base_url=f"{base.rstrip('/')}/api/v1", timeout=30)
    save("status", c.get("/status"))
    c.post("/users/register", json={"email": EMAIL, "name": "fixtures", "password": PASSWORD})
    login = c.post("/users/login", json={"username": EMAIL, "password": PASSWORD})
    tok = login.json()
    raw = tok["token"].removeprefix("Bearer ")
    scrub = {raw: "SESSIONTOKEN", tok["attachmentToken"]: "ATTACHMENTTOKEN"}
    save("login", login, scrub)
    c.headers["Authorization"] = tok["token"]
    key = c.post("/users/self/api-keys", json={"name": "fixtures"})
    scrub[key.json()["token"]] = "hb_APIKEY"
    save("api_key_created", key, scrub)
    refresh = c.get("/users/refresh")
    scrub[refresh.json()["raw"]] = "REFRESHEDTOKEN"
    scrub[refresh.json()["attachmentToken"]] = "ATTACHMENTTOKEN2"
    save("refresh", refresh, scrub)
    c.headers["Authorization"] = f"Bearer {key.json()['token']}"

    types = {t["name"]: t["id"] for t in c.get("/entity-types").json()}
    garage = next(
        e
        for e in c.get("/entities", params={"isLocation": "true"}).json()["items"]
        if e["name"] == "Garage"
    )
    item = c.post(
        "/entities",
        json={
            "name": "Generator",
            "description": "Portable inverter generator",
            "entityTypeId": types["Item"],
            "parentId": garage["id"],
            "manufacturer": "Honda",
            "modelNumber": "EU2200i",
        },
    ).json()
    iid = item["id"]
    # Full replace: send back everything we want to keep (incl. assetId).
    keep = ("name", "description", "manufacturer", "modelNumber", "assetId", "quantity")
    c.put(
        f"/entities/{iid}",
        json={
            **{k: item[k] for k in keep},
            "id": iid,
            "serialNumber": "EAMJ-1234567",
            "parentId": garage["id"],
            "entityTypeId": types["Item"],
        },
    ).raise_for_status()
    c.post(
        "/entities", json={"name": "Drill", "entityTypeId": types["Item"], "parentId": garage["id"]}
    )
    save(
        "upload_manual",
        c.post(
            f"/entities/{iid}/attachments",
            files={"file": ("EU2200i manual.pdf", PDF, "application/pdf")},
            data={"type": "manual", "name": "EU2200i manual.pdf"},
        ),
    )
    c.post(
        f"/entities/{iid}/attachments",
        files={"file": ("front.png", b"\x89PNG\r\n\x1a\nfake", "image/png")},
        data={"type": "photo", "name": "front.png"},
    )
    entity = save("entity", c.get(f"/entities/{iid}"))
    save("entities", c.get("/entities"))
    save("entities_query", c.get("/entities", params={"q": "honda"}))
    save("asset", c.get(f"/assets/{entity['assetId']}"))
    save("asset_unknown", c.get("/assets/999-999"))
    save("entity_missing", c.get("/entities/00000000-0000-0000-0000-000000000000"))
    manual = next(a for a in entity["attachments"] if a["type"] == "manual")
    dl = c.get(f"/entities/{iid}/attachments/{manual['id']}")
    assert dl.content == PDF, "download returned different bytes"

    sched = save(
        "maintenance_created",
        c.post(
            f"/entities/{iid}/maintenance",
            json={
                "name": "Change oil",
                "description": "10W-30, 0.4 l",
                "scheduledDate": "2027-01-15",
            },
        ),
    )
    c.post(
        f"/entities/{iid}/maintenance",
        json={"name": "Clean spark arrester", "completedDate": "2026-11-01", "cost": "4.5"},
    )
    save("maintenance_item", c.get(f"/entities/{iid}/maintenance", params={"status": "both"}))
    save("maintenance_scheduled", c.get("/maintenance", params={"status": "scheduled"}))
    save("maintenance_both", c.get("/maintenance", params={"status": "both"}))
    save(
        "maintenance_updated",
        c.put(
            f"/maintenance/{sched['id']}",
            json={
                "name": "Change oil",
                "description": "10W-30, 0.4 l",
                "scheduledDate": "2027-01-22",
                "completedDate": "",
                "cost": "0",
            },
        ),
    )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:37745")
