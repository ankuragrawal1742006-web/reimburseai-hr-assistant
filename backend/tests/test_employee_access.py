import os
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

# main.py seeds demo policies and accounts at import time; point that one-time import at a temp DB too.
_IMPORT_DB_DIR = tempfile.TemporaryDirectory()
os.environ["DATABASE_PATH"] = str(Path(_IMPORT_DB_DIR.name) / "import.db")
import main


class EmployeeAccessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.original_db = main.DB
        main.DB = Path(self.temp.name) / "test.db"
        main.init_db()
        main.ensure_demo_employees()
        main.ensure_demo_admin()
        self.admin = TestClient(main.app)
        login = self.admin.post("/api/auth/login", json={"login": "admin@technova.demo", "password": "TechNova!2026"})
        self.assertEqual(login.status_code, 200, login.text)
        self.employees = {row["email"]: row for row in self.admin.get("/api/employees").json()}

    def tearDown(self):
        self.admin.close()
        main.DB = self.original_db
        self.temp.cleanup()

    def employee_client(self, email, password):
        client = TestClient(main.app)
        response = client.post("/api/auth/login", json={"login": email, "password": password})
        self.assertEqual(response.status_code, 200, response.text)
        return client, response.json()

    def test_employee_can_only_read_own_profile_and_records(self):
        maya = self.employees["maya.rao@example.com"]
        rohan = self.employees["rohan.shah@example.com"]
        client, account = self.employee_client("maya.rao@example.com", "MayaDemo!2026")
        try:
            listing = client.get("/api/employees")
            self.assertEqual([row["id"] for row in listing.json()], [maya["id"]])
            self.assertEqual(client.get(f"/api/employees/{maya['id']}").status_code, 200)
            self.assertEqual(client.get(f"/api/employees/{rohan['id']}").status_code, 403)
            self.assertEqual(client.post(f"/api/employees/{maya['id']}/records", json={
                "category": "Leave", "title": "Unauthorized", "details": "Should be rejected."
            }).status_code, 403)
            self.assertEqual(client.get("/api/analytics/overview").status_code, 403)
            self.assertEqual(account["employee_id"], maya["id"])
        finally:
            client.close()

    def test_employee_chat_uses_own_record_even_if_request_spoofs_another_id(self):
        captured = []
        session_ids = {}

        def fake_infer(question, context, history, complexity, selected_model=None, employee_context=""):
            captured.append(employee_context)
            remaining = re.search(r"(\d+) days remain", employee_context)
            answer = f"Your saved leave record says {remaining.group(1)} days remain [Source 2]." if remaining else "No leave balance was found."
            return selected_model or "test-model", answer, 100, 15, "test prompt", True

        with patch.object(main, "get_sources", return_value=[]), patch.object(main, "infer", side_effect=fake_infer):
            answers = {}
            for email, password in [
                ("aarav.mehta@example.com", "AaravDemo!2026"),
                ("maya.rao@example.com", "MayaDemo!2026"),
                ("rohan.shah@example.com", "RohanDemo!2026"),
            ]:
                client, account = self.employee_client(email, password)
                try:
                    response = client.post("/api/chat", json={
                        "question": "How many annual leave days do I have remaining?",
                        "mode": "optimized",
                        "employee_id": "an-admin-selected-different-employee",
                    })
                    self.assertEqual(response.status_code, 200, response.text)
                    result = response.json()
                    self.assertEqual(result["employee_id"], account["employee_id"])
                    self.assertFalse(result["cache_hit"])
                    self.assertTrue(any(source["document"] == "Employee record · Annual leave balance" for source in result["sources"]))
                    answers[email] = result["answer"]
                    session_ids[email] = result["session_id"]
                finally:
                    client.close()

        expected = {
            "aarav.mehta@example.com": "12 days",
            "maya.rao@example.com": "5 days",
            "rohan.shah@example.com": "1 days",
        }
        for email, balance in expected.items():
            self.assertIn(balance, answers[email])
        self.assertEqual(len(captured), 3)
        self.assertNotIn("Maya Rao", captured[0])
        self.assertNotIn("Rohan Shah", captured[0])
        self.assertNotIn("Aarav Mehta", captured[1])
        self.assertNotIn("Rohan Shah", captured[1])
        self.assertNotIn("Aarav Mehta", captured[2])
        self.assertNotIn("Maya Rao", captured[2])

        maya_client, _ = self.employee_client("maya.rao@example.com", "MayaDemo!2026")
        try:
            sessions = maya_client.get("/api/conversations").json()
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0]["id"], session_ids["maya.rao@example.com"])
            self.assertEqual(maya_client.get(f"/api/conversations/{session_ids['rohan.shah@example.com']}").status_code, 403)
            self.assertEqual(self.admin.get(f"/api/conversations/{session_ids['rohan.shah@example.com']}").status_code, 200)
        finally:
            maya_client.close()

    def test_admin_can_create_employee_login_and_records(self):
        profile = self.admin.post("/api/employees", json={
            "full_name": "New Demo Employee",
            "email": "new.demo.employee@example.com",
            "department": "Finance",
            "role": "Analyst",
            "account_password": "InitialPass!2026",
        })
        self.assertEqual(profile.status_code, 200, profile.text)
        employee_id = profile.json()["id"]
        record = self.admin.post(f"/api/employees/{employee_id}/records", json={
            "category": "Leave",
            "title": "Annual leave balance",
            "details": "Demo record: 9 annual leave days remain.",
            "effective_date": "2026-12-12",
        })
        self.assertEqual(record.status_code, 200, record.text)
        employee, account = self.employee_client("new.demo.employee@example.com", "InitialPass!2026")
        try:
            self.assertEqual(account["employee_id"], employee_id)
            self.assertEqual(employee.get(f"/api/employees/{employee_id}").json()["records"][0]["title"], "Annual leave balance")
            self.assertEqual(employee.get("/api/employees").json()[0]["id"], employee_id)
        finally:
            employee.close()
            self.assertEqual(self.admin.delete(f"/api/employees/{employee_id}").status_code, 200)

    def test_admin_can_view_all_employees_and_preflight_reaches_cors(self):
        listing = self.admin.get("/api/employees")
        self.assertEqual(len(listing.json()), 3)
        preflight = self.admin.options("/api/chat", headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
        self.assertEqual(preflight.status_code, 200)
        self.assertEqual(preflight.headers.get("access-control-allow-origin"), "http://localhost:5173")
        self.assertEqual(preflight.headers.get("access-control-allow-credentials"), "true")

    def test_cost_analytics_reads_recorded_stage_costs(self):
        metrics = {"input_tokens": 100, "stages": [{
            "stage": "LLM inference", "status": "complete", "tokens": 100, "cost_usd": 0.0125,
        }]}
        with main.db() as conn:
            conn.execute("INSERT INTO executions VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (
                "analytics-cost-test", "analytics-session", "test question", "test answer", "baseline",
                "test-model", main.now(), 500, 0.0125, json.dumps(metrics), "[]", 0,
            ))
        response = self.admin.get("/api/analytics/stages")
        self.assertEqual(response.status_code, 200, response.text)
        llm = next(row for row in response.json() if row["stage"] == "LLM inference")
        self.assertEqual(llm["tokens"], 100)
        self.assertAlmostEqual(llm["cost_usd"], 0.0125)


if __name__ == "__main__":
    unittest.main()
