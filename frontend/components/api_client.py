"""HTTP & in-process FastAPI client connecting Streamlit to the CausalTwin backend."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import httpx

from backend.config import API_BASE_URL


class BackendAPIError(RuntimeError):
    """Raised when the FastAPI backend returns an error or is unreachable."""


_LOCAL_TEST_CLIENT: Any = None


def _get_embedded_client() -> Any:
    """Lazily initialize an in-process FastAPI TestClient if external Uvicorn is not running."""
    global _LOCAL_TEST_CLIENT
    if _LOCAL_TEST_CLIENT is None:
        from fastapi.testclient import TestClient
        from backend.main import app

        client = TestClient(app)
        client.__enter__()
        _LOCAL_TEST_CLIENT = client
    return _LOCAL_TEST_CLIENT


class CausalTwinAPIClient:
    """Typed client communicating with FastAPI over HTTP (with automatic in-process fallback)."""

    def __init__(self, base_url: str = API_BASE_URL, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.connection_mode: str = "FastAPI REST Server"

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        resp = None
        try:
            with httpx.Client(timeout=self.timeout, trust_env=False) as client:
                resp = client.request(method, url, **kwargs)
            self.connection_mode = f"FastAPI REST ({self.base_url})"
        except httpx.RequestError:
            # Seamless fallback to in-process FastAPI backend modules when uvicorn isn't launched separately
            try:
                local_client = _get_embedded_client()
                resp = local_client.request(method, path, **kwargs)
                self.connection_mode = "Embedded FastAPI Backend"
            except Exception as exc:
                raise BackendAPIError(
                    f"Cannot connect to CausalTwin backend at {self.base_url} or embedded engine: {exc}"
                ) from exc

        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise BackendAPIError(f"API error ({resp.status_code}): {detail}")
        return resp.json()

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/api/health")

    def list_datasets(self) -> List[Dict[str, Any]]:
        return self._request("GET", "/api/datasets")

    def generate_dataset(
        self,
        n_samples: int,
        seed: int,
        dataset_name: str,
        failure_regime: str,
        append_to_dataset_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        return self._request(
            "POST",
            "/api/datasets/generate",
            json={
                "n_samples": n_samples,
                "seed": seed,
                "dataset_name": dataset_name,
                "failure_regime": failure_regime,
                "append_to_dataset_id": append_to_dataset_id,
            },
        )

    def upload_csv(
        self,
        filename: str,
        content: bytes,
        dataset_name: str,
        append_to_dataset_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        data: Dict[str, Any] = {"dataset_name": dataset_name}
        if append_to_dataset_id is not None:
            data["append_to_dataset_id"] = str(append_to_dataset_id)
        return self._request(
            "POST",
            "/api/datasets/upload",
            files={"file": (filename, content, "text/csv")},
            data=data,
        )

    def get_telemetry(self, dataset_id: int, limit: int = 250) -> Dict[str, Any]:
        return self._request("GET", f"/api/datasets/{dataset_id}/telemetry", params={"limit": limit})

    def preview_dataset(self, dataset_id: int, limit: int = 100, offset: int = 0) -> Dict[str, Any]:
        return self._request(
            "GET",
            f"/api/datasets/{dataset_id}/preview",
            params={"limit": limit, "offset": offset},
        )

    def get_graph(self, dataset_id: int) -> Dict[str, Any]:
        return self._request("GET", f"/api/datasets/{dataset_id}/graph")

    def discover_graph(
        self,
        dataset_id: int,
        algorithm: str = "hybrid",
        alpha: float = 0.05,
        n_bootstrap: int = 15,
    ) -> Dict[str, Any]:
        return self._request(
            "POST",
            f"/api/datasets/{dataset_id}/discover",
            json={"algorithm": algorithm, "alpha": alpha, "n_bootstrap": n_bootstrap},
        )

    def get_inference(self, dataset_id: int, run_refutation: bool = True) -> Dict[str, Any]:
        return self._request(
            "GET",
            f"/api/datasets/{dataset_id}/inference",
            params={"run_refutation": run_refutation},
        )

    def simulate(
        self,
        dataset_id: int,
        baseline_state: Dict[str, float],
        interventions: Optional[Dict[str, float]] = None,
        interventions_pct: Optional[Dict[str, float]] = None,
        pressure_unit: str = "bar",
        n_mc_samples: int = 300,
    ) -> Dict[str, Any]:
        return self._request(
            "POST",
            "/api/simulate",
            json={
                "dataset_id": dataset_id,
                "baseline_state": baseline_state,
                "interventions": interventions or {},
                "interventions_pct": interventions_pct or {},
                "pressure_unit": pressure_unit,
                "n_mc_samples": n_mc_samples,
            },
        )

    def simulate_batch(
        self,
        dataset_id: int,
        baseline_state: Dict[str, float],
        scenarios: List[Dict[str, Any]],
        pressure_unit: str = "bar",
        n_mc_samples: int = 250,
    ) -> Dict[str, Any]:
        return self._request(
            "POST",
            "/api/simulate/batch",
            json={
                "dataset_id": dataset_id,
                "baseline_state": baseline_state,
                "scenarios": scenarios,
                "pressure_unit": pressure_unit,
                "n_mc_samples": n_mc_samples,
            },
        )

    def counterfactual(
        self,
        dataset_id: int,
        observed_state: Dict[str, float],
        observed_failure: int = 1,
        counterfactual_interventions: Optional[Dict[str, float]] = None,
        counterfactual_interventions_pct: Optional[Dict[str, float]] = None,
        pressure_unit: str = "bar",
        n_mc_samples: int = 250,
    ) -> Dict[str, Any]:
        return self._request(
            "POST",
            "/api/counterfactual",
            json={
                "dataset_id": dataset_id,
                "observed_state": observed_state,
                "observed_failure": observed_failure,
                "counterfactual_interventions": counterfactual_interventions or {},
                "counterfactual_interventions_pct": counterfactual_interventions_pct or {},
                "pressure_unit": pressure_unit,
                "n_mc_samples": n_mc_samples,
            },
        )

    def run_demo(
        self,
        dataset_id: int,
        fault_type: str = "cooling_fouling",
        target_failure_prob: float = 0.20,
        seed: int = 123,
    ) -> Dict[str, Any]:
        return self._request(
            "POST",
            "/api/demo/run",
            json={
                "dataset_id": dataset_id,
                "fault_type": fault_type,
                "target_failure_prob": target_failure_prob,
                "seed": seed,
            },
        )

    def recommend(
        self,
        dataset_id: int,
        baseline_state: Dict[str, float],
        target_failure_prob: float = 0.10,
        max_budget_usd: Optional[float] = None,
        locked_variables: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "dataset_id": dataset_id,
            "baseline_state": baseline_state,
            "target_failure_prob": target_failure_prob,
            "locked_variables": locked_variables or [],
        }
        if max_budget_usd is not None:
            payload["max_budget_usd"] = max_budget_usd
        return self._request("POST", "/api/recommend", json=payload)

    def validate_intervention(
        self,
        dataset_id: int,
        source_variable: str,
        baseline_value: float,
        intervened_value: float,
        observed_failure_delta: float,
        notes: str = "",
    ) -> Dict[str, Any]:
        return self._request(
            "POST",
            "/api/interventions/validate",
            json={
                "dataset_id": dataset_id,
                "source_variable": source_variable,
                "target_variable": "machine_failure",
                "baseline_value": baseline_value,
                "intervened_value": intervened_value,
                "observed_failure_delta": observed_failure_delta,
                "notes": notes,
            },
        )

    def list_interventions(self, dataset_id: int) -> List[Dict[str, Any]]:
        return self._request("GET", f"/api/datasets/{dataset_id}/interventions")
