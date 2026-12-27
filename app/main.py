"""FastAPI backend for the Fine Radar interactive web dashboard."""

from __future__ import annotations

import json
import logging
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
APP_STATIC_DIR = BASE_DIR / "app" / "static"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

app = FastAPI(
    title="Fine Radar — Detroit Blight Ticket Payment Prediction",
    description="Interactive ML dashboard for exploring model evaluation and prioritizing unpaid tickets.",
    version="1.0.0",
)

if APP_STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(APP_STATIC_DIR)), name="static")


def _read_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.exception("Failed to read JSON file: %s", path)
        return None


@lru_cache(maxsize=1)
def _load_model() -> Any | None:
    model_path = MODELS_DIR / "best_pipeline.joblib"
    if not model_path.exists():
        return None
    return joblib.load(model_path)


@lru_cache(maxsize=1)
def _load_predictions_df() -> pd.DataFrame | None:
    preds_path = OUTPUTS_DIR / "predictions.csv"
    if not preds_path.exists():
        return None
    df = pd.read_csv(preds_path)
    return df


def _classify_risk(prob_paid: float) -> tuple[str, str]:
    """Map predicted probability of on-time payment to city review priority."""
    if prob_paid < 0.08:
        return "High Risk", "high"
    if prob_paid < 0.20:
        return "Medium Risk", "medium"
    return "Lower Risk", "low"


class PredictRequest(BaseModel):
    """Input schema for single-ticket payment prediction."""

    agency_name: str = Field(
        default="Buildings, Safety Engineering & Env Department", max_length=200
    )
    inspector_name: str = Field(default="Unknown", max_length=200)
    violation_code: str = Field(default="9-1-36(a)", max_length=100)
    disposition: str = Field(default="Responsible by Default", max_length=200)
    ticket_issued_date: str = Field(default="2014-06-15")
    hearing_date: str | None = Field(default="2014-08-15")
    fine_amount: float = Field(default=250.0, ge=0.0, le=50000.0)
    late_fee: float = Field(default=25.0, ge=0.0, le=20000.0)
    discount_amount: float = Field(default=0.0, ge=0.0, le=20000.0)
    admin_fee: float = Field(default=20.0, ge=0.0, le=5000.0)
    state_fee: float = Field(default=10.0, ge=0.0, le=5000.0)
    clean_up_cost: float = Field(default=0.0, ge=0.0, le=50000.0)
    lat: float | None = Field(default=42.38, ge=41.5, le=43.5)
    lon: float | None = Field(default=-83.10, ge=-84.0, le=-82.0)
    grafitti_status: str | None = Field(default=None)
    country: str = Field(default="USA", max_length=50)
    state: str = Field(default="MI", max_length=20)

    @field_validator("ticket_issued_date")
    @classmethod
    def validate_issue_date(cls, value: str) -> str:
        """Require a valid ISO calendar date (YYYY-MM-DD)."""
        cleaned = value.strip()
        try:
            date.fromisoformat(cleaned)
        except ValueError as exc:
            raise ValueError(
                "ticket_issued_date must be a valid YYYY-MM-DD date."
            ) from exc
        return cleaned

    @field_validator("hearing_date", mode="before")
    @classmethod
    def validate_hearing_date(cls, value: Any) -> str | None:
        """Normalize blank hearing dates to None and validate YYYY-MM-DD format."""
        if value is None:
            return None
        cleaned = str(value).strip()
        if not cleaned:
            return None
        try:
            date.fromisoformat(cleaned)
        except ValueError as exc:
            raise ValueError("hearing_date must be a valid YYYY-MM-DD date.") from exc
        return cleaned

    @field_validator(
        "agency_name",
        "inspector_name",
        "violation_code",
        "disposition",
        "country",
        "state",
    )
    @classmethod
    def strip_text_fields(cls, value: str) -> str:
        """Trim surrounding whitespace from text inputs."""
        return value.strip()


@app.exception_handler(Exception)
async def safe_exception_handler(request: Any, exc: Exception) -> JSONResponse:
    """Prevent leaking raw Python stack traces to end users."""
    logger.exception("Unhandled error on %s", getattr(request, "url", "unknown"))
    return JSONResponse(
        status_code=500,
        content={
            "error": "An unexpected error occurred while processing your request. "
            "Please verify inputs or ensure the training pipeline has been run."
        },
    )


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the single-page Fine Radar dashboard."""
    index_file = APP_STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(
            status_code=404, detail="Dashboard frontend files not found."
        )
    return FileResponse(index_file)


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Quick readiness check for model and evaluation artifacts."""
    return {
        "status": "ok",
        "model_ready": (MODELS_DIR / "best_pipeline.joblib").exists(),
        "metrics_ready": (OUTPUTS_DIR / "metrics.json").exists(),
        "predictions_ready": (OUTPUTS_DIR / "predictions.csv").exists(),
        "ablation_ready": (OUTPUTS_DIR / "ablation_results.json").exists(),
    }


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    """Return headline metrics, metadata, and prediction queue summary."""
    metrics = _read_json(OUTPUTS_DIR / "metrics.json")
    metadata = _read_json(MODELS_DIR / "training_metadata.json")
    preds_df = _load_predictions_df()

    if metrics is None:
        return {
            "ready": False,
            "message": "No evaluation outputs found yet. Run train.py first.",
        }

    queue_stats: dict[str, Any] = {}
    if preds_df is not None and len(preds_df) > 0:
        probs = preds_df["predicted_probability_paid_on_time"]
        queue_stats = {
            "total_test_tickets": int(len(preds_df)),
            "high_risk_count": int((probs < 0.08).sum()),
            "medium_risk_count": int(((probs >= 0.08) & (probs < 0.20)).sum()),
            "lower_risk_count": int((probs >= 0.20).sum()),
            "avg_probability": round(float(probs.mean()), 4),
            "median_probability": round(float(probs.median()), 4),
        }

    return {
        "ready": True,
        "metrics": metrics,
        "metadata": metadata,
        "queue_stats": queue_stats,
    }


@app.get("/api/curves")
def get_curves() -> dict[str, Any]:
    data = _read_json(OUTPUTS_DIR / "curves_data.json")
    if data is None:
        return {"ready": False, "message": "ROC/PR curve data not available yet."}
    return {"ready": True, "data": data}


@app.get("/api/confusion-matrix")
def get_confusion_matrix() -> dict[str, Any]:
    data = _read_json(OUTPUTS_DIR / "confusion_matrix.json")
    if data is None:
        return {"ready": False, "message": "Confusion matrix data not available yet."}
    return {"ready": True, "data": data}


@app.get("/api/calibration")
def get_calibration() -> dict[str, Any]:
    data = _read_json(OUTPUTS_DIR / "calibration_data.json")
    if data is None:
        return {"ready": False, "message": "Calibration data not available yet."}
    return {"ready": True, "data": data}


@app.get("/api/features")
def get_features() -> dict[str, Any]:
    data = _read_json(OUTPUTS_DIR / "feature_importance.json")
    if data is None:
        return {"ready": False, "message": "Feature importance data not available yet."}
    return {"ready": True, "data": data}


@app.get("/api/ablation")
def get_ablation() -> dict[str, Any]:
    """Return Day-0 issuance-time ablation results for transparent comparison."""
    data = _read_json(OUTPUTS_DIR / "ablation_results.json")
    if data is None:
        return {
            "ready": False,
            "message": "Issuance-time ablation results not available yet.",
        }
    return {"ready": True, "data": data}


@app.get("/api/options")
def get_options() -> dict[str, Any]:
    meta = _read_json(MODELS_DIR / "training_metadata.json")
    if meta and "ui_reference" in meta:
        return {"ready": True, "options": meta["ui_reference"]}
    return {
        "ready": True,
        "options": {
            "agencies": [
                "Buildings, Safety Engineering & Env Department",
                "Department of Public Works",
                "Detroit Police Department",
                "Health Department",
            ],
            "dispositions": [
                "Responsible by Default",
                "Responsible by Admission",
                "Responsible by Determination",
                "Responsible (Fine Waived) by Deter",
            ],
            "violation_codes": [
                "9-1-36(a)",
                "22-2-88",
                "22-2-45",
                "61-81.0100/32.0066",
            ],
            "states": ["MI", "OH", "IL", "NY", "CA", "FL", "TX", "OTHER"],
            "defaults": {
                "fine_amount": 250.0,
                "late_fee": 25.0,
                "discount_amount": 0.0,
                "admin_fee": 20.0,
                "state_fee": 10.0,
                "clean_up_cost": 0.0,
                "lat": 42.38,
                "lon": -83.10,
            },
        },
    }


@app.post("/api/predict")
def predict_single(payload: PredictRequest) -> dict[str, Any]:
    """Score a single ticket using the saved end-to-end scikit-learn Pipeline."""
    model = _load_model()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Trained model is not available yet. Run the training script first.",
        )

    judgment = (
        payload.fine_amount
        + payload.late_fee
        + payload.admin_fee
        + payload.state_fee
        + payload.clean_up_cost
        - payload.discount_amount
    )

    row = pd.DataFrame(
        [
            {
                "ticket_id": 0,
                "agency_name": payload.agency_name,
                "inspector_name": payload.inspector_name or "Unknown",
                "violation_code": payload.violation_code,
                "disposition": payload.disposition,
                "ticket_issued_date": payload.ticket_issued_date,
                "hearing_date": payload.hearing_date or np.nan,
                "fine_amount": payload.fine_amount,
                "late_fee": payload.late_fee,
                "discount_amount": payload.discount_amount,
                "admin_fee": payload.admin_fee,
                "state_fee": payload.state_fee,
                "clean_up_cost": payload.clean_up_cost,
                "judgment_amount": max(judgment, 0.0),
                "lat": payload.lat if payload.lat is not None else np.nan,
                "lon": payload.lon if payload.lon is not None else np.nan,
                "grafitti_status": payload.grafitti_status or np.nan,
                "country": payload.country,
                "state": payload.state,
            }
        ]
    )

    prob = float(np.clip(model.predict_proba(row)[0, 1], 0.0, 1.0))
    risk_label, risk_level = _classify_risk(prob)

    if risk_level == "high":
        summary = (
            "Very unlikely to be paid on time. Prioritize this ticket for proactive "
            "outreach, payment-plan reminders, or enforcement follow-up."
        )
    elif risk_level == "medium":
        summary = (
            "Moderate likelihood of payment. Consider including this ticket in a "
            "standard reminder cycle."
        )
    else:
        summary = (
            "Above-average likelihood of being paid on time compared with historical "
            "Detroit blight tickets (~7% baseline compliance)."
        )

    return {
        "probability_paid_on_time": round(prob, 4),
        "probability_percent": round(prob * 100.0, 1),
        "risk_label": risk_label,
        "risk_level": risk_level,
        "total_fee": round(max(judgment, 0.0), 2),
        "summary": summary,
    }


@app.get("/api/queue")
def get_priority_queue(
    search: str = Query(default="", max_length=64),
    risk: str = Query(default="all"),
    sort: str = Query(default="priority_rank"),
    order: str = Query(default="asc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=5, le=100),
) -> dict[str, Any]:
    """Return a filtered, sorted, paginated slice of test.csv predictions."""
    df = _load_predictions_df()
    if df is None or df.empty:
        return {
            "ready": False,
            "items": [],
            "total": 0,
            "page": page,
            "page_size": page_size,
            "total_pages": 0,
            "message": "predictions.csv not found yet. Run predict.py first.",
        }

    work = df

    # Filter by risk bucket
    probs = work["predicted_probability_paid_on_time"]
    risk_key = risk.strip().lower()
    if risk_key == "high":
        work = work[probs < 0.08]
    elif risk_key == "medium":
        work = work[(probs >= 0.08) & (probs < 0.20)]
    elif risk_key == "low":
        work = work[probs >= 0.20]

    # Search by literal ticket_id substring (regex=False avoids crashes on "[" etc.)
    q = search.strip()
    if q:
        work = work[
            work["ticket_id"].astype(str).str.contains(q, regex=False, na=False)
        ]

    # Sorting
    allowed_sort = {
        "priority_rank",
        "ticket_id",
        "predicted_probability_paid_on_time",
    }
    sort_col = sort if sort in allowed_sort else "priority_rank"
    ascending = order.lower() != "desc"
    work = work.sort_values(by=sort_col, ascending=ascending, kind="mergesort")

    total = int(len(work))
    total_pages = max(1, (total + page_size - 1) // page_size) if total > 0 else 0
    start = (page - 1) * page_size
    end = start + page_size
    slice_df = work.iloc[start:end]

    items: list[dict[str, Any]] = []
    for row in slice_df.itertuples(index=False):
        p = float(row.predicted_probability_paid_on_time)
        risk_label, risk_level = _classify_risk(p)
        items.append(
            {
                "ticket_id": int(row.ticket_id),
                "predicted_probability_paid_on_time": round(p, 4),
                "probability_percent": round(p * 100.0, 2),
                "priority_rank": int(row.priority_rank),
                "risk_label": risk_label,
                "risk_level": risk_level,
            }
        )

    return {
        "ready": True,
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
    }


@app.get("/api/download/predictions")
def download_predictions() -> FileResponse:
    """Download the full predictions.csv file."""
    preds_path = OUTPUTS_DIR / "predictions.csv"
    if not preds_path.exists():
        raise HTTPException(
            status_code=404, detail="predictions.csv has not been generated yet."
        )
    return FileResponse(
        path=str(preds_path),
        media_type="text/csv",
        filename="predictions.csv",
    )


def main() -> None:
    """Run the FastAPI server locally with uvicorn."""
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
