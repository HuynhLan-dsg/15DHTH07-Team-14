"""
Nguoi phu trach: Doan Duong Gia
GET /ket-qua : doc cac file da tinh san trong results/ cho Man hinh 5 (khong tinh lai).
"""
import json
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException

router = APIRouter()
KET_QUA = Path(__file__).resolve().parents[2] / "results"


def _doc(ten):
    f = KET_QUA / ten
    if not f.exists():
        return None
    return json.loads(pd.read_csv(f).to_json(orient="records"))


@router.get("")
def ket_qua():
    tom_tat = _doc("baseline_tom_tat.csv")
    if tom_tat is None:
        raise HTTPException(404, "Chưa có results/baseline_tom_tat.csv, hãy chạy: python -m experiments.baseline_experiment")
    return {"tom_tat": tom_tat, "wilcoxon": _doc("baseline_wilcoxon.csv") or [], "quet_k": _doc("quet_k.csv")}
