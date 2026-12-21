"""
Nguoi phu trach: Doan Duong Gia
GET /du-lieu/mau : moi muc benh (0..4) lay 1 mau that cua bo du lieu, cho Man hinh 1.
"""
import json

from fastapi import APIRouter

from data.tien_xu_ly import load_raw_data

router = APIRouter()


@router.get("/mau")
def mau_du_lieu():
    df = load_raw_data()
    mau = df.groupby("num").head(1).sort_values("num")
    return json.loads(mau.to_json(orient="records"))
