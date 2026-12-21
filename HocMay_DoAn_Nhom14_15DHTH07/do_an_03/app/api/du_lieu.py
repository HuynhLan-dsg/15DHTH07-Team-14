"""
Nguoi phu trach:
Huynh Van Lan

Endpoint:
- Thong ke dataset
- Thong tin EDA
"""
from fastapi import APIRouter

import pandas as pd
import numpy as np
from data.tien_xu_ly import (load_processed_data, load_raw_data)

router = APIRouter()


@router.get("/thong-ke")
def thong_ke():

    df = load_raw_data()

    missing = (df == "?").sum().sum()

    return {
        "samples": len(df),
        "features": len(df.columns)-1,
        "missing_values": int(missing)
    }
@router.get("/thong-ke-sau-xu-ly")
def thong_ke_sau_xu_ly():

    df = load_processed_data()

    return {
        "samples": len(df),
        "features": len(df.columns)-1,
        "missing_values": int(
            df.isnull().sum().sum()
        )
    }
@router.get("/phan-bo-benh")
def phan_bo_benh():

    df = load_processed_data()

    result = df["num"].value_counts()

    return result.to_dict()