from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.du_lieu import router as du_lieu_router
from app.api.mau_du_lieu import router as mau_router
from app.api.ket_qua import router as ket_qua_router
from app.api.giam_chieu import router as pca_router
from app.api.du_doan import router as predict_router
from app.api.huan_luyen import router as train_router
from app.api.cay_quyet_dinh import router as tree_router

THU_MUC_APP = Path(__file__).parent

app = FastAPI(title="DA03 - Trái Tim Kể Chuyện")

# Giao diện web (HTML/CSS/JS thuần, chạy offline)
app.mount("/statics", StaticFiles(directory=THU_MUC_APP / "statics"), name="statics")


@app.get("/", include_in_schema=False)
def trang_chu():
    return FileResponse(THU_MUC_APP / "templates" / "index.html")


app.include_router(du_lieu_router, prefix="/du-lieu")
app.include_router(mau_router, prefix="/du-lieu")
app.include_router(ket_qua_router, prefix="/ket-qua")
app.include_router(pca_router, prefix="/pca")
app.include_router(predict_router, prefix="/predict")
app.include_router(train_router, prefix="/train")
# API hai cay
app.include_router(
    tree_router,
    prefix="/tree",
    tags=["Decision Tree Visualization"]
)
