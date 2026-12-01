import json
import os
import pickle
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ase import Atoms
from ase.io import read
from ase.neighborlist import natural_cutoffs, neighbor_list
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from ensemble_predictor import FormationEnergyEnsemble
from predictor import FormationEnergyPredictor

app = FastAPI()

# 允许跨域请求，以便前端可以访问后端 API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有来源（在生产环境中应该限制）
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. 在程序启动时就加载模型（避免重复加载）
# 使用基于当前文件的绝对路径，适配当前项目结构
base_dir = os.path.dirname(os.path.abspath(__file__))
use_ensemble = FormationEnergyEnsemble.has_weights(base_dir)
if use_ensemble:
    predictor = FormationEnergyEnsemble(base_dir)
    model_name = predictor.name
else:
    predictor = FormationEnergyPredictor(
        model_path=os.path.join(base_dir, "models", "formation_energy_model.pth"),
        feature_path=os.path.join(base_dir, "atom_features.pth"),
    )
    model_name = "CrystalTransformer"


# 提供静态前端文件服务
frontend_dir = os.path.join(base_dir, "frontend")
if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


@app.get("/")
def read_root():
    if os.path.exists(os.path.join(frontend_dir, "index.html")):
        return FileResponse(os.path.join(frontend_dir, "index.html"))
    return {"message": "二维材料缺陷预测平台后端已启动"}


@app.get("/model")
def model_info():
    return {"name": model_name, "supports_defect_metadata": use_ensemble}


def predict_structure(structure, **defect_metadata):
    if use_ensemble:
        return predictor.predict(structure, **defect_metadata)
    return predictor.predict(structure)


def read_uploaded_structure(file: UploadFile) -> Atoms:
    """Read the same frame and format for preview and prediction."""
    with TemporaryDirectory(prefix="dast-structure-") as temp_dir:
        path = Path(temp_dir) / Path(file.filename or "structure").name
        with path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        return read(path)


@app.post("/preview_structure")
def preview_structure(file: UploadFile = File(...)):
    try:
        structure = read_uploaded_structure(file)
        if not len(structure):
            raise ValueError("结构中没有原子")
        positions = structure.get_positions()
        cell = structure.cell.array
        if not np.isfinite(positions).all() or not np.isfinite(cell).all():
            raise ValueError("结构中有无效的原子坐标或晶胞参数")

        # Draw only bonds between atoms in the uploaded frame. The crystal's
        # periodicity is preserved separately for the unit-cell outline.
        display_structure = Atoms(numbers=structure.numbers, positions=positions)
        first, second = neighbor_list(
            "ij", display_structure, natural_cutoffs(display_structure, mult=1.15)
        )
        unique = first < second
        return {
            "status": "success",
            "formula": structure.get_chemical_formula(),
            "symbols": structure.get_chemical_symbols(),
            "positions": positions.tolist(),
            "cell": cell.tolist(),
            "pbc": structure.pbc.tolist(),
            "bonds": np.column_stack((first[unique], second[unique])).tolist(),
        }
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@app.post("/predict")
def predict_formation_energy(
    file: UploadFile = File(...),
    defect_type: str | None = Form(None),
    dopant: str | None = Form(None),
):
    try:
        structure = read_uploaded_structure(file)
        result = predict_structure(structure, defect_type=defect_type, dopant=dopant)
        return {
            "filename": file.filename,
            "formation_energy": result,
            "model": model_name,
            "status": "success",
        }
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@app.post("/predict_batch_stream")
async def predict_batch_stream(
    file_path: str | None = Form(None),
    file: UploadFile | None = File(None),
):
    async def generate():
        try:
            if file_path and os.path.exists(file_path):
                with open(file_path, "rb") as source:
                    data = await run_in_threadpool(pickle.load, source)
            elif file:
                data = await run_in_threadpool(pickle.load, file.file)
            else:
                yield json.dumps({"status": "error", "message": "未提供文件或文件路径"}) + "\n"
                return

            if isinstance(data, dict) and "data" in data:
                data = data["data"]
            if not isinstance(data, list):
                yield json.dumps({"status": "error", "message": "不支持的数据格式，需要List[dict]"}) + "\n"
                return

            total = len(data)
            yield json.dumps({"status": "start", "total": total, "model": model_name}) + "\n"

            for i, item in enumerate(data):
                try:
                    if not all(key in item for key in ("numbers", "positions", "cell")):
                        raise ValueError("缺少必要的结构信息 (numbers, positions, cell)")
                    atoms = Atoms(
                        numbers=item["numbers"],
                        positions=item["positions"],
                        cell=item["cell"],
                        pbc=item.get("pbc", True),
                        info=item.get("metadata") or {},
                    )
                    res = await run_in_threadpool(
                        predict_structure,
                        atoms,
                        defect_type=item.get("defect_type") or item.get("defecttype"),
                        dopant=item.get("dopant"),
                        defect_mask=item.get("defect_mask"),
                    )

                    yield json.dumps({
                        "status": "progress",
                        "current": i + 1,
                        "total": total,
                        "result": {
                            "id": str(item.get('id', item.get('unique_id', i))),
                            "formula": atoms.get_chemical_formula(),
                            "formation_energy": float(res)
                        }
                    }) + "\n"
                except Exception as e:
                    yield json.dumps({
                        "status": "progress_error",
                        "current": i + 1,
                        "message": str(e)
                    }) + "\n"

            yield json.dumps({"status": "done"}) + "\n"

        except Exception as e:
            yield json.dumps({"status": "error", "message": f"处理批次数据时出错: {str(e)}"}) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")
