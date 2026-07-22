# Unified MRI Toolkit

1. **Field Translation** — translate a 2D MRI slice between 3T / 7T / 11.7T field strengths (FiLM-conditioned Attention U-Net). One real trained checkpoint (`enhancement`, medicalnet-backbone, val_ssim 0.55 / val_psnr 17.3) is bundled and used by default; the other five (`joint_norm`, `stage1_3t7t`, `stage1_mednet`, `v2_medicalnet`, `v2_medicalnet_unfrozen`) are corrupted/truncated placeholders from the source repo — the API and UI both surface this explicitly (`checkpoint_status`).
2. **Tumor Segmentation** — segment whole tumor / tumor core / enhancing tumor from 4-modality BraTS scans (FLAIR/T1ce/T1/T2) with a real trained Swin UNETR checkpoint.
3. **7T/11.7T → 3T Downgrader** — simulate clinical 3T image quality from an ultra-high-field scan via B-spline resampling + physical Rician noise, with PSNR/SSIM/NRMSE metrics.

## Weights & sample data

`backend/weights/` and `backend/sample_data/` are **not committed to git** (the SwinUNETR checkpoint alone is ~256MB, over GitHub's 100MB per-file limit) — they're listed in `.gitignore`. After cloning, place them yourself before running the app:

```
backend/
  weights/
    field_translation/
      enhancement/{model_best.safetensors, meta_best.json}            # real, trained (medicalnet)
      joint_norm/{model_best.safetensors, meta_best.json}             # corrupted placeholder (medicalnet)
      stage1_3t7t/{model_best.safetensors, meta_best.json}            # corrupted placeholder (scratch encoder)
      stage1_mednet/{model_best.safetensors, meta_best.json}          # corrupted placeholder (medicalnet)
      v2_medicalnet/{model_best.safetensors, meta_best.json}          # corrupted placeholder (medicalnet)
      v2_medicalnet_unfrozen/{model_best.safetensors, meta_best.json} # corrupted placeholder (medicalnet)
    swin_unetr/
      model.pt
  sample_data/
    stanford/
      3T_t2star_gre2d_tra_0.2x0.2x1.0mm3.nii
      7T_t2star_gre2d_tra_0.2x0.2x1mm3.nii
      11.7T_t2star_gre2d_sag_0.2x0.2x1.0mm3.nii
    brats/
      BraTS2021_01111/{..._flair,_t1,_t1ce,_t2,_seg}.nii.gz
      BraTS2021_01619/{..._flair,_t1,_t1ce,_t2,_seg}.nii.gz
```

- **`weights/field_translation/*`** — `enhancement` is a real, verified checkpoint and is used by default. The other five ship as corrupted/truncated files from the source repo (fail to parse as valid safetensors) — the API detects this per-checkpoint (`GET /checkpoints` → `placeholder`, `/translate` → `checkpoint_status`) rather than guessing from file size, so dropping in real weights for any of them is picked up automatically. Each checkpoint's encoder architecture (`none` vs `medicalnet`) is fixed in `CHECKPOINT_ENCODER` in `app/models/field_translation/service.py` — a replacement file must match the architecture already mapped for that name.
- **`weights/swin_unetr/model.pt`** — a real trained SwinUNETR checkpoint (`state_dict` key), required for Tumor Segmentation to work.
- **`sample_data/`** — optional demo volumes used by the "sample"/"demo" buttons in each tool. The app works without them (endpoints just 404 on the sample/demo routes); uploading your own NIfTI files always works regardless.

## Run it

```bash
docker compose up --build
```

- Frontend: http://localhost:5173
- Backend + Swagger UI: http://localhost:8000/docs (OpenAPI JSON at http://localhost:8000/openapi.json)

### Without Docker

```bash
# backend
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app.main:app --reload

# frontend (separate terminal)
cd frontend
npm install
VITE_API_URL=http://localhost:8000 npm run dev
```

## Project layout

```
backend/
  app/
    models/{field_translation,tumor_segmentation,downgrader}/  # ported inference logic
    routers/       # FastAPI endpoints (drive the Swagger docs)
    schemas/       # Pydantic request/response models
    utils/         # NIfTI I/O, PNG rendering, in-memory volume cache
  weights/         # bundled checkpoints (1 real field-translation + 5 placeholders + real SwinUNETR)
  sample_data/     # bundled demo volumes (Stanford 3T/7T/11.7T, 2 BraTS cases)
frontend/
  src/
    api/client.ts  # typed fetch wrapper for all endpoints
    pages/         # Home + one page per tool
    components/    # SliceViewer, FileDropzone, MetricCard, etc.
```

## API surface

All endpoints are documented (with request/response schemas) at `/docs`. Summary:

| Tool               | Endpoint                                  | Notes                                                                  |
| ------------------ | ----------------------------------------- | ---------------------------------------------------------------------- |
| Field Translation  | `GET /api/field-translation/checkpoints`  | lists checkpoints + placeholder flag                                   |
|                    | `POST /api/field-translation/volume`      | upload NIfTI                                                           |
|                    | `POST /api/field-translation/demo-volume` | synthetic phantom, no upload needed                                    |
|                    | `POST /api/field-translation/translate`   | translate one slice                                                    |
| Tumor Segmentation | `POST /api/tumor-segmentation/volume`     | upload FLAIR/T1ce/T1/T2 (+ optional ground truth)                      |
|                    | `POST /api/tumor-segmentation/sample`     | load a bundled BraTS case                                              |
|                    | `POST /api/tumor-segmentation/segment`    | run 3D sliding-window inference (slow: several minutes on CPU, no GPU) |
|                    | `GET /api/tumor-segmentation/slice`       | rendered anatomy/label/prediction slice                                |
| Downgrader         | `POST /api/downgrader/simulate`           | upload + simulate                                                      |
|                    | `POST /api/downgrader/sample`             | simulate from a bundled Stanford sample                                |
|                    | `GET /api/downgrader/download/{id}`       | download the simulated `.nii.gz`                                       |
