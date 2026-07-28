const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed: ${res.status}`);
  }
  return res.json();
}

export function apiDocsUrl(): string {
  return `${API_URL}/docs`;
}

// ───────────────────────────── Field Translation ─────────────────────────────

export interface CheckpointInfo {
  name: string;
  placeholder: boolean;
}

export interface VolumeInfo {
  volume_id: string;
  shape: number[];
  num_slices: number;
}

export interface TranslationStats {
  input_mean: number;
  input_std: number;
  output_mean: number;
  output_std: number;
  peak_diff: number;
}

export interface TranslateResponse {
  input_png: string;
  output_png: string;
  diff_png: string;
  stats: TranslationStats;
  checkpoint_status: "placeholder" | "trained";
}

export const fieldTranslationApi = {
  listCheckpoints: () => request<CheckpointInfo[]>("/api/field-translation/checkpoints"),

  uploadVolume: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<VolumeInfo>("/api/field-translation/volume", { method: "POST", body: form });
  },

  demoVolume: () => request<VolumeInfo>("/api/field-translation/demo-volume", { method: "POST" }),

  translate: (body: {
    volume_id: string;
    slice_index: number;
    field_in: number;
    field_out: number;
    checkpoint: string;
  }) =>
    request<TranslateResponse>("/api/field-translation/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
};

// ───────────────────────────── Tumor Segmentation ─────────────────────────────

export interface VoxelCounts {
  whole_tumor: number;
  tumor_core: number;
  enhancing_tumor: number;
}

export interface SegmentResponse {
  volume_id: string;
  num_slices: number;
  voxel_counts: VoxelCounts;
}

export interface SliceResponse {
  t1ce_png: string;
  label_png: string | null;
  pred_png: string | null;
}

export const tumorSegApi = {
  uploadVolume: (files: { flair: File; t1ce: File; t1: File; t2: File; seg?: File }) => {
    const form = new FormData();
    form.append("flair", files.flair);
    form.append("t1ce", files.t1ce);
    form.append("t1", files.t1);
    form.append("t2", files.t2);
    if (files.seg) form.append("seg", files.seg);
    return request<VolumeInfo>("/api/tumor-segmentation/volume", { method: "POST", body: form });
  },

  loadSample: (caseId: "01111" | "01619") =>
    request<VolumeInfo>("/api/tumor-segmentation/sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ case: caseId }),
    }),

  segment: (volume_id: string) =>
    request<SegmentResponse>("/api/tumor-segmentation/segment", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ volume_id }),
    }),

  getSlice: (volume_id: string, index: number) =>
    request<SliceResponse>(`/api/tumor-segmentation/slice?volume_id=${encodeURIComponent(volume_id)}&index=${index}`),

  downloadMaskUrl: (volume_id: string) =>
    `${API_URL}/api/tumor-segmentation/download?volume_id=${encodeURIComponent(volume_id)}`,
};

// ───────────────────────────── Downgrader ─────────────────────────────

export interface SimulateMetrics {
  psnr: number;
  ssim: number;
  nrmse: number;
}

export interface SimulateResponse {
  download_id: string;
  detected_modality: string | null;
  used_modality: string;
  metrics: SimulateMetrics;
  original_png: string;
  simulated_png: string;
}

export const downgraderApi = {
  simulate: (file: File, modality: string | undefined, targetSpacing: number) => {
    const form = new FormData();
    form.append("file", file);
    if (modality) form.append("modality", modality);
    form.append("target_spacing", String(targetSpacing));
    return request<SimulateResponse>("/api/downgrader/simulate", { method: "POST", body: form });
  },

  loadSample: (field: "7T" | "11.7T", modality: string | undefined, targetSpacing: number) =>
    request<SimulateResponse>("/api/downgrader/sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ field, modality: modality || null, target_spacing: targetSpacing }),
    }),

  downloadUrl: (downloadId: string) => `${API_URL}/api/downgrader/download/${downloadId}`,
};
