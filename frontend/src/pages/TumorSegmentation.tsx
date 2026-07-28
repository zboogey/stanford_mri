import { useEffect, useState } from "react";
import { SliceResponse, VolumeInfo, VoxelCounts, tumorSegApi } from "../api/client";
import { ContentHeader } from "../components/ContentHeader";
import { ChevronDownIcon } from "../components/Icons";
import { FileDropzone } from "../components/FileDropzone";
import { SegmentedControl } from "../components/SegmentedControl";

type Modality = "flair" | "t1ce" | "t1" | "t2" | "seg";

const SAMPLE_CASES: { value: "01111" | "01619"; label: string }[] = [
  { value: "01111", label: "BraTS2021_01111" },
  { value: "01619", label: "BraTS2021_01619" },
];

export function TumorSegmentation() {
  const [mode, setMode] = useState<"sample" | "upload">("sample");
  const [sampleCase, setSampleCase] = useState<"01111" | "01619">("01111");
  const [files, setFiles] = useState<Partial<Record<Modality, File>>>({});
  const [volume, setVolume] = useState<VolumeInfo | null>(null);
  const [sliceIndex, setSliceIndex] = useState(0);
  const [sliceData, setSliceData] = useState<SliceResponse | null>(null);
  const [voxelCounts, setVoxelCounts] = useState<VoxelCounts | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadingSlice, setLoadingSlice] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [scoresOpen, setScoresOpen] = useState(true);
  // Bumped once /segment finishes, to re-fetch the slice the user is
  // currently viewing (not whatever slice was active when Run was clicked —
  // segmentation can take minutes, during which the user may have scrubbed
  // to a different slice).
  const [segmentedVolumeId, setSegmentedVolumeId] = useState<string | null>(null);

  const canRun = mode === "sample" || !!(files.flair && files.t1ce && files.t1 && files.t2);

  // The result panel's captions (sample case id, slices, voxel counts) must
  // never be shown alongside images that were generated for a *different*
  // form state — so any change to what a future Run would actually submit
  // clears the previous result rather than leaving a stale panel visible
  // under a caption that no longer matches it.
  const resetResult = () => {
    setVolume(null);
    setVoxelCounts(null);
    setSliceData(null);
    setSegmentedVolumeId(null);
  };

  useEffect(() => {
    if (!volume) return;
    setLoadingSlice(true);
    const timer = setTimeout(() => {
      tumorSegApi
        .getSlice(volume.volume_id, sliceIndex)
        .then(setSliceData)
        .catch((err) => setError(err.message))
        .finally(() => setLoadingSlice(false));
    }, 150);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [volume, sliceIndex, segmentedVolumeId]);

  const run = async () => {
    setLoading(true);
    setError(null);
    setVoxelCounts(null);
    setSegmentedVolumeId(null);
    try {
      const info =
        mode === "sample"
          ? await tumorSegApi.loadSample(sampleCase)
          : await tumorSegApi.uploadVolume({
              flair: files.flair!,
              t1ce: files.t1ce!,
              t1: files.t1!,
              t2: files.t2!,
              seg: files.seg,
            });
      setVolume(info);
      setSliceIndex(Math.floor(info.num_slices / 2));

      const seg = await tumorSegApi.segment(info.volume_id);
      setVoxelCounts(seg.voxel_counts);
      setSegmentedVolumeId(info.volume_id);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <ContentHeader />

      <div className="eyebrow">
        <span className="eyebrow__dash" />
        Research utility · locate tumor regions
      </div>
      <h1>Tumor Segmentation</h1>
      <p className="subtitle">
        Segments whole tumor, tumor core and enhancing tumor from 4-modality BraTS scans (FLAIR/T1ce/T1/T2) using
        Swin UNETR.
      </p>

      <SegmentedControl
        options={[
          { value: "sample", label: "Sample case" },
          { value: "upload", label: "Upload scans" },
        ]}
        value={mode}
        onChange={(v) => {
          setMode(v as "sample" | "upload");
          resetResult();
        }}
      />

      <div className="panel" style={{ marginTop: 16 }}>
        {mode === "sample" ? (
          <div className="preset-select">
            <select
              value={sampleCase}
              onChange={(e) => {
                setSampleCase(e.target.value as "01111" | "01619");
                resetResult();
              }}
            >
              {SAMPLE_CASES.map((c) => (
                <option key={c.value} value={c.value}>
                  {c.label}
                </option>
              ))}
            </select>
            <ChevronDownIcon />
          </div>
        ) : (
          <div className="dropzone-grid" style={{ marginBottom: 18 }}>
            <FileDropzone
              compact
              label="FLAIR"
              accept=".nii,.gz"
              onFile={(f) => {
                setFiles((p) => ({ ...p, flair: f }));
                resetResult();
              }}
              fileName={files.flair?.name}
            />
            <FileDropzone
              compact
              label="T1ce"
              accept=".nii,.gz"
              onFile={(f) => {
                setFiles((p) => ({ ...p, t1ce: f }));
                resetResult();
              }}
              fileName={files.t1ce?.name}
            />
            <FileDropzone
              compact
              label="T1"
              accept=".nii,.gz"
              onFile={(f) => {
                setFiles((p) => ({ ...p, t1: f }));
                resetResult();
              }}
              fileName={files.t1?.name}
            />
            <FileDropzone
              compact
              label="T2"
              accept=".nii,.gz"
              onFile={(f) => {
                setFiles((p) => ({ ...p, t2: f }));
                resetResult();
              }}
              fileName={files.t2?.name}
            />
            <FileDropzone
              compact
              label="Ground truth (optional)"
              accept=".nii,.gz"
              onFile={(f) => {
                setFiles((p) => ({ ...p, seg: f }));
                resetResult();
              }}
              fileName={files.seg?.name}
            />
          </div>
        )}

        <div className="banner banner--warning" style={{ marginBottom: 0 }}>
          Sliding-window SwinUNETR inference over the full 3D volume — this can take several minutes on CPU (no
          GPU). Stay on this page until it's done.
        </div>

        <div className="status-bar">
          <span className="status-bar__label">Loaded</span>
          <span className="status-bar__filename">
            {mode === "sample" ? `BraTS2021_${sampleCase}` : canRun ? "4 modality files ready" : "Select FLAIR, T1ce, T1 and T2"}
          </span>
          <button onClick={run} disabled={!canRun || loading}>
            {loading ? <span className="spinner" /> : null}
            {loading ? "Segmenting…" : "Run"}
          </button>
        </div>
      </div>

      {error && <div className="banner banner--error">{error}</div>}

      {volume && (
        <div className="panel">
          <h2 style={{ fontSize: "1.4rem" }}>Segmentation Result</h2>

          {volume.num_slices > 1 && (
            <div className="field" style={{ marginBottom: 8 }}>
              <label>
                Axial slice ({sliceIndex + 1} / {volume.num_slices}) {loadingSlice && <span className="spinner" />}
              </label>
              <input
                type="range"
                min={0}
                max={volume.num_slices - 1}
                value={sliceIndex}
                onChange={(e) => setSliceIndex(Number(e.target.value))}
              />
            </div>
          )}

          <div className="viewer-grid">
            <div className="slice-viewer--card">
              <div className="slice-viewer__title">T1ce (anatomy)</div>
              <div className="slice-viewer__frame">
                {sliceData?.t1ce_png && <img src={`data:image/png;base64,${sliceData.t1ce_png}`} alt="T1ce" />}
              </div>
            </div>
            <div className="slice-viewer--card">
              <div className="slice-viewer__title">Ground truth</div>
              <div className="slice-viewer__frame">
                {sliceData?.label_png ? (
                  <img src={`data:image/png;base64,${sliceData.label_png}`} alt="Ground truth" />
                ) : (
                  <span className="slice-viewer__empty">No ground truth provided</span>
                )}
              </div>
            </div>
            <div className="slice-viewer--card">
              <div className="slice-viewer__title">Prediction</div>
              <div className="slice-viewer__frame">
                {sliceData?.pred_png ? (
                  <img src={`data:image/png;base64,${sliceData.pred_png}`} alt="Prediction" />
                ) : (
                  <span className="slice-viewer__empty">Run segmentation to see this</span>
                )}
              </div>
            </div>
          </div>

          {voxelCounts && (
            <div className="panel" style={{ boxShadow: "none", marginBottom: 0, marginTop: 20 }}>
              <div className="collapsible__header" onClick={() => setScoresOpen((o) => !o)}>
                <h2 style={{ margin: 0 }}>Show Tumor Volumes</h2>
                <span className={`collapsible__chevron ${scoresOpen ? "open" : ""}`}>
                  <ChevronDownIcon />
                </span>
              </div>

              {scoresOpen && (
                <div className="metrics-grid">
                  <div className="metric-card">
                    <div className="metric-card__label">Whole tumor</div>
                    <div className="metric-card__value">
                      {voxelCounts.whole_tumor.toLocaleString()}
                      <small>vox</small>
                    </div>
                  </div>
                  <div className="metric-card">
                    <div className="metric-card__label">Tumor core</div>
                    <div className="metric-card__value">
                      {voxelCounts.tumor_core.toLocaleString()}
                      <small>vox</small>
                    </div>
                  </div>
                  <div className="metric-card">
                    <div className="metric-card__label">Enhancing tumor</div>
                    <div className="metric-card__value">
                      {voxelCounts.enhancing_tumor.toLocaleString()}
                      <small>vox</small>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {segmentedVolumeId && (
            <div className="button-row" style={{ marginTop: 16 }}>
              <a href={tumorSegApi.downloadMaskUrl(segmentedVolumeId)}>
                <button>Download Mask</button>
              </a>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
