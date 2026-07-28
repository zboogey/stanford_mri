import { useState } from "react";
import { SimulateResponse, downgraderApi } from "../api/client";
import { ContentHeader } from "../components/ContentHeader";
import { FileDropzone } from "../components/FileDropzone";
import { ChevronDownIcon, FolderIcon } from "../components/Icons";
import { PillGroup } from "../components/PillGroup";
import { SegmentedControl } from "../components/SegmentedControl";

type ScanType = "T1" | "T2" | "FLAIR" | "DWI" | "OTHER";

const VALID_MODALITIES = ["T1", "T2", "FLAIR", "DWI"];

function detectModality(filename: string): ScanType {
  const upper = filename.toUpperCase();
  for (const mod of VALID_MODALITIES) {
    if (upper.includes(mod)) return mod as ScanType;
  }
  if (upper.includes("DTI")) return "DWI";
  return "OTHER";
}

const SAMPLE_PRESETS: { value: "7T" | "11.7T"; label: string; filename: string }[] = [
  { value: "7T", label: "7T · T2* · axial · 0.2×0.2×1.0 mm", filename: "7T_t2star_gre2d_tra_0.2x0.2x1mm3.nii" },
  {
    value: "11.7T",
    label: "11.7T · T2* · sagittal · 0.2×0.2×1.0 mm",
    filename: "11.7T_t2star_gre2d_sag_0.2x0.2x1.0mm3.nii",
  },
];

const QUALITY_OPTIONS = [
  { value: "1.0", label: "Standard 3T — 1.0 mm (recommended)" },
  { value: "1.3", label: "Lower — 1.3 mm" },
  { value: "1.6", label: "Much lower — 1.6 mm" },
];

const SCAN_TYPE_OPTIONS: { value: ScanType; label: string }[] = [
  { value: "T1", label: "T1" },
  { value: "T2", label: "T2" },
  { value: "FLAIR", label: "FLAIR" },
  { value: "DWI", label: "DWI" },
  { value: "OTHER", label: "Other" },
];

export function Downgrader() {
  const [mode, setMode] = useState<"sample" | "upload">("sample");
  const [samplePreset, setSamplePreset] = useState<"7T" | "11.7T">(SAMPLE_PRESETS[1].value);
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [scanType, setScanType] = useState<ScanType>(detectModality(SAMPLE_PRESETS[1].filename));
  const [customModality, setCustomModality] = useState("");
  const [quality, setQuality] = useState("1.0");
  const [result, setResult] = useState<SimulateResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [scoresOpen, setScoresOpen] = useState(true);

  const activeFilename = mode === "sample" ? SAMPLE_PRESETS.find((p) => p.value === samplePreset)?.filename : uploadedFile?.name;

  const canRun = mode === "sample" || !!uploadedFile;

  const effectiveModality = scanType === "OTHER" ? customModality || undefined : scanType;

  const handleSamplePresetChange = (value: string) => {
    const preset = value as "7T" | "11.7T";
    setSamplePreset(preset);
    setScanType(detectModality(SAMPLE_PRESETS.find((p) => p.value === preset)!.filename));
    setResult(null);
  };

  const handleUpload = (file: File) => {
    setUploadedFile(file);
    setScanType(detectModality(file.name));
    setResult(null);
  };

  const run = async () => {
    setLoading(true);
    setError(null);
    try {
      const targetSpacing = Number(quality);
      const res =
        mode === "sample"
          ? await downgraderApi.loadSample(samplePreset, effectiveModality, targetSpacing)
          : await downgraderApi.simulate(uploadedFile!, effectiveModality, targetSpacing);
      setResult(res);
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
        Research utility · make a scan look standard-quality
      </div>
      <h1>Scan Degradation</h1>
      <p className="subtitle">
        Recreates how a high-field research scan (7T/11.7T) would look on an ordinary 3T hospital scanner. A
        research tool for building training data — not for diagnosis.
      </p>

      <div className="field-scale">
        <span>11.7 T</span>
        <div className="field-scale__line" />
        <span>7 T</span>
        <div className="field-scale__line field-scale__line--arrow" />
        <span className="field-scale__end">3 T</span>
      </div>

      <SegmentedControl
        options={[
          { value: "sample", label: "Sample scan" },
          { value: "upload", label: "Upload MRI scan" },
        ]}
        value={mode}
        onChange={(v) => {
          setMode(v as "sample" | "upload");
          setResult(null);
        }}
      />

      <div className="panel" style={{ marginTop: 16 }}>
        {mode === "sample" ? (
          <div className="preset-select">
            <select value={samplePreset} onChange={(e) => handleSamplePresetChange(e.target.value)}>
              {SAMPLE_PRESETS.map((p) => (
                <option key={p.value} value={p.value}>
                  {p.label}
                </option>
              ))}
            </select>
            <ChevronDownIcon />
          </div>
        ) : (
          <div className="dropzone-grid" style={{ marginBottom: 18 }}>
            <FileDropzone
              label="Drag and drop the file here or select it on your computer"
              accept=".nii,.gz"
              onFile={handleUpload}
              fileName={uploadedFile?.name}
              hint="Formats .nii and .nii.gz · up to 200 MB per file"
            />
          </div>
        )}

        <div className="field" style={{ marginBottom: 18 }}>
          <label>Scan Type</label>
          <div className="pill-group">
            {SCAN_TYPE_OPTIONS.map((opt) => (
              <div
                key={opt.value}
                className={`pill ${scanType === opt.value ? "active" : ""}`}
                onClick={() => setScanType(opt.value)}
              >
                {opt.label}
              </div>
            ))}
            {scanType === "OTHER" && (
              <input
                type="text"
                placeholder="Enter modality"
                value={customModality}
                onChange={(e) => setCustomModality(e.target.value)}
              />
            )}
          </div>
        </div>

        <div className="field" style={{ marginBottom: 4 }}>
          <label>Output Quality</label>
          <PillGroup
            options={QUALITY_OPTIONS}
            value={quality}
            onChange={(v) => {
              setQuality(v);
              setResult(null);
            }}
          />
        </div>

        <div className="status-bar">
          <span className="status-bar__label">Loaded</span>
          <span className="status-bar__filename">
            <FolderIcon />
            {activeFilename || "No file selected"}
          </span>
          <button onClick={run} disabled={!canRun || loading}>
            {loading ? <span className="spinner" /> : null}
            {loading ? "Running…" : "Run"}
          </button>
        </div>
      </div>

      {error && <div className="banner banner--error">{error}</div>}

      {result && (
        <div className="panel">
          <h2 style={{ fontSize: "1.4rem" }}>Simulated Scan</h2>
          <div className="viewer-grid">
            <div className="slice-viewer--card">
              <div className="slice-viewer__title">ORIGINAL · high-field scan</div>
              <div className="slice-viewer__frame">
                <img src={`data:image/png;base64,${result.original_png}`} alt="Original" />
              </div>
            </div>
            <div className="slice-viewer--card">
              <div className="slice-viewer__title">SIMULATED · standard 3T scan</div>
              <div className="slice-viewer__frame">
                <img src={`data:image/png;base64,${result.simulated_png}`} alt="Simulated 3T" />
              </div>
            </div>
          </div>

          <div className="calibration-bar">
            <span>Signal calibration</span>
            <span>0</span>
            <div className="calibration-bar__track" />
            <span>MAX</span>
          </div>

          <div className="panel" style={{ boxShadow: "none", marginBottom: 0 }}>
            <div className="collapsible__header" onClick={() => setScoresOpen((o) => !o)}>
              <h2 style={{ margin: 0 }}>Show Quality Scores</h2>
              <span className={`collapsible__chevron ${scoresOpen ? "open" : ""}`}>
                <ChevronDownIcon />
              </span>
            </div>

            {scoresOpen && (
              <>
                <div className="metrics-grid">
                  <div className="metric-card">
                    <div className="metric-card__label">PSNR</div>
                    <div className="metric-card__value">
                      {result.metrics.psnr.toFixed(2)}
                      <small>dB</small>
                    </div>
                    <div className="metric-card__hint">image fidelity · higher = closer to original</div>
                  </div>
                  <div className="metric-card">
                    <div className="metric-card__label">SSIM</div>
                    <div className="metric-card__value">{result.metrics.ssim.toFixed(4)}</div>
                    <div className="metric-card__hint">structure match · 1.0 = identical</div>
                  </div>
                  <div className="metric-card">
                    <div className="metric-card__label">NRMSE</div>
                    <div className="metric-card__value">{result.metrics.nrmse.toFixed(4)}</div>
                    <div className="metric-card__hint">overall error · lower = better</div>
                  </div>
                  <div className="metric-card">
                    <div className="metric-card__label">Target</div>
                    <div className="metric-card__value">
                      {quality}
                      <small>mm</small>
                    </div>
                    <div className="metric-card__hint">simulated voxel size</div>
                  </div>
                </div>

                <div className="explainer">
                  <h3>What these numbers mean</h3>
                  <p>
                    They compare the simulated standard-quality image against the original high-field scan. High{" "}
                    <strong>PSNR / SSIM</strong> with low <strong>NRMSE</strong> means the simulation kept the real
                    anatomy intact and only lowered the apparent scanner quality — exactly what this tool should do.
                  </p>
                </div>
              </>
            )}
          </div>

          <div className="button-row" style={{ marginTop: 16 }}>
            <a href={downgraderApi.downloadUrl(result.download_id)}>
              <button>Download Result</button>
            </a>
          </div>
        </div>
      )}
    </div>
  );
}
