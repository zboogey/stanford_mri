import { useEffect, useState } from "react";
import { CheckpointInfo, TranslateResponse, VolumeInfo, fieldTranslationApi } from "../api/client";
import { ContentHeader } from "../components/ContentHeader";
import { FileDropzone } from "../components/FileDropzone";
import { ChevronDownIcon } from "../components/Icons";
import { PillGroup } from "../components/PillGroup";
import { PlaceholderBanner } from "../components/PlaceholderBanner";
import { SegmentedControl } from "../components/SegmentedControl";

const FIELD_NAMES: Record<number, string> = { 0: "3T", 1: "7T", 2: "11.7T" };
const FIELD_OPTIONS = [
  { value: "0", label: "3T" },
  { value: "1", label: "7T" },
  { value: "2", label: "11.7T" },
];

export function FieldTranslation() {
  const [mode, setMode] = useState<"demo" | "upload">("demo");
  const [checkpoints, setCheckpoints] = useState<CheckpointInfo[]>([]);
  const [checkpoint, setCheckpoint] = useState("enhancement");
  const [volume, setVolume] = useState<VolumeInfo | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [sliceIndex, setSliceIndex] = useState(0);
  const [fieldIn, setFieldIn] = useState(0);
  const [fieldOut, setFieldOut] = useState(1);
  const [result, setResult] = useState<TranslateResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadingVolume, setLoadingVolume] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [scoresOpen, setScoresOpen] = useState(true);

  useEffect(() => {
    fieldTranslationApi
      .listCheckpoints()
      .then((list) => {
        setCheckpoints(list);
        if (list.length > 0) setCheckpoint(list[0].name);
      })
      .catch(() => setCheckpoints([]));
  }, []);

  const handleUpload = async (file: File) => {
    setLoadingVolume(true);
    setError(null);
    try {
      const info = await fieldTranslationApi.uploadVolume(file);
      setFileName(file.name);
      setVolume(info);
      setSliceIndex(Math.floor(info.num_slices / 2));
      setResult(null);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoadingVolume(false);
    }
  };

  const handleDemo = async () => {
    setLoadingVolume(true);
    setError(null);
    try {
      const info = await fieldTranslationApi.demoVolume();
      setFileName("synthetic-phantom");
      setVolume(info);
      setSliceIndex(0);
      setResult(null);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoadingVolume(false);
    }
  };

  const run = async () => {
    if (!volume) return;
    setLoading(true);
    setError(null);
    try {
      const res = await fieldTranslationApi.translate({
        volume_id: volume.volume_id,
        slice_index: sliceIndex,
        field_in: fieldIn,
        field_out: fieldOut,
        checkpoint,
      });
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
        Research utility · translate field strength
      </div>
      <h1>Field Enhancement</h1>
      <p className="subtitle">
        Translate a single axial slice between 3T, 7T and 11.7T using a FiLM-conditioned Attention U-Net. Upload a scan or try the synthetic demo phantom.
      </p>

      <div className="field-scale">
        <span>3 T</span>
        <div className="field-scale__line" />
        <span>7 T</span>
        <div className="field-scale__line field-scale__line--arrow" />
        <span className="field-scale__end">11.7 T</span>
      </div>

      <SegmentedControl
        options={[
          { value: "demo", label: "Demo phantom" },
          { value: "upload", label: "Upload MRI scan" },
        ]}
        value={mode}
        onChange={(v) => {
          setMode(v as "demo" | "upload");
          setVolume(null);
          setResult(null);
        }}
      />

      <div className="panel" style={{ marginTop: 16 }}>
        {mode === "demo" ? (
          <div className="dropzone-grid" style={{ marginBottom: 18 }}>
            <div className="dropzone dropzone--compact" onClick={handleDemo}>
              <div className="dropzone__label">🎨 Generate synthetic demo phantom</div>
              <div className="dropzone__filename">A 256×256 synthetic brain-like slice, no upload needed</div>
            </div>
          </div>
        ) : (
          <div className="dropzone-grid" style={{ marginBottom: 18 }}>
            <FileDropzone
              label="Drag and drop the file here or select it on your computer"
              accept=".nii,.gz"
              onFile={handleUpload}
              fileName={fileName ?? undefined}
              hint="Formats .nii and .nii.gz"
            />
          </div>
        )}

        {volume && volume.num_slices > 1 && (
          <div className="field" style={{ marginBottom: 18 }}>
            <label>
              Slice ({sliceIndex + 1} / {volume.num_slices})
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

        <div className="field" style={{ marginBottom: 18 }}>
          <label>Source field</label>
          <PillGroup
            options={FIELD_OPTIONS}
            value={String(fieldIn)}
            onChange={(v) => {
              setFieldIn(Number(v));
              setResult(null);
            }}
          />
        </div>

        <div className="field" style={{ marginBottom: 18 }}>
          <label>Target field</label>
          <PillGroup
            options={FIELD_OPTIONS}
            value={String(fieldOut)}
            onChange={(v) => {
              setFieldOut(Number(v));
              setResult(null);
            }}
          />
        </div>

        <div className="preset-select" style={{ marginBottom: 4 }}>
          <select
            value={checkpoint}
            onChange={(e) => {
              setCheckpoint(e.target.value);
              setResult(null);
            }}
          >
            {checkpoints.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name} {c.placeholder ? "(placeholder)" : ""}
              </option>
            ))}
          </select>
          <ChevronDownIcon />
        </div>

        {fieldIn === fieldOut && <div className="banner banner--warning">Source and target fields are the same.</div>}

        <div className="status-bar">
          <span className="status-bar__label">Loaded</span>
          <span className="status-bar__filename">{fileName || "Nothing loaded yet"}</span>
          <button onClick={run} disabled={!volume || loading || loadingVolume}>
            {loading ? <span className="spinner" /> : null}
            {loading ? "Running…" : "Run"}
          </button>
        </div>
      </div>

      {error && <div className="banner banner--error">{error}</div>}

      {result && (
        <div className="panel">
          <h2 style={{ fontSize: "1.4rem" }}>Enhanced Scan</h2>
          {result.checkpoint_status === "placeholder" && <PlaceholderBanner />}

          <div className="viewer-grid">
            <div className="slice-viewer--card">
              <div className="slice-viewer__title">Input ({FIELD_NAMES[fieldIn]})</div>
              <div className="slice-viewer__frame">
                <img src={`data:image/png;base64,${result.input_png}`} alt="Input" />
              </div>
            </div>
            <div className="slice-viewer--card">
              <div className="slice-viewer__title">Output ({FIELD_NAMES[fieldOut]})</div>
              <div className="slice-viewer__frame">
                <img src={`data:image/png;base64,${result.output_png}`} alt="Output" />
              </div>
            </div>
            <div className="slice-viewer--card">
              <div className="slice-viewer__title">Absolute difference</div>
              <div className="slice-viewer__frame">
                <img src={`data:image/png;base64,${result.diff_png}`} alt="Difference" />
              </div>
            </div>
          </div>

          <div className="panel" style={{ boxShadow: "none", marginBottom: 0, marginTop: 20 }}>
            <div className="collapsible__header" onClick={() => setScoresOpen((o) => !o)}>
              <h2 style={{ margin: 0 }}>Show Quality Scores</h2>
              <span className={`collapsible__chevron ${scoresOpen ? "open" : ""}`}>
                <ChevronDownIcon />
              </span>
            </div>

            {scoresOpen && (
              <div className="metrics-grid">
                <div className="metric-card">
                  <div className="metric-card__label">Input mean</div>
                  <div className="metric-card__value">{result.stats.input_mean.toFixed(3)}</div>
                </div>
                <div className="metric-card">
                  <div className="metric-card__label">Input std</div>
                  <div className="metric-card__value">{result.stats.input_std.toFixed(3)}</div>
                </div>
                <div className="metric-card">
                  <div className="metric-card__label">Output mean</div>
                  <div className="metric-card__value">{result.stats.output_mean.toFixed(3)}</div>
                </div>
                <div className="metric-card">
                  <div className="metric-card__label">Output std</div>
                  <div className="metric-card__value">{result.stats.output_std.toFixed(3)}</div>
                </div>
                <div className="metric-card">
                  <div className="metric-card__label">Peak diff</div>
                  <div className="metric-card__value">{result.stats.peak_diff.toFixed(3)}</div>
                </div>
              </div>
            )}
          </div>

          <div className="button-row" style={{ marginTop: 16 }}>
            <a href={`data:image/png;base64,${result.output_png}`} download="translated_slice.png">
              <button>Download Result</button>
            </a>
          </div>
        </div>
      )}
    </div>
  );
}
