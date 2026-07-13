import { ChangeEvent, DragEvent, useRef, useState } from "react";
import { UploadIcon } from "./Icons";

interface Props {
  label: string;
  accept?: string;
  onFile: (file: File) => void;
  fileName?: string | null;
  hint?: string;
  compact?: boolean;
}

export function FileDropzone({ label, accept, onFile, fileName, hint, compact }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) onFile(file);
  };

  const handleChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) onFile(file);
  };

  return (
    <div
      className={`dropzone ${compact ? "dropzone--compact" : ""} ${dragOver ? "dropzone--active" : ""}`}
      onClick={() => inputRef.current?.click()}
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={handleDrop}
    >
      <input ref={inputRef} type="file" accept={accept} onChange={handleChange} hidden />
      {!compact && (
        <div className="dropzone__icon">
          <UploadIcon />
        </div>
      )}
      <div className="dropzone__label">{label}</div>
      <div className="dropzone__filename">{fileName || hint || "Click or drag a file here"}</div>
      {!compact && <span className="dropzone__cta">Upload file</span>}
    </div>
  );
}
