interface Props {
  title: string;
  base64Png?: string | null;
  placeholder?: string;
}

export function SliceViewer({ title, base64Png, placeholder = "No image yet" }: Props) {
  return (
    <div className="slice-viewer">
      <div className="slice-viewer__title">{title}</div>
      <div className="slice-viewer__frame">
        {base64Png ? (
          <img src={`data:image/png;base64,${base64Png}`} alt={title} />
        ) : (
          <div className="slice-viewer__empty">{placeholder}</div>
        )}
      </div>
    </div>
  );
}
