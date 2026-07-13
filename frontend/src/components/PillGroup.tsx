interface Option {
  value: string;
  label: string;
}

interface Props {
  options: Option[];
  value: string;
  onChange: (value: string) => void;
  stacked?: boolean;
}

export function PillGroup({ options, value, onChange, stacked }: Props) {
  return (
    <div className={`pill-group ${stacked ? "pill-group--stacked" : ""}`}>
      {options.map((opt) => (
        <div
          key={opt.value}
          className={`pill ${stacked ? "pill--wide" : ""} ${value === opt.value ? "active" : ""}`}
          onClick={() => onChange(opt.value)}
        >
          {opt.label}
        </div>
      ))}
    </div>
  );
}
