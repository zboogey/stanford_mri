interface IconProps {
  size?: number;
}

const base = {
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.8,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
};

export function MenuIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <line x1="3" y1="6" x2="21" y2="6" />
      <line x1="3" y1="12" x2="21" y2="12" />
      <line x1="3" y1="18" x2="21" y2="18" />
    </svg>
  );
}

export function GridIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <rect x="3" y="3" width="7" height="7" rx="1.5" />
      <rect x="14" y="3" width="7" height="7" rx="1.5" />
      <rect x="3" y="14" width="7" height="7" rx="1.5" />
      <rect x="14" y="14" width="7" height="7" rx="1.5" />
    </svg>
  );
}

export function TrendingUpIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <polyline points="3,17 10,10 14,14 21,6" />
      <polyline points="14,6 21,6 21,13" />
    </svg>
  );
}

export function TrendingDownIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <polyline points="3,7 10,14 14,10 21,18" />
      <polyline points="14,18 21,18 21,11" />
    </svg>
  );
}

export function BrainIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M9 4a2.5 2.5 0 0 0-2.5 2.5v.2A3 3 0 0 0 4 9.5c0 .9.4 1.7 1 2.3a3 3 0 0 0 1.2 5.4c.2 1.6 1.6 2.8 3.3 2.8.6 0 1-.4 1-1V6a2 2 0 0 0-1.5-2z" />
      <path d="M15 4a2.5 2.5 0 0 1 2.5 2.5v.2A3 3 0 0 1 20 9.5c0 .9-.4 1.7-1 2.3a3 3 0 0 1-1.2 5.4c-.2 1.6-1.6 2.8-3.3 2.8-.6 0-1-.4-1-1V6a2 2 0 0 1 1.5-2z" />
    </svg>
  );
}

export function ChevronDownIcon({ size = 16 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <polyline points="6,9 12,15 18,9" />
    </svg>
  );
}

export function UploadIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" />
      <polyline points="8,9 12,13 16,9" />
      <line x1="12" y1="13" x2="12" y2="3" />
    </svg>
  );
}

export function FolderIcon({ size = 16 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M3 7a1 1 0 0 1 1-1h5l2 2h9a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1z" />
    </svg>
  );
}
