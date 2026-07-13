import { Link } from "react-router-dom";
import { ContentHeader } from "../components/ContentHeader";
import { BrainIcon, TrendingDownIcon, TrendingUpIcon } from "../components/Icons";

const TOOLS = [
  {
    to: "/field-translation",
    icon: TrendingUpIcon,
    title: "Enhancement",
    desc: "Translate a 2D MRI slice between 3T, 7T and 11.7T field strengths with a FiLM-conditioned Attention U-Net. Upload a NIfTI volume or try the synthetic demo phantom.",
  },
  {
    to: "/downgrader",
    icon: TrendingDownIcon,
    title: "Degradation",
    desc: "Recreate how a high-field research scan (7T/11.7T) would look on an ordinary 3T hospital scanner, via B-spline resampling and physical Rician noise.",
  },
  {
    to: "/tumor-segmentation",
    icon: BrainIcon,
    title: "Tumor Segmentation",
    desc: "Segment whole tumor, tumor core and enhancing tumor from 4-modality BraTS scans (FLAIR/T1ce/T1/T2) using Swin UNETR.",
  },
];

export function Home() {
  return (
    <div>
      <ContentHeader />

      <div className="eyebrow">
        <span className="eyebrow__dash" />
        Research toolkit · brain MRI, one API
      </div>
      <h1>Overview</h1>
      <p className="subtitle">
        Three MRI research tools behind one API. Pick a module below, or explore the full REST surface in the API
        docs.
      </p>
      <div className="home-grid">
        {TOOLS.map((tool) => (
          <Link key={tool.to} to={tool.to} className="home-card">
            <div className="home-card__icon">
              <tool.icon />
            </div>
            <div className="home-card__title">{tool.title}</div>
            <div className="home-card__desc">{tool.desc}</div>
          </Link>
        ))}
      </div>
    </div>
  );
}
