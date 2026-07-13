import { useState } from "react";
import { NavLink } from "react-router-dom";
import { BrainIcon, GridIcon, MenuIcon, TrendingDownIcon, TrendingUpIcon } from "./Icons";

const NAV_ITEMS = [
  { to: "/", label: "Overview", icon: GridIcon, end: true },
  { to: "/field-translation", label: "Enhancement", icon: TrendingUpIcon, end: false },
  { to: "/downgrader", label: "Degradation", icon: TrendingDownIcon, end: false },
  { to: "/tumor-segmentation", label: "Tumor Segmentation", icon: BrainIcon, end: false },
];

export function Sidebar() {
  const [expanded, setExpanded] = useState(false);

  return (
    <aside className={`sidebar ${expanded ? "sidebar--expanded" : ""}`}>
      <div className="sidebar__brand-row">
        <button className="sidebar__toggle" onClick={() => setExpanded((e) => !e)} aria-label="Toggle menu">
          <MenuIcon />
        </button>
        {expanded && <span className="sidebar__heading">Modules</span>}
      </div>

      <div className="sidebar__divider" />

      <nav className="sidebar__nav">
        {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
          <NavLink key={to} to={to} end={end} className={({ isActive }) => `sidebar__item ${isActive ? "active" : ""}`}>
            <Icon />
            {expanded && <span>{label}</span>}
          </NavLink>
        ))}
      </nav>

      <div className="sidebar__spacer" />

      {expanded ? (
        <div className="sidebar__footer">
          AlfaCenter — medical imaging research
          <br />
          Build v1.0 · for research use only
        </div>
      ) : (
        <div className="sidebar__version">v1</div>
      )}
    </aside>
  );
}
