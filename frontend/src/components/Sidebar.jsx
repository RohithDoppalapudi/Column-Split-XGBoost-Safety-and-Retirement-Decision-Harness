import React from "react";

const navigation = [
  { id: "overview", label: "Overview", icon: "▦" },
  { id: "prediction", label: "Credit Prediction", icon: "⌘" },
  { id: "analytics", label: "Model Analytics", icon: "▥" },
  { id: "lifecycle", label: "Safety & Lifecycle", icon: "♢" },
  { id: "history", label: "Prediction History", icon: "◷" },
  { id: "settings", label: "Settings", icon: "⚙" },
];

export default function Sidebar({ activePage, onNavigate }) {
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-mark" aria-hidden="true">⌘</div>
        <div>
          <div className="brand-name">Credence AI</div>
          <div className="brand-subtitle">Credit Intelligence</div>
        </div>
      </div>

      <div className="sidebar-label">WORKSPACE</div>
      <nav className="sidebar-nav" aria-label="Main navigation">
        {navigation.map((item) => (
          <button
            key={item.id}
            type="button"
            className={`nav-button ${activePage === item.id ? "active" : ""}`}
            onClick={() => onNavigate(item.id)}
          >
            <span className="nav-icon" aria-hidden="true">{item.icon}</span>
            <span>{item.label}</span>
          </button>
        ))}
      </nav>

      <div className="sidebar-footer">
        <div className="footer-project">Capstone Prototype</div>
        <div className="footer-version">Model v1.0</div>
      </div>
    </aside>
  );
}
