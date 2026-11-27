import React from "react";

const pageLabels = {
  overview: "Overview",
  prediction: "Credit Prediction",
  analytics: "Model Analytics",
  lifecycle: "Safety & Lifecycle",
  history: "Prediction History",
  settings: "Settings",
};

export default function AppHeader({ activePage, backendConnected }) {
  return (
    <header className="app-header">
      <div className="breadcrumb">
        <span className="breadcrumb-home">Workspace</span>
        <span className="breadcrumb-divider">/</span>
        <span className="breadcrumb-current">{pageLabels[activePage] || "Workspace"}</span>
      </div>

      <div className="header-status">
        <span className={`connection-dot ${backendConnected ? "connected" : "disconnected"}`} />
        <span>{backendConnected ? "Backend connected" : "Backend offline"}</span>
        <div className="avatar" title="Prototype user">B</div>
      </div>
    </header>
  );
}
