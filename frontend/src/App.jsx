import React, { useEffect, useMemo, useState } from "react";
import Sidebar from "./components/Sidebar.jsx";
import AppHeader from "./components/AppHeader.jsx";
import "./App.css";

const API_BASE = "http://127.0.0.1:5000";
const HISTORY_KEY = "credence_prediction_history_v1";

const fieldGroups = [
  {
    id: "profile",
    title: "Customer Profile",
    description: "Basic customer and credit account information.",
    fields: [
      {
        name: "LIMIT_BAL",
        label: "Credit Limit",
        type: "number",
        helper: "NT dollars",
        min: 0,
        step: 1000,
      },
      {
        name: "SEX",
        label: "Sex",
        type: "select",
        options: [
          { value: 1, label: "Male" },
          { value: 2, label: "Female" },
        ],
      },
      {
        name: "EDUCATION",
        label: "Education",
        type: "select",
        options: [
          { value: 1, label: "Graduate school" },
          { value: 2, label: "University" },
          { value: 3, label: "High school" },
          { value: 4, label: "Other" },
          { value: 5, label: "Unknown (5)" },
          { value: 6, label: "Unknown (6)" },
          { value: 0, label: "Unspecified (0)" },
        ],
      },
      {
        name: "MARRIAGE",
        label: "Marriage Status",
        type: "select",
        options: [
          { value: 1, label: "Married" },
          { value: 2, label: "Single" },
          { value: 3, label: "Other" },
          { value: 0, label: "Unspecified (0)" },
        ],
      },
      {
        name: "AGE",
        label: "Age",
        type: "number",
        helper: "Years",
        min: 18,
        max: 100,
        step: 1,
      },
    ],
  },
  {
    id: "repayment",
    title: "Repayment History",
    description:
      "Repayment status codes from the most recent six billing periods.",
    fields: [
      ...[0, 2, 3, 4, 5, 6].map((period, index) => ({
        name: `PAY_${period}`,
        label:
          index === 0
            ? "Recent Repayment Status"
            : `Repayment Status - ${period}`,
        type: "number",
        helper: "Dataset code: -2 to 8",
        min: -2,
        max: 8,
        step: 1,
      })),
    ],
  },
  {
    id: "financial",
    title: "Financial History",
    description: "Monthly bill amounts and payment amounts.",
    fields: [
      ...[1, 2, 3, 4, 5, 6].map((month) => ({
        name: `BILL_AMT${month}`,
        label: `Bill Amount - ${month}`,
        type: "number",
        helper: "NT dollars",
        step: 100,
      })),
      ...[1, 2, 3, 4, 5, 6].map((month) => ({
        name: `PAY_AMT${month}`,
        label: `Payment Amount - ${month}`,
        type: "number",
        helper: "NT dollars",
        min: 0,
        step: 100,
      })),
    ],
  },
];

const allFields = fieldGroups.flatMap((group) => group.fields);

function makeInitialForm() {
  const initial = {};

  allFields.forEach((field) => {
    if (field.name === "LIMIT_BAL") initial[field.name] = "50000";
    else if (field.name === "SEX") initial[field.name] = "2";
    else if (field.name === "EDUCATION") initial[field.name] = "2";
    else if (field.name === "MARRIAGE") initial[field.name] = "2";
    else if (field.name === "AGE") initial[field.name] = "30";
    else initial[field.name] = "0";
  });

  return initial;
}

function readHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  } catch {
    return [];
  }
}

function saveHistory(items) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(items));
  } catch {
    // Browser storage may be unavailable.
  }
}

function formatProbability(value) {
  return typeof value === "number" && Number.isFinite(value)
    ? `${(value * 100).toFixed(2)}%`
    : "—";
}

function formatDate(value) {
  try {
    return new Date(value).toLocaleString();
  } catch {
    return value || "—";
  }
}

function Field({ field, value, onChange }) {
  const inputId = `field-${field.name}`;

  return (
    <div className="form-field">
      <label htmlFor={inputId}>{field.label}</label>

      {field.type === "select" ? (
        <select
          id={inputId}
          name={field.name}
          value={value}
          onChange={(event) =>
            onChange(field.name, event.target.value)
          }
        >
          {field.options.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      ) : (
        <input
          id={inputId}
          name={field.name}
          type="number"
          value={value}
          min={field.min}
          max={field.max}
          step={field.step ?? 1}
          onChange={(event) =>
            onChange(field.name, event.target.value)
          }
        />
      )}

      {field.helper && (
        <small className="field-helper">{field.helper}</small>
      )}
    </div>
  );
}

function PageHeading({ eyebrow, title, description, tag }) {
  return (
    <div className="page-heading">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>

      {tag && (
        <div className="model-pill">
          <span className="pill-dot" />
          {tag}
        </div>
      )}
    </div>
  );
}

function StatCard({ label, value, note }) {
  return (
    <div className="dashboard-stat">
      <span>{label}</span>
      <strong>{value}</strong>
      {note && <small>{note}</small>}
    </div>
  );
}

function SectionCard({
  title,
  subtitle,
  children,
  className = "",
}) {
  return (
    <section className={`dashboard-card ${className}`}>
      <div className="dashboard-card-heading">
        <div>
          <h2>{title}</h2>
          {subtitle && <p>{subtitle}</p>}
        </div>
      </div>
      {children}
    </section>
  );
}


function FeatureExplanation({ explanation }) {
  if (!explanation || explanation.status !== "success") {
    return (
      <div className="empty-state compact">
        <strong>Feature explanation unavailable</strong>
        <p>
          {explanation?.message ||
            "The API did not return SHAP feature contributions for this prediction."}
        </p>
      </div>
    );
  }

  const features = Array.isArray(explanation.top_features)
    ? explanation.top_features.slice(0, 5)
    : [];

  if (!features.length) {
    return (
      <div className="empty-state compact">
        <strong>No feature contributions returned</strong>
        <p>The model response did not include top feature values.</p>
      </div>
    );
  }

  const maxMagnitude = Math.max(
    ...features.map((item) => Math.abs(Number(item.shap_value) || 0)),
    0.000001
  );

  return (
    <div className="shap-explanation">
      <p className="shap-note">
        SHAP shows how each feature contributed to this individual model output.
        Positive values push toward default; negative values push away from
        default. Values are model-output contributions, not percentage points.
      </p>

      <div className="shap-feature-list">
        {features.map((item) => {
          const value = Number(item.shap_value) || 0;
          const increasesRisk =
            item.impact === "INCREASES_RISK" || value > 0;
          const decreasesRisk =
            item.impact === "DECREASES_RISK" || value < 0;
          const width = Math.max(
            2,
            Math.min(100, (Math.abs(value) / maxMagnitude) * 100)
          );

          return (
            <div className="shap-feature" key={item.feature}>
              <div className="shap-feature-heading">
                <strong>{item.feature}</strong>
                <span className={increasesRisk ? "shap-positive" : decreasesRisk ? "shap-negative" : ""}>
                  {value > 0 ? "+" : ""}
                  {value.toFixed(6)}
                </span>
              </div>
              <div className="shap-track" aria-label={`${item.feature} contribution`}>
                <div
                  className={`shap-bar ${increasesRisk ? "shap-bar-positive" : decreasesRisk ? "shap-bar-negative" : "shap-bar-neutral"}`}
                  style={{ width: `${width}%` }}
                />
              </div>
              <small>
                {increasesRisk
                  ? "Increases default risk"
                  : decreasesRisk
                    ? "Decreases default risk"
                    : "No meaningful impact"}
              </small>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default function App() {
  const [activePage, setActivePage] = useState("prediction");
  const [form, setForm] = useState(makeInitialForm);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [backendConnected, setBackendConnected] = useState(false);
  const [evaluationMetrics, setEvaluationMetrics] = useState(null);
  const [metricsError, setMetricsError] = useState("");
  const [history, setHistory] = useState(readHistory);

  const featureCount = useMemo(() => allFields.length, []);

  useEffect(() => {
    let cancelled = false;

    async function checkBackend() {
      try {
        const response = await fetch(`${API_BASE}/api/health`);

        if (!cancelled) {
          setBackendConnected(response.ok);
        }
      } catch {
        if (!cancelled) {
          setBackendConnected(false);
        }
      }
    }

    checkBackend();

    const interval = window.setInterval(checkBackend, 10000);

    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, []);

  useEffect(() => {
    let cancelled = false;

    async function loadEvaluationMetrics() {
      try {
        const response = await fetch(`${API_BASE}/api/metrics`);
        const data = await response.json().catch(() => ({}));

        if (!response.ok || !data.success || !data.metrics) {
          throw new Error(
            data.error || "Could not load evaluation metrics."
          );
        }

        if (!cancelled) {
          setEvaluationMetrics(data.metrics);
          setMetricsError("");
        }
      } catch (err) {
        if (!cancelled) {
          setMetricsError(
            err.message || "Could not load evaluation metrics."
          );
        }
      }
    }

    loadEvaluationMetrics();

    const interval = window.setInterval(
      loadEvaluationMetrics,
      30000
    );

    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, []);

  function updateField(name, value) {
    setForm((previous) => ({
      ...previous,
      [name]: value,
    }));
  }

  function resetForm() {
    setForm(makeInitialForm());
    setResult(null);
    setError("");
  }

  async function handleSubmit(event) {
    event.preventDefault();

    setLoading(true);
    setError("");
    setResult(null);

    const features = {};

    for (const field of allFields) {
      const raw = form[field.name];
      const number = Number(raw);

      if (raw === "" || !Number.isFinite(number)) {
        setError(
          `Please enter a valid value for ${field.label}.`
        );
        setLoading(false);
        return;
      }

      features[field.name] = number;
    }

    try {
      const response = await fetch(`${API_BASE}/api/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(features),
      });

      const data = await response.json().catch(() => ({}));

      if (!response.ok || data.success === false) {
        throw new Error(
          data.error ||
            data.message ||
            `Prediction request failed (${response.status}).`
        );
      }

      const predictionResult =
        data.result ?? data.prediction ?? data;

      setResult(predictionResult);

      const record = {
        id: `${Date.now()}-${Math.random()
          .toString(16)
          .slice(2, 7)}`,
        createdAt: new Date().toISOString(),
        result: predictionResult,
        features,
      };

      setHistory((previous) => {
        const updated = [record, ...previous].slice(0, 100);
        saveHistory(updated);
        return updated;
      });
    } catch (requestError) {
      setError(
        requestError.message ||
          "Could not connect to the prediction service. Make sure the Flask backend is running."
      );
    } finally {
      setLoading(false);
    }
  }

  function clearHistory() {
    if (
      !window.confirm(
        "Clear all saved prediction history from this browser?"
      )
    ) {
      return;
    }

    setHistory([]);
    saveHistory([]);
  }

  const probability = result?.default_probability;
  const riskLevel = result?.risk_level || "UNKNOWN";
  const prediction = result?.prediction;
  const threshold = result?.threshold;

  const defaultCount = history.filter(
    (item) => Number(item.result?.prediction) === 1
  ).length;

  const nonDefaultCount = history.filter(
    (item) => Number(item.result?.prediction) === 0
  ).length;

  const highRiskCount = history.filter((item) =>
    String(item.result?.risk_level || "")
      .toUpperCase()
      .includes("HIGH")
  ).length;

  const predictionPage = (
    <div className="content-container">
      <PageHeading
        eyebrow="CREDIT RISK WORKSPACE"
        title="Credit Default Prediction"
        description="Assess customer default probability using the trained XGBoost model."
        tag="XGBoost Model"
      />

      <form className="prediction-form" onSubmit={handleSubmit}>
        <div className="form-intro">
          <div>
            <h2>Customer Information</h2>
            <p>
              Enter financial and repayment details to generate a
              prediction.
            </p>
          </div>
          <span className="feature-count">
            {featureCount} input features
          </span>
        </div>

        <div className="field-sections">
          {fieldGroups.map((group) => (
            <section className="field-section" key={group.id}>
              <div className="section-heading">
                <div>
                  <h3>{group.title}</h3>
                  <p>{group.description}</p>
                </div>
                <span>{group.fields.length} fields</span>
              </div>

              <div className="field-grid">
                {group.fields.map((field) => (
                  <Field
                    key={field.name}
                    field={field}
                    value={form[field.name]}
                    onChange={updateField}
                  />
                ))}
              </div>
            </section>
          ))}
        </div>

        {error && (
          <div className="error-message" role="alert">
            {error}
          </div>
        )}

        <div className="form-actions">
          <button
            className="primary-button"
            type="submit"
            disabled={loading}
          >
            {loading
              ? "Generating prediction..."
              : "Generate Prediction"}
          </button>

          <button
            className="secondary-button"
            type="button"
            onClick={resetForm}
            disabled={loading}
          >
            Reset Form
          </button>
        </div>
      </form>

      {result && (
        <section className="result-card" aria-live="polite">
          <div className="result-top">
            <div>
              <div className="eyebrow">MODEL OUTPUT</div>
              <h2>Prediction Result</h2>
              <p>Output from the current XGBoost decision harness.</p>
            </div>

            <span
              className={`risk-badge ${String(riskLevel)
                .toLowerCase()
                .replaceAll("_", "-")}`}
            >
              {String(riskLevel).replaceAll("_", " ")}
            </span>
          </div>

          <div className="result-metrics">
            <div className="metric-card">
              <span>Default Probability</span>
              <strong>{formatProbability(probability)}</strong>
            </div>

            <div className="metric-card">
              <span>Predicted Class</span>
              <strong>
                {prediction === 1
                  ? "Default"
                  : prediction === 0
                    ? "Non-default"
                    : "—"}
              </strong>
            </div>

            <div className="metric-card">
              <span>Decision Threshold</span>
              <strong>
                {typeof threshold === "number"
                  ? threshold.toFixed(2)
                  : "—"}
              </strong>
            </div>
          </div>

          <section className="dashboard-card shap-card">
            <div className="dashboard-card-heading">
              <div>
                <h2>Feature Explanation</h2>
                <p>Top factors influencing this prediction, calculated with SHAP.</p>
              </div>
            </div>
            <FeatureExplanation explanation={result.explanation} />
          </section>
        </section>
      )}

      <div className="disclaimer">
        <strong>Research prototype:</strong> This capstone system is
        for academic evaluation and model-safety validation only.
        It is not intended to make or replace real lending
        decisions. Predictions require appropriate human review.
      </div>
    </div>
  );


  const overviewPage = (
    <div className="content-container">
      <PageHeading
        eyebrow="PROJECT OVERVIEW"
        title="Credence AI Overview"
        description="A consolidated view of the credit-risk prediction prototype and your recent local test activity."
        tag="Capstone"
      />

      <div className="dashboard-stats">
        <StatCard
          label="Backend Status"
          value={backendConnected ? "Connected" : "Offline"}
          note="Flask API health check"
        />
        <StatCard
          label="Input Features"
          value={featureCount}
          note="Customer attributes accepted by form"
        />
        <StatCard
          label="Predictions Saved"
          value={history.length}
          note="Stored in this browser"
        />
        <StatCard
          label="High-risk Results"
          value={highRiskCount}
          note="From saved predictions"
        />
      </div>

      <SectionCard
        title="Prototype workflow"
        subtitle="The current end-to-end prediction flow."
      >
        <div className="workflow-grid">
          {[
            "Customer input",
            "Feature payload",
            "Trained XGBoost",
            "Risk output",
          ].map((step, index) => (
            <div className="workflow-step" key={step}>
              <span>{String(index + 1).padStart(2, "0")}</span>
              <strong>{step}</strong>
              {index < 3 && <em>→</em>}
            </div>
          ))}
        </div>
      </SectionCard>

      <SectionCard
        title="Recent predictions"
        subtitle="Latest records saved after successful API responses."
      >
        {history.length ? (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Risk</th>
                  <th>Default probability</th>
                  <th>Class</th>
                </tr>
              </thead>
              <tbody>
                {history.slice(0, 5).map((item) => (
                  <tr key={item.id}>
                    <td>{formatDate(item.createdAt)}</td>
                    <td>
                      <span className="table-tag">
                        {item.result?.risk_level || "—"}
                      </span>
                    </td>
                    <td>
                      {formatProbability(
                        item.result?.default_probability
                      )}
                    </td>
                    <td>
                      {Number(item.result?.prediction) === 1
                        ? "Default"
                        : Number(item.result?.prediction) === 0
                          ? "Non-default"
                          : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="empty-state">
            <strong>No prediction records yet</strong>
            <p>Run a prediction to populate this overview.</p>
            <button
              className="primary-button"
              onClick={() => setActivePage("prediction")}
            >
              Go to Credit Prediction
            </button>
          </div>
        )}
      </SectionCard>
    </div>
  );

  const analyticsPage = (
    <div className="content-container">
      <PageHeading
        eyebrow="MODEL EVALUATION"
        title="Model Analytics"
        description="Review prediction activity and evaluation metrics for the trained model."
        tag="XGBoost"
      />

      <div className="dashboard-stats">
        <StatCard
          label="Total Predictions"
          value={history.length}
          note="Local dashboard history"
        />
        <StatCard
          label="Default Predictions"
          value={defaultCount}
          note="Predicted class = 1"
        />
        <StatCard
          label="Non-default Predictions"
          value={nonDefaultCount}
          note="Predicted class = 0"
        />
        <StatCard
          label="High-risk Outputs"
          value={highRiskCount}
          note="Risk label returned by API"
        />
      </div>

      <SectionCard
        title="Evaluation metrics"
        subtitle="Actual scores calculated on the held-out test set and served by the backend."
      >
        {evaluationMetrics ? (
          <>
            <div className="metric-unavailable-grid">
              {[
                {
                  label: "Precision",
                  value: evaluationMetrics.test_precision,
                },
                {
                  label: "Recall",
                  value: evaluationMetrics.test_recall,
                },
                {
                  label: "F1-score",
                  value: evaluationMetrics.test_f1_score,
                },
                {
                  label: "ROC-AUC",
                  value: evaluationMetrics.test_roc_auc,
                },
              ].map((metric) => (
                <div
                  className="metric-unavailable"
                  key={metric.label}
                >
                  <span>{metric.label}</span>
                  <strong>
                    {Number.isFinite(Number(metric.value))
                      ? `${(
                          Number(metric.value) * 100
                        ).toFixed(2)}%`
                      : "—"}
                  </strong>
                  <small>Held-out test set</small>
                </div>
              ))}
            </div>

            <div className="notice-box">
              <strong>Decision threshold:</strong>{" "}
              {Number.isFinite(
                Number(evaluationMetrics.selected_threshold)
              )
                ? Number(
                    evaluationMetrics.selected_threshold
                  ).toFixed(2)
                : "Not reported"}
              . Accuracy is not included in the saved evaluation
              report.
            </div>
          </>
        ) : (
          <div className="empty-state compact">
            <strong>
              {metricsError
                ? "Evaluation metrics unavailable"
                : "Loading evaluation metrics…"}
            </strong>
            <p>
              {metricsError ||
                "Fetching the saved test-set report from the backend."}
            </p>
          </div>
        )}
      </SectionCard>

      <SectionCard
        title="Prediction distribution"
        subtitle="Counts are calculated from successful predictions saved in this browser."
      >
        <div className="distribution-list">
          {[
            { label: "Default", count: defaultCount },
            { label: "Non-default", count: nonDefaultCount },
          ].map((row) => (
            <div className="distribution-row" key={row.label}>
              <div className="distribution-label">
                <span>{row.label}</span>
                <strong>{row.count}</strong>
              </div>
              <div className="distribution-track">
                <div
                  className={`distribution-fill ${
                    row.label === "Default"
                      ? "default-fill"
                      : "nondefault-fill"
                  }`}
                  style={{
                    width: `${
                      history.length
                        ? (row.count / history.length) * 100
                        : 0
                    }%`,
                  }}
                />
              </div>
            </div>
          ))}
        </div>
      </SectionCard>

      <SectionCard
        title="Feature importance & explainability"
        subtitle="SHAP contributions from the most recent prediction saved in this browser."
      >
        {history.length ? (
          <FeatureExplanation
            explanation={history[0].result?.explanation}
          />
        ) : (
          <div className="empty-state compact">
            <strong>No prediction available for explanation</strong>
            <p>Generate a prediction first. Its SHAP explanation will appear here.</p>
          </div>
        )}
      </SectionCard>
    </div>
  );

  const lifecyclePage = (
    <div className="content-container">
      <PageHeading
        eyebrow="MODEL GOVERNANCE"
        title="Safety & Lifecycle"
        description="Inspect the available decision information and the current prototype’s safety boundaries."
        tag="Governance"
      />

      <div className="dashboard-stats">
        <StatCard
          label="Model"
          value="XGBoost"
          note="Current prediction engine"
        />
        <StatCard
          label="Latest threshold"
          value={
            typeof threshold === "number"
              ? threshold.toFixed(2)
              : "API output"
          }
          note="Shown from latest prediction response"
        />
        <StatCard
          label="Human review"
          value="Required"
          note="Prototype guidance"
        />
        <StatCard
          label="Validation status"
          value="Not exposed"
          note="No lifecycle endpoint found"
        />
      </div>

      <SectionCard
        title="Decision safety checks"
        subtitle="These are review items, not a claim that automated tests have passed."
      >
        <div className="safety-list">
          {[
            [
              "Input validation",
              "The form checks that all 23 values are numeric before sending.",
            ],
            [
              "Prediction threshold",
              "The threshold is displayed when returned by the prediction API.",
            ],
            [
              "Explainability",
              "SHAP feature contributions are returned with successful prediction responses.",
            ],
            [
              "Model drift / retraining",
              "Monitoring and retraining status are not exposed by the current API.",
            ],
            [
              "Human oversight",
              "Do not use this academic prototype as an automated lending decision.",
            ],
          ].map(([title, detail]) => (
            <div className="safety-item" key={title}>
              <span className="safety-status">Review</span>
              <div>
                <strong>{title}</strong>
                <p>{detail}</p>
              </div>
            </div>
          ))}
        </div>
      </SectionCard>

      <SectionCard
        title="Lifecycle stages"
        subtitle="Suggested documentation structure for your capstone report."
      >
        <div className="lifecycle-grid">
          {[
            "Training",
            "Evaluation",
            "Deployment",
            "Monitoring",
            "Retirement",
          ].map((stage, index) => (
            <div className="lifecycle-stage" key={stage}>
              <span>Stage {index + 1}</span>
              <strong>{stage}</strong>
              <small>
                {index === 0
                  ? "Model artifact"
                  : index === 1
                    ? "Test metrics"
                    : index === 2
                      ? "Flask API"
                      : "Document in report"}
              </small>
            </div>
          ))}
        </div>
      </SectionCard>
    </div>
  );


  const historyPage = (
    <div className="content-container">
      <PageHeading
        eyebrow="LOCAL RECORDS"
        title="Prediction History"
        description="Successful predictions are saved in this browser for review during your capstone demo."
        tag={`${history.length} records`}
      />

      <SectionCard
        title="Saved prediction records"
        subtitle="History is stored in browser localStorage; it is not a central database."
      >
        <div className="history-toolbar">
          <span>{history.length} saved record(s)</span>
          <button
            className="secondary-button"
            onClick={clearHistory}
            disabled={!history.length}
          >
            Clear History
          </button>
        </div>

        {history.length ? (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Date & time</th>
                  <th>Risk level</th>
                  <th>Probability</th>
                  <th>Class</th>
                  <th>Threshold</th>
                </tr>
              </thead>
              <tbody>
                {history.map((item) => (
                  <tr key={item.id}>
                    <td>{formatDate(item.createdAt)}</td>
                    <td>
                      <span className="table-tag">
                        {item.result?.risk_level || "—"}
                      </span>
                    </td>
                    <td>
                      {formatProbability(
                        item.result?.default_probability
                      )}
                    </td>
                    <td>
                      {Number(item.result?.prediction) === 1
                        ? "Default"
                        : Number(item.result?.prediction) === 0
                          ? "Non-default"
                          : "—"}
                    </td>
                    <td>
                      {typeof item.result?.threshold === "number"
                        ? item.result.threshold.toFixed(2)
                        : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="empty-state">
            <strong>Your history is empty</strong>
            <p>
              After a prediction succeeds, its result will appear
              here.
            </p>
            <button
              className="primary-button"
              onClick={() => setActivePage("prediction")}
            >
              Create a prediction
            </button>
          </div>
        )}
      </SectionCard>
    </div>
  );

  const settingsPage = (
    <div className="content-container">
      <PageHeading
        eyebrow="CONFIGURATION"
        title="Settings"
        description="Review the frontend connection and local dashboard storage."
        tag="Prototype settings"
      />

      <SectionCard
        title="API connection"
        subtitle="The current frontend uses this Flask API base address."
      >
        <div className="settings-list">
          <div>
            <span>API base URL</span>
            <strong>{API_BASE}</strong>
          </div>
          <div>
            <span>Health endpoint</span>
            <strong>/api/health</strong>
          </div>
          <div>
            <span>Prediction endpoint</span>
            <strong>POST /api/predict</strong>
          </div>
          <div>
            <span>Connection status</span>
            <strong
              className={
                backendConnected
                  ? "status-positive"
                  : "status-negative"
              }
            >
              {backendConnected ? "Connected" : "Not connected"}
            </strong>
          </div>
        </div>
      </SectionCard>

      <SectionCard
        title="Model information"
        subtitle="Details currently shown by the dashboard."
      >
        <div className="settings-list">
          <div>
            <span>Model family</span>
            <strong>XGBoost</strong>
          </div>
          <div>
            <span>Input feature count</span>
            <strong>{featureCount}</strong>
          </div>
          <div>
            <span>Model version</span>
            <strong>v1.0 (dashboard label)</strong>
          </div>
          <div>
            <span>Explainability</span>
            <strong>SHAP prediction response</strong>
          </div>
        </div>
      </SectionCard>

      <SectionCard
        title="Browser data"
        subtitle="Saved prediction history is kept only in this browser profile."
      >
        <div className="settings-actions">
          <div>
            <strong>{history.length} prediction record(s)</strong>
            <p>
              Clearing history removes the saved records from this
              browser.
            </p>
          </div>
          <button
            className="secondary-button"
            onClick={clearHistory}
            disabled={!history.length}
          >
            Clear saved history
          </button>
        </div>
      </SectionCard>
    </div>
  );

  const pageContent = {
    overview: overviewPage,
    prediction: predictionPage,
    analytics: analyticsPage,
    lifecycle: lifecyclePage,
    history: historyPage,
    settings: settingsPage,
  };

  return (
    <div className="app-shell">
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
      />

      <div className="workspace">
        <AppHeader
          activePage={activePage}
          backendConnected={backendConnected}
        />

        <main className="main-content">
          {pageContent[activePage] || predictionPage}
        </main>
      </div>
    </div>
  );
}
