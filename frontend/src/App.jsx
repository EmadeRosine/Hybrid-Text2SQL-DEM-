import { useEffect, useState } from "react";
import demLogo from "./assets/dem-logo.png";
import "./App.css";

const API_BASE = "http://127.0.0.1:5000/api";
const SAMPLE_DBS = [
  "concert_singer",
  "pets_1",
  "flight_2",
  "car_1",
  "student_transcripts_tracking",
];

export default function App() {
  const [question, setQuestion] = useState("How many singers are older than 30?");
  const [dbId, setDbId] = useState("concert_singer");
  const [forceTarget, setForceTarget] = useState("auto");

  // Theme state: "light" | "dark" | "system"
  const [theme, setTheme] = useState(() => {
    return localStorage.getItem("dem-theme") || "system";
  });

  const [health, setHealth] = useState(null);
  const [classification, setClassification] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  // Apply theme to <html> and listen for OS preference changes in "system" mode
  useEffect(() => {
    const root = document.documentElement;
    const mediaQuery = window.matchMedia("(prefers-color-scheme: dark)");

    const applyTheme = () => {
      const resolved =
        theme === "system" ? (mediaQuery.matches ? "dark" : "light") : theme;
      root.setAttribute("data-theme", resolved);
    };

    applyTheme();
    localStorage.setItem("dem-theme", theme);

    mediaQuery.addEventListener("change", applyTheme);
    return () => mediaQuery.removeEventListener("change", applyTheme);
  }, [theme]);

  async function checkHealth() {
    try {
      const res = await fetch(`${API_BASE}/health`);
      const data = await res.json();
      setHealth({ ok: res.ok, data });
    } catch (err) {
      setHealth({ ok: false, data: { error: err.message } });
    }
  }

  useEffect(() => {
    checkHealth();
  }, []);

  async function handleClassify() {
    setError("");
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/classify`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || data.detail || "Classification failed.");
      setClassification(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleGenerate(e) {
    e.preventDefault();
    setError("");
    setResult(null);
    setLoading(true);
    try {
      const payload = {
        question: question.trim(),
        db_id: dbId.trim() || "auto",
        force_target: forceTarget === "auto" ? null : forceTarget,
      };
      const res = await fetch(`${API_BASE}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || data.detail || "Query generation failed.");
      setResult(data);
      if (data.classification) setClassification(data.classification);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const aiReady = Boolean(health?.data?.ai_engine?.router_ready);

  return (
    <div className="container">
      <header className="header">
        <div className="brand">
          <img src={demLogo} alt="DEM Logo" className="brand-logo" />
          <div>
            <h1>Hybrid Text-to-SQL</h1>
            <p className="subtitle">Low-Resource Translation Console</p>
          </div>
        </div>

        <div className="header-controls">
          <div className="theme-toggle" role="group" aria-label="Theme selector">
            <button
              type="button"
              className={`theme-btn ${theme === "light" ? "active" : ""}`}
              onClick={() => setTheme("light")}
              title="Light theme"
            >
              Light
            </button>
            <button
              type="button"
              className={`theme-btn ${theme === "dark" ? "active" : ""}`}
              onClick={() => setTheme("dark")}
              title="Dark theme"
            >
              Dark
            </button>
            <button
              type="button"
              className={`theme-btn ${theme === "system" ? "active" : ""}`}
              onClick={() => setTheme("system")}
              title="System theme"
            >
              System
            </button>
          </div>

          <button type="button" className="health-badge" onClick={checkHealth}>
            <span className={`dot ${health?.ok ? "green" : "red"}`} />
            {health === null
              ? "Checking..."
              : !health.ok
              ? "Backend / AI Offline"
              : aiReady
              ? "System Ready"
              : "Gateway OK (AI Router Unconfigured)"}
          </button>
        </div>
      </header>

      <form className="card" onSubmit={handleGenerate}>
        <label htmlFor="question">Natural-Language Question</label>
        <textarea
          id="question"
          rows={3}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="e.g., List all singer names sorted by age."
          required
        />

        <div className="row">
          <div className="field">
            <label htmlFor="dbId">Database ID (Optional — Auto-detect)</label>
            <input
              id="dbId"
              type="text"
              value={dbId}
              onChange={(e) => setDbId(e.target.value)}
              placeholder="Leave blank to auto-detect"
              list="spider-db-list"
            />
            <datalist id="spider-db-list">
              {SAMPLE_DBS.map((db) => (
                <option key={db} value={db} />
              ))}
            </datalist>
          </div>

          <div className="field">
            <label htmlFor="forceTarget">Routing Mode</label>
            <select
              id="forceTarget"
              value={forceTarget}
              onChange={(e) => setForceTarget(e.target.value)}
            >
              <option value="auto">Auto (Complexity-Based)</option>
              <option value="local">Force Local (Qwen)</option>
              <option value="cloud">Force Cloud (Colab)</option>
            </select>
          </div>
        </div>

        <div className="actions">
          <button
            type="button"
            className="btn secondary"
            onClick={handleClassify}
            disabled={loading}
          >
            Preview Complexity
          </button>
          <button type="submit" className="btn primary" disabled={loading}>
            {loading ? "Working..." : "Generate SQL"}
          </button>
        </div>
      </form>

      {error && (
        <div className="card error-box">
          <strong>Error:</strong> {error}
        </div>
      )}

      {classification && (
        <div className="card">
          <h3>Complexity Classification</h3>
          <div className="chips">
            <span className="chip">
              Level: <strong>{classification.complexity_level}</strong>
            </span>
            <span className="chip">
              Score: <strong>{classification.complexity_score}</strong>
            </span>
            <span className={`chip target-${classification.recommended_target}`}>
              Recommended: <strong>{classification.recommended_target?.toUpperCase()}</strong>
            </span>
          </div>
          {classification.signals?.length > 0 && (
            <p className="signals">Signals: {classification.signals.join(", ")}</p>
          )}
        </div>
      )}

      {result && (
        <div className="card">
          <div className="result-header">
            <h3>Generated SQL</h3>
            <span className={`chip target-${result.actual_target}`}>
              Executed on: <strong>{result.actual_target?.toUpperCase()}</strong>
            </span>
          </div>

          <pre className="sql-box">{result.sql || "(empty SQL)"}</pre>

          <div className="meta-grid">
            <div>
              <span>Selected Target:</span> <strong>{result.selected_target}</strong>
            </div>
            <div>
              <span>Actual Target:</span> <strong>{result.actual_target}</strong>
            </div>
            <div>
              <span>Latency:</span>{" "}
              <strong>{Number(result.inference_seconds || 0).toFixed(3)} s</strong>
            </div>
            <div>
              <span>Fallback:</span>{" "}
              <strong>
                {result.fallback_used ? `Yes (${result.fallback_reason})` : "No"}
              </strong>
            </div>
          </div>

          {result.error && (
            <p className="error-text">
              <strong>Pipeline error:</strong> {result.error}
            </p>
          )}
        </div>
      )}
    </div>
  );
}