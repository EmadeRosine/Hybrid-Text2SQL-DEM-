import cors from "cors";
import express from "express";

const app = express();
const PORT = Number(process.env.PORT || 5000);
const AI_ENGINE_URL = (process.env.AI_ENGINE_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

app.use(cors());
app.use(express.json({ limit: "1mb" }));

async function forwardJson(path, options = {}) {
  const response = await fetch(`${AI_ENGINE_URL}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
  });

  const text = await response.text();
  let data;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text || "Invalid JSON response from AI engine." };
  }

  return { status: response.status, data };
}

app.get("/api/health", async (_req, res) => {
  try {
    const { status, data } = await forwardJson("/health", { method: "GET" });
    return res.status(status).json({
      backend: "ok",
      ai_engine_url: AI_ENGINE_URL,
      ai_engine: data,
    });
  } catch (err) {
    return res.status(502).json({
      backend: "ok",
      ai_engine_url: AI_ENGINE_URL,
      error: `Unable to reach AI engine: ${err.message}`,
    });
  }
});

app.post("/api/classify", async (req, res) => {
  const { question, linked_tables } = req.body || {};
  if (!question || typeof question !== "string" || !question.trim()) {
    return res.status(400).json({ error: "A non-empty 'question' string is required." });
  }

  try {
    const { status, data } = await forwardJson("/classify", {
      method: "POST",
      body: JSON.stringify({
        question: question.trim(),
        linked_tables: Array.isArray(linked_tables) ? linked_tables : undefined,
      }),
    });
    return res.status(status).json(data);
  } catch (err) {
    return res.status(502).json({ error: `AI engine request failed: ${err.message}` });
  }
});

app.post("/api/query", async (req, res) => {
  const { question, db_id, linked_tables, force_target } = req.body || {};
  if (!question || typeof question !== "string" || !question.trim()) {
    return res.status(400).json({ error: "A non-empty 'question' string is required." });
  }
  if (!db_id || typeof db_id !== "string" || !db_id.trim()) {
    return res.status(400).json({ error: "A non-empty 'db_id' string is required." });
  }

  try {
    const { status, data } = await forwardJson("/query", {
      method: "POST",
      body: JSON.stringify({
        question: question.trim(),
        db_id: db_id.trim(),
        linked_tables: Array.isArray(linked_tables) ? linked_tables : undefined,
        force_target: force_target || undefined,
      }),
    });
    return res.status(status).json(data);
  } catch (err) {
    return res.status(502).json({ error: `AI engine request failed: ${err.message}` });
  }
});

app.listen(PORT, () => {
  console.log(`Backend gateway running on http://127.0.0.1:${PORT}`);
  console.log(`Forwarding to AI engine at ${AI_ENGINE_URL}`);
});