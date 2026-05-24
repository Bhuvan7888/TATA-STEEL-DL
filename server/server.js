import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { appendFile, mkdir, readFile, writeFile, rm } from "node:fs/promises";
import path from "node:path";
import express from "express";

const app = express();
const port = Number(process.env.PORT || 3001);
const root = process.cwd();
const uploadDir = path.join(root, "outputs", "uploads");
const logPath = path.join(root, "outputs", "logs", "inspection_log.jsonl");
const modelPath = path.join(root, "outputs", "models", "steel_crack_cnn.pt");

app.use(express.json({ limit: "20mb" }));

app.get("/api/health", (_request, response) => {
  response.json({ ok: true, model: modelPath });
});

app.get("/api/logs", async (_request, response) => {
  try {
    const content = await readFile(logPath, "utf8");
    const rows = content
      .trim()
      .split("\n")
      .filter(Boolean)
      .slice(-20)
      .map((line) => JSON.parse(line));
    response.json({ rows });
  } catch {
    response.json({ rows: [] });
  }
});

app.post("/api/predict", async (request, response) => {
  const { image, fileName = "upload.jpg" } = request.body ?? {};

  if (!image || !String(image).startsWith("data:image/")) {
    return response.status(400).json({ message: "Upload an image file first." });
  }

  await mkdir(uploadDir, { recursive: true });
  const extension = safeExtension(fileName);
  const uploadPath = path.join(uploadDir, `${randomUUID()}${extension}`);
  const base64 = String(image).split(",")[1];

  try {
    await writeFile(uploadPath, Buffer.from(base64, "base64"));
    const result = await runPythonInference(uploadPath);
    await writeInspectionLog(fileName, result);
    response.json(result);
  } catch (error) {
    response.status(500).json({
      message: error.message || "CNN inference failed. Check that the model was trained successfully.",
    });
  } finally {
    await rm(uploadPath, { force: true }).catch(() => {});
  }
});

app.listen(port, () => {
  console.log(`CNN inference server listening on http://localhost:${port}`);
});

function runPythonInference(imagePath) {
  return new Promise((resolve, reject) => {
    const child = spawn(
      "python",
      ["ml/predict_image.py", "--model", modelPath, "--image", imagePath, "--threshold", "70"],
      { cwd: root }
    );

    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk) => {
      stdout += chunk.toString();
    });
    child.stderr.on("data", (chunk) => {
      stderr += chunk.toString();
    });
    child.on("close", (code) => {
      if (code !== 0) {
        reject(new Error(stderr.trim() || `Python exited with code ${code}`));
        return;
      }
      try {
        resolve(JSON.parse(stdout.trim()));
      } catch {
        reject(new Error(`Could not parse CNN output: ${stdout}`));
      }
    });
  });
}

async function writeInspectionLog(fileName, result) {
  await mkdir(path.dirname(logPath), { recursive: true });
  const row = {
    timestamp: new Date().toISOString(),
    fileName,
    label: result.displayLabel || result.label,
    confidence: result.confidence,
    decision: result.decision?.status,
    inferenceMs: result.inferenceMs,
    source: result.source,
  };
  await appendFile(logPath, `${JSON.stringify(row)}\n`, "utf8");
}

function safeExtension(fileName) {
  const ext = path.extname(String(fileName)).toLowerCase();
  if ([".jpg", ".jpeg", ".png", ".bmp", ".webp"].includes(ext)) {
    return ext;
  }
  return ".jpg";
}
