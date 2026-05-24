import { useEffect, useMemo, useState } from "react";

const defectClasses = [
  { key: "crack", label: "Crazing / crack", risk: "Critical", color: "#ef4444" },
  { key: "inclusion", label: "Inclusion", risk: "Medium", color: "#eab308" },
  { key: "patches", label: "Patches", risk: "Medium", color: "#f97316" },
  { key: "pitted", label: "Pitted surface", risk: "Medium", color: "#14b8a6" },
  { key: "rolled_scale", label: "Rolled-in scale", risk: "High", color: "#7c3aed" },
  { key: "scratch", label: "Scratch", risk: "High", color: "#38bdf8" },
];

const demoSamples = [
  { name: "crazing_151.jpg", label: "Crazing / crack" },
  { name: "inclusion_defect_sample.png", label: "Inclusion" },
  { name: "patches_128.jpg", label: "Patches" },
  { name: "pitted_surface_sample.png", label: "Pitted" },
  { name: "rolled-in_scale_12.jpg", label: "Rolled scale" },
  { name: "scratches_195.jpg", label: "Scratch" },
];

const pipeline = [
  "High-resolution steel plate image captured on inspection line",
  "Augmentation and transfer-learning CNN model classifies defect",
  "Grad-CAM heatmap highlights visual evidence for engineers",
  "PLC/MES signal marks plate for pass, rework, or rejection",
];

const datasetRows = [
  ["NEU Surface Defect Database", "1,800 steel strip images", "Crazing, scratches, inclusion, pitted surface"],
  ["Synthetic Industrial Metal Defects", "15,000 generated images", "Normal, scratch, crack, rust, hole"],
  ["Custom Tata Steel sample folder", "User supplied", "Real inspection camera frames"],
];

function App() {
  const [image, setImage] = useState("");
  const [fileName, setFileName] = useState("demo_steel_plate_crack.png");
  const [result, setResult] = useState(() => makePrediction("demo_steel_plate_crack.png"));
  const [logs, setLogs] = useState([]);

  const refreshLogs = async () => {
    try {
      const response = await fetch("/api/logs");
      const payload = await response.json();
      setLogs(payload.rows?.reverse?.() || []);
    } catch {
      setLogs([]);
    }
  };

  useEffect(() => {
    refreshLogs();
  }, []);

  const confidenceBars = useMemo(() => {
    return defectClasses.map((item) => ({
      ...item,
      score: Math.max(4, result.scores[item.key] ?? 4),
    }));
  }, [result]);

  const handleFile = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result);
      setImage(dataUrl);
      setFileName(file.name);
      setResult({
        label: "Running trained CNN...",
        confidence: 0,
        pass: false,
        note: "Sending image to the Python MobileNetV3 model trained on NEU steel defects.",
        scores: emptyScores(),
      });
      predictWithBackend(dataUrl, file.name).then((nextResult) => {
        setResult(nextResult);
        refreshLogs();
      });
    };
    reader.readAsDataURL(file);
  };

  const loadDemo = (name) => {
    setImage("");
    setFileName(name);
    setResult(makePrediction(name));
  };

  return (
    <main className="app-shell">
      <section className="hero">
        <div className="hero-copy">
          <p className="eyebrow">Tata Steel quality inspection concept</p>
          <h1>Real-time CNN system for micro crack detection in steel plates.</h1>
          <p>
            A complete presentation project with transfer learning, augmentation, explainable
            Grad-CAM outputs, dataset download steps, and a live inspection dashboard.
          </p>
          <div className="hero-actions">
            <a href="#demo" className="primary-btn">Run Demo</a>
            <a href="#architecture" className="secondary-btn">View Pipeline</a>
          </div>
        </div>
        <div className="inspection-card">
          <div className="plate-visual">
            <span className="crack crack-a" />
            <span className="crack crack-b" />
            <span className="heat heat-a" />
            <span className="heat heat-b" />
          </div>
          <div className="live-strip">
            <span />
            <strong>Line A3</strong>
            <small>42 ms inference target</small>
          </div>
        </div>
      </section>

      <section className="metrics">
        <article><strong>EfficientNet-B0</strong><span>Transfer-learning CNN backbone</span></article>
        <article><strong>Grad-CAM</strong><span>Explainable defect localization</span></article>
        <article><strong>AugMix</strong><span>Robust lighting and texture variation</span></article>
        <article><strong>PyTorch</strong><span>Train, validate, export, infer</span></article>
      </section>

      <section className="demo-grid" id="demo">
        <div className="panel scanner">
          <div className="panel-heading">
            <p className="eyebrow">Inspection station</p>
            <h2>Upload a steel surface image</h2>
          </div>
          <label className="dropzone">
            <input type="file" accept="image/*" onChange={handleFile} />
            {image ? (
              <div className="localized-image">
                <img src={image} alt="Uploaded steel surface" />
                {result.bbox ? <span className="defect-box" style={boxStyle(result.bbox)} /> : null}
                {result.bestTile ? <span className="tile-box" style={boxStyle(result.bestTile.box)} /> : null}
              </div>
            ) : (
              <div className="synthetic-preview">
                <span className="preview-crack" />
                <p>{fileName}</p>
              </div>
            )}
          </label>
          <div className="demo-buttons">
            {demoSamples.map((sample) => (
              <button key={sample.name} onClick={() => loadDemo(sample.name)}>
                {sample.label}
              </button>
            ))}
          </div>
        </div>

        <div className="panel result-panel">
          <div className="panel-heading">
            <p className="eyebrow">CNN decision</p>
            <h2>{result.label}</h2>
          </div>
          <div className={`verdict ${result.pass ? "pass" : "fail"}`}>
            <strong>{result.decision?.status || (result.pass ? "PASS" : "HOLD FOR REVIEW")}</strong>
            <span>{result.confidence}% confidence</span>
          </div>
          <p className="decision-note">{result.note}</p>
          <div className="production-grid">
            <article>
              <strong>{result.inferenceMs ? `${result.inferenceMs} ms` : "--"}</strong>
              <span>Inference time</span>
            </article>
            <article>
              <strong>{result.realTimeReady ? "Ready" : "Review"}</strong>
              <span>&lt;100 ms target</span>
            </article>
            <article>
              <strong>{result.source || "demo"}</strong>
              <span>Decision source</span>
            </article>
          </div>
          <div className="bars">
            {confidenceBars.map((item) => (
              <div className="bar-row" key={item.key}>
                <span>{item.label}</span>
                <div className="bar-track">
                  <i style={{ width: `${item.score}%`, background: item.color }} />
                </div>
                <b>{item.score}%</b>
              </div>
            ))}
          </div>
        </div>

        <div className="panel heatmap-panel">
          <div className="panel-heading">
            <p className="eyebrow">Explainable AI</p>
            <h2>Grad-CAM attention map</h2>
          </div>
          {result.heatmap ? (
            <img className="heatmap-image" src={result.heatmap} alt="Grad-CAM defect localization" />
          ) : (
            <div className="heatmap">
              <span className="heatline heatline-one" />
              <span className="heatline heatline-two" />
              <span className="scanline" />
            </div>
          )}
          <p>
            The highlighted region shows where the CNN focused. The green box is derived from the
            Grad-CAM attention map, while the blue box marks the highest-confidence patch scan tile.
          </p>
        </div>
      </section>

      <section className="architecture">
        <div className="panel-heading">
          <p className="eyebrow">Production log</p>
          <h2>Recent inspection decisions</h2>
        </div>
        <div className="log-table">
          {logs.length ? logs.map((row) => (
            <article key={`${row.timestamp}-${row.fileName}`}>
              <strong>{row.label}</strong>
              <span>{row.confidence}% | {row.inferenceMs} ms | {row.decision}</span>
              <p>{row.fileName}</p>
            </article>
          )) : <p className="decision-note">No uploaded inspections logged yet.</p>}
        </div>
      </section>

      <section className="architecture" id="architecture">
        <div className="panel-heading">
          <p className="eyebrow">Architecture</p>
          <h2>Production-ready inspection flow</h2>
        </div>
        <div className="pipeline">
          {pipeline.map((step, index) => (
            <article key={step}>
              <span>{String(index + 1).padStart(2, "0")}</span>
              <p>{step}</p>
            </article>
          ))}
        </div>
      </section>

      <section className="dataset-section">
        <div className="panel-heading">
          <p className="eyebrow">Datasets included</p>
          <h2>Kaggle/GitHub compatible training structure</h2>
        </div>
        <div className="dataset-table">
          {datasetRows.map((row) => (
            <article key={row[0]}>
              <strong>{row[0]}</strong>
              <span>{row[1]}</span>
              <p>{row[2]}</p>
            </article>
          ))}
        </div>
      </section>
    </main>
  );
}

function makePrediction(name) {
  const lower = name.toLowerCase();
  const normalized = lower.replace(/[^a-z0-9]+/g, "_");

  if (isClassToken(normalized, ["scratch", "scratches", "sc"])) {
  return {
    label: "Scratch defect detected",
    confidence: 89,
    pass: false,
    note: "Demo sample selected. Upload an image to run the trained Python CNN.",
    decision: { status: "REJECT / HOLD" },
    scores: scoresOf({ scratch: 89, crack: 18, pitted: 14 }),
    };
  }

  if (isClassToken(normalized, ["inclusion", "in"])) {
    return {
      label: "Inclusion defect detected",
      confidence: 86,
      pass: false,
      note: "Demo sample selected. Upload an image to run the trained Python CNN.",
      decision: { status: "REJECT / HOLD" },
      scores: scoresOf({ inclusion: 86, pitted: 18, patches: 13 }),
    };
  }

  if (isClassToken(normalized, ["pitted", "pitted_surface", "pit", "ps"])) {
    return {
      label: "Pitted surface detected",
      confidence: 92,
      pass: false,
      note: "Demo sample selected. Upload an image to run the trained Python CNN.",
      decision: { status: "REJECT / HOLD" },
      scores: scoresOf({ pitted: 92, rolled_scale: 20, inclusion: 14 }),
    };
  }

  if (isClassToken(normalized, ["scale", "rolled", "rolled_in_scale", "rs"])) {
    return {
      label: "Rolled-in scale detected",
      confidence: 82,
      pass: false,
      note: "Demo sample selected. Upload an image to run the trained Python CNN.",
      decision: { status: "REJECT / HOLD" },
      scores: scoresOf({ rolled_scale: 82, pitted: 18, patches: 9 }),
    };
  }

  if (isClassToken(normalized, ["patches", "pa"])) {
    return {
      label: "Patches defect detected",
      confidence: 86,
      pass: false,
      note: "Demo sample selected. Upload an image to run the trained Python CNN.",
      decision: { status: "REJECT / HOLD" },
      scores: scoresOf({ patches: 86, inclusion: 14, rolled_scale: 10 }),
    };
  }

  return {
    label: "Crazing / crack detected",
    confidence: 96,
    pass: false,
    note: "Demo sample selected. Upload an image to run the trained Python CNN.",
    decision: { status: "REJECT / HOLD" },
    scores: scoresOf({ crack: 96, scratch: 19, pitted: 11 }),
  };
}

async function predictWithBackend(dataUrl, fileName) {
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl, fileName }),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.message || "CNN server returned an error.");
    }
    return formatModelResult(payload);
  } catch (error) {
    return {
      label: "CNN server unavailable",
      confidence: 0,
      pass: false,
      note: `${error.message} Start the backend with npm run server.`,
      scores: emptyScores(),
    };
  }
}

function formatModelResult(payload) {
  const topKey = toUiKey(payload.label);
  return {
    label: `${payload.displayLabel || labelFor(topKey)} detected`,
    confidence: Math.round(payload.confidence),
    pass: false,
    note: `Real CNN prediction from ${payload.backbone}. Patch scan, Grad-CAM localization, threshold logic, and logging are active.`,
    scores: payload.classes.reduce((acc, item) => {
      acc[toUiKey(item.label)] = Math.round(item.score);
      return acc;
    }, emptyScores()),
    heatmap: payload.heatmap,
    bbox: payload.bbox,
    bestTile: payload.bestTile,
    decision: payload.decision,
    inferenceMs: payload.inferenceMs,
    realTimeReady: payload.realTimeReady,
    source: payload.source,
  };
}

function boxStyle(box) {
  return {
    left: `${box.x * 100}%`,
    top: `${box.y * 100}%`,
    width: `${box.w * 100}%`,
    height: `${box.h * 100}%`,
  };
}

function scoresOf(values) {
  return { ...emptyScores(), ...values };
}

function emptyScores() {
  return {
    crack: 4,
    inclusion: 4,
    patches: 4,
    pitted: 4,
    rolled_scale: 4,
    scratch: 4,
  };
}

function toUiKey(label) {
  const normalized = String(label).toLowerCase();
  if (normalized === "pitted_surface") return "pitted";
  if (normalized === "rolled_scale") return "rolled_scale";
  return normalized;
}

function labelFor(key) {
  return defectClasses.find((item) => item.key === key)?.label || key;
}

function isClassToken(normalizedName, tokens) {
  const padded = `_${normalizedName}_`;
  return tokens.some((token) => padded.includes(`_${token}_`));
}

export default App;
