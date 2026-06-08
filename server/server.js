'use strict';

/**
 * WearOS TinyML Benchmark — Node.js server
 *
 * Standalone server that includes both existing WebSocket proxy routes and
 * new benchmark-specific REST endpoints. If you already have a running
 * Express + ws server, import benchmarkRoutes.js instead:
 *
 *   const benchmarkRoutes = require('./benchmarkRoutes');
 *   app.use(benchmarkRoutes(wss));
 *
 * Endpoints added:
 *   POST /benchmark/upload          — receive CSV results from the watch
 *   GET  /benchmark/model/config    — return active model_config.json
 *   GET  /benchmark/model/:name     — download a .tflite file
 *   POST /benchmark/model           — upload a new .tflite and update config
 *   POST /benchmark/test_vector     — store test_vector.json
 *   GET  /benchmark/test_vector     — download test_vector.json
 *   POST /logs                      — receive inference logs (existing endpoint, extended)
 */

const express  = require('express');
const multer   = require('multer');
const WebSocket = require('ws');
const http     = require('http');
const path     = require('path');
const fs       = require('fs');

const PORT              = process.env.PORT || 3000;
const MODELS_DIR        = path.join(__dirname, 'models');
const RESULTS_DIR       = path.join(__dirname, 'benchmark_results');
const CONFIG_FILE       = path.join(MODELS_DIR, 'model_config.json');
const MANIFEST_FILE     = path.join(MODELS_DIR, 'models_manifest.json');
const TEST_VECTOR_FILE  = path.join(MODELS_DIR, 'test_vector.json');

[MODELS_DIR, RESULTS_DIR].forEach(d => fs.mkdirSync(d, { recursive: true }));

const app    = express();
const server = http.createServer(app);
const wss    = new WebSocket.Server({ server });

app.use(express.json());

// ─── WebSocket — broadcast helper ────────────────────────────────────────────

function broadcast(payload) {
  const msg = JSON.stringify(payload);
  wss.clients.forEach(client => {
    if (client.readyState === WebSocket.OPEN) client.send(msg);
  });
}

wss.on('connection', (ws) => {
  console.log('[WS] client connected');
  ws.on('close', () => console.log('[WS] client disconnected'));
});

// ─── Multer storage configurations ───────────────────────────────────────────

const csvStorage = multer.diskStorage({
  destination: RESULTS_DIR,
  filename: (_req, file, cb) => cb(null, file.originalname)
});

const modelStorage = multer.diskStorage({
  destination: MODELS_DIR,
  filename: (_req, file, cb) => {
    // Use the uploaded filename directly (e.g. dense_nn.tflite).
    // req.body is not populated yet when this callback runs in multer.
    const name = file.originalname.endsWith('.tflite')
      ? file.originalname
      : `${file.originalname}.tflite`;
    cb(null, name);
  }
});

const uploadCSV   = multer({ storage: csvStorage });
const uploadModel = multer({ storage: modelStorage });

// ─── POST /benchmark/upload ───────────────────────────────────────────────────

/**
 * Receives a CSV benchmark result from the watch.
 * Body: multipart/form-data with fields: file, modelName, timestamp
 * Saves to ./benchmark_results/benchmark_<modelName>_<timestamp>.csv
 */
app.post('/benchmark/upload', uploadCSV.single('file'), (req, res) => {
  if (!req.file) return res.status(400).json({ error: 'No file received' });

  const modelName = req.body.modelName || 'unknown';
  const timestamp = req.body.timestamp || Date.now();
  const finalName = `benchmark_${modelName}_${timestamp}.csv`;
  const finalPath = path.join(RESULTS_DIR, finalName);

  fs.renameSync(req.file.path, finalPath);
  console.log(`[upload] Saved CSV: ${finalName}`);
  res.json({ status: 'ok', filename: finalName });
});

// ─── GET /benchmark/model/config ─────────────────────────────────────────────

/** Returns the active model_config.json. */
app.get('/benchmark/model/config', (req, res) => {
  if (!fs.existsSync(CONFIG_FILE)) {
    return res.status(404).json({ error: 'No active model config' });
  }
  res.sendFile(CONFIG_FILE);
});

// ─── GET /benchmark/model/:name ──────────────────────────────────────────────

/** Downloads a .tflite file from ./models/<name>.tflite */
app.get('/benchmark/model/:name', (req, res) => {
  const tflitePath = path.join(MODELS_DIR, `${req.params.name}.tflite`);
  if (!fs.existsSync(tflitePath)) {
    return res.status(404).json({ error: `Model ${req.params.name} not found` });
  }
  res.download(tflitePath);
});

// ─── GET /benchmark/models ───────────────────────────────────────────────────

/** Returns the list of all uploaded models as [{modelName, preprocessMode, sizeBytes}]. */
app.get('/benchmark/models', (req, res) => {
  const manifest = fs.existsSync(MANIFEST_FILE)
    ? JSON.parse(fs.readFileSync(MANIFEST_FILE, 'utf8'))
    : [];
  // Annotate each entry with current file size
  const enriched = manifest.map(entry => {
    const tflitePath = path.join(MODELS_DIR, `${entry.modelName}.tflite`);
    const sizeBytes  = fs.existsSync(tflitePath) ? fs.statSync(tflitePath).size : 0;
    return { ...entry, sizeBytes };
  });
  res.json(enriched);
});

// ─── POST /benchmark/model ───────────────────────────────────────────────────

/**
 * Uploads a new .tflite model and updates the active config + manifest.
 * Body: multipart/form-data with fields: file (.tflite), modelName, preprocessMode
 * Notifies the watch via WebSocket: { type: "model_update", modelName, preprocessMode }
 */
app.post('/benchmark/model', uploadModel.single('file'), (req, res) => {
  if (!req.file) return res.status(400).json({ error: 'No .tflite file received' });

  const modelName      = req.body.modelName     || 'model';
  const preprocessMode = req.body.preprocessMode || 'FFT_FEATURES';

  // Update active config
  const config = { modelName, preprocessMode };
  fs.writeFileSync(CONFIG_FILE, JSON.stringify(config, null, 2));

  // Update manifest (upsert by modelName)
  const manifest = fs.existsSync(MANIFEST_FILE)
    ? JSON.parse(fs.readFileSync(MANIFEST_FILE, 'utf8'))
    : [];
  const idx = manifest.findIndex(e => e.modelName === modelName);
  if (idx >= 0) manifest[idx] = config; else manifest.push(config);
  fs.writeFileSync(MANIFEST_FILE, JSON.stringify(manifest, null, 2));

  console.log(`[model] Uploaded: ${modelName} (${preprocessMode})`);
  broadcast({ type: 'model_update', modelName, preprocessMode });
  res.json({ status: 'ok', modelName, preprocessMode, file: req.file.filename });
});

// ─── POST /benchmark/test_vector ─────────────────────────────────────────────

/**
 * Stores test_vector.json generated by train_and_export.py.
 * Body: JSON object with fields: modelName, raw, features_fft, features_raw,
 *       expected_label, expected_confidence
 */
app.post('/benchmark/test_vector', (req, res) => {
  if (!req.body || typeof req.body !== 'object') {
    return res.status(400).json({ error: 'Expected JSON body' });
  }
  fs.writeFileSync(TEST_VECTOR_FILE, JSON.stringify(req.body, null, 2));
  console.log('[test_vector] Saved test_vector.json');
  res.json({ status: 'ok' });
});

// ─── GET /benchmark/test_vector ──────────────────────────────────────────────

/** Downloads the stored test_vector.json for the watch to validate its preprocessor. */
app.get('/benchmark/test_vector', (req, res) => {
  if (!fs.existsSync(TEST_VECTOR_FILE)) {
    return res.status(404).json({ error: 'test_vector.json not found' });
  }
  res.sendFile(TEST_VECTOR_FILE);
});

// ─── GET /benchmark/crossover/manifest ───────────────────────────────────────

/**
 * Returns crossover_manifest.json generated by generate_tcn_variants.py.
 * Schema: [{ modelName, channelWidth, macCount, params, sizeKb, preprocessMode }]
 * The watch uses this to know which variants to download and what MAC count
 * to assign to each variant's latency measurements.
 */
const CROSSOVER_MANIFEST_FILE = path.join(MODELS_DIR, 'crossover_manifest.json');

app.get('/benchmark/crossover/manifest', (req, res) => {
  if (!fs.existsSync(CROSSOVER_MANIFEST_FILE)) {
    return res.status(404).json({
      error: 'crossover_manifest.json not found — run scripts/generate_tcn_variants.py first'
    });
  }
  res.sendFile(CROSSOVER_MANIFEST_FILE);
});

// ─── POST /logs ───────────────────────────────────────────────────────────────

/**
 * Existing endpoint extended with modelName and preprocessMode fields.
 * Appends the log batch to benchmark_results/inference_logs.jsonl
 */
app.post('/logs', (req, res) => {
  const logs    = Array.isArray(req.body) ? req.body : [req.body];
  const outFile = path.join(RESULTS_DIR, 'inference_logs.jsonl');
  const lines   = logs.map(entry => JSON.stringify(entry)).join('\n') + '\n';
  fs.appendFileSync(outFile, lines);
  res.json({ status: 'ok', received: logs.length });
});

// ─── Start ────────────────────────────────────────────────────────────────────

server.listen(PORT, () => {
  console.log(`Benchmark server running on http://0.0.0.0:${PORT}`);
  console.log(`  Models dir:  ${MODELS_DIR}`);
  console.log(`  Results dir: ${RESULTS_DIR}`);
});

module.exports = { app, server, wss, broadcast };
