#!/usr/bin/env node
/**
 * Render posts/v2/*.html diagrams to PNG, MP4, and GIF at 2x DPR using
 * headless Chromium (via CDP) and ffmpeg.
 */
import { spawn, execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const JOBS = [
  { name: "elephant-goldfish-loops", staticT: 0.25 },
  { name: "rag-vertical-stack", staticT: 0.45 },
];

const WIDTH = 1080;
const HEIGHT = 1350;
const DPR = 2;
const DURATION_SEC = 4;
const MP4_FPS = 30;
const GIF_FPS = 20;

function findChromiumBinary() {
  const cacheRoot = path.join(os.homedir(), "Library/Caches/ms-playwright");
  if (fs.existsSync(cacheRoot)) {
    const entries = fs.readdirSync(cacheRoot).filter((d) => d.startsWith("chromium_headless_shell-"));
    for (const dir of entries.sort().reverse()) {
      const candidate = path.join(
        cacheRoot,
        dir,
        "chrome-headless-shell-mac-arm64",
        "chrome-headless-shell"
      );
      if (fs.existsSync(candidate)) return candidate;
    }
  }
  const chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
  if (fs.existsSync(chrome)) return chrome;
  throw new Error("Could not find headless Chromium or Google Chrome binary");
}

class CDPClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.nextId = 1;
    this.pending = new Map();
    this.events = new Map();
    this.ready = new Promise((resolve, reject) => {
      this.ws.addEventListener("open", resolve, { once: true });
      this.ws.addEventListener("error", reject, { once: true });
    });
    this.ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(ev.data.toString());
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message));
        else resolve(msg.result);
      } else if (msg.method && this.events.has(msg.method)) {
        for (const fn of this.events.get(msg.method)) fn(msg.params);
      }
    });
  }

  send(method, params = {}, sessionId = undefined) {
    const id = this.nextId++;
    const payload = { id, method, params };
    if (sessionId) payload.sessionId = sessionId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify(payload));
    });
  }

  on(method, fn) {
    if (!this.events.has(method)) this.events.set(method, []);
    this.events.get(method).push(fn);
  }

  close() {
    this.ws.close();
  }
}

async function launchBrowser() {
  const bin = findChromiumBinary();
  const proc = spawn(
    bin,
    [
      "--headless",
      "--no-sandbox",
      "--disable-gpu",
      "--disable-dev-shm-usage",
      "--remote-debugging-port=0",
      "about:blank",
    ],
    { stdio: ["ignore", "pipe", "pipe"] }
  );

  const wsUrl = await new Promise((resolve, reject) => {
    let stderr = "";
    const timer = setTimeout(() => reject(new Error("Timed out waiting for Chromium CDP")), 10000);
    proc.stderr.on("data", (chunk) => {
      stderr += chunk.toString();
      const m = stderr.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) {
        clearTimeout(timer);
        resolve(m[1]);
      }
    });
    proc.on("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`Chromium exited early (${code}): ${stderr}`));
    });
  });

  const cdp = new CDPClient(wsUrl);
  await cdp.ready;
  return { proc, cdp };
}

async function renderJob(cdp, job, tmpRoot) {
  const htmlPath = path.join(__dirname, `${job.name}.html`);
  const fileUrl = pathToFileURL(htmlPath).href;

  const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });

  await cdp.send("Page.enable", {}, sessionId);
  await cdp.send("Runtime.enable", {}, sessionId);
  await cdp.send(
    "Emulation.setDeviceMetricsOverride",
    {
      width: WIDTH,
      height: HEIGHT,
      deviceScaleFactor: DPR,
      mobile: false,
    },
    sessionId
  );

  const loadPromise = new Promise((resolve) => {
    const handler = (params) => {
      if (!params || params.sessionId === undefined) resolve();
    };
    cdp.on("Page.loadEventFired", handler);
  });

  await cdp.send("Page.navigate", { url: fileUrl }, sessionId);
  await loadPromise;

  // Verify required Terracotta fonts loaded cleanly
  const fontStatus = await cdp.send(
    "Runtime.evaluate",
    {
      awaitPromise: true,
      returnByValue: true,
      expression: `(async () => {
        await document.fonts.ready;
        await Promise.all([
          document.fonts.load('400 50px "DM Serif Display"'),
          document.fonts.load('500 23px "Plus Jakarta Sans"'),
          document.fonts.load('600 20px "JetBrains Mono"'),
          document.fonts.load('700 20px "JetBrains Mono"'),
        ]);
        await document.fonts.ready;
        const checks = {
          'DM Serif Display (400)': document.fonts.check('400 50px "DM Serif Display"'),
          'Plus Jakarta Sans (500)': document.fonts.check('500 23px "Plus Jakarta Sans"'),
          'JetBrains Mono (700)': document.fonts.check('700 20px "JetBrains Mono"'),
        };
        return { status: document.fonts.status, count: document.fonts.size, loaded: checks };
      })()`,
    },
    sessionId
  );

  const fontInfo = fontStatus.result.value;
  console.log(`[${job.name}] fonts:`, JSON.stringify(fontInfo));
  for (const [family, ok] of Object.entries(fontInfo.loaded)) {
    if (!ok) {
      throw new Error(`Font failed to load for ${job.name}: ${family}`);
    }
  }

  // 1. Static PNG at 2x DPR (2160x2700)
  await cdp.send(
    "Runtime.evaluate",
    { expression: `window.setProgress(${job.staticT})` },
    sessionId
  );
  const { data: pngB64 } = await cdp.send(
    "Page.captureScreenshot",
    { format: "png", fromSurface: true },
    sessionId
  );
  const outPng = path.join(__dirname, `${job.name}.png`);
  fs.writeFileSync(outPng, Buffer.from(pngB64, "base64"));
  console.log(`[${job.name}] wrote ${outPng}`);

  // 2. Capture 120 frames at 30fps (2x DPR) for MP4
  const mp4FramesDir = path.join(tmpRoot, `${job.name}-mp4`);
  fs.mkdirSync(mp4FramesDir, { recursive: true });
  const totalMp4Frames = DURATION_SEC * MP4_FPS;
  for (let i = 0; i < totalMp4Frames; i++) {
    const t = i / totalMp4Frames;
    await cdp.send("Runtime.evaluate", { expression: `window.setProgress(${t})` }, sessionId);
    const { data } = await cdp.send(
      "Page.captureScreenshot",
      { format: "png", fromSurface: true },
      sessionId
    );
    const frameFile = path.join(mp4FramesDir, `frame_${String(i).padStart(4, "0")}.png`);
    fs.writeFileSync(frameFile, Buffer.from(data, "base64"));
  }

  const outMp4 = path.join(__dirname, `${job.name}.mp4`);
  execFileSync(
    "ffmpeg",
    [
      "-y",
      "-framerate",
      String(MP4_FPS),
      "-i",
      path.join(mp4FramesDir, "frame_%04d.png"),
      "-c:v",
      "libx264",
      "-pix_fmt",
      "yuv420p",
      "-crf",
      "16",
      "-preset",
      "slow",
      "-movflags",
      "+faststart",
      outMp4,
    ],
    { stdio: "inherit" }
  );
  console.log(`[${job.name}] wrote ${outMp4}`);

  // 3. Capture 80 frames at 20fps (2x DPR) for GIF with clean global palette (no ghosting)
  const gifFramesDir = path.join(tmpRoot, `${job.name}-gif`);
  fs.mkdirSync(gifFramesDir, { recursive: true });
  const totalGifFrames = DURATION_SEC * GIF_FPS;
  for (let i = 0; i < totalGifFrames; i++) {
    const t = i / totalGifFrames;
    await cdp.send("Runtime.evaluate", { expression: `window.setProgress(${t})` }, sessionId);
    const { data } = await cdp.send(
      "Page.captureScreenshot",
      { format: "png", fromSurface: true },
      sessionId
    );
    const frameFile = path.join(gifFramesDir, `frame_${String(i).padStart(4, "0")}.png`);
    fs.writeFileSync(frameFile, Buffer.from(data, "base64"));
  }

  const palettePath = path.join(tmpRoot, `${job.name}-palette.png`);
  execFileSync(
    "ffmpeg",
    [
      "-y",
      "-framerate",
      String(GIF_FPS),
      "-i",
      path.join(gifFramesDir, "frame_%04d.png"),
      "-vf",
      "palettegen=max_colors=128:stats_mode=full",
      palettePath,
    ],
    { stdio: "inherit" }
  );

  const outGif = path.join(__dirname, `${job.name}.gif`);
  execFileSync(
    "ffmpeg",
    [
      "-y",
      "-framerate",
      String(GIF_FPS),
      "-i",
      path.join(gifFramesDir, "frame_%04d.png"),
      "-i",
      palettePath,
      "-lavfi",
      "paletteuse=dither=bayer:bayer_scale=3:diff_mode=none",
      "-loop",
      "0",
      outGif,
    ],
    { stdio: "inherit" }
  );
  console.log(`[${job.name}] wrote ${outGif}`);

  await cdp.send("Target.closeTarget", { targetId });
}

async function main() {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "terracotta-render-"));
  const { proc, cdp } = await launchBrowser();
  try {
    for (const job of JOBS) {
      await renderJob(cdp, job, tmpRoot);
    }
  } finally {
    cdp.close();
    proc.kill();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
