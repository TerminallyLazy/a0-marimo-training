import { createStore } from "/js/AlpineStore.js";
import { createNamespacedClient } from "/js/websocket.js";
import { fetchApi } from "/js/api.js";
import { getContext } from "/index.js";
import {
  toastFrontendError,
  toastFrontendSuccess,
} from "/components/notifications/notification-store.js";
import { readPairPrompt } from "./pair-prompt.js";
import { plot, metrics, pruneCharts } from "./plot.js";

import { advisory } from "./advisory.js";
import { library } from "./library.js";
import { datasetBuilder } from "./datasets.js";

const endpoint = "/api/plugins/marimo_training/training";
const defaults = () => ({
  model: "",
  revision: "",
  dataset: "",
  recipe: "instruction",
  precision: "auto",
  qlora: true,
  gradient_checkpointing: true,
  steps: 100,
  save_steps: 25,
  rank: 16,
  alpha: 32,
  sequence: 2048,
  batch: 1,
  accumulation: 4,
  seed: 3407,
  learning_rate: 0.0002,
  eval_fraction: 0.1,
  modules: [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
  ],
});
const socket = createNamespacedClient("/ws");
socket.addHandlers(["plugins/marimo_training/ws_training"]);
let watched = "",
  lastPush = 0;
let timer,
  owner = "",
  generation = 0,
  visible = false,
  polling = false;
function selectionKey(id) {
  return "marimo-training:selection:" + id;
}
function savedSelection(id) {
  try {
    return JSON.parse(sessionStorage.getItem(selectionKey(id))) || {};
  } catch {
    return {};
  }
}
function chat() {
  return getContext() || globalThis.Alpine?.store("chats")?.selected || "";
}
async function api(action, params = {}, id = owner) {
  const res = await fetchApi(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, params, chat: id }),
  });
  if (id !== owner) throw Error("The active chat changed.");
  if (!res.ok) throw Error("Agent Zero returned HTTP " + res.status);
  const data = await res.json();
  if (data.error) throw Error(data.error);
  return data.result;
}
async function datasetFile(action, params, name) {
  const id = owner;
  const response = await fetchApi(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, params, chat: id }),
  });
  if (id !== owner) throw Error("The active chat changed.");
  if (!response.ok) throw Error("Could not download this dataset.");
  if (
    response.headers.get("content-type")?.split(";")[0].trim() ===
    "application/json"
  ) {
    const result = await response.json();
    throw Error(result.error || "Dataset unavailable.");
  }
  const url = URL.createObjectURL(await response.blob()),
    link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}
let frame = 0;
function refreshPlots() {
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(() => {
    pruneCharts();
    const events = store.view.events || [];
    const options = {
      window: Number(store.stepWindow),
      truncated: store.view.history_truncated,
      train: store.trainLine,
      eval: store.evalLine,
      inspected: store.follow ? null : events[store.sample]?.step,
      inspect: (index) => store.inspect(index),
    };
    document
      .querySelectorAll(".mt canvas[data-metric]")
      .forEach((canvas) =>
        plot(canvas, events, canvas.dataset.metric, options),
      );
  });
}
const initialView = () => ({ state: {}, events: [], log: "", artifacts: [] });
export const store = createStore("modelTraining", {
  ...advisory(() => visible && owner === chat() ? owner : ""),
  ...library(api),
  ...datasetBuilder(api, datasetFile),
  libraryTicks: 0,
  editorReady: false,
  editorSrc: "",
  editorError: "",
  editorBook: "",
  decision: null,
  jobKind: "custom",
  jobConfidence: 0,
  jobQuestions: "",
  jobSchemas: [],
  decisionPurpose: "",
  decisionBase: "",
  decisionKey: "",
  decisionName: "",
  base: "",
  apiKey: "",
  available: [],
  model: "",
  tab: "Runs",
  notebooks: [],
  runs: [],
  notebook: "",
  run: "",
  view: initialView(),
  busy: "",
  form: "",
  newName: "training",
  localChoice: "create",
  mode: "local",
  url: "",
  token: "",
  choices: [],
  remote: "",
  allowAgents: true,
  replaceBook: "",
  pairSession: "",
  picker: null,
  pickFor: "",
  launchId: "",
  probe: null,
  spec: defaults(),
  advanced: false,
  examples: [],
  uploadFile: null,
  checkpoint: "",
  prompt: "",
  sample: 0,
  metric: "learning_rate",
  stepWindow: 0,
  trainLine: true,
  evalLine: true,
  follow: true,
  decisionState: "",
  decisionQuestions: JSON.stringify(
    {
      match: {
        type: "noul",
        instructions: "Does the input meet the requirements?",
      },
    },
    null,
    2,
  ),
  compareOutput: null,
  offline: false,
  savedPath: "",
  intent: "",
  subs: [],
  get book() {
    return this.notebooks.find((b) => b.id === this.notebook);
  },
  get selected() {
    return this.runs.find((r) => r.id === this.run);
  },
  get reportedMetrics() {
    return Object.entries(metrics).filter(([key]) =>
      this.view.events.some((e) => Number.isFinite(e[key])),
    );
  },
  get activeMetric() {
    return (
      this.reportedMetrics.find(([key]) => key === this.metric)?.[0] ||
      this.reportedMetrics[0]?.[0] ||
      "learning_rate"
    );
  },
  get sampleLabel() {
    const e = this.view.events[this.sample];
    if (!e) return "";
    return (
      "Step " +
      e.step +
      " · " +
      (e.kind === "checkpoint"
        ? "Checkpoint"
        : e.loss != null
          ? "Loss " + this.number(e.loss)
          : e.eval_loss != null
            ? "Eval " + this.number(e.eval_loss)
            : e.kind)
    );
  },
  inspect(index) {
    this.follow = false;
    this.sample = Number(index);
    refreshPlots();
  },
  followLatest() {
    this.follow = true;
    this.sample = Math.max(0, this.view.events.length - 1);
    refreshPlots();
  },
  receive(view) {
    const old = this.view.events[this.sample];
    this.view = view;
    if (this.follow) this.sample = Math.max(0, view.events.length - 1);
    else if (old) {
      const found = view.events.findIndex(
        (e) =>
          e.time === old.time && e.kind === old.kind && e.step === old.step,
      );
      this.sample = found < 0 ? 0 : found;
    }
    refreshPlots();
  },
  get latest() {
    const rows = this.view.events.filter((e) => e.kind === "metrics");
    return Object.assign({}, ...rows.slice(-4));
  },
  modelTitle(spec) {
    const name = spec?.model || "";
    return name.startsWith("/") ? name.split("/").filter(Boolean).at(-1) : name;
  },
  get progress() {
    return this.latest.total
      ? Math.min(100, (100 * this.latest.step) / this.latest.total)
      : 0;
  },
  get eta() {
    const a = this.view.events.filter((e) => e.kind === "metrics");
    const f = a[0],
      l = a.at(-1);
    if (!f || l.step <= f.step || !l.total) return "—";
    return this.duration(
      ((l.total - l.step) * (l.time - f.time)) / (l.step - f.step),
    );
  },
  duration(n) {
    return Number.isFinite(n)
      ? (n >= 3600 ? Math.floor(n / 3600) + "h " : "") +
          Math.floor((n % 3600) / 60) +
          "m " +
          Math.floor(n % 60) +
          "s"
      : "—";
  },
  memory(v) {
    return Number.isFinite(v) ? (v / 1073741824).toFixed(1) + " GiB" : "—";
  },
  percent(v) {
    return Number.isFinite(v) ? (100 * v).toFixed(1) + "%" : "—";
  },
  size(v) {
    if (v < 1024) return v + " B";
    if (v < 1048576) return (v / 1024).toFixed(1) + " KiB";
    if (v < 1073741824) return (v / 1048576).toFixed(1) + " MiB";
    return this.memory(v);
  },
  jobSettings() {
    let questions;
    try {
      questions = JSON.parse(this.jobQuestions);
    } catch {
      throw Error("Load trained questions or enter valid questions as JSON.");
    }
    return {
      job: this.jobKind,
      minimum_confidence: this.jobConfidence,
      questions,
    };
  },
  loadJobQuestions() {
    this.work("Reading trained questions", async () => {
      const run = this.run;
      const r = await api("decision_questions", { run });
      if (run !== this.run) return;
      this.jobSchemas = r.schemas.flatMap((schema) =>
        Object.entries(schema).map(([name, question]) => ({ name, question })),
      );
      if (this.jobSchemas.length) this.chooseJobQuestion("0");
    });
  },
  chooseJobQuestion(index) {
    const item = this.jobSchemas[Number(index)];
    if (item)
      this.jobQuestions = JSON.stringify(
        { [item.name]: item.question },
        null,
        2,
      );
  },
  bindDecisionEndpoint() {
    this.work("Testing decision endpoint", async () => {
      await api("decision_endpoint", {
        ...this.jobSettings(),
        base: this.decisionBase,
        model: this.decisionName,
        key: this.decisionKey,
        purpose: this.decisionPurpose,
      });
      this.decisionKey = "";
      await this.refresh();
    });
  },
  useDecision(enable) {
    this.work("Updating decision model", async () => {
      await api(enable ? "decision_use" : "decision_clear", {
        ...(enable ? this.jobSettings() : {}),
        run: this.run,
        purpose: this.decisionPurpose,
      });
      await this.refresh();
    });
  },
  predictDecision() {
    this.work("Scoring options", async () => {
      let questions;
      try {
        questions = JSON.parse(this.decisionQuestions);
      } catch {
        throw Error("Enter a valid JSON questions object.");
      }
      await api("predict", {
        run: this.run,
        state: this.decisionState,
        questions,
      });
      this.view = {
        ...this.view,
        prediction: null,
        state: { status: "queued" },
      };
    });
  },
  number(v) {
    return Number.isFinite(v) ? Number(v.toPrecision(4)).toString() : "—";
  },
  visibility(on, id) {
    queueMicrotask(() => {
      if (on) this.show(id);
      else if (visible) this.hide();
    });
  },
  show(id) {
    id = id || chat();
    if (visible && owner === id) return;
    const changed = owner !== id;
    const keepBrowsing = !owner && this.tab === "Models";
    this.hide();
    visible = true;
    owner = id;
    this.workspaceChat = id;
    generation++;
    if (changed) {
      this.notebooks = [];
      this.runs = [];
      const saved = savedSelection(id);
      this.run = saved.run || "";
      this.notebook = saved.notebook || "";
      this.tab = keepBrowsing ? "Models" : "Runs";
      this.view = initialView();
      this.pendingDownload = null;
      this.datasetId = "";
      this.datasetMode = "list";
      this.datasetView = null;
      this.editExample = null;
      this.editPayload = null;
      this.drafts = [];
      this.datasetSources = [];
      this.sourceIds = [];
      this.sourceSeq++;
      this.datasetNotice = "";
      this.cancelSearch();
      if (!keepBrowsing) this.catalogQuery = "";
      this.localBase = this.connectedBase = "";
      this.catalogRows = [];
      this.catalogError = "";
      this.libraryError = "";
      this.localBases = {};
      this.cachedModels = [];
      this.runtimeModels = [];
      this.modelLabel = "";
      this.intent = "";
      this.editorSrc = this.editorError = this.editorBook = "";
      this.form = "";
      this.probe = null;
      this.token = "";
      this.url = "";
      this.remote = this.pairSession = this.replaceBook = "";
      this.choices = [];
      this.savedPath = "";
      this.examples = [];
      this.spec = defaults();
      this.picker = null;
      this.compareOutput = null;
      this.launchId = "";
      this.base = "";
      this.model = "";
      this.decisionState = "";
      this.decisionPurpose = this.decisionBase = this.decisionName = "";
      this.jobKind = "custom";
      this.jobConfidence = 0;
      this.jobQuestions = "";
      this.jobSchemas = [];
      this.reviewAssignment = "";
      this.decision = null;
      this.uploadFile = null;
      this.busy = "";
    }
    if (!id) {
      this.openTab("Models");
      return;
    }
    if (this.tab === "Models") this.openTab("Models");
    const opening = generation;
    this.refresh()
      .then(() => {
        if (generation !== opening) return;
        if (!this.runs.length && this.tab === "Runs" && !this.form)
          this.openTab("Notebook");
      })
      .catch((e) => toastFrontendError(e.message, "Model Training"));
    let ticks = 0;
    timer = setInterval(() => {
      if (this.tab === "Datasets" && !this.form) this.pollDataset();
      if (this.tab === "Models" && !this.form && ++this.libraryTicks % 2 === 0)
        this.refreshLibrary();
      if (++ticks % 3 === 0) this.refresh().catch(() => {});
      else this.tick();
    }, 2600);
  },
  hide() {
    this.clearReview();
    if (watched && socket.isConnected())
      socket.emit("training_unwatch", {}).catch(() => {});
    watched = "";
    lastPush = 0;
    this.apiKey = "";
    this.decisionKey = "";
    this.available = [];
    clearInterval(timer);
    this.cancelSearch();
    visible = false;
    generation++;
  },
  rememberSelection() {
    if (!owner) return;
    try {
      sessionStorage.setItem(
        selectionKey(owner),
        JSON.stringify({ notebook: this.notebook, run: this.run }),
      );
    } catch {
      // The canvas also works when browser storage is unavailable.
    }
  },
  async refresh() {
    const seq = generation;
    const r = await api("summary");
    if (seq !== generation) return;
    this.notebooks = r.notebooks;
    this.runs = r.runs;
    if (this.reviewAssignment !== (r.advisory || "") ||
        JSON.stringify(this.decision) !== JSON.stringify(r.decision || null))
      this.clearReview();
    this.reviewAssignment = r.advisory || "";
    this.decision = r.decision || null;
    if (this.tab === "Decision" && !this.hasAdvisory()) this.openTab("Artifacts");
    if (!r.runs.some((item) => item.id === this.run)) {
      this.run = "";
    }
    if (!this.run && r.runs.length) {
      this.run = (
        r.runs.find((x) =>
          ["running", "queued", "preparing"].includes(x.state.status),
        ) || r.runs[0]
      ).id;
    }
    if (!r.notebooks.some((item) => item.id === this.notebook))
      this.notebook = this.selected?.notebook || r.notebooks[0]?.id || "";
    this.rememberSelection();
    if (
      this.tab === "Notebook" &&
      !this.form &&
      this.notebook &&
      this.editorBook !== this.notebook
    )
      this.openEditor();
    await this.tick();
  },
  async tick() {
    if (!visible || polling || this.busy || !this.run) return;
    polling = true;
    const subscription = owner + "|" + this.run;
    if (watched !== subscription) {
      watched = subscription;
      lastPush = 0;
      socket
        .request(
          "training_watch",
          { chat: owner, run: this.run },
          { timeoutMs: 8000 },
        )
        .catch(() => {
          if (watched === subscription) watched = "";
        });
    }
    if (watched === subscription && Date.now() - lastPush < 7500) {
      polling = false;
      return;
    }
    const seq = generation,
      id = this.run;
    try {
      const v = await api("observe", { run: id });
      if (seq === generation && id === this.run) {
        this.receive(v);
      }
    } catch (e) {
      if (seq === generation)
        this.view = {
          ...this.view,
          state: { status: "disconnected", detail: e.message },
        };
    } finally {
      polling = false;
    }
  },
  async work(label, fn) {
    if (this.busy) return;
    this.busy = label;
    try {
      await fn();
    } catch (e) {
      toastFrontendError(e.message, "Model Training");
    } finally {
      this.busy = "";
    }
  },
  openTab(t) {
    if (t !== "Decision") this.clearReview();
    this.tab = t;
    this.form = "";
    if (t === "Notebook" && this.notebook) this.openEditor();
    if (t === "Datasets")
      this.work("Opening datasets", () => this.listDatasets());
    if (t === "Models") {
      this.searchModels();
      this.refreshLibrary();
    }
    if (t !== "Models") this.cancelSearch();
    if (t === "Runs") refreshPlots();
  },
  newRun() {
    this.clearReview();
    this.tab = "Runs";
    if (this.notebook) this.form = "run";
    else this.connectForm();
    this.intent = "run";
    this.examples = [];
  },
  async selectRun(id) {
    this.jobSchemas = [];
    this.jobQuestions = "";
    this.decisionPurpose = "";
    this.jobConfidence = 0;
    this.jobKind = "custom";
    this.follow = true;
    this.stepWindow = 0;
    this.run = id;
    this.notebook = this.selected?.notebook || this.notebook;
    this.rememberSelection();
    this.view = initialView();
    this.form = "";
    this.savedPath = "";
    await this.tick();
  },
  connectForm(replace = false) {
    this.replaceBook = replace ? this.notebook : "";
    this.allowAgents = replace ? Boolean(this.book?.agent) : true;
    this.url = "";
    this.token = "";
    this.remote = "";
    this.pairSession = "";
    this.choices = [];
    this.mode = replace ? "remote" : "local";
    this.form = "connect";
  },
  pastePair(event) {
    event.preventDefault();
    try {
      const info = readPairPrompt(event.clipboardData.getData("text/plain"));
      this.url = info.url;
      this.token = info.token;
      this.remote = info.notebook;
      this.pairSession = info.session;
      this.choices = [];
      this.connect();
    } catch (e) {
      toastFrontendError(e.message, "Model Training");
    }
  },
  connect() {
    this.work("Connecting notebook", async () => {
      const p =
        this.mode === "local"
          ? this.localChoice === "create"
            ? { create: this.newName }
            : { remote: this.remote }
          : { url: this.url, token: this.token, remote: this.remote };
      const result = await api("connect", {
        ...p,
        allow_agents: this.allowAgents,
        replace: this.replaceBook,
        session: this.pairSession,
      });
      if (result.choices) {
        this.choices = result.choices;
        if (!result.choices.length)
          throw Error("Open a running notebook in that server first.");
        this.remote = result.choices[0].id;
        return;
      }
      this.notebook = result.notebook;
      this.replaceBook = "";
      this.token = "";
      this.choices = [];
      this.remote = "";
      await this.refresh();
      const next = this.intent;
      this.intent = "";
      if (next === "run") {
        this.form = "run";
        this.tab = "Runs";
      } else {
        this.openTab(next === "models" ? "Models" : "Notebook");
        if (next === "models" && this.pendingDownload) {
          const repo = this.pendingDownload;
          this.pendingDownload = null;
          await api("model_download", { notebook: this.notebook, repo });
          await this.refreshLibrary();
        }
      }
    });
  },
  async openEditor(force = false) {
    const id = this.notebook,
      seq = generation;
    this.rememberSelection();
    if (!force && this.editorBook === id && this.editorSrc) return;
    this.editorReady = false;
    this.editorSrc = "";
    this.editorError = "";
    this.editorBook = id;
    try {
      const result = await api("editor", { notebook: id });
      if (id === this.notebook && generation === seq)
        this.editorSrc = result.src;
    } catch (e) {
      if (id === this.notebook && generation === seq)
        this.editorError = e.message;
    }
  },
  browse(field, dir = "") {
    return this.work("Opening runtime files", async () => {
      this.pickFor = field;
      this.picker = await api("browse", {
        notebook: this.notebook,
        directory: dir,
      });
    });
  },
  choosePath(path) {
    this.spec[this.pickFor] = path;
    if (this.pickFor === "model") this.modelLabel = "";
    this.picker = null;
    this.examples = [];
  },
  registerRun() {
    this.work("Tracking notebook training", async () => {
      const r = await api("register", {
        notebook: this.notebook,
        model: this.customName,
        steps: this.customSteps,
      });
      this.run = r.run;
      await api("cell", { notebook: this.notebook, code: r.code });
      await this.refresh();
    });
  },
  customName: "",
  customSteps: 100,
  grant(on) {
    this.work("Updating access", async () => {
      await api("grant", { notebook: this.notebook, enable: on });
      await this.refresh();
    });
  },
  provider() {
    this.work("Opening molab", async () => {
      const { openLatest } = await import("/js/surfaces.js");
      const { store: b } = await import(
        "/plugins/_browser/webui/browser-store.js"
      );
      const url = "https://molab.marimo.io/notebooks",
        source = "model-training";
      await openLatest("browser", { url, source });
      for (let attempt = 0; attempt < 40; attempt++) {
        if (await b.openUrlIntent(url, { source })) return;
        await new Promise((resolve) => setTimeout(resolve, 75));
      }
      throw Error("Enable the Agent Zero Browser plugin to open molab here.");
    });
  },
  upload() {
    this.work("Uploading dataset", async () => {
      const f = this.uploadFile;
      if (!f) return;
      let off = 0;
      const upload = crypto.randomUUID();
      while (off < f.size) {
        const bytes = new Uint8Array(
          await f.slice(off, off + 131072).arrayBuffer(),
        );
        let bin = "";
        for (const b of bytes) bin += String.fromCharCode(b);
        const r = await api("upload", {
          notebook: this.notebook,
          name: f.name,
          upload,
          offset: off,
          chunk: btoa(bin),
          last: off + bytes.length === f.size,
        });
        off = r.bytes;
        this.spec.dataset = r.path;
        this.busy = "Uploading " + Math.round((off * 100) / f.size) + "%";
      }
      this.examples = [];
    });
  },
  preview() {
    this.work("Checking dataset", async () => {
      this.examples = (
        await api("preview", { notebook: this.notebook, ...this.spec })
      ).examples;
      this.probe = await api("probe", { notebook: this.notebook });
    });
  },
  start() {
    this.work("Starting training", async () => {
      const r = await api("start", {
        notebook: this.notebook,
        run: (this.launchId ||= crypto.randomUUID().replaceAll("-", "")),
        spec: this.spec,
      });
      this.run = r.run;
      this.form = "";
      this.launchId = "";
      await this.refresh();
    });
  },
  async revealArtifact() {
    const { store: files } = await import(
      "/components/modals/file-browser/file-browser-store.js"
    );
    await files.open(this.savedPath);
  },
  action(a, p = {}) {
    this.work(a === "collect" ? "Saving verified artifact" : a, async () => {
      const run = this.run;
      const chat = owner;
      const r = await api(a, { run, ...p }, chat);
      if (r.path) {
        this.savedPath = r.path;
        toastFrontendSuccess("Verified artifact saved", "Model Training");
      }
      if (a === "wasm") {
        const response = await fetchApi(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            action: "download_report",
            chat,
            run,
            offline: p.offline === true,
          }),
        });
        if (
          !response.ok ||
          response.headers.get("Content-Type")?.includes("json")
        )
          throw Error("Report download failed.");
        const url = URL.createObjectURL(await response.blob());
        const link = document.createElement("a");
        link.href = url;
        link.download = "training-report.zip";
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 10000);
      }
    });
  },
  endpoint(use = false) {
    this.work("Connecting to inference endpoint", async () => {
      const id = owner;
      const args = { base: this.base, key: this.apiKey, model: this.model };
      if (!use) {
        const r = await api("endpoint_test", args);
        this.available = r.models;
        this.model = r.models[0] || "";
        return;
      }
      const cfg = await api("chat_activate", args, id);
      this.apiKey = "";
      document.dispatchEvent(new Event("model-setup-changed"));
      toastFrontendSuccess(
        "Selected " + cfg.name + " for this chat",
        "Model Training",
      );
    });
  },
  redraw: refreshPlots,
});
window.addEventListener("resize", refreshPlots);

socket.on("training_samples", ({ data }) => {
  if (!visible || data.chat !== owner || data.run !== store.run) return;
  lastPush = Date.now();
  store.receive(data.view);
});
socket.onDisconnect(() => {
  watched = "";
  lastPush = 0;
});
socket.on("training_closed", () => {
  watched = "";
  lastPush = 0;
});

window.addEventListener("message", (event) => {
  if (event.origin !== "null" || event.data !== "marimo-training-editor-ready")
    return;
  const frame = [...document.querySelectorAll(".mt-native-editor")].find(
    (f) => f.contentWindow === event.source,
  );
  if (frame && frame.getAttribute("src") === store.editorSrc)
    store.editorReady = true;
});
