const asset = "/plugins/marimo_training/webui/assets/";
export const sources = [
  { id: "unsloth", name: "Unsloth", logo: asset + "unsloth-avatar.webp" },
  { id: "huggingface", name: "Hugging Face", logo: asset + "huggingface.svg" },
  { id: "ollama", name: "Ollama", logo: asset + "ollama.svg" },
  { id: "lm_studio", name: "LM Studio", logo: asset + "lmstudio.svg" },
];
const isHub = (source) => source === "unsloth" || source === "huggingface";
export function library(api) {
  let searchTimer;
  return {
    pendingDownload: null,
    sources,
    catalogSource: "unsloth",
    catalogQuery: "",
    catalogRows: [],
    catalogError: "",
    catalogLoading: false,
    catalogRequest: 0,
    localBases: { ollama: "", lm_studio: "" },
    localBase: "",
    connectedBase: "",
    localTotal: 0,
    workspaceChat: "",
    cachedModels: [],
    runtimeModels: [],
    modelLabel: "",
    libraryError: "",
    cancelSearch() {
      clearTimeout(searchTimer);
      this.catalogRequest++;
      this.catalogLoading = false;
    },
    queueSearch(value) {
      this.cancelSearch();
      this.catalogQuery = value;
      this.catalogRows = [];
      this.catalogLoading = true;
      this.catalogError = "";
      searchTimer = setTimeout(() => this.searchModels(), 350);
    },
    async searchModels(source = this.catalogSource) {
      this.cancelSearch();
      const seq = this.catalogRequest;
      if (source !== this.catalogSource) {
        if (!(isHub(source) && isHub(this.catalogSource)))
          this.catalogQuery = "";
        this.connectedBase = "";
        this.localBase = this.localBases[source] || "";
      }
      this.catalogSource = source;
      this.catalogLoading = true;
      this.catalogError = "";
      this.catalogRows = [];
      try {
        const r = await api("model_search", {
          source,
          query: this.catalogQuery,
          base: this.localBases[source] || "",
        });
        if (seq !== this.catalogRequest) return;
        this.catalogRows = r.models;
        this.connectedBase = r.base || "";
        this.localTotal = r.total || 0;
      } catch (e) {
        if (seq === this.catalogRequest) {
          this.catalogError = e.message;
          this.connectedBase = "";
        }
      } finally {
        if (seq === this.catalogRequest) this.catalogLoading = false;
      }
    },
    setLocalBase(value) {
      this.localBase = value.trim();
      this.localBases = {
        ...this.localBases,
        [this.catalogSource]: value.trim(),
      };
      this.searchModels();
    },
    findWeights(row) {
      this.catalogSource = "huggingface";
      const hint = row.hint
        .replace(/:latest$/, "")
        .replace(/:(\d+(\.\d+)?[bBmM]).*$/, "-$1")
        .replace(/-(GGUF|MLX).*$/i, "");
      this.catalogQuery = hint;
      this.searchModels();
    },
    async refreshLibrary() {
      const id = this.notebook;
      if (!id) {
        this.cachedModels = [];
        this.runtimeModels = [];
        return;
      }
      try {
        const r = await api("model_library", { notebook: id });
        if (id === this.notebook) {
          this.cachedModels = r.models;
          this.runtimeModels = r.available || [];
          this.libraryError = "";
        }
      } catch (e) {
        if (id === this.notebook) this.libraryError = e.message;
      }
    },
    async downloadModel(row) {
      if (!this.notebook) {
        this.pendingDownload = row.id;
        this.intent = "models";
        this.connectForm();
        return;
      }
      const book = this.notebook;
      await this.work("Starting download", async () => {
        await api("model_download", { notebook: book, repo: row.id });
        if (this.notebook === book) await this.refreshLibrary();
      });
    },
    useModel(id, path = "") {
      this.spec.model = path || id;
      this.spec.revision = "";
      this.modelLabel = id;
      this.examples = [];
      this.launchId = "";
      this.newRun();
    },
    chooseModels() {
      this.openTab("Models");
    },
    catalogCount(n) {
      return Intl.NumberFormat(undefined, {
        notation: "compact",
        maximumFractionDigits: 1,
      }).format(n);
    },
  };
}
