export function datasetBuilder(api, downloadFile) {
  return {
    drafts: [],
    datasetMode: "list",
    datasetId: "",
    datasetName: "",
    datasetFormat: "instruction",
    datasetScope: "current",
    datasetFilter: "",
    datasetSources: [],
    sourceIds: [],
    datasetView: null,
    sourcePending: false,
    sourceSeq: 0,
    editExample: null,
    editPayload: null,
    datasetNotice: "",
    labelType: "noul",
    labelPrompt: "",
    labelOptions: "",
    datasetPolling: false,
    filteredSources() {
      const q = this.datasetFilter.trim().toLowerCase();
      return this.datasetSources.filter((x) =>
        (x.name + " " + x.project + " " + x.kind).toLowerCase().includes(q),
      );
    },
    selectSources(on) {
      const ids = new Set(this.sourceIds);
      for (const s of this.filteredSources()) {
        if (on) ids.add(s.id);
        else ids.delete(s.id);
      }
      this.sourceIds = [...ids];
    },
    toggleSource(id) {
      this.sourceIds = this.sourceIds.includes(id)
        ? this.sourceIds.filter((x) => x !== id)
        : [...this.sourceIds, id];
    },
    async listDatasets() {
      this.drafts = await api("dataset_list");
      if (this.datasetId)
        await this.viewDataset(this.datasetId, this.datasetView?.page || 0);
    },
    async newDataset() {
      this.datasetMode = "create";
      this.datasetId = "";
      this.datasetName = "";
      this.datasetView = null;
      this.editExample = null;
      this.datasetScope = "current";
      this.datasetFormat = "instruction";
      this.datasetFilter = "";
      this.labelPrompt = "";
      this.labelOptions = "";
      this.datasetNotice = "";
      await this.sourceInventory();
    },
    async sourceInventory() {
      const seq = ++this.sourceSeq;
      this.sourceIds = [];
      this.datasetSources = [];
      this.sourcePending = true;
      this.datasetNotice = "";
      try {
        const r = await api("dataset_sources", { scope: this.datasetScope });
        if (seq === this.sourceSeq) this.datasetSources = r;
      } catch (e) {
        if (seq === this.sourceSeq) this.datasetNotice = e.message;
      } finally {
        if (seq === this.sourceSeq) this.sourcePending = false;
      }
    },
    buildDataset() {
      this.work("Creating dataset", async () => {
        const q = {
          type: this.labelType,
          instructions: this.labelPrompt.trim(),
        };
        const options = this.labelOptions
          .split("\n")
          .map((l) => l.trim())
          .filter(Boolean);
        if (this.labelType === "choice")
          q.criteria = Object.fromEntries(options.map((o) => [o, o]));
        if (this.labelType === "score") q.criteria = options;
        const v = await api("dataset_build", {
          name: this.datasetName,
          scope: this.datasetScope,
          sources: this.sourceIds,
          format: this.datasetFormat,
          questions: this.datasetFormat === "decision" ? { decision: q } : {},
        });
        this.datasetId = v.id;
        this.datasetView = v;
        this.datasetMode = "review";
        this.drafts = await api("dataset_list");
      });
    },
    async viewDataset(id, page = 0) {
      this.datasetId = id;
      const v = await api("dataset_view", { draft: id, page });
      if (this.datasetId === id) {
        this.datasetView = v;
        this.datasetMode = "review";
      }
    },
    async pollDataset() {
      if (this.datasetPolling || this.datasetView?.status !== "building")
        return;
      this.datasetPolling = true;
      try {
        await this.viewDataset(this.datasetId);
      } catch (e) {
        this.datasetNotice = e.message;
      } finally {
        this.datasetPolling = false;
      }
    },
    rowTitle(row) {
      const p = row.payload;
      const value =
        p.text ||
        p.state ||
        p.messages?.[0]?.content ||
        p.messages?.[1]?.content ||
        "";
      return (typeof value === "string" ? value : JSON.stringify(value)).slice(
        0,
        175,
      );
    },
    editDatasetRow(row) {
      this.editExample = row;
      this.editPayload = JSON.parse(JSON.stringify(row.payload));
      this.editIncluded = !!row.included;
      const state = this.editPayload.state;
      this.editStateText =
        typeof state === "string" ? state : JSON.stringify(state, null, 2);
    },
    editStateText: "",
    editIncluded: false,
    changeGold(key, value) {
      const q = this.editPayload.questions[key];
      if (value === "") {
        delete this.editPayload.gold[key];
        return;
      }
      this.editPayload.gold[key] =
        q.type === "noul"
          ? value === "true"
          : q.type === "score"
            ? Number(value)
            : value;
      this.editIncluded = true;
    },
    editGoldOptions(q) {
      if (q.type === "noul")
        return [
          ["true", "Yes"],
          ["false", "No"],
        ];
      if (q.type === "score") return q.criteria.map((v, i) => [String(i), v]);
      return Object.entries(q.criteria);
    },
    async updateExample(row, payload, included) {
      await this.work("Saving example", async () => {
        if (this.datasetView.format === "decision") {
          const value = this.editStateText.trim();
          if (included && !value)
            throw new Error("Enter the input for this decision.");
          try {
            payload.state = /^[{\[]/.test(value) ? JSON.parse(value) : value;
          } catch {
            throw new Error("Check the JSON in the decision state.");
          }
        }
        this.datasetView = await api("dataset_edit", {
          draft: this.datasetId,
          id: row.id,
          version: row.version,
          payload,
          included,
          page: this.datasetView.page,
        });
        this.editExample = null;
        this.editPayload = null;
      });
    },
    saveDataset() {
      this.work("Saving JSONL", async () => {
        this.datasetView = await api("dataset_save", {
          draft: this.datasetId,
          page: this.datasetView.page,
        });
      });
    },
    downloadDataset(item, provenance = false) {
      this.work("Downloading dataset", () =>
        downloadFile(
          provenance ? "download_provenance" : "download_dataset",
          { export: item.id },
          provenance ? "sources.jsonl" : item.filename,
        ),
      );
    },
    sendDataset(item) {
      this.work("Copying dataset to notebook", async () => {
        const id = this.notebook;
        const r = await api("dataset_send", { notebook: id, export: item.id });
        if (id !== this.notebook) return;
        this.spec.dataset = r.path;
        this.spec.recipe =
          this.datasetView.format === "text"
            ? this.spec.recipe === "scratch"
              ? "scratch"
              : "pretraining"
            : this.datasetView.format;
        this.examples = [];
        this.launchId = "";
        this.newRun();
      });
    },
  };
}
