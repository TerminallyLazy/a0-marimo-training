import { Chart } from "./vendor/chart.js";

export const metrics = {
  learning_rate: "Learning rate",
  tokens_per_second: "Throughput (tokens/s)",
  grad_norm: "Gradient norm",
  gpu_percent: "GPU utilization (%)",
  vram_used: "GPU memory (GiB)",
  eval_accuracy: "Held-out accuracy (%)",
};

const charts = new Map();
const checkpointGuide = {
  id: "checkpointGuide",
  afterDatasetsDraw(chart) {
    const {
      ctx,
      chartArea: area,
      scales: { x },
    } = chart;
    if (!area) return;
    ctx.save();
    for (const step of chart.checkpoints || []) {
      if (step < x.min || step > x.max) continue;
      const left = x.getPixelForValue(step);
      ctx.fillStyle = chart.guideColor;
      ctx.beginPath();
      ctx.moveTo(left - 3, area.top);
      ctx.lineTo(left + 3, area.top);
      ctx.lineTo(left, area.top + 5);
      ctx.fill();
    }
    if (
      chart.inspectedStep != null &&
      chart.inspectedStep >= x.min &&
      chart.inspectedStep <= x.max
    ) {
      const left = x.getPixelForValue(chart.inspectedStep);
      ctx.strokeStyle = chart.guideColor;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(left, area.top);
      ctx.lineTo(left, area.bottom);
      ctx.stroke();
    }
    ctx.restore();
  },
};

export function pruneCharts() {
  for (const [canvas, chart] of charts) {
    if (!canvas.isConnected) {
      chart.destroy();
      charts.delete(canvas);
    }
  }
}

export function plot(canvas, events, metric, options) {
  if (!canvas?.isConnected || !canvas.clientWidth) return;
  const style = getComputedStyle(canvas),
    color = (name) => style.getPropertyValue(name).trim();
  const train = color("--mt-train"),
    evalColor = color("--mt-eval"),
    muted = color("--color-text-muted"),
    grid = color("--color-border");
  const last = Math.max(1, ...events.map((e) => Number(e.step) || 0));
  const first = options.truncated ? Math.min(...events.map((e) => e.step)) : 0;
  const low = options.window
    ? Math.max(first, last - options.window + 1)
    : first;
  const keys =
    metric === "loss"
      ? [
          ["loss", "Training", train],
          ["eval_loss", "Evaluation", evalColor],
        ]
      : [[metric, metrics[metric] || metric, train]];
  const datasets = keys.map(([key, label, ink]) => {
    const data = [];
    for (const [index, event] of events.entries()) {
      if (event.step < low || !Number.isFinite(event[key])) continue;
      const previous = data.at(-1);
      if (
        previous &&
        (event.step < previous.x || event.time - previous.time > 120)
      )
        data.push({ x: event.step, y: null });
      const y =
        key === "vram_used"
          ? event[key] / 1073741824
          : key === "eval_accuracy"
            ? event[key] * 100
            : event[key];
      data.push({ x: event.step, y, time: event.time, index });
    }
    return {
      label,
      data,
      hidden:
        metric === "loss" && !(key === "loss" ? options.train : options.eval),
      borderColor: ink,
      backgroundColor: ink,
      borderDash: key === "eval_loss" ? [5, 3] : [],
      borderWidth: 2,
      pointRadius: data.length < 35 ? 2 : 0,
      pointHoverRadius: 5,
      pointHitRadius: 8,
      spanGaps: false,
    };
  });
  let chart = charts.get(canvas);
  if (!chart) {
    chart = new Chart(canvas, {
      type: "line",
      data: { datasets: [] },
      plugins: [checkpointGuide],
      options: {
        animation: false,
        responsive: true,
        maintainAspectRatio: false,
        parsing: false,
        layout: { padding: { top: 7, right: 6 } },
        interaction: { mode: "nearest", intersect: false, axis: "x" },
        onClick: (_event, hits, instance) => {
          const hit = hits[0];
          if (!hit) return;
          const point =
            instance.data.datasets[hit.datasetIndex].data[hit.index];
          if (point?.index != null) options.inspect(point.index);
        },
        plugins: {
          tooltip: {
            callbacks: {
              title: (items) =>
                items.length ? "Step " + items[0].parsed.x : "",
              label: (item) =>
                item.dataset.label +
                "  " +
                Number(item.parsed.y.toPrecision(5)),
              afterBody: (items) =>
                items.length &&
                items[0].chart.checkpoints.includes(items[0].parsed.x)
                  ? "Checkpoint saved"
                  : "",
            },
          },
        },
        scales: {
          x: { type: "linear", ticks: { maxTicksLimit: 7, precision: 0 } },
          y: { type: "linear", ticks: { maxTicksLimit: 5 } },
        },
      },
    });
    charts.set(canvas, chart);
  }
  chart.inspectedStep = options.inspected;
  chart.checkpoints = events
    .filter((e) => e.kind === "checkpoint")
    .map((e) => e.step);
  chart.guideColor = muted;
  chart.data.datasets = datasets;
  chart.options.scales.x.min = low;
  chart.options.scales.x.max = Math.max(low + 1, last);
  for (const scale of Object.values(chart.options.scales)) {
    scale.ticks.color = muted;
    scale.grid.color = grid;
    scale.border.color = grid;
  }
  chart.update("none");
}
