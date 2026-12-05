import { store } from "/plugins/marimo_training/webui/store.js";
export default function register(canvas) {
  canvas.registerSurface({
    id: "model-training",
    title: "Model Training",
    icon: "monitoring",
    order: 30,
    image: "/plugins/marimo_training/webui/assets/marimo.svg",
    modalPath: "/plugins/marimo_training/webui/main.html",
    open() {
      store.show();
    },
    close() {
      store.hide();
    },
  });
}
