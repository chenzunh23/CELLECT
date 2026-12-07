(() => {
  const dialog = document.getElementById("astroViewerDialog");
  const form = document.getElementById("astroViewerForm");
  const choices = document.getElementById("astroExperiments");
  const status = document.getElementById("astroStatus");
  const progress = document.getElementById("astroProgress");
  const submit = document.getElementById("astroContinue");
  const launch = document.getElementById("astroLaunch");
  const active = form.elements.namedItem("active");
  const stages = {
    planning: "匹配固定小块与输入", waiting: "等待 CUDA 0", checking_cache: "检查缓存",
    loading_model: "加载 checkpoint", preparing_inputs: "读取图像", inference: "批量检测",
    decoding_masks: "生成三张候选 mask", publishing: "发布 Viewer 目录",
  };
  const delay = (ms) => new Promise(resolve => setTimeout(resolve, ms));
  const api = async (path, options) => {
    const response = await fetch(path, { cache: "no-store", ...options });
    const data = await response.json();
    if (!response.ok) throw Error(data.error || String(response.status));
    return data;
  };
  let job = null;
  let labels = {};
  async function poll(id) {
    while (job === id) {
      const state = await api("/api/astro_viewer_status?job=" + encodeURIComponent(id));
      if (state.stage === "ready") {
        const url = new URL(state.url.replace(/^\/+/, ""), location.href);
        if (state.selection) {
          url.searchParams.set("dataset", state.selection.dataset);
          url.searchParams.set("patch", state.selection.patch);
        }
        location.assign(url);
        return;
      }
      if (state.stage === "failed") throw Error(state.error);
      const hasTotal = Number.isInteger(state.total) && state.total > 0;
      if (hasTotal) {
        progress.max = state.total;
        progress.value = state.completed || 0;
      } else {
        progress.removeAttribute("value");
      }
      status.textContent = [
        stages[state.stage] || state.stage,
        labels[state.experiment] || state.experiment,
        hasTotal && state.completed + " / " + state.total + "（缓存 " + state.cached + "）",
        state.batch_size && "batch " + state.batch_size,
      ].filter(Boolean).join(" · ");
      await delay(650);
    }
  }
  document.querySelectorAll("[data-astro-open]").forEach(button => button.addEventListener("click", async () => {
    if (!dialog.open) dialog.showModal();
    if (job) return;
    submit.disabled = true;
    status.textContent = "";
    try {
      const config = await api("/api/astro_viewer");
      labels = config.experiments;
      launch.hidden = !config.launch || config.launch.stage === "failed";
      if (!choices.children.length) {
        for (const [key, name] of Object.entries(labels)) {
          const line = document.createElement("div");
          const label = document.createElement("label");
          const input = Object.assign(document.createElement("input"), {
            type: "checkbox", name: "experiment", value: key, checked: true,
          });
          label.append(input, " " + name);
          line.append(label);
          choices.append(line);
        }
      }
      active.disabled = !config.active;
    } catch (error) {
      status.textContent = error.message;
    } finally {
      submit.disabled = false;
    }
  }));
  document.getElementById("astroClose").addEventListener("click", () => dialog.close());
  launch.addEventListener("click", async () => {
    if (job) return;
    job = "launch";
    submit.disabled = true;
    progress.hidden = false;
    try {
      await poll(job);
    } catch (error) {
      status.textContent = error.message;
    } finally {
      job = null;
      progress.hidden = true;
      submit.disabled = false;
    }
  });
  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (job) return;
    const data = new FormData(form);
    submit.disabled = true;
    progress.hidden = false;
    progress.removeAttribute("value");
    try {
      const state = await api("/api/astro_viewer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ experiments: data.getAll("experiment"), mock: data.has("mock"), active: data.has("active") }),
      });
      job = state.job;
      await poll(job);
    } catch (error) {
      status.textContent = error.message;
      submit.textContent = "重试";
    } finally {
      job = null;
      progress.hidden = true;
      submit.disabled = false;
    }
  });
  const entry = document.getElementById("astroMenuEntry");
  const header = document.getElementById("browserHeader");
  const updateEntry = () => { entry.hidden = !header.classList.contains("hidden"); };
  new MutationObserver(updateEntry).observe(header, { attributes: true, attributeFilter: ["class"] });
  updateEntry();
})();
