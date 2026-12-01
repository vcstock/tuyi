"use strict";

const field = (id) => document.getElementById(id);
let options;
let image;
let sourceUrl;
let resultUrl;
let pending;
let webJob;
let activeProvider;
const sessionKeys = new Map();
const storageName = (provider) => "tuyi:key:v1:" + provider;

function setOptions(id, values) {
  field(id).replaceChildren(...values.map((name) => new Option(name, name)));
}

function saveKeyPreference(announce = true) {
  if (!activeProvider || !Object.hasOwn(options.providers, activeProvider)) return;
  const value = field("key").value.trim();
  const remember = field("remember-key").checked;
  sessionKeys.set(activeProvider, {value, remember});
  try {
    if (remember && value) localStorage.setItem(storageName(activeProvider), value);
    else localStorage.removeItem(storageName(activeProvider));
    if (announce) {
      field("key-status").textContent = remember && value ? "已保存到当前浏览器，仅用于此翻译服务。"
        : remember ? "输入 API Key 后将保存在当前浏览器。" : "仅在当前页面使用，刷新后清除。";
    }
  } catch {
    field("key-status").textContent = "无法更新浏览器本地存储。请检查网站数据权限。";
  }
}

function serviceChanged() {
  const provider = field("provider").value;
  activeProvider = provider;
  const model = options.providers[provider];
  field("key-field").hidden = !model;
  field("model-field").hidden = !model;
  field("key-preferences").hidden = !model;
  field("web-help").hidden = Boolean(model);
  let entry = sessionKeys.get(provider);
  let inaccessible = false;
  if (!entry && model) {
    try {
      const value = localStorage.getItem(storageName(provider)) || "";
      entry = {value, remember: Boolean(value)};
    } catch {
      inaccessible = true;
    }
  }
  field("key").value = entry?.value || "";
  field("remember-key").checked = entry?.remember ?? false;
  field("key-status").textContent = inaccessible ? "无法读取浏览器本地存储。"
    : entry?.remember ? "已启用本地保存。" : "仅在当前页面使用，刷新后清除。";
  field("model").value = "";
  field("model").placeholder = model?.model || "火山方舟模型 ID / 接入点";
}

function message(text) {
  field("status").textContent = text;
}

function clearResult() {
  if (resultUrl) URL.revokeObjectURL(resultUrl);
  resultUrl = undefined;
  field("result-preview").removeAttribute("src");
  field("result-preview").hidden = true;
  field("result-empty").hidden = false;
  field("result-empty").textContent = "翻译完成后在这里预览";
  field("output-info").textContent = "";
  field("download").removeAttribute("href");
  field("download").hidden = true;
}

function resetImage() {
  pending?.abort();
  pending = undefined;
  webJob = undefined;
  image = undefined;
  if (field("reply-dialog").open) field("reply-dialog").close();
  for (const id of ["prompt", "reply", "file"]) field(id).value = "";
  field("reply-error").textContent = "";
  field("reply-note").textContent = "";
  if (sourceUrl) URL.revokeObjectURL(sourceUrl);
  sourceUrl = undefined;
  field("source-preview").removeAttribute("src");
  field("source-preview").hidden = true;
  field("source-empty").textContent = "拖入、粘贴或选择图片";
  field("source-empty").hidden = false;
  field("source-name").textContent = "";
  field("original").hidden = false;
  field("toggle").textContent = "收起原图";
  field("clear-image").disabled = true;
  field("translate").disabled = true;
  field("render").disabled = false;
  field("activity").hidden = true;
  clearResult();
}

function importImage(file) {
  if (!file) return;
  if (file.size > 19 * 1024 * 1024) {
    message("请上传小于 19 MiB 的图片。");
    return;
  }
  resetImage();
  field("clear-image").disabled = false;
  image = file;
  sourceUrl = URL.createObjectURL(file);
  field("source-name").textContent = file.name;
  field("source-preview").src = sourceUrl;
  field("source-preview").hidden = false;
  field("source-empty").hidden = true;
  field("translate").disabled = !options;
  message("图片已载入。选择目标语言后开始翻译。");
}

function makeJob(action, jobImage = image) {
  const data = new FormData();
  data.append("image", jobImage, jobImage.name || "clipboard.png");
  for (const name of ["provider", "language", "instructions", "key", "model", "format", "scale", "quality"]) {
    data.append(name, field(name).value);
  }
  data.set("text_scale", field("text-scale").value);
  data.set("action", action);
  if (action !== "translate") data.delete("key");
  return data;
}

function displayResult(blob, dimensions, data) {
  clearResult();
  resultUrl = URL.createObjectURL(blob);
  const preview = field("result-preview");
  preview.src = resultUrl;
  preview.hidden = false;
  field("result-empty").hidden = true;
  const size = blob.size >= 1048576 ? (blob.size / 1048576).toFixed(2) + " MiB"
    : (blob.size / 1024).toFixed(1) + " KiB";
  field("output-info").textContent = dimensions.replace("x", " × ") + " px · " + size;
  const extensions = {PNG: "png", JPG: "jpg", WebP: "webp", AVIF: "avif", TIFF: "tiff",
    BMP: "bmp", GIF: "gif", SVG: "svg", SVGZ: "svgz"};
  const rawName = data.get("image").name;
  const name = (rawName.replace(/\.[^.]+$/, "").replace(/[<>:"/\\|?*]/g, "_").slice(0, 80) || "image");
  const timestamp = new Date().toISOString().slice(0, 19).replace(/[-:T]/g, "");
  const download = field("download");
  download.href = resultUrl;
  download.download = name + "_" + timestamp + "." + extensions[data.get("format")];
  download.hidden = false;
}

async function submit(data) {
  pending?.abort();
  const controller = new AbortController();
  pending = controller;
  const action = data.get("action");
  field("translate").disabled = true;
  field("render").disabled = true;
  const feedback = field("reply-error");
  feedback.textContent = "";
  if (action === "render") feedback.textContent = "正在生成译图…";
  else message(action === "prepare" ? "正在识别文字…" : "正在识别文字并请求翻译服务…");
  field("activity").hidden = false;
  const job = Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, "0")).join("");
  data.set("job", job);
  const started = Date.now();
  let timer;
  async function showProgress() {
    if (pending !== controller) return;
    try {
      const reply = await fetch("/api/progress/" + job, {signal: controller.signal});
      if (reply.ok) {
        const {message: stage} = await reply.json();
        if (stage && pending === controller) {
          const text = stage + " · " + Math.floor((Date.now()-started)/1000) + " 秒";
          if (action === "render") feedback.textContent = text;
          else message(text);
        }
      }
    } catch { /* The image request reports connection errors. */ }
    if (pending === controller) timer = setTimeout(showProgress, 1100);
  }
  timer = setTimeout(showProgress, 500);
  try {
    const response = await fetch("/api/image", {method: "POST", body: data, signal: controller.signal});
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.error || "请求失败，HTTP " + response.status);
    }
    if (action === "prepare") {
      const body = await response.json();
      if (pending !== controller) return;
      webJob = data;
      field("prompt").value = body.prompt;
      field("reply").value = "";
      field("reply-note").textContent = "在官网发送提示词，然后粘贴对应的 " + body.lines + " 条译文。";
      field("open-provider").href = options.web[data.get("provider")];
      field("reply-dialog").showModal();
      message("已识别文字，等待网页译文。");
    } else {
      const blob = await response.blob();
      if (controller.signal.aborted) return;
      displayResult(blob, response.headers.get("X-Image-Dimensions") || "", data);
      if (action === "render") field("reply-dialog").close();
      message("译图已生成 · " + response.headers.get("X-Translated-Count") + " 条译文 · 可下载。");
    }
  } catch (error) {
    if (pending === controller && error.name !== "AbortError") {
      if (action === "render") feedback.textContent = error.message;
      else message(error.message);
    }
  } finally {
    clearTimeout(timer);
    if (pending === controller) {
      field("activity").hidden = true;
      pending = undefined;
      field("translate").disabled = !image;
      field("render").disabled = false;
    }
  }
}

field("provider").addEventListener("change", serviceChanged);
field("key").addEventListener("input", () => saveKeyPreference());
field("remember-key").addEventListener("change", () => saveKeyPreference());
field("clear-key").addEventListener("click", () => {
  field("key").value = "";
  field("remember-key").checked = false;
  saveKeyPreference(false);
  try {
    if (!localStorage.getItem(storageName(activeProvider))) {
      field("key-status").textContent = "此翻译服务的本地 Key 已清除。";
    }
  } catch {
    field("key-status").textContent = "无法清除本地存储。可在浏览器中清除本站数据。";
  }
});
window.addEventListener("storage", (event) => {
  if (!options || event.storageArea !== localStorage) return;
  for (const provider of Object.keys(options.providers)) {
    if (event.key !== null && event.key !== storageName(provider)) continue;
    if (sessionKeys.get(provider)?.remember) sessionKeys.delete(provider);
    if (provider === activeProvider && field("remember-key").checked) {
      const value = event.newValue || "";
      field("key").value = value;
      field("remember-key").checked = Boolean(value);
      field("key-status").textContent = value ? "本地 Key 已同步。" : "此翻译服务的本地 Key 已清除。";
    }
  }
});
field("clear-image").addEventListener("click", () => {
  resetImage();
  message("已清空原图和译图。可粘贴或选择下一张图片。");
});
field("pick-file").addEventListener("click", () => field("file").click());
field("file").addEventListener("change", (event) => {
  importImage(event.target.files[0]);
  event.target.value = "";
});
document.addEventListener("paste", (event) => {
  if (event.target.matches?.("input, textarea, select") || field("reply-dialog").open) return;
  const file = [...event.clipboardData.files].find((item) => item.type.startsWith("image/"));
  if (file) {
    event.preventDefault();
    importImage(file);
  }
});
const drop = field("previews");
drop.addEventListener("dragover", (event) => {
  event.preventDefault();
  field("drop").classList.add("is-over");
});
drop.addEventListener("dragleave", () => field("drop").classList.remove("is-over"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  field("drop").classList.remove("is-over");
  importImage(event.dataTransfer.files[0]);
});
field("source-preview").addEventListener("error", () => {
  field("source-preview").hidden = true;
  field("source-empty").hidden = false;
  field("source-empty").textContent = "浏览器无法预览此格式，仍可开始翻译。";
});
field("result-preview").addEventListener("error", () => {
  field("result-preview").hidden = true;
  field("result-empty").hidden = false;
  field("result-empty").textContent = "浏览器无法预览此格式，译图可以下载。";
});
field("toggle").addEventListener("click", () => {
  const original = field("original");
  original.hidden = !original.hidden;
  field("toggle").textContent = original.hidden ? "显示原图" : "收起原图";
});
field("format").addEventListener("change", () => {
  field("quality-field").hidden = field("format").value !== "JPG";
});
field("workbench").addEventListener("submit", (event) => {
  event.preventDefault();
  if (!image || !options) return;
  const provider = field("provider").value;
  submit(makeJob(provider in options.web ? "prepare" : "translate"));
});
field("copy-prompt").addEventListener("click", async () => {
  const prompt = field("prompt");
  try {
    await navigator.clipboard.writeText(prompt.value);
    field("reply-error").textContent = "提示词已复制。";
  } catch {
    prompt.select();
    field("reply-error").textContent = "提示词已选中。请按 Ctrl+C 或 ⌘+C 复制。";
  }
});
field("cancel-reply").addEventListener("click", () => field("reply-dialog").close());
field("reply-dialog").addEventListener("close", () => {
  if (field("render").disabled && pending) pending.abort();
});
field("render").addEventListener("click", () => {
  if (!webJob) return;
  const data = makeJob("render", webJob.get("image"));
  data.set("provider", webJob.get("provider"));
  data.set("language", webJob.get("language"));
  data.set("reply", field("reply").value);
  submit(data);
});

fetch("/api/options").then((response) => {
  if (!response.ok) throw new Error();
  return response.json();
}).then((data) => {
  options = data;
  setOptions("provider", [...Object.keys(data.providers), ...Object.keys(data.web)]);
  setOptions("language", data.languages);
  setOptions("format", data.formats);
  serviceChanged();
  field("translate").disabled = !image;
}).catch(() => message("无法读取服务设置。请检查部署后重新加载。"));
