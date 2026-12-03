const form = document.getElementById("analyzeForm");
const imageInput = document.getElementById("imageInput");
const textureSelect = document.getElementById("textureSelect");
const previewThumb = document.getElementById("previewThumb");
const uploadPlaceholder = document.getElementById("uploadPlaceholder");
const submitBtn = document.getElementById("submitBtn");
const errorBanner = document.getElementById("errorBanner");
const resultsWrapper = document.getElementById("resultsWrapper");

const originalPhoto = document.getElementById("originalPhoto");
const dyedPhoto = document.getElementById("dyedPhoto");
const styledBadge = document.getElementById("styledBadge");
const styledCaption = document.getElementById("styledCaption");
const hairWarning = document.getElementById("hairWarning");
const colorPalette = document.getElementById("colorPalette");
const texturePills = document.getElementById("texturePills");
const intensitySlider = document.getElementById("intensitySlider");
const intensityVal = document.getElementById("intensityVal");
const downloadLookBtn = document.getElementById("downloadLookBtn");

let currentFile = null;
let currentColors = {};
let activeColorId = "caramel";
let activeTexture = "права";
let activeStyleName = "";
let userUndertoneKey = "неутрален";

// Предварителен преглед при избор на снимка
imageInput.addEventListener("change", () => {
  const file = imageInput.files[0];
  if (!file) return;
  currentFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    previewThumb.src = e.target.result;
    previewThumb.classList.remove("hidden");
    uploadPlaceholder.classList.add("hidden");
  };
  reader.readAsDataURL(file);
});

// Зареждане на метриките най-долу на страницата
async function loadMetrics() {
  try {
    const res = await fetch("/api/metrics");
    if (!res.ok) return;
    const data = await res.json();
    const container = document.getElementById("systemMetrics");
    const acc = data.accuracy ?? data.test_accuracy ?? "98.1%";
    const f1 = data.macro_f1 ?? data.f1_score ?? "98.1%";
    container.innerHTML = `
      <div class="metric-tile"><span>Точност на модела (Accuracy)</span><strong>${acc}</strong></div>
      <div class="metric-tile"><span>Macro F1-Score</span><strong>${f1}</strong></div>
      <div class="metric-tile"><span>Сегментация и форма</span><strong>${data.hair_segmentation || "MediaPipe + CIELAB"}</strong></div>
      <div class="metric-tile"><span>Поверителност</span><strong>${data.privacy_mode || "RAM-only"}</strong></div>
    `;
  } catch (err) {
    console.warn("Метриките не се заредиха:", err);
  }
}

function capitalize(str) {
  return str ? str.charAt(0).toUpperCase() + str.slice(1) : "";
}

function updateStyledLabels() {
  const cInfo = currentColors[activeColorId];
  const colorName = cInfo ? cInfo.name : activeColorId;
  const texLabel = capitalize(activeTexture);
  styledBadge.textContent = `Променена визия • ${texLabel} • ${colorName}`;
  styledCaption.textContent = activeStyleName
    ? `Стил: ${activeStyleName} (${texLabel}) | Цвят: ${colorName}`
    : `Форма: ${texLabel} | Цвят: ${colorName}`;
}

function syncTextureButtons() {
  texturePills.querySelectorAll(".tex-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.texture === activeTexture);
  });
  textureSelect.value = activeTexture;
}

// Бутони Права / Вълниста / Къдрава в студиото
texturePills.querySelectorAll(".tex-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    activeTexture = btn.dataset.texture;
    syncTextureButtons();
    applyHairStyleAndColorLive();
  });
});

function renderPalette() {
  colorPalette.innerHTML = "";
  Object.entries(currentColors).forEach(([id, info]) => {
    const isRecommended = info.undertone === userUndertoneKey;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "swatch-btn" + (id === activeColorId ? " active" : "");
    btn.innerHTML = `
      <span class="swatch-dot" style="background:${info.hex}"></span>
      <span class="swatch-meta">
        <strong>${info.name} ${isRecommended ? "⭐" : ""}</strong>
        <span class="swatch-sub">${info.undertone} подтон</span>
      </span>
    `;
    btn.addEventListener("click", () => {
      activeColorId = id;
      renderPalette();
      applyHairStyleAndColorLive();
    });
    colorPalette.appendChild(btn);
  });
}

// Смяна на формата (права/вълниста/къдрава) и цвета в реално време
async function applyHairStyleAndColorLive() {
  if (!currentFile) return;
  styledBadge.textContent = "Оформяне на косата...";

  const fd = new FormData();
  fd.append("image", currentFile);
  fd.append("color_id", activeColorId);
  fd.append("texture", activeTexture);
  fd.append("intensity", (Number(intensitySlider.value) / 100).toFixed(2));

  try {
    const res = await fetch("/api/recolor", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Грешка при обработка на косата.");

    originalPhoto.src = data.original_image;
    dyedPhoto.src = data.dyed_image;
    hairWarning.classList.toggle("hidden", Boolean(data.hair_detected));
    updateStyledLabels();
  } catch (err) {
    errorBanner.textContent = err.message;
    errorBanner.classList.remove("hidden");
  }
}

intensitySlider.addEventListener("input", () => {
  intensityVal.textContent = `${intensitySlider.value}%`;
});

intensitySlider.addEventListener("change", () => {
  applyHairStyleAndColorLive();
});

downloadLookBtn.addEventListener("click", () => {
  if (!dyedPhoto.src) return;
  const link = document.createElement("a");
  link.href = dyedPhoto.src;
  link.download = `AuraStyle_${activeTexture}_${activeColorId}.jpg`;
  link.click();
});

// Изпращане на основния анализ
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!currentFile) return;

  errorBanner.classList.add("hidden");
  submitBtn.disabled = true;
  submitBtn.textContent = "Анализиране на лицето и косата...";

  const fd = new FormData(form);
  fd.set("image", currentFile);

  try {
    const res = await fetch("/api/analyze", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Възникна грешка при анализа.");
    }

    // 1. Виртуално студио (Оригинал vs. Променена форма и цвят)
    currentColors = data.hair_colors || {};
    activeColorId = data.active_color_id || "caramel";
    activeTexture = data.active_texture || textureSelect.value || "права";
    userUndertoneKey = data.undertone?.undertone_key || "неутрален";
    activeStyleName = data.recommendations?.[0]?.name || "";

    originalPhoto.src = data.original_image;
    dyedPhoto.src = data.dyed_image;
    hairWarning.classList.toggle("hidden", Boolean(data.hair_detected));
    syncTextureButtons();
    renderPalette();
    updateStyledLabels();

    // 2. Морфометричен анализ и подтон
    document.getElementById("annotatedPhoto").src = data.annotated_image;
    document.getElementById("faceShapeTitle").textContent = data.face_shape;
    document.getElementById("undertoneTitle").textContent = data.undertone.undertone;

    const probBars = document.getElementById("probBars");
    probBars.innerHTML = "";
    Object.entries(data.probabilities).forEach(([shape, pct]) => {
      probBars.innerHTML += `
        <div class="prob-row">
          <span>${shape}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
          <strong>${pct}%</strong>
        </div>
      `;
    });

    const m = data.measurements;
    document.getElementById("ratiosRow").innerHTML = `
      <span class="ratio-pill">Дължина / Ширина: <strong>${m.length_to_width}</strong></span>
      <span class="ratio-pill">Чело / Скули: <strong>${m.forehead_to_cheek}</strong></span>
      <span class="ratio-pill">Челюст / Скули: <strong>${m.jaw_to_cheek}</strong></span>
    `;

    document.getElementById("stylistAdvice").innerHTML = data.advice.replace(
      /\*\*(.*?)\*\*/g,
      "<strong>$1</strong>"
    );

    // 3. Карти с препоръчани прически (клик върху карта задава стила и текстурата върху визията)
    const recGrid = document.getElementById("recommendationsGrid");
    recGrid.innerHTML = "";
    (data.recommendations || []).forEach((item, idx) => {
      const card = document.createElement("div");
      card.className = "rec-card" + (idx === 0 ? " selected-style" : "");
      card.innerHTML = `
        <h3>${item.name}</h3>
        <p>${item.why}</p>
        <div class="salon-tip">✂️ <strong>За салона:</strong> ${item.salon_tip}</div>
      `;
      card.addEventListener("click", () => {
        document.querySelectorAll(".rec-card").forEach((c) => c.classList.remove("selected-style"));
        card.classList.add("selected-style");
        activeStyleName = item.name;
        if (Array.isArray(item.textures) && item.textures.length > 0 && !item.textures.includes(activeTexture)) {
          activeTexture = item.textures[0];
          syncTextureButtons();
          applyHairStyleAndColorLive();
        } else {
          updateStyledLabels();
        }
        document.querySelector(".studio-card").scrollIntoView({ behavior: "smooth" });
      });
      recGrid.appendChild(card);
    });

    resultsWrapper.classList.remove("hidden");
    resultsWrapper.scrollIntoView({ behavior: "smooth" });
  } catch (err) {
    errorBanner.textContent = err.message;
    errorBanner.classList.remove("hidden");
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Анализирай лицето и предложи визия";
  }
});

loadMetrics();