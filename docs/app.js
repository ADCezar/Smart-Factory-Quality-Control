/**
 * Smart Factory Quality Control — Exact Client-Side Spline-GAM Simulator
 * Evaluates the exported 36-parameter scikit-learn pipeline to < 1e-12 precision.
 */
(function initSimulator() {
  "use strict";

  const THEME_STORAGE_KEY = "sfqc_theme_v1";

  let modelSpec = null;
  let activePresetId = "nominal_pass";
  let state = {
    values: {},
    missing: {}
  };

  function bsplineBasis(x, knots, degree = 3, dropLast = true) {
    const nT = knots.length;
    const nBasis = nT - degree - 1;
    const rightBound = knots[nT - degree - 1];
    const xClamped = Math.min(Math.max(Number(x), knots[degree]), rightBound);

    let b = new Array(nBasis).fill(0);
    for (let i = 0; i < nBasis; i++) {
      if (
        (knots[i] <= xClamped && xClamped < knots[i + 1]) ||
        (xClamped === rightBound && knots[i] <= xClamped && xClamped <= knots[i + 1] && i === nBasis - 1)
      ) {
        b[i] = 1;
      }
    }

    for (let d = 1; d <= degree; d++) {
      const nb = new Array(nBasis).fill(0);
      for (let i = 0; i < nBasis; i++) {
        if (i + d < nT) {
          const d1 = knots[i + d] - knots[i];
          if (d1 > 0) nb[i] += ((xClamped - knots[i]) / d1) * b[i];
        }
        if (i + 1 < nBasis && i + d + 1 < nT) {
          const d2 = knots[i + d + 1] - knots[i + 1];
          if (d2 > 0) nb[i] += ((knots[i + d + 1] - xClamped) / d2) * b[i + 1];
        }
      }
      b = nb;
    }

    return dropLast ? b.slice(0, -1) : b;
  }

  function dot(weights, vec) {
    let s = 0;
    for (let i = 0; i < weights.length; i++) {
      s += weights[i] * vec[i];
    }
    return s;
  }

  function sigmoid(logit) {
    if (logit >= 0) return 1 / (1 + Math.exp(-logit));
    const e = Math.exp(logit);
    return e / (1 + e);
  }

  function evalTpTerm(tpSpec, tempRaw, pressRaw) {
    const tVal = tempRaw === null || !Number.isFinite(tempRaw) ? tpSpec.medians[0] : tempRaw;
    const pVal = pressRaw === null || !Number.isFinite(pressRaw) ? tpSpec.medians[1] : pressRaw;
    const zT = (tVal - tpSpec.means[0]) / tpSpec.scales[0];
    const zP = (pVal - tpSpec.means[1]) / tpSpec.scales[1];
    const w = tpSpec.weights;
    return w[0] * zT + w[1] * zP + w[2] * zT * zT + w[3] * zT * zP + w[4] * zP * zP;
  }

  function scoreFromSpec(spec, sample) {
    const vSpec = spec.vibration;
    const vRaw = sample.vibratii_mm_s;
    const vVal = vRaw !== null && Number.isFinite(vRaw) && vRaw > 0 ? vRaw : vSpec.median;
    const zVib = (Math.log(vVal) - vSpec.log_mean) / vSpec.log_scale;
    const rawVib = dot(vSpec.weights, bsplineBasis(zVib, vSpec.knots, vSpec.degree, true));

    const rawTp = evalTpTerm(spec.tp_interaction, sample.temperatura_c, sample.presiune_kpa);

    const rawTerms = {
      vibratii_mm_s: rawVib,
      tp_interaction: rawTp
    };

    for (const numSpec of spec.numeric_splines) {
      const col = numSpec.feature;
      const xRaw = sample[col];
      const xVal = xRaw !== null && Number.isFinite(xRaw) ? xRaw : numSpec.median;
      const zVal = (xVal - numSpec.mean) / numSpec.scale;
      rawTerms[col] = dot(numSpec.weights, bsplineBasis(zVal, numSpec.knots, numSpec.degree, true));
    }

    const mSpec = spec.material;
    const matStr = typeof sample.material === "string" && sample.material.trim()
      ? sample.material.trim()
      : mSpec.mode;
    let rawMat = 0;
    for (let i = 0; i < mSpec.categories.length; i++) {
      if (matStr === mSpec.categories[i]) {
        rawMat = mSpec.weights[i];
        break;
      }
    }
    rawTerms.material = rawMat;

    const contributions = {};
    let deltaSum = 0;
    for (const key of Object.keys(rawTerms)) {
      const delta = rawTerms[key] - spec.term_means[key];
      contributions[key] = delta;
      deltaSum += delta;
    }

    const logit = spec.base_logit + deltaSum;
    const probability = sigmoid(logit);
    return {
      probability,
      prediction: probability >= 0.5 ? 1 : 0,
      logit,
      base_logit: spec.base_logit,
      contributions
    };
  }

  function currentSamplePayload() {
    const out = { material: state.values.material };
    for (const sl of modelSpec.sliders) {
      out[sl.key] = state.missing[sl.key] ? null : Number(state.values[sl.key]);
    }
    return out;
  }

  function applyTheme(theme) {
    document.documentElement.classList.add("no-theme-transition");
    document.documentElement.setAttribute("data-theme", theme);
    const iconSvg = document.getElementById("icon-theme");
    if (iconSvg) {
      iconSvg.innerHTML = theme === "light"
        ? '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>'
        : '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>';
    }
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {}
    if (modelSpec) drawTpSurface(scoreFromSpec(modelSpec, currentSamplePayload()));
    void document.documentElement.offsetHeight;
    document.documentElement.classList.remove("no-theme-transition");
  }

  function buildSliders() {
    const listEl = document.getElementById("slider-list");
    listEl.innerHTML = "";

    for (const sl of modelSpec.sliders) {
      const card = document.createElement("div");
      card.className = "slider-item";
      card.dataset.key = sl.key;

      const top = document.createElement("div");
      top.className = "slider-top";

      const title = document.createElement("label");
      title.className = "sensor-name";
      title.htmlFor = `range-${sl.key}`;
      title.textContent = `${sl.label} (${sl.unit})`;

      const meta = document.createElement("div");
      meta.className = "slider-meta";

      const valEl = document.createElement("span");
      valEl.className = "sensor-val mono";
      valEl.id = `val-${sl.key}`;

      const missLbl = document.createElement("label");
      missLbl.className = "missing-toggle";
      const missCb = document.createElement("input");
      missCb.type = "checkbox";
      missCb.id = `miss-${sl.key}`;
      missCb.setAttribute("aria-label", `Simulate missing ${sl.label}`);
      missCb.addEventListener("change", () => {
        state.missing[sl.key] = missCb.checked;
        activePresetId = "";
        syncControlsUI();
        renderPrediction();
      });
      const missSpan = document.createElement("span");
      missSpan.textContent = "Missing";
      missLbl.append(missCb, missSpan);

      meta.append(valEl, missLbl);
      top.append(title, meta);

      const range = document.createElement("input");
      range.type = "range";
      range.className = "sensor-range";
      range.id = `range-${sl.key}`;
      range.min = String(sl.min);
      range.max = String(sl.max);
      range.step = String(sl.step);
      range.addEventListener("input", () => {
        state.values[sl.key] = Number(range.value);
        state.missing[sl.key] = false;
        activePresetId = "";
        syncControlsUI();
        renderPrediction();
      });

      const bounds = document.createElement("div");
      bounds.className = "slider-bounds mono";
      bounds.innerHTML = `<span>${sl.min.toFixed(sl.decimals)}</span><span>median ${sl.median.toFixed(sl.decimals)}</span><span>${sl.max.toFixed(sl.decimals)}</span>`;

      card.append(top, range, bounds);
      listEl.appendChild(card);
    }
  }

  function buildPresets() {
    const row = document.getElementById("preset-row");
    row.innerHTML = "";
    for (const preset of modelSpec.presets) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn";
      btn.dataset.presetId = preset.id;
      btn.setAttribute("aria-pressed", "false");
      btn.textContent = preset.label;
      btn.addEventListener("click", () => loadPreset(preset.id));
      row.appendChild(btn);
    }
  }

  function loadPreset(presetId) {
    const preset = modelSpec.presets.find((p) => p.id === presetId) || modelSpec.presets[0];
    activePresetId = preset.id;
    state.values = { ...preset.values };
    state.missing = {};
    syncControlsUI();
    renderPrediction();
  }

  function syncControlsUI() {
    for (const sl of modelSpec.sliders) {
      const isMiss = Boolean(state.missing[sl.key]);
      const val = Number(state.values[sl.key]);
      const card = document.querySelector(`.slider-item[data-key="${sl.key}"]`);
      const range = document.getElementById(`range-${sl.key}`);
      const valEl = document.getElementById(`val-${sl.key}`);
      const missCb = document.getElementById(`miss-${sl.key}`);

      if (card) card.classList.toggle("is-missing", isMiss);
      if (range) {
        range.disabled = isMiss;
        range.value = String(val);
        range.setAttribute(
          "aria-valuetext",
          isMiss ? `imputed ${sl.median.toFixed(sl.decimals)} ${sl.unit}` : `${val.toFixed(sl.decimals)} ${sl.unit}`
        );
      }
      if (missCb) missCb.checked = isMiss;
      if (valEl) {
        valEl.textContent = isMiss
          ? `imputed (${sl.median.toFixed(sl.decimals)})`
          : `${val.toFixed(sl.decimals)} ${sl.unit}`;
      }
    }

    const matVal = state.values.material || "";
    document.getElementById("material-val-readout").textContent =
      matVal ? matVal : `imputed (${modelSpec.material.mode})`;
    document.querySelectorAll("#material-seg .seg-btn").forEach((b) => {
      const isActive = b.dataset.mat === matVal;
      b.classList.toggle("active", isActive);
      b.setAttribute("aria-pressed", String(isActive));
    });

    document.querySelectorAll(".preset-btn").forEach((b) => {
      const isActive = b.dataset.presetId === activePresetId;
      b.classList.toggle("active", isActive);
      b.setAttribute("aria-pressed", String(isActive));
    });
    const activePreset = modelSpec.presets.find((p) => p.id === activePresetId);
    document.getElementById("preset-desc").textContent = activePreset
      ? activePreset.description
      : "Custom operating point — live spline & quadratic interaction evaluation.";
  }

  function renderAttributions(result) {
    const listEl = document.getElementById("attr-list");
    listEl.innerHTML = "";

    const entries = Object.entries(result.contributions).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
    const maxMag = Math.max(1.5, ...entries.map(([, v]) => Math.abs(v)));

    for (const [key, val] of entries) {
      const row = document.createElement("div");
      row.className = "attr-row";

      const lbl = document.createElement("span");
      lbl.className = "attr-label";
      lbl.textContent = modelSpec.term_labels[key] || key;

      const track = document.createElement("div");
      track.className = "attr-track";
      const zero = document.createElement("div");
      zero.className = "attr-zero";
      const bar = document.createElement("div");
      const pctWidth = Math.min(50, (Math.abs(val) / maxMag) * 50);
      if (val >= 0) {
        bar.className = "attr-bar pos";
        bar.style.left = "50%";
        bar.style.width = `${pctWidth}%`;
      } else {
        bar.className = "attr-bar neg";
        bar.style.left = `${50 - pctWidth}%`;
        bar.style.width = `${pctWidth}%`;
      }
      track.append(zero, bar);

      const num = document.createElement("span");
      num.className = `attr-val mono ${val >= 0 ? "pos" : "neg"}`;
      num.textContent = `${val >= 0 ? "+" : ""}${val.toFixed(2)}`;

      row.append(lbl, track, num);
      listEl.appendChild(row);
    }
  }

  function probToColor(p, isDark) {
    // Smooth calm palette: emerald (Pass) -> neutral slate (0.50) -> coral (Defect)
    const mid = isDark ? [38, 40, 46] : [234, 236, 240];
    const pass = isDark ? [16, 155, 108] : [16, 185, 129];
    const fail = isDark ? [215, 68, 68] : [239, 68, 68];

    if (p <= 0.5) {
      const t = 1 - p / 0.5;
      const r = Math.round(mid[0] + (pass[0] - mid[0]) * t);
      const g = Math.round(mid[1] + (pass[1] - mid[1]) * t);
      const b = Math.round(mid[2] + (pass[2] - mid[2]) * t);
      return `rgb(${r},${g},${b})`;
    }
    const t = (p - 0.5) / 0.5;
    const r = Math.round(mid[0] + (fail[0] - mid[0]) * t);
    const g = Math.round(mid[1] + (fail[1] - mid[1]) * t);
    const b = Math.round(mid[2] + (fail[2] - mid[2]) * t);
    return `rgb(${r},${g},${b})`;
  }

  function getTpBounds() {
    const tSlider = modelSpec.sliders.find((s) => s.key === "temperatura_c");
    const pSlider = modelSpec.sliders.find((s) => s.key === "presiune_kpa");
    return { tMin: tSlider.min, tMax: tSlider.max, pMin: pSlider.min, pMax: pSlider.max };
  }

  function drawTpSurface(result) {
    const canvas = document.getElementById("tp-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const isDark = document.documentElement.getAttribute("data-theme") !== "light";

    const W = canvas.width;
    const H = canvas.height;
    const padL = 48;
    const padR = 14;
    const padT = 14;
    const padB = 30;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = isDark ? "#18181B" : "#FFFFFF";
    ctx.fillRect(0, 0, W, H);

    const { tMin, tMax, pMin, pMax } = getTpBounds();
    const rawTpCur = result.contributions.tp_interaction + modelSpec.term_means.tp_interaction;
    const baseWithoutTp = result.logit - rawTpCur;

    const cols = 48;
    const rows = 48;
    const cellW = plotW / cols;
    const cellH = plotH / rows;
    const tpSpec = modelSpec.tp_interaction;

    for (let r = 0; r < rows; r++) {
      const pFrac = 1 - (r + 0.5) / rows;
      const press = pMin + pFrac * (pMax - pMin);
      for (let c = 0; c < cols; c++) {
        const tFrac = (c + 0.5) / cols;
        const temp = tMin + tFrac * (tMax - tMin);
        const prob = sigmoid(baseWithoutTp + evalTpTerm(tpSpec, temp, press));

        if (Math.abs(prob - 0.5) < 0.045) {
          ctx.fillStyle = isDark ? "rgba(244,244,245,0.68)" : "rgba(24,24,27,0.55)";
        } else {
          ctx.fillStyle = probToColor(prob, isDark);
        }
        ctx.fillRect(
          padL + c * cellW,
          padT + r * cellH,
          Math.ceil(cellW),
          Math.ceil(cellH)
        );
      }
    }

    // Plot border & ticks
    ctx.strokeStyle = isDark ? "rgba(255,255,255,0.16)" : "rgba(24,24,27,0.22)";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);

    ctx.fillStyle = isDark ? "#A1A1AA" : "#52525B";
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const tv = tMin + frac * (tMax - tMin);
      ctx.fillText(`${Math.round(tv)}°C`, padL + frac * plotW, H - 10);
    }

    ctx.textAlign = "right";
    for (let i = 0; i <= 3; i++) {
      const frac = i / 3;
      const pv = pMin + frac * (pMax - pMin);
      ctx.fillText(`${Math.round(pv)}`, padL - 6, padT + (1 - frac) * plotH + 3);
    }

    // Active crosshair
    const activeT = state.missing.temperatura_c ? tpSpec.medians[0] : Number(state.values.temperatura_c);
    const activeP = state.missing.presiune_kpa ? tpSpec.medians[1] : Number(state.values.presiune_kpa);
    const cx = padL + Math.min(1, Math.max(0, (activeT - tMin) / (tMax - tMin))) * plotW;
    const cy = padT + (1 - Math.min(1, Math.max(0, (activeP - pMin) / (pMax - pMin)))) * plotH;

    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(cx - 8, cy);
    ctx.lineTo(cx + 8, cy);
    ctx.moveTo(cx, cy - 8);
    ctx.lineTo(cx, cy + 8);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = result.prediction === 1 ? "#EF4444" : "#10B981";
    ctx.fill();
    ctx.strokeStyle = "#FFFFFF";
    ctx.stroke();

    document.getElementById("surface-coords").textContent = `${activeT.toFixed(1)} °C · ${Math.round(activeP)} kPa`;
  }

  function renderPrediction() {
    const res = scoreFromSpec(modelSpec, currentSamplePayload());
    const pct = res.probability * 100;

    document.getElementById("prob-value").textContent = `${pct.toFixed(1)}%`;
    const pill = document.getElementById("verdict-pill");
    pill.textContent = res.prediction === 1 ? "DEFECT (1)" : "PASS (0)";
    pill.className = `verdict-pill ${res.prediction === 1 ? "defect" : "pass"}`;

    document.getElementById("logit-value").textContent = `${res.logit >= 0 ? "+" : ""}${res.logit.toFixed(3)}`;
    document.getElementById("base-logit-value").textContent = `${res.base_logit >= 0 ? "+" : ""}${res.base_logit.toFixed(3)}`;

    const fill = document.getElementById("prob-bar-fill");
    fill.style.width = `${Math.max(1.5, pct)}%`;
    fill.className = `prob-bar-fill ${res.prediction === 1 ? "defect" : ""}`;

    renderAttributions(res);
    drawTpSurface(res);
    return res;
  }

  function renderSummaryAndTable() {
    const s = modelSpec.summary;
    document.getElementById("hdr-metrics-badge").innerHTML =
      `<span class="status-dot"></span><span>5F CV ${(s.cv5_val_acc * 100).toFixed(2)}% · AUC ${s.oof_roc_auc.toFixed(4)}</span>`;
    document.getElementById("kpi-cv5").textContent =
      `${(s.cv5_val_acc * 100).toFixed(2)}% ± ${(s.cv5_val_std * 100).toFixed(2)}%`;
    document.getElementById("kpi-gap").textContent = `${s.cv5_gap >= 0 ? "+" : ""}${(s.cv5_gap * 100).toFixed(2)}%`;
    document.getElementById("kpi-auc").textContent = s.oof_roc_auc.toFixed(4);
    document.getElementById("kpi-cv10").textContent = `${(s.cv10_val_acc * 100).toFixed(2)}%`;
    document.getElementById("kpi-brier").textContent = s.oof_brier.toFixed(4);
    document.getElementById("kpi-f1").textContent = s.oof_f1.toFixed(4);
    document.getElementById("kpi-params").textContent = `${modelSpec.n_parameters} parameters`;

    const tbody = document.getElementById("bench-tbody");
    tbody.innerHTML = "";
    for (const row of modelSpec.benchmark) {
      const tr = document.createElement("tr");
      if (row.model.includes("Spline-GAM")) tr.className = "is-best";
      tr.innerHTML = `
        <td>${row.model}</td>
        <td class="mono">${row.feature_set}</td>
        <td class="mono">${(row.train_acc * 100).toFixed(2)}%</td>
        <td class="mono">${(row.cv_acc * 100).toFixed(2)}% ± ${(row.cv_std * 100).toFixed(2)}%</td>
        <td class="mono">${row.gap >= 0 ? "+" : ""}${(row.gap * 100).toFixed(2)}%</td>
        <td class="mono">${row.cv_f1.toFixed(4)}</td>
        <td class="mono">${row.cv_auc.toFixed(4)}</td>
      `;
      tbody.appendChild(tr);
    }

    // Verify client-side preset parity at startup
    let maxErr = 0;
    for (const p of modelSpec.presets) {
      const res = scoreFromSpec(modelSpec, p.values);
      maxErr = Math.max(maxErr, Math.abs(res.probability - p.expected_prob));
    }
    document.getElementById("parity-badge").textContent =
      `Browser <-> scikit-learn max diff: ${maxErr.toExponential(2)}`;
  }

  function wireInteractions() {
    document.getElementById("btn-reset").addEventListener("click", () => loadPreset("nominal_pass"));

    document.getElementById("btn-theme").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") || "dark";
      applyTheme(cur === "dark" ? "light" : "dark");
    });

    document.querySelectorAll("#material-seg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.values.material = btn.dataset.mat;
        activePresetId = "";
        syncControlsUI();
        renderPrediction();
      });
    });

    const canvas = document.getElementById("tp-canvas");
    let dragging = false;
    const updateFromCanvas = (ev) => {
      const rect = canvas.getBoundingClientRect();
      const sx = ((ev.clientX - rect.left) / rect.width) * canvas.width;
      const sy = ((ev.clientY - rect.top) / rect.height) * canvas.height;
      const padL = 48;
      const padR = 14;
      const padT = 14;
      const padB = 30;
      const plotW = canvas.width - padL - padR;
      const plotH = canvas.height - padT - padB;
      const fx = Math.min(1, Math.max(0, (sx - padL) / plotW));
      const fy = Math.min(1, Math.max(0, 1 - (sy - padT) / plotH));
      const { tMin, tMax, pMin, pMax } = getTpBounds();
      state.values.temperatura_c = Number((tMin + fx * (tMax - tMin)).toFixed(1));
      state.values.presiune_kpa = Math.round(pMin + fy * (pMax - pMin));
      state.missing.temperatura_c = false;
      state.missing.presiune_kpa = false;
      activePresetId = "";
      syncControlsUI();
      renderPrediction();
    };
    let activePointerId = null;
    const endDrag = (ev) => {
      if (!dragging) return;
      dragging = false;
      if (activePointerId !== null && canvas.hasPointerCapture?.(activePointerId)) {
        canvas.releasePointerCapture(activePointerId);
      }
      activePointerId = null;
    };
    canvas.addEventListener("pointerdown", (ev) => {
      dragging = true;
      activePointerId = ev.pointerId;
      canvas.setPointerCapture?.(ev.pointerId);
      updateFromCanvas(ev);
    });
    canvas.addEventListener("pointermove", (ev) => {
      if (dragging) updateFromCanvas(ev);
    });
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);
  }

  async function boot() {
    let savedTheme = document.documentElement.getAttribute("data-theme");
    if (savedTheme !== "light" && savedTheme !== "dark") {
      try {
        const stored = window.localStorage.getItem(THEME_STORAGE_KEY);
        if (stored === "light" || stored === "dark") savedTheme = stored;
      } catch {}
    }
    if (savedTheme !== "light" && savedTheme !== "dark") {
      savedTheme = window.matchMedia?.("(prefers-color-scheme: light)").matches ? "light" : "dark";
    }
    applyTheme(savedTheme);

    const resp = await fetch("model_export.json");
    if (!resp.ok) throw new Error(`Failed to load model_export.json (${resp.status})`);
    modelSpec = await resp.json();

    buildPresets();
    buildSliders();
    renderSummaryAndTable();
    wireInteractions();
    loadPreset("nominal_pass");

    window.__SFQC_DEBUG__ = {
      loadPreset,
      evaluateCurrent: () => scoreFromSpec(modelSpec, currentSamplePayload()),
      getPresetVerification: () =>
        modelSpec.presets.map((p) => {
          const got = scoreFromSpec(modelSpec, p.values);
          return {
            id: p.id,
            expected: p.expected_prob,
            actual: got.probability,
            diff: Math.abs(got.probability - p.expected_prob)
          };
        })
    };
  }

  boot().catch((err) => {
    const errBox = document.getElementById("load-error");
    if (errBox) {
      errBox.textContent = `Unable to initialize simulator (${err.message}). Serve docs/ over HTTP or verify model_export.json.`;
      errBox.hidden = false;
    }
    document.getElementById("parity-badge").textContent = `Load error: ${err.message}`;
  });
})();
