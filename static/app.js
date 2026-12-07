// AquaBPNN Frontend Logic — 2 Skenario Outlier (FastAPI + TailwindCSS + Chart.js)

let modelInfoData = null;
let demoSamples = [];
let predictScenario = "retained";
let inspectedScenario = "retained";

let sensitivityChartInstance = null;
let lossChartInstance = null;
let accChartInstance = null;
let scenarioF1ChartInstance = null;
let scenarioAucChartInstance = null;

// --- Tab Navigation ---
document.querySelectorAll("#navTabs .tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll("#navTabs .tab-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.add("hidden"));
    document.getElementById(`tab-${target}`).classList.remove("hidden");
  });
});

// --- Initial Data Load ---
async function initApp() {
  try {
    const [infoRes, sampleRes] = await Promise.all([
      fetch("/api/model-info"),
      fetch("/api/samples"),
    ]);
    modelInfoData = await infoRes.json();
    const sampleJson = await sampleRes.json();
    demoSamples = sampleJson.samples || [];

    renderPredictTab();
    renderScenarioComparisonSection();
    renderModelScenarioDetails(inspectedScenario);
    renderEdaTab();
    renderReferencesTab();
  } catch (err) {
    console.error("Gagal memuat data API:", err);
    alert("Gagal terhubung ke backend FastAPI. Pastikan server berjalan.");
  }
}

function getScenarioData(key) {
  return modelInfoData.model_summary.scenarios[key];
}

function getBestExpForScenario(key) {
  const sc = getScenarioData(key);
  return sc.experiments.find((e) => e.id === sc.best_model_id);
}

// --- TAB 1: PREDIKSI ---
function updatePredictBanner() {
  const sc = getScenarioData(predictScenario);
  const best = getBestExpForScenario(predictScenario);
  const arch = best.architecture;
  document.getElementById("bannerScenarioTag").textContent =
    predictScenario === "retained" ? "Skenario A • Dipertahankan" : "Skenario B • Dihapus Train";
  document.getElementById("bannerModelName").textContent =
    `${best.name} (${arch.input_neurons}→${arch.hidden_layers.join("→")}→${arch.output_neurons})`;
  document.getElementById("bannerModelMetrics").textContent =
    `Train ${sc.train_samples.toLocaleString("id-ID")} • Test Acc ${(best.test_metrics.accuracy * 100).toFixed(1)}% • F1 ${(best.test_metrics.f1_score * 100).toFixed(1)}% • AUC ${(best.test_metrics.roc_auc * 100).toFixed(1)}%`;
}

function renderPredictTab() {
  updatePredictBanner();

  // Scenario Toggle Buttons (Tab 1)
  document.querySelectorAll("#predictScenarioToggle .scen-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      predictScenario = btn.dataset.scenario;
      document.querySelectorAll("#predictScenarioToggle .scen-btn").forEach((b) => {
        const isActive = b.dataset.scenario === predictScenario;
        b.classList.toggle("active", isActive);
        if (isActive) {
          b.classList.remove("bg-white", "text-slate-700", "hover:bg-slate-100");
        } else {
          b.classList.add("bg-white", "text-slate-700", "hover:bg-slate-100");
        }
      });
      updatePredictBanner();
      if (!document.getElementById("resultCard").classList.contains("hidden")) {
        runPrediction();
      }
    });
  });

  // Render Sample Buttons
  const sampleContainer = document.getElementById("sampleButtons");
  sampleContainer.innerHTML = "";
  demoSamples.forEach((s) => {
    const isPos = s.actual_label === 1;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = isPos
      ? "text-xs font-semibold px-3 py-1.5 rounded-lg border border-emerald-200 bg-emerald-50 text-emerald-700 hover:bg-emerald-100 transition"
      : "text-xs font-semibold px-3 py-1.5 rounded-lg border border-rose-200 bg-rose-50 text-rose-700 hover:bg-rose-100 transition";
    btn.textContent = s.name;
    btn.addEventListener("click", () => {
      fillFormValues(s.values);
      runPrediction();
    });
    sampleContainer.appendChild(btn);
  });

  // Render 9 Feature Inputs
  const grid = document.getElementById("featureInputsGrid");
  grid.innerHTML = "";
  modelInfoData.features.forEach((f) => {
    const wrapper = document.createElement("div");
    wrapper.className = "space-y-1";
    wrapper.innerHTML = `
      <label for="input_${f.name}" class="block text-xs font-semibold text-slate-700">
        ${f.label}
      </label>
      <div class="relative">
        <input
          type="number"
          step="${f.step}"
          id="input_${f.name}"
          name="${f.name}"
          value="${f.median}"
          placeholder="${f.median}"
          class="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-sky-500 focus:border-sky-500"
        />
      </div>
      <div class="flex justify-between text-[11px] text-slate-400">
        <span>${f.unit}</span>
        <span>Ideal: ${f.ideal_min}–${f.ideal_max}</span>
      </div>
    `;
    grid.appendChild(wrapper);
  });

  document.getElementById("btnResetMedian").addEventListener("click", () => {
    const medVals = {};
    modelInfoData.features.forEach((f) => (medVals[f.name] = f.median));
    fillFormValues(medVals);
  });

  document.getElementById("btnClearForm").addEventListener("click", () => {
    modelInfoData.features.forEach((f) => {
      document.getElementById(`input_${f.name}`).value = "";
    });
  });

  document.getElementById("predictForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction();
  });
}

function fillFormValues(valuesObj) {
  Object.entries(valuesObj).forEach(([k, v]) => {
    const el = document.getElementById(`input_${k}`);
    if (el) el.value = v;
  });
}

async function runPrediction() {
  const payload = { scenario: predictScenario };
  modelInfoData.features.forEach((f) => {
    const raw = document.getElementById(`input_${f.name}`).value;
    payload[f.name] = raw === "" ? null : parseFloat(raw);
  });

  const btn = document.getElementById("btnSubmitPredict");
  btn.disabled = true;
  btn.classList.add("opacity-70");

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error("Gagal melakukan prediksi");
    const data = await res.json();
    renderPredictionResult(data);
  } catch (err) {
    console.error(err);
    alert("Terjadi kesalahan saat memproses prediksi.");
  } finally {
    btn.disabled = false;
    btn.classList.remove("opacity-70");
  }
}

function renderPredictionResult(data) {
  document.getElementById("resultEmpty").classList.add("hidden");
  document.getElementById("resultCard").classList.remove("hidden");

  const isPotable = data.prediction === 1;
  const box = document.getElementById("resultStatusBox");
  const badge = document.getElementById("resultBadge");
  const probBar = document.getElementById("probBar");

  if (isPotable) {
    box.className = "rounded-2xl p-6 border shadow-sm bg-emerald-50 border-emerald-200 text-emerald-950";
    badge.className = "px-3 py-1 rounded-full text-xs font-bold bg-emerald-600 text-white";
    badge.textContent = "KELAS 1 • AMAN";
    probBar.className = "h-full rounded-full transition-all duration-500 bg-emerald-500";
  } else {
    box.className = "rounded-2xl p-6 border shadow-sm bg-rose-50 border-rose-200 text-rose-950";
    badge.className = "px-3 py-1 rounded-full text-xs font-bold bg-rose-600 text-white";
    badge.textContent = "KELAS 0 • TIDAK LAYAK";
    probBar.className = "h-full rounded-full transition-all duration-500 bg-rose-500";
  }

  document.getElementById("resultScenarioSub").textContent = data.scenario_label || "Hasil Klasifikasi BPNN";
  document.getElementById("resultLabel").textContent = data.label;
  const pctPotable = (data.probability_potable * 100).toFixed(2);
  const pctNot = (data.probability_not_potable * 100).toFixed(2);
  document.getElementById("probPotableText").textContent = `${pctPotable}%`;
  document.getElementById("probNotPotableText").textContent = `${pctNot}%`;
  document.getElementById("confidenceLevelText").textContent = `${data.confidence_level} (${(data.confidence * 100).toFixed(1)}%)`;
  probBar.style.width = `${Math.max(4, Math.min(100, data.probability_potable * 100))}%`;

  // Other Scenario Comparison Box
  if (data.comparison) {
    const cmp = data.comparison;
    const agreeBadge = cmp.agrees
      ? `<span class="px-2 py-0.5 rounded-full bg-emerald-600/15 text-emerald-800 font-bold text-[11px]">Sepakat</span>`
      : `<span class="px-2 py-0.5 rounded-full bg-amber-600/20 text-amber-900 font-bold text-[11px]">Berbeda</span>`;
    document.getElementById("otherScenarioBox").innerHTML = `
      <div>
        <div class="opacity-75">Pembanding (${cmp.scenario_label}):</div>
        <div class="font-bold mt-0.5">${cmp.label} (P = ${(cmp.probability_potable * 100).toFixed(2)}%)</div>
      </div>
      ${agreeBadge}
    `;
  }

  // Preprocessing notices
  const noticeEl = document.getElementById("prepNotices");
  const notices = [];
  if (data.imputed_fields && data.imputed_fields.length > 0) {
    notices.push(`• Imputasi median otomatis diterapkan pada: <strong>${data.imputed_fields.join(", ")}</strong>.`);
  }
  if (data.outlier_fields && data.outlier_fields.length > 0) {
    notices.push(`• Nilai ekstrem (outlier) terdeteksi pada: <strong>${data.outlier_fields.join(", ")}</strong> — dipertahankan apa adanya tanpa diubah.`);
  }
  if (notices.length > 0) {
    noticeEl.innerHTML = notices.join("<br/>");
    noticeEl.classList.remove("hidden");
  } else {
    noticeEl.classList.add("hidden");
  }

  // Sensitivity Chart
  const sens = data.feature_sensitivity;
  const labels = sens.map((s) => s.feature);
  const values = sens.map((s) => s.contribution);
  const colors = values.map((v) => (v >= 0 ? "rgba(16, 185, 129, 0.8)" : "rgba(244, 63, 94, 0.8)"));

  if (sensitivityChartInstance) sensitivityChartInstance.destroy();
  sensitivityChartInstance = new Chart(document.getElementById("sensitivityChart"), {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Kontribusi ke Probabilitas Layak",
          data: values,
          backgroundColor: colors,
          borderRadius: 6,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: "#f1f5f9" }, ticks: { font: { size: 10 } } },
        y: { grid: { display: false }, ticks: { font: { size: 11 } } },
      },
    },
  });

  // WHO Check Table
  const tbody = document.getElementById("whoCheckBody");
  tbody.innerHTML = data.parameter_checks
    .map(
      (c) => `
      <tr>
        <td class="py-2 font-medium text-slate-800">${c.label}</td>
        <td class="py-2 font-mono text-slate-700">${c.value}</td>
        <td class="py-2 text-slate-500">${c.ideal_range}</td>
        <td class="py-2 text-right">
          <span class="px-2 py-0.5 rounded-full text-[11px] font-semibold ${
            c.in_range ? "bg-emerald-100 text-emerald-700" : "bg-amber-100 text-amber-800"
          }">${c.status}</span>
        </td>
      </tr>
    `
    )
    .join("");
}

// --- TAB 2: PERBANDINGAN 2 SKENARIO + ARSITEKTUR ---
function renderScenarioComparisonSection() {
  const summary = modelInfoData.model_summary;
  const scA = summary.scenarios.retained;
  const scB = summary.scenarios.dropped;

  document.getElementById("recommendationBanner").innerHTML =
    `<strong>Kesimpulan Eksperimen 2 Skenario:</strong> ${summary.recommendation_reason}`;

  const labels = scA.experiments.map((e, i) => `Model ${i + 1}`);
  const f1A = scA.experiments.map((e) => +(e.test_metrics.f1_score * 100).toFixed(2));
  const f1B = scB.experiments.map((e) => +(e.test_metrics.f1_score * 100).toFixed(2));
  const aucA = scA.experiments.map((e) => +(e.test_metrics.roc_auc * 100).toFixed(2));
  const aucB = scB.experiments.map((e) => +(e.test_metrics.roc_auc * 100).toFixed(2));

  if (scenarioF1ChartInstance) scenarioF1ChartInstance.destroy();
  scenarioF1ChartInstance = new Chart(document.getElementById("scenarioF1Chart"), {
    type: "bar",
    data: {
      labels,
      datasets: [
        { label: "Skenario A (Outlier Dipertahankan)", data: f1A, backgroundColor: "#0284c7", borderRadius: 6 },
        { label: "Skenario B (Outlier Dihapus Train)", data: f1B, backgroundColor: "#f97316", borderRadius: 6 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { title: { display: true, text: "Perbandingan Test F1-Score (%) — Skenario A vs B" } },
      scales: { y: { min: 40, max: 70 } },
    },
  });

  if (scenarioAucChartInstance) scenarioAucChartInstance.destroy();
  scenarioAucChartInstance = new Chart(document.getElementById("scenarioAucChart"), {
    type: "bar",
    data: {
      labels,
      datasets: [
        { label: "Skenario A (Outlier Dipertahankan)", data: aucA, backgroundColor: "#10b981", borderRadius: 6 },
        { label: "Skenario B (Outlier Dihapus Train)", data: aucB, backgroundColor: "#f59e0b", borderRadius: 6 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { title: { display: true, text: "Perbandingan Test ROC-AUC (%) — Skenario A vs B" } },
      scales: { y: { min: 55, max: 75 } },
    },
  });

  // Head-to-head Delta Table
  document.getElementById("scenarioHeadToHeadBody").innerHTML = scA.experiments
    .map((eA, i) => {
      const eB = scB.experiments[i];
      const dF1 = (eA.test_metrics.f1_score - eB.test_metrics.f1_score) * 100;
      const dAuc = (eA.test_metrics.roc_auc - eB.test_metrics.roc_auc) * 100;
      const f1Cls = dF1 >= 0 ? "text-emerald-700 font-bold" : "text-rose-600 font-bold";
      const aucCls = dAuc >= 0 ? "text-emerald-700 font-bold" : "text-rose-600 font-bold";
      const sign = (v) => (v >= 0 ? `+${v.toFixed(2)}%` : `${v.toFixed(2)}%`);
      return `
        <tr class="hover:bg-slate-50">
          <td class="py-2.5 px-3 font-semibold text-slate-900">${eA.name}</td>
          <td class="py-2.5 px-3 font-mono">${(eA.test_metrics.accuracy * 100).toFixed(2)}% / <strong>${(eA.test_metrics.f1_score * 100).toFixed(2)}%</strong> / ${(eA.test_metrics.roc_auc * 100).toFixed(2)}%</td>
          <td class="py-2.5 px-3 font-mono">${(eB.test_metrics.accuracy * 100).toFixed(2)}% / <strong>${(eB.test_metrics.f1_score * 100).toFixed(2)}%</strong> / ${(eB.test_metrics.roc_auc * 100).toFixed(2)}%</td>
          <td class="py-2.5 px-3 font-mono ${f1Cls}">${sign(dF1)}</td>
          <td class="py-2.5 px-3 font-mono ${aucCls}">${sign(dAuc)}</td>
        </tr>
      `;
    })
    .join("");

  // Switcher buttons for detailed model inspection
  document.querySelectorAll("#modelScenarioSwitcher button").forEach((btn) => {
    btn.addEventListener("click", () => {
      inspectedScenario = btn.dataset.scenario;
      document.querySelectorAll("#modelScenarioSwitcher button").forEach((b) => {
        const active = b.dataset.scenario === inspectedScenario;
        b.className = active
          ? "px-3.5 py-2 rounded-lg text-xs font-semibold bg-sky-500 text-white transition"
          : "px-3.5 py-2 rounded-lg text-xs font-semibold bg-slate-800 text-slate-300 hover:bg-slate-700 transition";
      });
      renderModelScenarioDetails(inspectedScenario);
    });
  });
}

function renderModelScenarioDetails(scenKey) {
  const summary = modelInfoData.model_summary;
  const sc = getScenarioData(scenKey);
  const best = getBestExpForScenario(scenKey);
  const arch = best.architecture;

  document.getElementById("inspectedScenarioTitle").textContent =
    `${sc.label} (Train: ${sc.train_samples.toLocaleString("id-ID")} baris • Dihapus: ${sc.removed_train_rows} baris)`;
  document.getElementById("expTableHeading").textContent = `Detail 4 Eksperimen BPNN — ${sc.label}`;
  document.getElementById("bestModelDesc").textContent = `${best.description} (${sc.description})`;
  document.getElementById("bestModelBadge").textContent = `Terbaik: ${best.name}`;
  document.getElementById("selectionCriterionText").textContent = `Kriteria pemilihan model terbaik: ${summary.selection_criterion}.`;

  // Neural Network Diagram
  const layers = [
    { title: "Input Layer", nodes: arch.input_neurons, sub: "9 Fitur Air", color: "bg-sky-600 text-white" },
    ...arch.hidden_layers.map((n, i) => ({
      title: `Hidden Layer ${i + 1}`,
      nodes: n,
      sub: `${arch.hidden_activation.toUpperCase()} • Drop ${arch.dropout_rate}`,
      color: "bg-indigo-600 text-white",
    })),
    { title: "Output Layer", nodes: 1, sub: "Sigmoid (0–1)", color: "bg-emerald-600 text-white" },
  ];

  document.getElementById("nnDiagram").innerHTML = `
    <div class="flex items-center justify-between min-w-[620px] gap-2">
      ${layers
        .map(
          (l, idx) => `
        <div class="flex-1 text-center">
          <div class="rounded-xl ${l.color} px-4 py-3 shadow-sm">
            <div class="text-[11px] uppercase tracking-wider opacity-85">${l.title}</div>
            <div class="text-2xl font-extrabold mt-0.5">${l.nodes} <span class="text-xs font-medium">neuron</span></div>
            <div class="text-[11px] opacity-90 mt-0.5">${l.sub}</div>
          </div>
        </div>
        ${idx < layers.length - 1 ? `<div class="text-slate-400 font-bold text-xl px-1">→</div>` : ""}
      `
        )
        .join("")}
    </div>
  `;

  // Hyperparameter Cards
  const hpItems = [
    { k: "Optimizer", v: arch.optimizer.toUpperCase() },
    { k: "Learning Rate", v: arch.learning_rate },
    { k: "Batch Size", v: arch.batch_size },
    { k: "Best / Max Epoch", v: `${arch.best_epoch} / ${arch.max_epochs}` },
    { k: "L2 / Class Weight", v: `${arch.l2_lambda} / ${arch.class_weight || "None"}` },
    { k: "Total Parameter", v: arch.total_parameters.toLocaleString("id-ID") },
  ];
  document.getElementById("hyperparamCards").innerHTML = hpItems
    .map(
      (item) => `
      <div class="rounded-xl bg-slate-50 border border-slate-200 p-3">
        <div class="text-[11px] text-slate-500">${item.k}</div>
        <div class="text-sm font-bold text-slate-900 mt-0.5">${item.v}</div>
      </div>
    `
    )
    .join("");

  // Experiments Comparison Table
  document.getElementById("experimentsTableBody").innerHTML = sc.experiments
    .map((exp) => {
      const isBest = exp.id === sc.best_model_id;
      const a = exp.architecture;
      const tm = exp.test_metrics;
      return `
        <tr class="${isBest ? "bg-emerald-50/70 font-semibold" : "hover:bg-slate-50"}">
          <td class="py-3 px-3">
            ${exp.name}
            ${isBest ? '<span class="ml-1.5 px-2 py-0.5 text-[10px] rounded-full bg-emerald-600 text-white">TERBAIK</span>' : ""}
          </td>
          <td class="py-3 px-3 font-mono text-xs">${a.hidden_layers.join("–")}</td>
          <td class="py-3 px-3 uppercase text-xs">${a.hidden_activation}</td>
          <td class="py-3 px-3 font-mono text-xs">${a.learning_rate} / ${a.batch_size}</td>
          <td class="py-3 px-3 font-mono text-xs">${a.best_epoch}</td>
          <td class="py-3 px-3 font-mono">${(tm.accuracy * 100).toFixed(2)}%</td>
          <td class="py-3 px-3 font-mono">${(tm.precision * 100).toFixed(2)}%</td>
          <td class="py-3 px-3 font-mono">${(tm.recall * 100).toFixed(2)}%</td>
          <td class="py-3 px-3 font-mono">${(tm.f1_score * 100).toFixed(2)}%</td>
          <td class="py-3 px-3 font-mono">${(tm.roc_auc * 100).toFixed(2)}%</td>
        </tr>
      `;
    })
    .join("");

  // Dropdown Selector for Training Curves & Confusion Matrix
  const selector = document.getElementById("expSelector");
  selector.innerHTML = sc.experiments
    .map(
      (exp) =>
        `<option value="${exp.id}" ${exp.id === sc.best_model_id ? "selected" : ""}>${exp.name}</option>`
    )
    .join("");

  selector.onchange = () => renderExperimentCharts(scenKey, selector.value);
  renderExperimentCharts(scenKey, sc.best_model_id);
}

function renderExperimentCharts(scenKey, expId) {
  const sc = getScenarioData(scenKey);
  const exp = sc.experiments.find((e) => e.id === expId);
  if (!exp) return;

  const epochs = exp.history.train_loss.map((_, i) => i + 1);

  if (lossChartInstance) lossChartInstance.destroy();
  lossChartInstance = new Chart(document.getElementById("lossChart"), {
    type: "line",
    data: {
      labels: epochs,
      datasets: [
        { label: "Train Loss", data: exp.history.train_loss, borderColor: "#0284c7", tension: 0.25, pointRadius: 0, borderWidth: 2 },
        { label: "Val Loss", data: exp.history.val_loss, borderColor: "#f97316", tension: 0.25, pointRadius: 0, borderWidth: 2 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { title: { display: true, text: "Binary Cross-Entropy Loss" } },
      scales: { x: { title: { display: true, text: "Epoch" } } },
    },
  });

  if (accChartInstance) accChartInstance.destroy();
  accChartInstance = new Chart(document.getElementById("accChart"), {
    type: "line",
    data: {
      labels: epochs,
      datasets: [
        { label: "Train Acc", data: exp.history.train_acc.map((v) => +(v * 100).toFixed(2)), borderColor: "#0284c7", tension: 0.25, pointRadius: 0, borderWidth: 2 },
        { label: "Val Acc", data: exp.history.val_acc.map((v) => +(v * 100).toFixed(2)), borderColor: "#10b981", tension: 0.25, pointRadius: 0, borderWidth: 2 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { title: { display: true, text: "Accuracy (%)" } },
      scales: { x: { title: { display: true, text: "Epoch" } }, y: { min: 30, max: 100 } },
    },
  });

  const cm = exp.test_metrics.confusion_matrix;
  document.getElementById("cmModelTitle").textContent =
    `${exp.name} • ${scenKey === "retained" ? "Skenario A" : "Skenario B"} • ${cm.tn + cm.fp + cm.fn + cm.tp} data uji`;
  document.getElementById("cmTN").textContent = cm.tn;
  document.getElementById("cmFP").textContent = cm.fp;
  document.getElementById("cmFN").textContent = cm.fn;
  document.getElementById("cmTP").textContent = cm.tp;
  document.getElementById("cmMetricsFooter").innerHTML = `
    <div>Accuracy: <strong>${(exp.test_metrics.accuracy * 100).toFixed(2)}%</strong></div>
    <div>Precision: <strong>${(exp.test_metrics.precision * 100).toFixed(2)}%</strong></div>
    <div>Recall: <strong>${(exp.test_metrics.recall * 100).toFixed(2)}%</strong></div>
    <div>F1-Score: <strong>${(exp.test_metrics.f1_score * 100).toFixed(2)}%</strong></div>
  `;
}

// --- TAB 3: DATA & PREPROCESSING ---
function renderEdaTab() {
  const ds = modelInfoData.model_summary.dataset;
  const scB = modelInfoData.model_summary.scenarios.dropped;
  const stats = [
    { label: "Total Sampel", value: ds.total_samples.toLocaleString("id-ID"), sub: "Water Potability Dataset" },
    { label: "Training (Skenario A / B)", value: `${ds.train_samples} / ${scB.train_samples}`, sub: `Skenario B membuang ${scB.removed_train_rows} baris outlier` },
    { label: "Validation (15% Utuh)", value: ds.val_samples.toLocaleString("id-ID"), sub: `Kelas 0: ${ds.class_distribution.val["0"]} • Kelas 1: ${ds.class_distribution.val["1"]}` },
    { label: "Testing (15% Utuh)", value: ds.test_samples.toLocaleString("id-ID"), sub: `Kelas 0: ${ds.class_distribution.test["0"]} • Kelas 1: ${ds.class_distribution.test["1"]}` },
  ];
  document.getElementById("datasetStatsCards").innerHTML = stats
    .map(
      (s) => `
      <div class="bg-white rounded-2xl border border-slate-200 shadow-sm p-4">
        <div class="text-xs text-slate-500">${s.label}</div>
        <div class="text-2xl font-extrabold text-slate-900 mt-1">${s.value}</div>
        <div class="text-[11px] text-slate-400 mt-1">${s.sub}</div>
      </div>
    `
    )
    .join("");

  const prep = modelInfoData.preprocessing_report;
  document.getElementById("missingTableBody").innerHTML = prep.missing_values
    .map(
      (r) => `
      <tr>
        <td class="py-2 font-medium text-slate-800">${r.feature}</td>
        <td class="py-2 font-mono">${r.jumlah}</td>
        <td class="py-2 font-mono ${r.persen > 0 ? "text-amber-700 font-semibold" : "text-slate-400"}">${r.persen}%</td>
      </tr>
    `
    )
    .join("");

  const fmt = (v) => Number(v).toLocaleString("id-ID", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  document.getElementById("outlierTableBody").innerHTML = prep.outliers
    .map(
      (r) => `
      <tr>
        <td class="py-2 pr-3 font-medium text-slate-800">${r.feature}</td>
        <td class="py-2 pr-3 font-mono">${fmt(r.Q1)}</td>
        <td class="py-2 pr-3 font-mono">${fmt(r.Q3)}</td>
        <td class="py-2 pr-3 font-mono">${fmt(r.IQR)}</td>
        <td class="py-2 pr-3 font-mono ${Number(r.pagar_bawah) < 0 ? "text-rose-600" : "text-slate-500"}">${fmt(r.pagar_bawah)}</td>
        <td class="py-2 pr-3 font-mono text-slate-500">${fmt(r.pagar_atas)}</td>
        <td class="py-2 pr-3 font-mono text-sky-700 font-semibold">${fmt(r.batas_bawah)}</td>
        <td class="py-2 pr-3 font-mono text-sky-700 font-semibold">${fmt(r.batas_atas)}</td>
        <td class="py-2 pr-3 font-mono text-slate-500">${fmt(r.data_min)}</td>
        <td class="py-2 pr-3 font-mono text-slate-500">${fmt(r.data_max)}</td>
        <td class="py-2 pr-3 font-mono">${Number(r.outlier_bawah)} / ${Number(r.outlier_atas)}</td>
        <td class="py-2 font-mono font-semibold">${Number(r.outlier_train)} (${Number(r.persen_outlier).toFixed(2)}%)</td>
      </tr>
    `
    )
    .join("");
}

// --- TAB 4: REFERENSI FITUR & JURNAL OPEN ACCESS ---
function renderReferencesTab() {
  document.getElementById("referencesTableBody").innerHTML = modelInfoData.features
    .map(
      (f) => `
      <tr class="hover:bg-slate-50">
        <td class="py-3 px-3">
          <div class="font-bold text-slate-900">${f.label}</div>
          <div class="text-xs font-mono text-slate-400">${f.name}</div>
        </td>
        <td class="py-3 px-3 text-xs text-slate-600">${f.unit}</td>
        <td class="py-3 px-3 font-mono text-xs text-emerald-700">${f.ideal_min} – ${f.ideal_max}</td>
        <td class="py-3 px-3 font-mono text-xs text-slate-700">${f.median}</td>
        <td class="py-3 px-3 text-xs text-slate-600 leading-relaxed">
          <div class="text-slate-800">${f.description}</div>
          <div class="mt-1 flex flex-wrap items-center gap-2">
            <span class="text-sky-700 font-medium">${f.reference}</span>
            ${
              f.reference_url
                ? `<a href="${f.reference_url}" target="_blank" rel="noopener noreferrer" class="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-sky-50 text-sky-700 hover:bg-sky-100 font-semibold transition">Buka Sumber ↗</a>`
                : ""
            }
          </div>
        </td>
      </tr>
    `
    )
    .join("");

  const refs = modelInfoData.open_access_references || [];
  document.getElementById("openAccessRefsGrid").innerHTML = refs
    .map(
      (r) => `
      <div class="rounded-xl border border-slate-200 p-4 hover:border-sky-300 hover:shadow-sm transition flex flex-col justify-between gap-3">
        <div>
          <span class="inline-block px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-sky-50 text-sky-700">${r.category}</span>
          <h3 class="font-bold text-slate-900 text-sm mt-2 leading-snug">${r.title}</h3>
          <div class="text-xs text-slate-500 mt-1">${r.authors}</div>
          <p class="text-xs text-slate-600 mt-2 leading-relaxed">${r.summary}</p>
        </div>
        <div>
          <a href="${r.url}" target="_blank" rel="noopener noreferrer" class="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700 hover:text-sky-900 break-all">
            ${r.url} ↗
          </a>
        </div>
      </div>
    `
    )
    .join("");
}

document.addEventListener("DOMContentLoaded", initApp);
