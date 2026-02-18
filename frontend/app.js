/* ============================================
   FALCON SEGMENTATION ANALYZER — App Logic
   ============================================ */

// ---- Class Data ----
const CLASSES = [
    { id: 0, name: "Background", color: "#000000" },
    { id: 1, name: "Trees", color: "#228B22" },
    { id: 2, name: "Lush Bushes", color: "#00FF00" },
    { id: 3, name: "Dry Grass", color: "#D2B48C" },
    { id: 4, name: "Dry Bushes", color: "#8B5A2B" },
    { id: 5, name: "Ground Clutter", color: "#808000" },
    { id: 6, name: "Logs", color: "#8B4513" },
    { id: 7, name: "Rocks", color: "#808080" },
    { id: 8, name: "Landscape", color: "#A0522D" },
    { id: 9, name: "Sky", color: "#87CEEB" },
];

// ============================================
// TRAINING DATA — 10 Epochs (2 Rounds so far)
// ============================================

// Round 1 (Baseline): vanilla CE, 10 epochs
const ROUND1_IOU = [0.4471, 0.5342, 0.4336, 0.5495, 0.3412, 0.2206, 0.1100, 0.2256, 0.4564, 0.9578];
const ROUND1_METRICS = { miou: 0.4276, dice: 0.6458, accuracy: 79.01, epochs: 10, bestEpoch: 6 };
const ROUND1_HISTORY = [
    { epoch: 1, trLoss: 1.6487, vlLoss: 1.4624, vlIoU: 0.3846 },
    { epoch: 2, trLoss: 1.4729, vlLoss: 1.4178, vlIoU: 0.4084 },
    { epoch: 3, trLoss: 1.4316, vlLoss: 1.3969, vlIoU: 0.4186 },
    { epoch: 4, trLoss: 1.4067, vlLoss: 1.3773, vlIoU: 0.4307 },
    { epoch: 5, trLoss: 1.3895, vlLoss: 1.3585, vlIoU: 0.4261 },
    { epoch: 6, trLoss: 1.3753, vlLoss: 1.3506, vlIoU: 0.4412 },
    { epoch: 7, trLoss: 1.3651, vlLoss: 1.3425, vlIoU: 0.4379 },
    { epoch: 8, trLoss: 1.3589, vlLoss: 1.3362, vlIoU: 0.4398 },
    { epoch: 9, trLoss: 1.3533, vlLoss: 1.3346, vlIoU: 0.4375 },
    { epoch: 10, trLoss: 1.3507, vlLoss: 1.3326, vlIoU: 0.4404 },
];

// Round 2 (Best): tuned training, 10 epochs
const ROUND2_IOU = [0.4937, 0.5638, 0.4698, 0.5656, 0.3574, 0.1375, 0.1396, 0.2470, 0.5694, 0.9501];
const ROUND2_METRICS = { miou: 0.4626, dice: 0.6591, accuracy: 82.75, epochs: 10, bestEpoch: 10 };
const ROUND2_HISTORY = [
    { epoch: 1, trLoss: 1.2582, vlLoss: 1.1379, vlIoU: 0.4068 },
    { epoch: 2, trLoss: 1.1168, vlLoss: 1.0979, vlIoU: 0.4319 },
    { epoch: 3, trLoss: 1.0864, vlLoss: 1.0786, vlIoU: 0.4431 },
    { epoch: 4, trLoss: 1.0690, vlLoss: 1.0669, vlIoU: 0.4494 },
    { epoch: 5, trLoss: 1.0588, vlLoss: 1.0607, vlIoU: 0.4521 },
    { epoch: 6, trLoss: 1.0496, vlLoss: 1.0552, vlIoU: 0.4539 },
    { epoch: 7, trLoss: 1.0429, vlLoss: 1.0481, vlIoU: 0.4571 },
    { epoch: 8, trLoss: 1.0356, vlLoss: 1.0441, vlIoU: 0.4614 },
    { epoch: 9, trLoss: 1.0313, vlLoss: 1.0420, vlIoU: 0.4582 },
    { epoch: 10, trLoss: 1.0265, vlLoss: 1.0405, vlIoU: 0.4626 },
];

// Best = Round 2
const BEST_IOU = ROUND2_IOU;
const BEST_METRICS = ROUND2_METRICS;

// Prediction images per round
const PREDICTION_IMAGES_R1 = [
    { name: "Sample 0000063", mask: "assets/predictions/round1/0000063_pred_color.png" },
    { name: "Sample 0000078", mask: "assets/predictions/round1/0000078_pred_color.png" },
];
const PREDICTION_IMAGES_R2 = [
    { name: "Sample 0000063", mask: "assets/predictions/round2/0000063_pred_color.png" },
    { name: "Sample 0000078", mask: "assets/predictions/round2/0000078_pred_color.png" },
];

// ============================================
// INITIALIZATION
// ============================================
document.addEventListener("DOMContentLoaded", () => {
    initNavigation();
    initParticles();
    initScrollAnimations();
    initGallery();
    initMetricCards();
    initDashboardCharts();
    initClassBreakdown();
    initFailureCaseAnalysis();
});

// ============================================
// METRIC CARDS
// ============================================
function initMetricCards() {
    document.getElementById("metric-miou").textContent = BEST_METRICS.miou.toFixed(4);
    document.getElementById("metric-dice").textContent = BEST_METRICS.dice.toFixed(4);
    document.getElementById("metric-accuracy").textContent = BEST_METRICS.accuracy.toFixed(2) + "%";
    document.getElementById("metric-epochs").textContent = BEST_METRICS.epochs;
}

// ============================================
// NAVIGATION
// ============================================
function initNavigation() {
    const nav = document.getElementById("main-nav");
    const toggle = document.getElementById("nav-toggle");
    const links = document.querySelector(".nav-links");

    window.addEventListener("scroll", () => {
        nav.classList.toggle("scrolled", window.scrollY > 60);
    });

    toggle.addEventListener("click", () => {
        links.classList.toggle("open");
        toggle.classList.toggle("active");
    });

    document.querySelectorAll(".nav-link").forEach(link => {
        link.addEventListener("click", (e) => {
            e.preventDefault();
            const targetId = link.getAttribute("href").slice(1);
            document.getElementById(targetId)?.scrollIntoView({ behavior: "smooth" });
            links.classList.remove("open");
            toggle.classList.remove("active");
        });
    });

    const sections = document.querySelectorAll(".section");
    const observer = new IntersectionObserver(
        (entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    document.querySelectorAll(".nav-link").forEach(l => l.classList.remove("active"));
                    const active = document.querySelector(`.nav-link[data-section="${entry.target.id}"]`);
                    if (active) active.classList.add("active");
                }
            });
        },
        { threshold: 0.3 }
    );
    sections.forEach(s => observer.observe(s));
}

// ============================================
// HERO PARTICLES
// ============================================
function initParticles() {
    const container = document.getElementById("hero-particles");
    const count = 30;
    for (let i = 0; i < count; i++) {
        const particle = document.createElement("div");
        particle.classList.add("particle");
        particle.style.left = Math.random() * 100 + "%";
        particle.style.animationDelay = Math.random() * 6 + "s";
        particle.style.animationDuration = (4 + Math.random() * 4) + "s";
        particle.style.width = (2 + Math.random() * 3) + "px";
        particle.style.height = particle.style.width;
        container.appendChild(particle);
    }
}

// ============================================
// SCROLL ANIMATIONS
// ============================================
function initScrollAnimations() {
    const observer = new IntersectionObserver(
        (entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) entry.target.classList.add("visible");
            });
        },
        { threshold: 0.1, rootMargin: "0px 0px -40px 0px" }
    );
    document.querySelectorAll(".animate-in").forEach(el => observer.observe(el));
}

// ============================================
// GALLERY — Shows Round 1 vs Round 2 predictions
// ============================================
function initGallery() {
    const grid = document.getElementById("gallery-grid");
    const placeholder = document.getElementById("gallery-placeholder");

    if (PREDICTION_IMAGES_R1.length === 0 && PREDICTION_IMAGES_R2.length === 0) {
        placeholder.style.display = "block";
        grid.style.display = "none";
        return;
    }

    placeholder.style.display = "none";
    grid.style.display = "grid";

    // Show both samples as comparison cards
    for (let i = 0; i < PREDICTION_IMAGES_R1.length; i++) {
        const r1 = PREDICTION_IMAGES_R1[i];
        const r2 = PREDICTION_IMAGES_R2[i];
        createComparisonGalleryCard(grid, r1, r2, i);
    }
}

function createComparisonGalleryCard(container, r1, r2, index) {
    const card = document.createElement("div");
    card.className = "gallery-card animate-in";
    card.style.transitionDelay = `${index * 0.1}s`;

    card.innerHTML = `
    <div class="gallery-card-images comparison-slider" data-index="${index}">
      <img src="${r1.mask}" alt="Round 1 prediction" class="original-img" />
      <img src="${r2.mask}" alt="Round 2 prediction" class="mask-img" />
      <div class="gallery-slider"></div>
    </div>
    <div class="gallery-card-label">
      <span>${r1.name}</span>
      <span class="comparison-labels">
        <span class="label-r1">◀ Round 1</span>
        <span class="label-r2">Round 2 ▶</span>
      </span>
    </div>
  `;

    container.appendChild(card);

    // Setup slider interaction
    setTimeout(() => {
        const imgContainer = card.querySelector(".gallery-card-images");
        const slider = card.querySelector(".gallery-slider");
        const maskImg = card.querySelector(".mask-img");
        let isDragging = false;

        function updateSlider(clientX) {
            const rect = imgContainer.getBoundingClientRect();
            let pct = ((clientX - rect.left) / rect.width) * 100;
            pct = Math.max(0, Math.min(100, pct));
            slider.style.left = pct + "%";
            maskImg.style.clipPath = `inset(0 0 0 ${pct}%)`;
        }

        imgContainer.addEventListener("mousedown", (e) => { isDragging = true; updateSlider(e.clientX); });
        window.addEventListener("mousemove", (e) => { if (isDragging) updateSlider(e.clientX); });
        window.addEventListener("mouseup", () => { isDragging = false; });
        imgContainer.addEventListener("touchstart", (e) => { isDragging = true; updateSlider(e.touches[0].clientX); });
        imgContainer.addEventListener("touchmove", (e) => { if (isDragging) updateSlider(e.touches[0].clientX); });
        imgContainer.addEventListener("touchend", () => { isDragging = false; });
    }, 0);

    // Scroll animate
    setTimeout(() => {
        const obs = new IntersectionObserver((entries) => {
            if (entries[0].isIntersecting) card.classList.add("visible");
        }, { threshold: 0.1 });
        obs.observe(card);
    }, 0);
}

// ============================================
// DASHBOARD — Charts
// ============================================
function initDashboardCharts() {
    initComparisonIoUChart();
    initLossChart();
    initImprovementSummary();
}

// ---- IoU Comparison Bar Chart ----
function initComparisonIoUChart() {
    const ctx = document.getElementById("iou-chart");
    if (!ctx) return;

    new Chart(ctx, {
        type: "bar",
        data: {
            labels: CLASSES.map(c => c.name),
            datasets: [
                {
                    label: "Round 1 (Baseline)",
                    data: ROUND1_IOU,
                    backgroundColor: "rgba(107, 114, 128, 0.6)",
                    borderColor: "rgba(107, 114, 128, 0.9)",
                    borderWidth: 1,
                    borderRadius: 4,
                },
                {
                    label: "Round 2 (Improved)",
                    data: ROUND2_IOU,
                    backgroundColor: CLASSES.map(c => c.color + "CC"),
                    borderColor: CLASSES.map(c => c.color),
                    borderWidth: 1,
                    borderRadius: 4,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: { color: "#a8a29e", usePointStyle: true, boxWidth: 8, padding: 16 },
                },
                tooltip: {
                    backgroundColor: "rgba(28,25,23,0.9)",
                    titleColor: "#fafaf9",
                    bodyColor: "#a8a29e",
                    borderColor: "rgba(245,158,11,0.3)",
                    borderWidth: 1,
                    cornerRadius: 8,
                    padding: 12,
                    callbacks: {
                        afterBody: function (context) {
                            const idx = context[0].dataIndex;
                            const diff = ROUND2_IOU[idx] - ROUND1_IOU[idx];
                            const sign = diff >= 0 ? "+" : "";
                            return `Change: ${sign}${(diff * 100).toFixed(1)}%`;
                        }
                    }
                },
            },
            scales: {
                y: {
                    beginAtZero: true,
                    max: 1,
                    grid: { color: "rgba(255,255,255,0.05)" },
                    ticks: { color: "#78716c", font: { size: 11 } },
                },
                x: {
                    grid: { display: false },
                    ticks: { color: "#78716c", font: { size: 10 }, maxRotation: 45 },
                },
            },
        },
    });
}

// ---- Loss Comparison Chart ----
function initLossChart() {
    const ctx = document.getElementById("loss-chart");
    if (!ctx) return;

    new Chart(ctx, {
        type: "line",
        data: {
            labels: ROUND1_HISTORY.map(h => h.epoch),
            datasets: [
                {
                    label: "R1 Train Loss",
                    data: ROUND1_HISTORY.map(h => h.trLoss),
                    borderColor: "#ef4444",
                    fill: false,
                    tension: 0.4,
                    pointRadius: 3,
                    pointBackgroundColor: "#ef4444",
                    borderWidth: 2,
                    borderDash: [5, 3],
                },
                {
                    label: "R1 Val Loss",
                    data: ROUND1_HISTORY.map(h => h.vlLoss),
                    borderColor: "#f97316",
                    fill: false,
                    tension: 0.4,
                    pointRadius: 3,
                    pointBackgroundColor: "#f97316",
                    borderWidth: 2,
                    borderDash: [5, 3],
                },
                {
                    label: "R2 Train Loss",
                    data: ROUND2_HISTORY.map(h => h.trLoss),
                    borderColor: "#ef4444",
                    backgroundColor: "rgba(239,68,68,0.05)",
                    fill: true,
                    tension: 0.4,
                    pointRadius: 4,
                    pointBackgroundColor: "#ef4444",
                    borderWidth: 2.5,
                },
                {
                    label: "R2 Val Loss",
                    data: ROUND2_HISTORY.map(h => h.vlLoss),
                    borderColor: "#f97316",
                    backgroundColor: "rgba(249,115,22,0.05)",
                    fill: true,
                    tension: 0.4,
                    pointRadius: 4,
                    pointBackgroundColor: "#f97316",
                    borderWidth: 2.5,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { intersect: false, mode: "index" },
            plugins: {
                legend: {
                    labels: { color: "#a8a29e", usePointStyle: true, boxWidth: 8, padding: 12 },
                },
                tooltip: {
                    backgroundColor: "rgba(28,25,23,0.9)",
                    titleColor: "#fafaf9",
                    bodyColor: "#a8a29e",
                    borderColor: "rgba(245,158,11,0.3)",
                    borderWidth: 1,
                    cornerRadius: 8,
                    padding: 12,
                },
            },
            scales: {
                x: {
                    title: { display: true, text: "Epoch", color: "#78716c" },
                    grid: { color: "rgba(255,255,255,0.03)" },
                    ticks: { color: "#78716c", font: { size: 11 } },
                },
                y: {
                    title: { display: true, text: "Loss", color: "#ef4444" },
                    grid: { color: "rgba(255,255,255,0.05)" },
                    ticks: { color: "#ef4444", font: { size: 11 } },
                },
            },
        },
    });
}

// ---- Improvement Summary Cards ----
function initImprovementSummary() {
    const container = document.getElementById("improvement-summary");
    if (!container) return;

    const improvements = [
        { label: "Mean IoU", r1: ROUND1_METRICS.miou, r2: ROUND2_METRICS.miou, format: v => (v * 100).toFixed(2) + "%" },
        { label: "Dice Score", r1: ROUND1_METRICS.dice, r2: ROUND2_METRICS.dice, format: v => (v * 100).toFixed(2) + "%" },
        { label: "Accuracy", r1: ROUND1_METRICS.accuracy, r2: ROUND2_METRICS.accuracy, format: v => v.toFixed(2) + "%" },
    ];

    improvements.forEach(item => {
        const diff = item.r2 - item.r1;
        const isUp = diff > 0;
        const card = document.createElement("div");
        card.className = "improvement-card glass-card";
        card.innerHTML = `
            <div class="improvement-label">${item.label}</div>
            <div class="improvement-values">
                <span class="improvement-old">${item.format(item.r1)}</span>
                <span class="improvement-arrow">→</span>
                <span class="improvement-new">${item.format(item.r2)}</span>
            </div>
            <div class="improvement-delta ${isUp ? "delta-up" : "delta-down"}">
                ${isUp ? "▲" : "▼"} ${Math.abs(diff) < 1 ? (Math.abs(diff) * 100).toFixed(2) + "%" : Math.abs(diff).toFixed(2) + "%"} ${isUp ? "improvement" : "change"}
            </div>
        `;
        container.appendChild(card);
    });
}

// ============================================
// CLASS BREAKDOWN BARS
// ============================================
function initClassBreakdown() {
    const grid = document.getElementById("breakdown-grid");
    if (!grid) return;

    CLASSES.forEach((cls, idx) => {
        const r2 = ROUND2_IOU[idx]; // best
        const r1 = ROUND1_IOU[idx]; // baseline
        const diff = r2 - r1;
        const isUp = diff > 0;
        const changeStr = isUp
            ? `<span class="delta-up">▲ +${(diff * 100).toFixed(1)}%</span>`
            : `<span class="delta-down">▼ ${(diff * 100).toFixed(1)}%</span>`;

        const row = document.createElement("div");
        row.className = "breakdown-row";
        row.innerHTML = `
      <span class="breakdown-dot" style="background:${cls.color}"></span>
      <span class="breakdown-name">${cls.name}</span>
      <div class="breakdown-bar">
        <div class="breakdown-bar-fill" style="width:0%;background:${cls.color}" data-target="${r2 * 100}"></div>
      </div>
      <span class="breakdown-value">${(r2 * 100).toFixed(1)}%</span>
      <span class="breakdown-change">${changeStr}</span>
    `;
        grid.appendChild(row);
    });

    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.querySelectorAll(".breakdown-bar-fill").forEach(bar => {
                    bar.style.width = bar.dataset.target + "%";
                });
            }
        });
    }, { threshold: 0.3 });
    observer.observe(grid);
}

// ============================================
// FAILURE CASE ANALYSIS
// ============================================
function initFailureCaseAnalysis() {
    const container = document.getElementById("failure-analysis");
    if (!container) return;

    // Identify weak classes (IoU < 0.30) and strong classes (IoU > 0.50)
    const weakClasses = [];
    const strongClasses = [];
    const regressions = [];

    CLASSES.forEach((cls, idx) => {
        const iou = BEST_IOU[idx];
        const diff = ROUND2_IOU[idx] - ROUND1_IOU[idx];

        if (iou < 0.20) {
            weakClasses.push({ ...cls, iou, reason: getFailureReason(cls.name) });
        } else if (iou > 0.50) {
            strongClasses.push({ ...cls, iou });
        }

        if (diff < -0.05) {
            regressions.push({ ...cls, r1: ROUND1_IOU[idx], r2: ROUND2_IOU[idx], diff });
        }
    });

    // Build failure analysis cards
    let html = '<div class="failure-grid">';

    // Weak Classes Card
    html += `
    <div class="failure-card glass-card">
      <div class="failure-card-header">
        <span class="failure-icon">⚠️</span>
        <h4>Low-Performing Classes</h4>
      </div>
      <p class="failure-desc">Classes with IoU below 20% — model struggles most here.</p>
      <div class="failure-list">
    `;
    weakClasses.forEach(cls => {
        html += `
        <div class="failure-item">
          <span class="breakdown-dot" style="background:${cls.color}"></span>
          <span class="failure-name">${cls.name}</span>
          <span class="failure-iou">${(cls.iou * 100).toFixed(1)}%</span>
        </div>
        <p class="failure-reason">${cls.reason}</p>
      `;
    });
    html += '</div></div>';

    // Strong Classes Card
    html += `
    <div class="failure-card glass-card success-card">
      <div class="failure-card-header">
        <span class="failure-icon">✅</span>
        <h4>Best-Performing Classes</h4>
      </div>
      <p class="failure-desc">Classes with IoU above 50% — model excels here.</p>
      <div class="failure-list">
    `;
    strongClasses.forEach(cls => {
        html += `
        <div class="failure-item">
          <span class="breakdown-dot" style="background:${cls.color}"></span>
          <span class="failure-name">${cls.name}</span>
          <span class="failure-iou success-iou">${(cls.iou * 100).toFixed(1)}%</span>
        </div>
      `;
    });
    html += '</div></div>';

    // Root Cause Analysis Card
    html += `
    <div class="failure-card glass-card analysis-card">
      <div class="failure-card-header">
        <span class="failure-icon">🔍</span>
        <h4>Root Cause Analysis</h4>
      </div>
      <div class="analysis-list">
        <div class="analysis-item">
          <span class="analysis-bullet">1</span>
          <div>
            <strong>Class Imbalance</strong>
            <p>Rare classes like Logs and Ground Clutter occupy very few pixels per image, causing the model to under-represent them during training.</p>
          </div>
        </div>
        <div class="analysis-item">
          <span class="analysis-bullet">2</span>
          <div>
            <strong>Visual Similarity</strong>
            <p>Dry Bushes, Dry Grass, and Landscape share similar brown/tan color distributions, making boundary detection difficult for the frozen backbone.</p>
          </div>
        </div>
        <div class="analysis-item">
          <span class="analysis-bullet">3</span>
          <div>
            <strong>Small Object Size</strong>
            <p>Logs and Rocks appear as small scattered objects in the scene. The ViT-S/14 patch size (14×14) is larger than many of these objects.</p>
          </div>
        </div>
        <div class="analysis-item">
          <span class="analysis-bullet">4</span>
          <div>
            <strong>Frozen Backbone</strong>
            <p>DINOv2 features were not fine-tuned — while this preserves generalization, domain-specific desert features are harder to capture.</p>
          </div>
        </div>
      </div>
    </div>
    `;

    html += '</div>';
    container.innerHTML = html;
}

function getFailureReason(className) {
    const reasons = {
        "Ground Clutter": "Highly irregular shapes and textures. Often confused with Background and Dry Grass due to similar visual patterns.",
        "Logs": "Appears as thin, elongated objects occupying very few pixels. Frequently misclassified as Dry Bushes or Rocks.",
        "Rocks": "High variability in size and color. Small rocks blend into Background while large rocks overlap with Landscape features.",
    };
    return reasons[className] || "Limited training samples and visual overlap with neighboring classes.";
}
