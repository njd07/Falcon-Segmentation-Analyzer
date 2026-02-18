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

// Placeholder IoU values (replace with real data after training)
const PLACEHOLDER_IOU = [0.12, 0.38, 0.25, 0.42, 0.31, 0.18, 0.14, 0.55, 0.62, 0.78];

// ============================================
// INITIALIZATION
// ============================================
document.addEventListener("DOMContentLoaded", () => {
    initNavigation();
    initParticles();
    initScrollAnimations();
    initGallery();
    initUpload();
    initDashboardCharts();
    initClassBreakdown();
});

// ============================================
// NAVIGATION
// ============================================
function initNavigation() {
    const nav = document.getElementById("main-nav");
    const toggle = document.getElementById("nav-toggle");
    const links = document.querySelector(".nav-links");
    const navLinks = document.querySelectorAll(".nav-link");

    // Scroll effect
    window.addEventListener("scroll", () => {
        nav.classList.toggle("scrolled", window.scrollY > 50);
        updateActiveNav();
    });

    // Mobile toggle
    toggle.addEventListener("click", () => {
        links.classList.toggle("open");
    });

    // Close mobile menu on link click
    navLinks.forEach(link => {
        link.addEventListener("click", () => {
            links.classList.remove("open");
        });
    });
}

function updateActiveNav() {
    const sections = document.querySelectorAll(".section");
    const navLinks = document.querySelectorAll(".nav-link");
    let current = "";

    sections.forEach(section => {
        const top = section.offsetTop - 100;
        if (window.scrollY >= top) {
            current = section.id;
        }
    });

    navLinks.forEach(link => {
        link.classList.toggle("active", link.dataset.section === current);
    });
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
// SCROLL ANIMATIONS (Intersection Observer)
// ============================================
function initScrollAnimations() {
    const observer = new IntersectionObserver(
        (entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    entry.target.classList.add("visible");
                }
            });
        },
        { threshold: 0.1, rootMargin: "0px 0px -40px 0px" }
    );

    document.querySelectorAll(".animate-in").forEach(el => observer.observe(el));
}

// ============================================
// GALLERY — Image Comparison Slider
// ============================================
function initGallery() {
    const grid = document.getElementById("gallery-grid");
    const placeholder = document.getElementById("gallery-placeholder");

    // Try to load predictions from assets/predictions/
    // For now, create demo cards with generated placeholder images
    const demoImages = loadPredictionImages();

    if (demoImages.length === 0) {
        placeholder.style.display = "block";
        grid.style.display = "none";
        return;
    }

    placeholder.style.display = "none";
    grid.style.display = "grid";
    demoImages.forEach((item, idx) => createGalleryCard(grid, item, idx));
}

function loadPredictionImages() {
    // Check if real prediction images exist in assets/predictions/
    // Since we can't do async file checking easily in static HTML,
    // we'll use a manifest approach — if window.__PREDICTIONS exists, use those
    if (window.__PREDICTIONS && window.__PREDICTIONS.length > 0) {
        return window.__PREDICTIONS;
    }

    // Generate placeholder demo data using canvas
    return generateDemoGalleryData();
}

function generateDemoGalleryData() {
    const demos = [];
    for (let i = 0; i < 6; i++) {
        demos.push({
            name: `Sample ${i + 1}`,
            original: generateDemoImage("original", i),
            mask: generateDemoImage("mask", i),
        });
    }
    return demos;
}

function generateDemoImage(type, seed) {
    const canvas = document.createElement("canvas");
    canvas.width = 480;
    canvas.height = 270;
    const ctx = canvas.getContext("2d");

    if (type === "original") {
        // Desert-ish gradient
        const grad = ctx.createLinearGradient(0, 0, 0, 270);
        grad.addColorStop(0, `hsl(${200 + seed * 5}, 60%, ${55 + seed * 3}%)`);
        grad.addColorStop(0.45, `hsl(${200 + seed * 5}, 50%, ${65 + seed * 2}%)`);
        grad.addColorStop(0.5, `hsl(${30 + seed * 8}, 40%, ${55 + seed * 3}%)`);
        grad.addColorStop(1, `hsl(${25 + seed * 5}, 50%, ${35 + seed * 2}%)`);
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, 480, 270);

        // Add some texture
        for (let j = 0; j < 200; j++) {
            ctx.fillStyle = `rgba(${Math.random() > 0.5 ? 255 : 0},${Math.random() > 0.5 ? 200 : 100},${Math.random() > 0.5 ? 100 : 50},0.05)`;
            ctx.fillRect(Math.random() * 480, 135 + Math.random() * 135, 4 + Math.random() * 8, 2 + Math.random() * 4);
        }

        // Add "rocks"
        for (let j = 0; j < 5 + seed; j++) {
            ctx.fillStyle = `hsl(${20 + Math.random() * 20}, 20%, ${40 + Math.random() * 20}%)`;
            ctx.beginPath();
            const rx = 80 + Math.random() * 320;
            const ry = 160 + Math.random() * 80;
            ctx.ellipse(rx, ry, 8 + Math.random() * 20, 5 + Math.random() * 12, 0, 0, Math.PI * 2);
            ctx.fill();
        }
    } else {
        // Segmentation mask — colorful regions
        const regions = [
            { y: 0, h: 0.45, color: CLASSES[9].color },    // Sky
            { y: 0.45, h: 0.1, color: CLASSES[8].color },   // Landscape
            { y: 0.55, h: 0.45, color: CLASSES[3].color },  // Dry Grass
        ];

        regions.forEach(r => {
            ctx.fillStyle = r.color;
            ctx.fillRect(0, r.y * 270, 480, r.h * 270);
        });

        // Scatter some class patches
        const patchClasses = [1, 2, 4, 5, 6, 7];
        for (let j = 0; j < 12 + seed * 2; j++) {
            const cls = patchClasses[Math.floor(Math.random() * patchClasses.length)];
            ctx.fillStyle = CLASSES[cls].color;
            ctx.beginPath();
            ctx.ellipse(
                40 + Math.random() * 400,
                80 + Math.random() * 160,
                10 + Math.random() * 30,
                8 + Math.random() * 20,
                Math.random() * Math.PI,
                0, Math.PI * 2
            );
            ctx.fill();
        }
    }

    return canvas.toDataURL("image/png");
}

function createGalleryCard(container, item, index) {
    const card = document.createElement("div");
    card.className = "gallery-card animate-in";
    card.style.transitionDelay = `${index * 0.1}s`;

    card.innerHTML = `
    <div class="gallery-card-images" data-index="${index}">
      <img src="${item.original}" alt="Original desert image" class="original-img" />
      <img src="${item.mask}" alt="Segmentation mask" class="mask-img" />
      <div class="gallery-slider"></div>
    </div>
    <div class="gallery-card-label">
      <span>${item.name}</span>
      <span>← Drag to compare →</span>
    </div>
  `;

    container.appendChild(card);

    // Set up slider interaction
    const imgArea = card.querySelector(".gallery-card-images");
    const slider = card.querySelector(".gallery-slider");
    const maskImg = card.querySelector(".mask-img");

    let isDragging = false;

    const updateSlider = (x) => {
        const rect = imgArea.getBoundingClientRect();
        let pct = ((x - rect.left) / rect.width) * 100;
        pct = Math.max(0, Math.min(100, pct));
        slider.style.left = pct + "%";
        maskImg.style.clipPath = `inset(0 0 0 ${pct}%)`;
    };

    imgArea.addEventListener("mousedown", (e) => { isDragging = true; updateSlider(e.clientX); });
    window.addEventListener("mousemove", (e) => { if (isDragging) updateSlider(e.clientX); });
    window.addEventListener("mouseup", () => { isDragging = false; });

    imgArea.addEventListener("touchstart", (e) => { isDragging = true; updateSlider(e.touches[0].clientX); }, { passive: true });
    imgArea.addEventListener("touchmove", (e) => { if (isDragging) updateSlider(e.touches[0].clientX); }, { passive: true });
    imgArea.addEventListener("touchend", () => { isDragging = false; });

    // Re-observe for scroll animation
    setTimeout(() => {
        const obs = new IntersectionObserver((entries) => {
            entries.forEach(e => { if (e.isIntersecting) e.target.classList.add("visible"); });
        }, { threshold: 0.1 });
        obs.observe(card);
    }, 0);
}

// ============================================
// UPLOAD — Drag & Drop
// ============================================
function initUpload() {
    const zone = document.getElementById("upload-zone");
    const fileInput = document.getElementById("file-input");
    const resultDiv = document.getElementById("upload-result");
    const statusDiv = document.getElementById("upload-status");
    const statusText = document.getElementById("upload-status-text");
    const resultOriginal = document.getElementById("result-original");
    const resultMask = document.getElementById("result-mask");
    const resultStats = document.getElementById("result-stats");

    // Drag events
    ["dragenter", "dragover"].forEach(evt => {
        zone.addEventListener(evt, (e) => {
            e.preventDefault();
            zone.classList.add("drag-over");
        });
    });

    ["dragleave", "drop"].forEach(evt => {
        zone.addEventListener(evt, (e) => {
            e.preventDefault();
            zone.classList.remove("drag-over");
        });
    });

    zone.addEventListener("drop", (e) => {
        const files = e.dataTransfer.files;
        if (files.length > 0) handleFileUpload(files[0]);
    });

    zone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => {
        if (fileInput.files.length > 0) handleFileUpload(fileInput.files[0]);
    });

    function handleFileUpload(file) {
        if (!file.type.startsWith("image/")) {
            alert("Please upload an image file (PNG or JPG).");
            return;
        }

        // Show original image
        const reader = new FileReader();
        reader.onload = (e) => {
            resultOriginal.src = e.target.result;

            // Try to send to backend
            sendToBackend(file, e.target.result);
        };
        reader.readAsDataURL(file);
    }

    async function sendToBackend(file, originalDataUrl) {
        statusDiv.style.display = "block";
        resultDiv.style.display = "none";
        statusText.textContent = "Sending image to model...";

        try {
            const formData = new FormData();
            formData.append("image", file);

            const response = await fetch("/predict", {
                method: "POST",
                body: formData,
            });

            if (!response.ok) throw new Error("Backend not available");

            const data = await response.json();

            // Show results
            resultMask.src = "data:image/png;base64," + data.mask_color;
            renderResultStats(resultStats, data.class_stats);
            statusDiv.style.display = "none";
            resultDiv.style.display = "block";

        } catch (err) {
            // Backend not running — show demo result
            statusText.textContent = "Backend not available. Showing demo segmentation...";
            setTimeout(() => {
                resultMask.src = generateDemoImage("mask", Math.floor(Math.random() * 6));
                renderResultStats(resultStats, generateDemoStats());
                statusDiv.style.display = "none";
                resultDiv.style.display = "block";
            }, 1500);
        }
    }

    function generateDemoStats() {
        const stats = {};
        let remaining = 100;
        CLASSES.forEach((cls, i) => {
            if (i === CLASSES.length - 1) {
                stats[cls.name] = Math.round(remaining * 10) / 10;
            } else {
                const val = Math.round(Math.random() * (remaining / (CLASSES.length - i)) * 2 * 10) / 10;
                stats[cls.name] = val;
                remaining -= val;
            }
        });
        return stats;
    }

    function renderResultStats(container, stats) {
        container.innerHTML = "<h4 style='margin-bottom:16px; font-size:0.95rem; color:var(--text-secondary)'>Class Distribution</h4>";
        CLASSES.forEach(cls => {
            const pct = stats[cls.name] || 0;
            container.innerHTML += `
        <div class="stat-bar-row">
          <span class="stat-label" style="display:flex;align-items:center;gap:6px">
            <span style="width:8px;height:8px;border-radius:2px;background:${cls.color};display:inline-block"></span>
            ${cls.name}
          </span>
          <div class="stat-bar">
            <div class="stat-bar-fill" style="width:${pct}%;background:${cls.color}"></div>
          </div>
          <span class="stat-value">${pct.toFixed(1)}%</span>
        </div>
      `;
        });
    }
}

// ============================================
// DASHBOARD — Charts
// ============================================
function initDashboardCharts() {
    initIoUChart();
    initTrainingChart();
}

function initIoUChart() {
    const ctx = document.getElementById("iou-chart");
    if (!ctx) return;

    new Chart(ctx, {
        type: "bar",
        data: {
            labels: CLASSES.map(c => c.name),
            datasets: [{
                label: "IoU Score",
                data: PLACEHOLDER_IOU,
                backgroundColor: CLASSES.map(c => c.color + "CC"),
                borderColor: CLASSES.map(c => c.color),
                borderWidth: 1,
                borderRadius: 6,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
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
                y: {
                    beginAtZero: true,
                    max: 1,
                    grid: { color: "rgba(255,255,255,0.05)" },
                    ticks: { color: "#78716c", font: { size: 11 } },
                },
                x: {
                    grid: { display: false },
                    ticks: {
                        color: "#78716c",
                        font: { size: 10 },
                        maxRotation: 45,
                    },
                },
            },
        },
    });
}

function initTrainingChart() {
    const ctx = document.getElementById("training-chart");
    if (!ctx) return;

    // Generate placeholder training curves
    const epochs = Array.from({ length: 30 }, (_, i) => i + 1);
    const lossData = epochs.map((_, i) => 2.0 * Math.exp(-0.08 * i) + 0.3 + Math.random() * 0.1);
    const miouData = epochs.map((_, i) => 0.1 + 0.5 * (1 - Math.exp(-0.1 * i)) + Math.random() * 0.03);

    new Chart(ctx, {
        type: "line",
        data: {
            labels: epochs,
            datasets: [
                {
                    label: "Loss",
                    data: lossData,
                    borderColor: "#ef4444",
                    backgroundColor: "rgba(239,68,68,0.1)",
                    fill: true,
                    tension: 0.4,
                    pointRadius: 0,
                    borderWidth: 2,
                    yAxisID: "y-loss",
                },
                {
                    label: "Mean IoU",
                    data: miouData,
                    borderColor: "#f59e0b",
                    backgroundColor: "rgba(245,158,11,0.1)",
                    fill: true,
                    tension: 0.4,
                    pointRadius: 0,
                    borderWidth: 2,
                    yAxisID: "y-miou",
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: {
                intersect: false,
                mode: "index",
            },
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
                },
            },
            scales: {
                x: {
                    title: { display: true, text: "Epoch", color: "#78716c" },
                    grid: { color: "rgba(255,255,255,0.03)" },
                    ticks: { color: "#78716c", font: { size: 11 } },
                },
                "y-loss": {
                    type: "linear",
                    position: "left",
                    title: { display: true, text: "Loss", color: "#ef4444" },
                    grid: { color: "rgba(255,255,255,0.05)" },
                    ticks: { color: "#ef4444", font: { size: 11 } },
                },
                "y-miou": {
                    type: "linear",
                    position: "right",
                    title: { display: true, text: "Mean IoU", color: "#f59e0b" },
                    grid: { display: false },
                    ticks: { color: "#f59e0b", font: { size: 11 } },
                    min: 0,
                    max: 1,
                },
            },
        },
    });
}

// ============================================
// CLASS BREAKDOWN BARS
// ============================================
function initClassBreakdown() {
    const grid = document.getElementById("breakdown-grid");
    if (!grid) return;

    CLASSES.forEach((cls, idx) => {
        const iou = PLACEHOLDER_IOU[idx];
        const row = document.createElement("div");
        row.className = "breakdown-row";
        row.innerHTML = `
      <span class="breakdown-dot" style="background:${cls.color}"></span>
      <span class="breakdown-name">${cls.name}</span>
      <div class="breakdown-bar">
        <div class="breakdown-bar-fill" style="width:0%;background:${cls.color}" data-target="${iou * 100}"></div>
      </div>
      <span class="breakdown-value">${(iou * 100).toFixed(1)}%</span>
    `;
        grid.appendChild(row);
    });

    // Animate bars on scroll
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
// UTILITY: Load real data when available
// ============================================
// When your ML friend provides real data, you can:
// 1. Drop images into frontend/assets/predictions/ and set window.__PREDICTIONS
// 2. Update PLACEHOLDER_IOU with real IoU values
// 3. Update metric card values
//
// Example — add this to a <script> in index.html before app.js:
//
//   window.__PREDICTIONS = [
//     { name: "0000060", original: "assets/predictions/0000060_orig.png", mask: "assets/predictions/0000060_pred_color.png" },
//     ...
//   ];
