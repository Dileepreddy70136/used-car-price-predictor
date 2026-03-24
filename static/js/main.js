/**
 * Used Car Price Prediction — Main JavaScript
 * Handles form interactions, AJAX predictions, dark mode, and dynamic UI
 */

document.addEventListener('DOMContentLoaded', () => {
    initThemeToggle();
    initBrandModelDependency();
    initFormValidation();
    initAjaxPrediction();
    initAnimations();
    initNumberFormatting();
});

// ── Theme Toggle ──────────────────────────────────────────────
function initThemeToggle() {
    const toggle = document.getElementById('themeToggle');
    if (!toggle) return;

    const savedTheme = localStorage.getItem('theme') || 'dark';
    document.documentElement.setAttribute('data-theme', savedTheme);
    updateThemeIcon(toggle, savedTheme);

    toggle.addEventListener('click', () => {
        const current = document.documentElement.getAttribute('data-theme');
        const next = current === 'dark' ? 'light' : 'dark';
        document.documentElement.setAttribute('data-theme', next);
        localStorage.setItem('theme', next);
        updateThemeIcon(toggle, next);
    });
}

function updateThemeIcon(btn, theme) {
    btn.innerHTML = theme === 'dark' ? '☀️' : '🌙';
    btn.title = theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode';
}

// ── Brand-Model Dependency ────────────────────────────────────
function initBrandModelDependency() {
    const brandSelect = document.getElementById('brand');
    const modelSelect = document.getElementById('model');
    if (!brandSelect || !modelSelect) return;

    brandSelect.addEventListener('change', async () => {
        const brand = brandSelect.value;
        if (!brand) {
            modelSelect.innerHTML = '<option value="">Select Model</option>';
            return;
        }

        modelSelect.innerHTML = '<option value="">Loading...</option>';
        modelSelect.disabled = true;

        try {
            const response = await fetch(`/api/brands/${encodeURIComponent(brand)}/models`);
            const data = await response.json();

            modelSelect.innerHTML = '<option value="">Select Model</option>';
            data.models.forEach(model => {
                const opt = document.createElement('option');
                opt.value = model;
                opt.textContent = model;
                modelSelect.appendChild(opt);
            });
        } catch (err) {
            console.error('Error loading models:', err);
            modelSelect.innerHTML = '<option value="">Error loading models</option>';
        }

        modelSelect.disabled = false;
    });
}

// ── Form Validation ───────────────────────────────────────────
function initFormValidation() {
    const form = document.getElementById('predictionForm');
    if (!form) return;

    const inputs = form.querySelectorAll('.form-control, .form-select');
    inputs.forEach(input => {
        input.addEventListener('blur', () => validateField(input));
        input.addEventListener('input', () => {
            if (input.classList.contains('is-invalid')) {
                validateField(input);
            }
        });
    });
}

function validateField(input) {
    const value = input.value.trim();
    if (input.required && !value) {
        input.classList.add('is-invalid');
        input.classList.remove('is-valid');
        return false;
    }
    if (input.type === 'number') {
        const num = parseFloat(value);
        const min = parseFloat(input.min);
        const max = parseFloat(input.max);
        if (isNaN(num) || (min && num < min) || (max && num > max)) {
            input.classList.add('is-invalid');
            input.classList.remove('is-valid');
            return false;
        }
    }
    input.classList.remove('is-invalid');
    input.classList.add('is-valid');
    return true;
}

// ── AJAX Prediction ───────────────────────────────────────────
function initAjaxPrediction() {
    const form = document.getElementById('predictionForm');
    const resultContainer = document.getElementById('ajaxResult');
    if (!form || !resultContainer) return;

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        // Validate all fields
        const inputs = form.querySelectorAll('[required]');
        let isValid = true;
        inputs.forEach(input => {
            if (!validateField(input)) isValid = false;
        });
        if (!isValid) return;

        // Show loading
        showLoading();

        const formData = new FormData(form);
        const data = {};
        formData.forEach((value, key) => data[key] = value);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data)
            });

            const result = await response.json();

            if (result.error) {
                showError(result.error);
            } else {
                displayResult(result, resultContainer);
            }
        } catch (err) {
            showError('Prediction failed. Please try again.');
            console.error('Prediction error:', err);
        }

        hideLoading();
    });
}

function displayResult(result, container) {
    const priceFormatted = new Intl.NumberFormat('en-IN', {
        style: 'currency',
        currency: 'INR',
        maximumFractionDigits: 0
    }).format(result.price);

    container.innerHTML = `
        <div class="result-card animate-scale-in">
            <div style="margin-bottom: 0.5rem;">
                <span class="metric-badge good">✓ Prediction Complete</span>
            </div>
            <h3 style="color: var(--text-secondary); font-weight: 500; font-size: 1rem; margin-bottom: 0.25rem;">
                Estimated Price
            </h3>
            <div class="price-display">${priceFormatted}</div>
            <div class="price-lakhs">≈ ₹${result.price_lakhs} Lakhs</div>
            
            <div class="confidence-bar">
                <div class="confidence-fill" style="width: 0%" id="confidenceFill"></div>
            </div>
            <div class="confidence-text">
                Confidence: <strong>${result.confidence}%</strong> | 
                Model: <strong>${result.model_used}</strong>
            </div>
            
            <div class="detail-grid" style="text-align: left; margin-top: 2rem;">
                <div class="detail-item">
                    <div class="label">Brand</div>
                    <div class="value">${result.input.brand}</div>
                </div>
                <div class="detail-item">
                    <div class="label">Model</div>
                    <div class="value">${result.input.model}</div>
                </div>
                <div class="detail-item">
                    <div class="label">Year</div>
                    <div class="value">${result.input.year}</div>
                </div>
                <div class="detail-item">
                    <div class="label">Fuel</div>
                    <div class="value">${result.input.fuel_type}</div>
                </div>
                <div class="detail-item">
                    <div class="label">Transmission</div>
                    <div class="value">${result.input.transmission}</div>
                </div>
                <div class="detail-item">
                    <div class="label">Km Driven</div>
                    <div class="value">${parseInt(result.input.km_driven).toLocaleString('en-IN')} km</div>
                </div>
                <div class="detail-item">
                    <div class="label">Engine</div>
                    <div class="value">${result.input.engine_cc} CC</div>
                </div>
                <div class="detail-item">
                    <div class="label">Location</div>
                    <div class="value">${result.input.location}</div>
                </div>
            </div>
            
            <div style="margin-top: 1.5rem; display: flex; gap: 0.75rem; justify-content: center; flex-wrap: wrap;">
                <button onclick="window.scrollTo({top: 0, behavior: 'smooth'})" class="btn-outline-accent">
                    ↑ New Prediction
                </button>
                <a href="/history" class="btn-glass">📋 View History</a>
                <a href="/visualizations" class="btn-glass">📊 Analytics</a>
            </div>
        </div>
    `;

    container.scrollIntoView({ behavior: 'smooth', block: 'center' });

    // Animate confidence bar
    setTimeout(() => {
        const fill = document.getElementById('confidenceFill');
        if (fill) fill.style.width = result.confidence + '%';
    }, 300);
}

// ── Loading State ─────────────────────────────────────────────
function showLoading() {
    let overlay = document.getElementById('loadingOverlay');
    if (!overlay) {
        overlay = document.createElement('div');
        overlay.id = 'loadingOverlay';
        overlay.className = 'loading-overlay';
        overlay.innerHTML = `
            <div class="spinner"></div>
            <p>Analyzing car details...</p>
        `;
        document.body.appendChild(overlay);
    }
    setTimeout(() => overlay.classList.add('active'), 10);
}

function hideLoading() {
    const overlay = document.getElementById('loadingOverlay');
    if (overlay) {
        overlay.classList.remove('active');
        setTimeout(() => overlay.remove(), 300);
    }
}

function showError(message) {
    hideLoading();
    const container = document.getElementById('ajaxResult');
    if (container) {
        container.innerHTML = `
            <div class="alert alert-danger alert-glass animate-fade-up">
                ⚠️ ${message}
            </div>
        `;
    }
}

// ── Animations ────────────────────────────────────────────────
function initAnimations() {
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('animate-fade-up');
                observer.unobserve(entry.target);
            }
        });
    }, { threshold: 0.1 });

    document.querySelectorAll('.card-glass, .viz-card, .stat-card').forEach(el => {
        el.style.opacity = '0';
        observer.observe(el);
    });
}

// ── Number Formatting ─────────────────────────────────────────
function initNumberFormatting() {
    const kmInput = document.getElementById('km_driven');
    if (kmInput) {
        kmInput.addEventListener('input', (e) => {
            let val = e.target.value.replace(/[^\d]/g, '');
            e.target.value = val;
        });
    }
}

// ── Price Trend Chart (for visualizations page) ────────────────
async function loadPriceTrend(brand = '') {
    const container = document.getElementById('trendChart');
    if (!container) return;

    try {
        let url = '/api/trend';
        if (brand) url += `?brand=${encodeURIComponent(brand)}`;

        const response = await fetch(url);
        const data = await response.json();

        if (data.trend && data.trend.length > 0) {
            renderTrend(data.trend, container, data.brand);
        }
    } catch (err) {
        console.error('Error loading trend:', err);
    }
}

function renderTrend(trend, container, brand) {
    const maxPrice = Math.max(...trend.map(t => t.avg_price));
    const chartHeight = 250;

    let barsHtml = trend.map((t, i) => {
        const height = (t.avg_price / maxPrice) * chartHeight;
        const priceInLakhs = (t.avg_price / 100000).toFixed(1);
        return `
            <div style="display: flex; flex-direction: column; align-items: center; gap: 4px; flex: 1;">
                <span style="font-size: 0.7rem; color: var(--text-muted);">₹${priceInLakhs}L</span>
                <div style="width: 80%; height: ${height}px; background: var(--accent-gradient); 
                     border-radius: 4px 4px 0 0; transition: all 0.5s ease ${i * 0.05}s;
                     min-height: 4px;"></div>
                <span style="font-size: 0.75rem; color: var(--text-secondary); font-weight: 500;">${t.Year}</span>
            </div>
        `;
    }).join('');

    container.innerHTML = `
        <div style="padding: 1.5rem;">
            <h4 style="margin-bottom: 1rem; font-size: 1.1rem;">
                Price Trend: ${brand}
            </h4>
            <div style="display: flex; align-items: flex-end; gap: 2px; height: ${chartHeight + 50}px; padding: 10px 0;">
                ${barsHtml}
            </div>
        </div>
    `;
}

// ── Utility ───────────────────────────────────────────────────
function formatINR(amount) {
    return new Intl.NumberFormat('en-IN', {
        style: 'currency',
        currency: 'INR',
        maximumFractionDigits: 0
    }).format(amount);
}
