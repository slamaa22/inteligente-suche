const searchForm = document.getElementById('search-form');
const searchInput = document.getElementById('search-input');
const searchBtn = document.getElementById('search-btn');
const resetBtn = document.getElementById('reset-btn');
const debugCheckbox = document.getElementById('debug-checkbox');
const statusBar = document.getElementById('status-bar');
const errorBanner = document.getElementById('error-banner');
const resultsGrid = document.getElementById('results-grid');
const apiStatusBox = document.getElementById('api-status-box');
const debugSection = document.getElementById('debug-section');
const debugTbody = document.getElementById('debug-tbody');

let hasServerKey = false;
let sessionApiKey = sessionStorage.getItem('hf_demo_key') || '';
let lastSearchPayload = null;

function formatPrice(eur) {
  return new Intl.NumberFormat('de-DE', {
    style: 'currency',
    currency: 'EUR',
  }).format(eur);
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function showError(msg) {
  if (!msg) {
    errorBanner.textContent = '';
    errorBanner.classList.add('hidden');
    return;
  }
  errorBanner.textContent = msg;
  errorBanner.classList.remove('hidden');
}

function renderApiStatus(health) {
  hasServerKey = Boolean(health.hasServerKey);
  if (hasServerKey) {
    apiStatusBox.innerHTML = `<span class="api-pill">HF API Key (.env) aktiv · ${escapeHtml(health.model)}</span>`;
    return;
  }

  apiStatusBox.innerHTML = `
    <div class="api-input-wrap">
      <input
        id="hf-key-input"
        type="password"
        placeholder="Hugging Face API Key (hf_...)"
        value="${escapeHtml(sessionApiKey)}"
      />
    </div>
  `;
  const keyInput = document.getElementById('hf-key-input');
  keyInput.addEventListener('input', (e) => {
    sessionApiKey = e.target.value.trim();
    sessionStorage.setItem('hf_demo_key', sessionApiKey);
  });
}

function renderProducts(items, isSearchResult = false) {
  if (!items || items.length === 0) {
    resultsGrid.innerHTML = '<p>Keine passenden Produkte gefunden.</p>';
    return;
  }

  resultsGrid.innerHTML = items
    .map((p) => {
      const badgeHtml = isSearchResult
        ? `<span class="badge ${p.matchType === 'direct' ? 'direct' : 'semantic'}">
             ${p.matchType === 'direct' ? 'Direkttreffer' : 'Semantisch'} · ${p.relevancePercent}%
           </span>`
        : '';

      const rawScoreHtml =
        isSearchResult && debugCheckbox.checked && typeof p.semScore === 'number'
          ? `<span class="raw-score">sem=${p.semScore.toFixed(3)} lex=${p.lexBonus.toFixed(2)}</span>`
          : '';

      return `
        <article class="card">
          <div class="card-top">
            <span class="category">${escapeHtml(p.category)}</span>
            ${badgeHtml}
          </div>
          <h3>${escapeHtml(p.name)}</h3>
          <p class="desc">${escapeHtml(p.description)}</p>
          <div class="tags">
            ${(p.tags || []).map((t) => `<span class="tag">${escapeHtml(t)}</span>`).join('')}
          </div>
          <div class="card-footer">
            <span class="price">${formatPrice(p.price)}</span>
            ${rawScoreHtml}
          </div>
        </article>
      `;
    })
    .join('');
}

function renderDebugTable(allScored) {
  if (!debugCheckbox.checked || !allScored || allScored.length === 0) {
    debugSection.classList.add('hidden');
    debugTbody.innerHTML = '';
    return;
  }

  debugSection.classList.remove('hidden');
  debugTbody.innerHTML = allScored
    .map(
      (item) => `
      <tr>
        <td>${escapeHtml(item.name)}</td>
        <td>${escapeHtml(item.category)}</td>
        <td>${item.matchType === 'direct' ? 'Direkt' : 'Semantisch'}</td>
        <td>${item.semScore.toFixed(4)}</td>
        <td>${item.lexBonus.toFixed(4)}</td>
        <td><strong>${item.combinedScore.toFixed(4)}</strong></td>
      </tr>
    `
    )
    .join('');
}

async function loadInitialCatalog() {
  showError('');
  try {
    const [healthRes, prodRes] = await Promise.all([
      fetch('/api/health'),
      fetch('/api/products'),
    ]);
    const health = await healthRes.json();
    const data = await prodRes.json();
    renderApiStatus(health);
    lastSearchPayload = null;
    statusBar.textContent = `Vorgefertigte Produkte (${data.totalCount}) – bereit für direkte Produktsuche oder ganze Sätze.`;
    renderProducts(data.products, false);
    renderDebugTable(null);
  } catch (err) {
    showError(`Fehler beim Laden des Katalogs: ${err.message}`);
  }
}

async function runSearch(query) {
  const trimmed = query.trim();
  if (!trimmed) {
    return loadInitialCatalog();
  }

  showError('');
  searchBtn.disabled = true;
  statusBar.textContent = `Suche läuft über Hugging Face API für "${trimmed}"...`;

  try {
    const res = await fetch('/api/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query: trimmed,
        apiKey: hasServerKey ? undefined : sessionApiKey,
        showAll: debugCheckbox.checked,
      }),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }

    lastSearchPayload = data;
    const modeLabel =
      data.mode === 'direct' ? 'Direkte Produktsuche' : 'Semantische Satzsuche';
    statusBar.textContent = `${data.totalCount} Treffer für "${data.query}" (${modeLabel} · Modell: ${data.model} · ${data.tookMs} ms)`;
    renderProducts(data.results, true);
    renderDebugTable(data.allScored);
  } catch (err) {
    showError(err.message);
    statusBar.textContent = 'Suche fehlgeschlagen.';
  } finally {
    searchBtn.disabled = false;
  }
}

searchForm.addEventListener('submit', (e) => {
  e.preventDefault();
  runSearch(searchInput.value);
});

resetBtn.addEventListener('click', () => {
  searchInput.value = '';
  loadInitialCatalog();
});

document.querySelectorAll('.chip').forEach((chip) => {
  chip.addEventListener('click', () => {
    const q = chip.dataset.query || '';
    searchInput.value = q;
    runSearch(q);
  });
});

debugCheckbox.addEventListener('change', () => {
  if (searchInput.value.trim()) {
    runSearch(searchInput.value);
  } else if (lastSearchPayload) {
    renderProducts(lastSearchPayload.results, true);
  }
});

loadInitialCatalog();
