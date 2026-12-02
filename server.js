import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Load .env if present (without overriding existing process.env)
function loadEnvFile(envPath) {
  if (!fs.existsSync(envPath)) return;
  const content = fs.readFileSync(envPath, 'utf8');
  for (const rawLine of content.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const eqIndex = line.indexOf('=');
    if (eqIndex === -1) continue;
    const key = line.slice(0, eqIndex).trim();
    let val = line.slice(eqIndex + 1).trim();
    if (
      (val.startsWith('"') && val.endsWith('"')) ||
      (val.startsWith("'") && val.endsWith("'"))
    ) {
      val = val.slice(1, -1);
    }
    if (!(key in process.env)) {
      process.env[key] = val;
    }
  }
}

loadEnvFile(path.join(__dirname, '.env'));

const PORT = Number(process.env.PORT || 3000);
const PRIMARY_MODEL = process.env.HF_MODEL || 'mixedbread-ai/deepset-mxbai-embed-de-large-v1';
const FALLBACK_MODEL = 'intfloat/multilingual-e5-large';

const PRODUCTS_PATH = path.join(__dirname, 'data', 'products.json');
const CACHE_DIR = path.join(__dirname, '.cache');
const CACHE_PATH = path.join(CACHE_DIR, 'embeddings.json');
const PUBLIC_DIR = path.join(__dirname, 'public');

const products = JSON.parse(fs.readFileSync(PRODUCTS_PATH, 'utf8'));

function buildProductPassage(product) {
  return `passage: ${product.name}. Kategorie: ${product.category}. Beschreibung: ${product.description} Stichworte: ${product.tags.join(', ')}.`;
}

function getCatalogHash() {
  const payload = products.map((p) => buildProductPassage(p)).join('\n');
  return crypto.createHash('sha256').update(payload).digest('hex').slice(0, 16);
}

const CATALOG_HASH = getCatalogHash();

// In-memory embedding cache: { [cacheKey]: number[][] }
let embeddingCache = {};
try {
  if (fs.existsSync(CACHE_PATH)) {
    embeddingCache = JSON.parse(fs.readFileSync(CACHE_PATH, 'utf8'));
  }
} catch {
  embeddingCache = {};
}

function saveEmbeddingCache() {
  try {
    if (!fs.existsSync(CACHE_DIR)) {
      fs.mkdirSync(CACHE_DIR, { recursive: true });
    }
    fs.writeFileSync(CACHE_PATH, JSON.stringify(embeddingCache));
  } catch (err) {
    console.warn('Warnung: Embedding-Cache konnte nicht gespeichert werden:', err.message);
  }
}

function normalizeVector(vec) {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    sumSq += vec[i] * vec[i];
  }
  const norm = Math.sqrt(sumSq) || 1;
  return vec.map((v) => v / norm);
}

function meanPool(tokenMatrix) {
  if (!Array.isArray(tokenMatrix) || tokenMatrix.length === 0) {
    throw new Error('Unerwartetes leeres Token-Embedding von Hugging Face.');
  }
  const dim = tokenMatrix[0].length;
  const out = new Array(dim).fill(0);
  for (const tokenVec of tokenMatrix) {
    for (let i = 0; i < dim; i++) {
      out[i] += tokenVec[i];
    }
  }
  for (let i = 0; i < dim; i++) {
    out[i] /= tokenMatrix.length;
  }
  return out;
}

function parseEmbeddingsResponse(data, expectedCount) {
  if (!Array.isArray(data) || data.length === 0) {
    throw new Error('Ungültige Antwort von Hugging Face (kein Array).');
  }
  // 1D: single vector when expectedCount === 1
  if (typeof data[0] === 'number') {
    return [normalizeVector(data)];
  }
  // 2D: either batch of vectors (data.length === expectedCount && typeof data[0][0] === 'number')
  // or token matrix for single input (expectedCount === 1 && data.length > 1)
  if (typeof data[0][0] === 'number') {
    if (expectedCount === 1 && data.length > 1) {
      return [normalizeVector(meanPool(data))];
    }
    return data.map(normalizeVector);
  }
  // 3D: batch of token matrices
  if (Array.isArray(data[0][0]) && typeof data[0][0][0] === 'number') {
    return data.map((matrix) => normalizeVector(meanPool(matrix)));
  }
  throw new Error('Unbekanntes Embedding-Format von Hugging Face erhalten.');
}

async function fetchEmbeddingsForModel(model, texts, apiKey, retryOnLoading = true) {
  const url = `https://router.huggingface.co/hf-inference/models/${model}/pipeline/feature-extraction`;

  const response = await fetch(url, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${apiKey}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      inputs: texts,
      truncate: true,
    }),
  });

  if (response.status === 503 && retryOnLoading) {
    let waitMs = 3500;
    try {
      const info = await response.json();
      if (typeof info?.estimated_time === 'number') {
        waitMs = Math.min(Math.max(info.estimated_time * 1000, 1500), 8000);
      }
    } catch {
      // ignore parse errors
    }
    await new Promise((resolve) => setTimeout(resolve, waitMs));
    return fetchEmbeddingsForModel(model, texts, apiKey, false);
  }

  if (!response.ok) {
    const errText = await response.text().catch(() => '');
    const err = new Error(
      `Hugging Face API Fehler (${response.status}): ${errText.slice(0, 260) || response.statusText}`
    );
    err.status = response.status;
    throw err;
  }

  const json = await response.json();
  return parseEmbeddingsResponse(json, texts.length);
}

async function getEmbeddings(texts, apiKey, preferredModel = PRIMARY_MODEL) {
  try {
    const vectors = await fetchEmbeddingsForModel(preferredModel, texts, apiKey);
    return { model: preferredModel, vectors };
  } catch (err) {
    // Do not fall back on auth/rate-limit errors
    if (err.status === 401 || err.status === 403 || err.status === 429) {
      throw err;
    }
    if (preferredModel !== FALLBACK_MODEL) {
      const vectors = await fetchEmbeddingsForModel(FALLBACK_MODEL, texts, apiKey);
      return { model: FALLBACK_MODEL, vectors };
    }
    throw err;
  }
}

async function getCatalogEmbeddings(apiKey, model) {
  const cacheKey = `${model}::${CATALOG_HASH}`;
  if (Array.isArray(embeddingCache[cacheKey]) && embeddingCache[cacheKey].length === products.length) {
    return { model, vectors: embeddingCache[cacheKey], fromCache: true };
  }

  const passages = products.map(buildProductPassage);
  const { model: usedModel, vectors } = await getEmbeddings(passages, apiKey, model);
  const usedKey = `${usedModel}::${CATALOG_HASH}`;
  embeddingCache[usedKey] = vectors;
  saveEmbeddingCache();
  return { model: usedModel, vectors, fromCache: false };
}

function cosineSimilarity(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
  }
  return dot;
}

const STOPWORDS = new Set([
  'der', 'die', 'das', 'den', 'dem', 'des', 'ein', 'eine', 'einen', 'einem', 'einer',
  'fuer', 'für', 'fuers', 'fürs', 'und', 'oder', 'mit', 'von', 'vom', 'zum', 'zur', 'im', 'in', 'am',
  'an', 'auf', 'aus', 'bei', 'ich', 'wir', 'du', 'ihr', 'mir', 'mich', 'suche',
  'brauche', 'moechte', 'möchte', 'will', 'wollen', 'kann', 'man', 'sich', 'alles',
  'etwas', 'gute', 'guter', 'gutes', 'guenstig', 'günstig', 'teile', 'sachen', 'dinge',
  'ausruestung', 'ausrüstung', 'produkt', 'produkte', 'artikel', 'kaufen'
]);

function normalizeText(str) {
  return str
    .toLowerCase()
    .replace(/ä/g, 'ae')
    .replace(/ö/g, 'oe')
    .replace(/ü/g, 'ue')
    .replace(/ß/g, 'ss')
    .replace(/[^a-z0-9]+/g, ' ')
    .trim();
}

function normalizePlain(str) {
  return str
    .toLowerCase()
    .replace(/ä/g, 'a')
    .replace(/ö/g, 'o')
    .replace(/ü/g, 'u')
    .replace(/ß/g, 'ss')
    .replace(/[^a-z0-9]+/g, ' ')
    .trim();
}

function tokenize(str) {
  const norm = normalizeText(str);
  if (!norm) return [];
  return norm.split(/\s+/).filter((t) => t.length >= 2 && !STOPWORDS.has(t));
}

function stemGermanToken(tok) {
  let t = tok;
  if (t.length <= 4) return t;
  for (const suffix of ['ern', 'en', 'er', 'es', 'e', 'n', 's']) {
    if (t.endsWith(suffix) && t.length - suffix.length >= 4) {
      t = t.slice(0, t.length - suffix.length);
      break;
    }
  }
  return t;
}

function normalizeStem(tok) {
  return stemGermanToken(normalizeText(tok)).replace(/aeu/g, 'au');
}

function tokenMatchesWordList(tok, words) {
  const tokPlain = normalizePlain(tok);
  const tokStem = normalizeStem(tok);
  const tokPlainStem = stemGermanToken(tokPlain);

  return words.some((w) => {
    if (w.length < 2) return false;
    const wPlain = normalizePlain(w);
    const wStem = normalizeStem(w);
    const wPlainStem = stemGermanToken(wPlain);
    return (
      w === tok ||
      wPlain === tokPlain ||
      wStem === tokStem ||
      wPlainStem === tokPlainStem ||
      (tokStem.length >= 5 &&
        wStem.length >= 5 &&
        (wStem.startsWith(tokStem) || tokStem.startsWith(wStem)))
    );
  });
}

function computeLexicalMetrics(query, product) {
  const qNorm = normalizeText(query);
  const qPlain = normalizePlain(query);
  const nameNorm = normalizeText(product.name);
  const namePlain = normalizePlain(product.name);
  const catNorm = normalizeText(product.category);
  const tagsNorm = product.tags.map(normalizeText);
  const descNorm = normalizeText(product.description);

  const nameWords = nameNorm.split(/\s+/).filter(Boolean);
  const tagWords = tagsNorm.join(' ').split(/\s+/).filter(Boolean);
  const catWords = catNorm.split(/\s+/).filter(Boolean);
  const descWords = descNorm.split(/\s+/).filter(Boolean);

  const queryTokens = tokenize(query);
  const nameExactSubstring =
    qNorm.length >= 3 && (nameNorm.includes(qNorm) || namePlain.includes(qPlain));

  let nameTokenHits = 0;
  let tagTokenHits = 0;
  let descTokenHits = 0;

  for (const tok of queryTokens) {
    if (tokenMatchesWordList(tok, nameWords)) {
      nameTokenHits++;
    } else if (tokenMatchesWordList(tok, tagWords) || tokenMatchesWordList(tok, catWords)) {
      tagTokenHits++;
    } else if (tokenMatchesWordList(tok, descWords)) {
      descTokenHits++;
    }
  }

  const nameCoverage = queryTokens.length > 0 ? nameTokenHits / queryTokens.length : 0;
  const tagCoverage = queryTokens.length > 0 ? tagTokenHits / queryTokens.length : 0;
  const descCoverage = queryTokens.length > 0 ? descTokenHits / queryTokens.length : 0;

  // Direct hit if query matches product name (including German plural/stem like Prozessoren -> Prozessor)
  // or a single-word query directly matches a primary product tag
  const isDirectHit =
    nameExactSubstring ||
    (queryTokens.length > 0 && nameCoverage >= 0.65 && queryTokens.length <= 4) ||
    (queryTokens.length === 1 && tagTokenHits === 1);

  const lexBonus =
    (nameExactSubstring ? 0.25 : 0) +
    nameCoverage * 0.16 +
    tagCoverage * 0.05 +
    descCoverage * 0.015;

  return {
    isDirectHit,
    nameExactSubstring,
    nameCoverage,
    lexBonus,
  };
}

function rankAndFilterProducts(query, queryVector, catalogVectors) {
  const scored = products.map((product, idx) => {
    const semScore = cosineSimilarity(queryVector, catalogVectors[idx]);
    const lex = computeLexicalMetrics(query, product);
    const combinedScore = semScore + lex.lexBonus;

    return {
      ...product,
      semScore,
      lexBonus: lex.lexBonus,
      combinedScore,
      isDirectHit: lex.isDirectHit,
      matchType: lex.isDirectHit ? 'direct' : 'semantic',
    };
  });

  scored.sort((a, b) => b.combinedScore - a.combinedScore);

  const directHits = scored.filter((item) => item.isDirectHit);
  const semSorted = [...scored].sort((a, b) => b.semScore - a.semScore);
  const semValues = semSorted.map((item) => item.semScore);
  const topSem = semValues[0];
  const meanSem = semValues.reduce((acc, v) => acc + v, 0) / semValues.length;
  const variance =
    semValues.reduce((acc, v) => acc + (v - meanSem) ** 2, 0) / semValues.length;
  const stdSem = Math.sqrt(variance);

  // Baseline adaptive cutoff for semantic queries
  let semThreshold = Math.max(topSem - 0.062, meanSem + 0.35 * stdSem);

  // Detect a sharp semantic cliff in top candidates (e.g. single-intent query vs multi-part query)
  for (let i = 0; i < Math.min(5, semSorted.length - 1); i++) {
    const gap = semSorted[i].semScore - semSorted[i + 1].semScore;
    if (gap >= 0.024 && semSorted[i + 1].semScore < topSem - 0.025) {
      semThreshold = Math.max(semThreshold, semSorted[i].semScore - 0.001);
      break;
    }
  }

  let mode = 'semantic';
  let filtered;

  if (directHits.length > 0) {
    mode = 'direct';
    const directIds = new Set(directHits.map((d) => d.id));
    filtered = scored.filter(
      (item) =>
        directIds.has(item.id) ||
        (item.semScore >= topSem - 0.015 && item.semScore >= semThreshold)
    );
  } else {
    filtered = scored.filter((item) => item.semScore >= semThreshold);
    if (filtered.length === 0 && scored.length > 0) {
      filtered = [scored[0]];
    }
    if (filtered.length > 10) {
      filtered = filtered.slice(0, 10);
    }
  }

  // Normalize display relevance percentage relative to cosine similarity band
  const minBand = Math.min(meanSem - stdSem, 0.65);
  const maxBand = Math.max(topSem, 0.82);
  const toPercent = (item) => {
    if (item.isDirectHit) {
      return Math.min(99, Math.max(88, Math.round(item.combinedScore * 88)));
    }
    const norm = (item.semScore - minBand) / Math.max(0.08, maxBand - minBand);
    return Math.min(98, Math.max(40, Math.round(45 + norm * 52)));
  };

  const formatItem = (item) => ({
    id: item.id,
    name: item.name,
    category: item.category,
    price: item.price,
    description: item.description,
    tags: item.tags,
    matchType: item.matchType,
    relevancePercent: toPercent(item),
    semScore: Number(item.semScore.toFixed(4)),
    lexBonus: Number(item.lexBonus.toFixed(4)),
    combinedScore: Number(item.combinedScore.toFixed(4)),
  });

  return {
    mode,
    semThreshold: Number(semThreshold.toFixed(4)),
    results: filtered.map(formatItem),
    allScored: scored.map(formatItem),
  };
}

function sendJson(res, status, data) {
  const body = JSON.stringify(data);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
  });
  res.end(body);
}

function readJsonBody(req, maxBytes = 64 * 1024) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > maxBytes) {
        reject(Object.assign(new Error('Request-Body zu groß'), { status: 413 }));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      try {
        const raw = Buffer.concat(chunks).toString('utf8');
        resolve(raw ? JSON.parse(raw) : {});
      } catch {
        reject(Object.assign(new Error('Ungültiges JSON'), { status: 400 }));
      }
    });
    req.on('error', reject);
  });
}

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
};

function serveStatic(reqPath, res) {
  const cleanPath = reqPath === '/' ? '/index.html' : reqPath;
  const resolved = path.resolve(PUBLIC_DIR, `.${cleanPath}`);
  if (!resolved.startsWith(PUBLIC_DIR)) {
    res.writeHead(403);
    res.end('Forbidden');
    return;
  }
  if (!fs.existsSync(resolved) || fs.statSync(resolved).isDirectory()) {
    res.writeHead(404);
    res.end('Not found');
    return;
  }
  const ext = path.extname(resolved);
  res.writeHead(200, { 'Content-Type': MIME_TYPES[ext] || 'application/octet-stream' });
  fs.createReadStream(resolved).pipe(res);
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, `http://${req.headers.host || 'localhost'}`);

    if (req.method === 'GET' && url.pathname === '/api/health') {
      const hasServerKey = Boolean(process.env.HF_API_KEY && process.env.HF_API_KEY.trim());
      return sendJson(res, 200, {
        ok: true,
        hasServerKey,
        model: PRIMARY_MODEL,
        productCount: products.length,
        cachedModels: Object.keys(embeddingCache).filter((k) => k.endsWith(`::${CATALOG_HASH}`)),
      });
    }

    if (req.method === 'GET' && url.pathname === '/api/products') {
      return sendJson(res, 200, {
        totalCount: products.length,
        products,
      });
    }

    if (req.method === 'POST' && url.pathname === '/api/search') {
      const started = Date.now();
      const body = await readJsonBody(req);
      const query = typeof body.query === 'string' ? body.query.trim() : '';
      const showAll = Boolean(body.showAll);

      if (!query) {
        return sendJson(res, 200, {
          query: '',
          mode: 'all',
          model: PRIMARY_MODEL,
          tookMs: Date.now() - started,
          totalCount: products.length,
          results: products,
        });
      }

      const apiKey = (process.env.HF_API_KEY || body.apiKey || '').trim();
      if (!apiKey) {
        return sendJson(res, 400, {
          error:
            'Kein Hugging Face API Key vorhanden. Bitte in .env (HF_API_KEY=...) hinterlegen oder oben im Demo-Feld eingeben.',
        });
      }

      // 1) Get or compute cached product embeddings
      const catalog = await getCatalogEmbeddings(apiKey, PRIMARY_MODEL);

      // 2) Embed the user query using the same model
      const queryRes = await getEmbeddings([`query: ${query}`], apiKey, catalog.model);
      const queryVector = queryRes.vectors[0];

      // If fallback model was used on query, ensure catalog matches that model
      const activeCatalog =
        queryRes.model === catalog.model
          ? catalog
          : await getCatalogEmbeddings(apiKey, queryRes.model);

      // 3) Rank & filter
      const ranked = rankAndFilterProducts(query, queryVector, activeCatalog.vectors);

      return sendJson(res, 200, {
        query,
        mode: ranked.mode,
        model: activeCatalog.model,
        catalogFromCache: activeCatalog.fromCache,
        semThreshold: ranked.semThreshold,
        tookMs: Date.now() - started,
        totalCount: ranked.results.length,
        results: ranked.results,
        ...(showAll ? { allScored: ranked.allScored } : {}),
      });
    }

    if (req.method === 'GET') {
      return serveStatic(url.pathname, res);
    }

    res.writeHead(405);
    res.end('Method Not Allowed');
  } catch (err) {
    const status = err.status && err.status >= 400 && err.status < 600 ? err.status : 500;
    sendJson(res, status, {
      error: err.message || 'Interner Serverfehler',
    });
  }
});

server.listen(PORT, () => {
  console.log(`Intelligente Suche Demo läuft auf http://localhost:${PORT}`);
});
