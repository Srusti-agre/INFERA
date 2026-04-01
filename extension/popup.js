// ── Config ──────────────────────────────────────────────────────────────────
const BACKEND_URL = 'http://localhost:8000'; // Change to your deployed backend URL

// ── DOM refs ────────────────────────────────────────────────────────────────
const siteEl   = document.getElementById('current-site');
const btn      = document.getElementById('fetch-button');
const statusEl = document.getElementById('status');
const resultsEl = document.getElementById('results');
const dot      = document.getElementById('hdr-dot');

// ── Platform detection ───────────────────────────────────────────────────────
const URL_PATTERNS = [
  { key: 'instagram', pattern: /https?:\/\/(www\.)?instagram\.com\/([^/?#]+)/i },
  { key: 'facebook',  pattern: /https?:\/\/(www\.)?facebook\.com\/([^/?#]+)/i  },
  { key: 'twitter',   pattern: /https?:\/\/(www\.)?twitter\.com\/([^/?#]+)/i   },
  { key: 'x',         pattern: /https?:\/\/(www\.)?x\.com\/([^/?#]+)/i         },
  { key: 'linkedin',  pattern: /https?:\/\/(www\.)?linkedin\.com\/in\/([^/?#]+)/i },
];

const SKIP_USERNAMES = new Set([
  'explore', 'accounts', 'direct', 'stories', 'reels',
  'home', 'login', 'signup', 'p', 'tv',
]);

function detectPlatformAndUsername(url) {
  for (const { key, pattern } of URL_PATTERNS) {
    const m = url.match(pattern);
    if (m && m[2] && !SKIP_USERNAMES.has(m[2].toLowerCase())) {
      return { platform: key, username: m[2] };
    }
  }
  return null;
}

// ── Init ─────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  chrome.tabs.query({ active: true, currentWindow: true }, ([tab]) => {
    const info = detectPlatformAndUsername(tab.url);

    if (info) {
      dot.classList.add('active');
      siteEl.innerHTML = `
        <div class="profile-card">
          <div class="profile-row">
            <span class="profile-label">Platform</span>
            <span class="platform-tag">${info.platform.toUpperCase()}</span>
          </div>
          <div class="profile-row">
            <span class="profile-label">Username</span>
            <span class="profile-value">@${info.username}</span>
          </div>
        </div>
      `;
      btn.disabled = false;
      btn.addEventListener('click', () => runAnalysis(info.platform, info.username));
    } else {
      siteEl.innerHTML = `
        <div class="no-platform">
          Visit a profile on Instagram, Facebook,<br>
          Twitter/X, or LinkedIn to analyse it.<br><br>
          <a href="https://imposter-r3q6.onrender.com" target="_blank">
            Open full dashboard ↗
          </a>
        </div>
      `;
    }
  });
});

// ── Run analysis ──────────────────────────────────────────────────────────────
async function runAnalysis(platform, username) {
  btn.disabled = true;
  btn.textContent = 'Analysing…';
  resultsEl.innerHTML = '';

  showStatus('loading', 'Fetching profile data…');

  try {
    // Step 1: Fetch raw profile from existing scraper API
    const scraperRes = await sendToBackground('fetchUserDetails', { platform, username });

    if (!scraperRes.success) throw new Error(scraperRes.error || 'Scraper failed');

    const profileData = scraperRes.data?.data?.ProfileInfo ?? scraperRes.data ?? {};

    showStatus('loading', 'Running ML analysis…');

    // Step 2: Send to Django backend for ML prediction
    const analyseRes = await fetch(`${BACKEND_URL}/api/analyse/`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ platform, username, profile_data: profileData }),
    });

    if (!analyseRes.ok) throw new Error(`Backend error: ${analyseRes.status}`);

    const analysis = await analyseRes.json();

    hideStatus();
    renderResults(analysis, profileData);

  } catch (err) {
    showStatus('error', err.message || 'Something went wrong. Please try again.');
    dot.classList.remove('active');
    dot.classList.add('danger');
  } finally {
    btn.disabled = false;
    btn.innerHTML = `
      <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
        <circle cx="7" cy="7" r="6" stroke="currentColor" stroke-width="1.4"/>
        <path d="M5 7H9M7 5L9 7L7 9" stroke="currentColor" stroke-width="1.4"
              stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      Analyse Again
    `;
  }
}

// ── Render results ────────────────────────────────────────────────────────────
function renderResults(analysis, profileData) {
  const p   = analysis.prediction ?? {};
  const isFake = p.is_fake;
  const conf   = Math.round((p.confidence ?? 0) * 100);
  const risk   = p.risk_level ?? 'Low';

  const verdictClass = isFake ? 'fake' : 'real';
  const verdictIcon  = isFake ? '⚠' : '✓';
  const verdictText  = isFake ? 'FAKE ACCOUNT' : 'REAL ACCOUNT';
  const verdictSub   = isFake
    ? `${Math.round((p.fake_probability ?? 0) * 100)}% probability of being fake`
    : `${Math.round((p.real_probability ?? 0) * 100)}% probability of being real`;

  resultsEl.innerHTML = '';

  // Verdict card
  const verdict = document.createElement('div');
  verdict.className = `verdict-card ${verdictClass}`;
  verdict.innerHTML = `
    <div class="verdict-icon">${verdictIcon}</div>
    <div class="verdict-label">${verdictText}</div>
    <div class="verdict-sub">${verdictSub}</div>
  `;
  resultsEl.appendChild(verdict);

  // Risk row
  const riskRow = document.createElement('div');
  riskRow.className = 'risk-row';
  riskRow.innerHTML = `
    <span class="risk-label">Risk Level</span>
    <span class="risk-badge ${risk}">${risk.toUpperCase()}</span>
  `;
  resultsEl.appendChild(riskRow);

  // Confidence bar
  const confBlock = document.createElement('div');
  confBlock.className = 'conf-block';
  confBlock.innerHTML = `
    <div class="conf-header">
      <span class="conf-title">Model Confidence</span>
      <span class="conf-pct">${conf}%</span>
    </div>
    <div class="conf-track">
      <div class="conf-fill" style="width:0%"></div>
    </div>
  `;
  resultsEl.appendChild(confBlock);
  // Animate bar
  setTimeout(() => {
    confBlock.querySelector('.conf-fill').style.width = conf + '%';
  }, 50);

  // Profile info
  const DISPLAY_KEYS = {
    username:      'Username',
    full_name:     'Full Name',
    followers:     'Followers',
    following:     'Following',
    posts:         'Posts',
    is_verified:   'Verified',
    is_private:    'Private',
    biography:     'Bio',
  };
  const rows = Object.entries(DISPLAY_KEYS)
    .map(([k, label]) => {
      const val = profileData[k];
      if (val === undefined || val === null || val === '') return '';
      return `
        <div class="info-row">
          <span class="info-key">${label}</span>
          <span class="info-val">${String(val)}</span>
        </div>
      `;
    }).join('');

  if (rows.replace(/\s/g, '')) {
    const infoBlock = document.createElement('div');
    infoBlock.className = 'info-block';
    infoBlock.innerHTML = `
      <div class="info-block-title">Profile Details</div>
      ${rows}
    `;
    resultsEl.appendChild(infoBlock);
  }
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function sendToBackground(action, payload) {
  return new Promise((resolve) => {
    chrome.runtime.sendMessage({ action, ...payload }, (resp) => {
      resolve(resp ?? { success: false, error: 'No response from background' });
    });
  });
}

function showStatus(type, msg) {
  statusEl.className = `status-msg ${type}`;
  if (type === 'loading') {
    statusEl.innerHTML = `
      <div class="scan-ring" style="width:14px;height:14px;border-width:1.5px"></div>
      ${msg}
    `;
  } else {
    statusEl.textContent = msg;
  }
  statusEl.style.display = type === 'loading' ? 'flex' : 'block';
}

function hideStatus() {
  statusEl.style.display = 'none';
}
