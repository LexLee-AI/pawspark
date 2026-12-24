/* PawSpark — all product logic, no server, no dependencies. */
(() => {
  'use strict';

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const money = (n) => (Number.isFinite(n) ? n : 0).toLocaleString('en-US', { style: 'currency', currency: 'USD' });
  const pct = (n) => `${Math.round(n * 100)}%`;
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  const store = {
    get(key, fallback) {
      try { const raw = localStorage.getItem(key); return raw ? JSON.parse(raw) : fallback; }
      catch { return fallback; }
    },
    set(key, value) {
      try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* private mode / file:// */ }
    },
    del(key) { try { localStorage.removeItem(key); } catch { /* noop */ } }
  };

  const SAMPLES = {
    '03bf614bc238fdac0d612cdd149b14fa': { name: 'Piggy', score: 54 },
    '4b22a815aecff494a98e915b3ffbed2f': { name: 'Max', score: 100 },
    'e14a2b3505c036b96f80133889505d7b': { name: 'Chelsea', score: 89 },
    'eabd6d70802942f789961c14c64de571': { name: 'Collage', score: 15 }
  };
  const DEFAULT_SAMPLE = '03bf614bc238fdac0d612cdd149b14fa';
  const RMSE = 18.7;
  const LEDGER_KEY = 'pawspark_ledger_v1';
  const MAX_FILE_BYTES = 12 * 1024 * 1024;

  const FLAG_DEFS = [
    { key: 'SubjectFocus', label: 'Subject focus', good: true,
      low: 'Make one pet the clear subject; simplify the background.', high: 'The main subject reads clearly.' },
    { key: 'Eyes', label: 'Eyes', good: true,
      low: 'Get both eyes open and visible; shoot at eye level.', high: 'Eyes are visible.' },
    { key: 'Face', label: 'Face', good: true,
      low: 'Turn the pet toward the camera so its face is clear.', high: 'Face is visible.' },
    { key: 'Near', label: 'Near', good: true,
      low: 'Move closer so the pet fills more of the frame.', high: 'The pet fills the frame.' },
    { key: 'Action', label: 'Action', good: true,
      low: 'Catch a natural action: a run, a stretch, a head tilt.', high: 'Shows a natural action.' },
    { key: 'Accessory', label: 'Accessory', good: true,
      low: 'A simple collar, bandana or toy adds personality.', high: 'Has a fun accessory.' },
    { key: 'Group', label: 'Group', good: true,
      low: 'If showing a group, keep every pet evenly lit and in frame.', high: 'A clear group shot.' },
    { key: 'Collage', label: 'No collage', good: false,
      low: 'Collage-free is best for the main card.', high: 'Try a single photo instead of a collage for the hero card.' },
    { key: 'Human', label: 'No human', good: false,
      low: 'Human-free is fine for a pet-first hero.', high: 'Crop the human out, or use a photo where the pet is the star.' },
    { key: 'Occlusion', label: 'Unobstructed', good: false,
      low: 'Nothing blocking the pet’s face or body.', high: 'Clear bars, cages or objects that block the face.' },
    { key: 'Info', label: 'No text overlay', good: false,
      low: 'No text overlay is ideal.', high: 'Remove text/logo overlays from the main photo.' },
    { key: 'Blur', label: 'Sharp', good: false,
      low: 'The photo looks sharp in the model’s read.', high: 'Hold steady in good light; avoid motion blur.' }
  ];

  const STATE = {
    photo: null,             // { url, img, name, hash, isSample }
    analysis: null,          // { score, flags }
    challenge: null,         // { score, pet }
    rate: 0.25,
    pendingCheckout: null,
    openedAt: 0,
    ledger: [],
    pawSession: null,
    adoptSession: null,
    adoptJson: null,
    adoptFallback: null,
    photoBusy: false,
    triageBusy: false
  };

  STATE.ledger = store.get(LEDGER_KEY, []);
  if (!Array.isArray(STATE.ledger)) STATE.ledger = [];

  /* ------------------------------------------------------------------ */
  /* Basic UI helpers                                                    */
  /* ------------------------------------------------------------------ */
  let toastTimer = 0;
  function toast(message) {
    const el = $('#toast');
    if (!el) return;
    el.textContent = message;
    el.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('show'), 3200);
  }

  function setUploadStatus(message) {
    const el = $('#uploadStatus');
    if (el) el.textContent = message || '';
  }

  function scrollToEl(sel) {
    const el = $(sel);
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function setLoading(which) {
    const empty = $('#resultEmpty');
    const loading = $('#resultLoading');
    const body = $('#resultBody');
    if (!empty || !loading || !body) return;
    empty.hidden = which !== 'empty';
    loading.hidden = which !== 'loading';
    body.hidden = which !== 'result';
  }

  function currentScore() {
    if (STATE.analysis && Number.isFinite(STATE.analysis.score)) return STATE.analysis.score;
    if (STATE.challenge && Number.isFinite(STATE.challenge.score)) return STATE.challenge.score;
    return 54;
  }

  function currentPetName() {
    const input = $('#petNameInput');
    return (input && input.value.trim()) || (STATE.photo && STATE.photo.name) || (STATE.challenge && STATE.challenge.pet) || 'Piggy';
  }

  function currentShelter() {
    const input = $('#shelterInput');
    return (input && input.value) || 'SPCA Selangor';
  }

  function getPhotoHash() {
    return (STATE.photo && STATE.photo.hash) || 'sample:' + DEFAULT_SAMPLE;
  }

  function getPhotoUrl() {
    return (STATE.photo && STATE.photo.url) || `assets/samples/${DEFAULT_SAMPLE}.jpg`;
  }

  function pledgeAmount() {
    const raw = Math.round(currentScore()) * STATE.rate;
    return Math.max(0, Math.min(50, Math.round(raw * 100) / 100));
  }

  /* ------------------------------------------------------------------ */
  /* Photo Studio                                                        */
  /* ------------------------------------------------------------------ */
  async function ensurePawSession() {
    if (STATE.pawSession) return STATE.pawSession;
    if (typeof ort === 'undefined') throw new Error('ONNX Runtime Web did not load. Check assets/vendor/ort.min.js.');
    ort.env.wasm.wasmPaths = new URL('assets/vendor/', document.baseURI).href;
    ort.env.wasm.numThreads = 1; // no COOP/COEP headers needed on static hosting
    STATE.pawSession = await ort.InferenceSession.create('assets/model/pawspark_petnet.onnx', {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all'
    });
    return STATE.pawSession;
  }

  async function sha256Hex(file) {
    try {
      if (!crypto || !crypto.subtle) throw new Error('no subtle crypto');
      const buf = await file.arrayBuffer();
      const digest = await crypto.subtle.digest('SHA-256', buf);
      return Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, '0')).join('');
    } catch {
      return `file:${file.size}:${file.name}`;
    }
  }

  function preprocessImage(img) {
    const S = 224;
    const canvas = document.createElement('canvas');
    canvas.width = S; canvas.height = S;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    const w = img.naturalWidth || img.width;
    const h = img.naturalHeight || img.height;
    const side = Math.min(w, h);
    const sx = (w - side) / 2;
    const sy = (h - side) / 2;
    ctx.drawImage(img, sx, sy, side, side, 0, 0, S, S);
    const { data } = ctx.getImageData(0, 0, S, S);
    const out = new Float32Array(3 * S * S);
    const mean = [0.485, 0.456, 0.406];
    const std = [0.229, 0.224, 0.225];
    const area = S * S;
    for (let i = 0; i < area; i++) {
      const r = data[i * 4] / 255;
      const g = data[i * 4 + 1] / 255;
      const b = data[i * 4 + 2] / 255;
      out[i] = (r - mean[0]) / std[0];
      out[area + i] = (g - mean[1]) / std[1];
      out[2 * area + i] = (b - mean[2]) / std[2];
    }
    return new ort.Tensor('float32', out, [1, 3, S, S]);
  }

  async function analyzePhoto(photo) {
    STATE.photo = photo;
    STATE.analysis = null;
    setUploadStatus('');
    setLoading('loading');
    $('#loadingDetail').textContent = 'Loading the browser model (first run only — about 22 MB)';
    $('#resultLoading').scrollIntoView({ behavior: 'smooth', block: 'center' });

    // Keep the card preview in sync with the new photo immediately.
    const nameInput = $('#petNameInput');
    if (nameInput && photo.name) nameInput.value = photo.name;
    renderCard();

    try {
      const session = await ensurePawSession();
      $('#loadingDetail').textContent = 'Running DeIT-Tiny + score & flag heads in your browser…';
      // Let the browser paint the loading state before the synchronous wasm call.
      await new Promise((r) => setTimeout(r, 40));
      const input = preprocessImage(photo.img);
      const inputName = session.inputNames[0] || 'pixel_values';
      const outputs = await session.run({ [inputName]: input });
      const outputValues = Object.values(outputs);
      const scoreTensor = outputs.score || outputValues.find((t) => t.dims.length === 1 || (t.dims.length === 2 && t.dims[1] === 1));
      const flagTensor = outputs.flags || outputValues.find((t) => t.dims.length === 2 && t.dims[1] === 12);
      if (!scoreTensor || !flagTensor) throw new Error('Unexpected model outputs: ' + Object.keys(outputs).join(', '));
      const rawScore = Number(scoreTensor.data[0]);
      const score = Math.max(0, Math.min(100, rawScore));
      const flags = Array.from(flagTensor.data, (v) => Math.max(0, Math.min(1, Number(v))));
      if (!Number.isFinite(score)) throw new Error('Model returned a non-finite score.');

      STATE.analysis = { score, flags };
      renderPhotoResult(photo, score, flags);
      setLoading('result');
      renderCard();
      updatePledgeUI();
    } catch (err) {
      console.error(err);
      STATE.analysis = null;
      STATE.photo = null;
      setLoading('empty');
      setUploadStatus('Could not run the photo model: ' + (err && err.message ? err.message : 'unknown error') + '. Check that assets/model/pawspark_petnet.onnx exists and is served over HTTP.');
    }
  }

  function flagIsIssue(def, prob) {
    return def.good ? prob < 0.45 : prob > 0.55;
  }

  function renderPhotoResult(photo, score, flags) {
    const rounded = Math.round(score * 10) / 10;
    $('#resultImage').src = photo.url;
    $('#resultImage').alt = `Preview of ${photo.name || 'the uploaded pet'}`;
    $('#scoreValue').textContent = String(Math.round(score));
    const lo = Math.round(Math.max(0, score - RMSE));
    const hi = Math.round(Math.min(100, score + RMSE));
    $('#scoreBand').textContent = `±${RMSE} RMSE · typical range ${lo}–${hi} · training median 33`;
    $('#scoreMarker').style.left = `${Math.max(0, Math.min(100, score))}%`;

    const grid = $('#flagsGrid');
    grid.innerHTML = '';
    const issues = [];
    let clear = 0;
    FLAG_DEFS.forEach((def, i) => {
      const prob = Number(flags[i] ?? 0.5);
      const bad = flagIsIssue(def, prob);
      const advice = def.good ? def.low : def.high;
      const positive = def.good ? def.high : def.low;
      if (!bad) clear++;
      else issues.push({ def, prob, severity: def.good ? (0.5 - prob) : (prob - 0.5) });
      const el = document.createElement('div');
      el.className = 'flag' + (bad ? ' warn' : '');
      el.title = `${def.label}: model probability ${pct(prob)} — ${bad ? advice : positive}`;
      el.innerHTML = `<span class="fdot" aria-hidden="true">${bad ? '!' : '✓'}</span><span>${esc(def.label)}</span>`;
      grid.appendChild(el);
    });
    $('#flagsGoodCount').textContent = `${clear}/12 look clear`;

    issues.sort((a, b) => b.severity - a.severity);
    const tips = [];
    issues.slice(0, 3).forEach(({ def }) => tips.push(def.good ? def.low : def.high));
    if (tips.length < 3) {
      const fillers = [
        'Try three angles at the pet’s eye level and pick the sharpest frame.',
        'Use soft natural window light; skip harsh flash and heavy filters.',
        'Add a short, warm description (30–50 words) to give the photo context.'
      ];
      for (const t of fillers) { if (tips.length >= 3) break; if (!tips.includes(t)) tips.push(t); }
    }
    const list = $('#tipsList');
    list.innerHTML = '';
    tips.slice(0, 3).forEach((t) => {
      const li = document.createElement('li');
      li.textContent = t;
      list.appendChild(li);
    });
  }

  async function handleFile(file) {
    if (!file) return;
    if (!/^image\/(jpeg|png|webp)$/i.test(file.type) && !/\.(jpe?g|png|webp)$/i.test(file.name)) {
      setUploadStatus('Please choose a JPG, PNG or WebP image.');
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      setUploadStatus('That image is larger than 12 MB. Please choose a smaller one.');
      return;
    }
    if (STATE.photo && STATE.photo.url && STATE.photo.url.startsWith('blob:')) {
      URL.revokeObjectURL(STATE.photo.url);
    }
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.decoding = 'async';
    img.src = url;
    try {
      await img.decode();
    } catch {
      // fallback for browsers without decode()
      await new Promise((resolve, reject) => {
        if (img.complete && img.naturalWidth) return resolve();
        img.onload = resolve;
        img.onerror = () => reject(new Error('Could not decode this image.'));
      }).catch((err) => { setUploadStatus(err.message); throw err; });
    }
    if (img.naturalWidth * img.naturalHeight > 40_000_000) {
      setUploadStatus('That image has too many pixels (max ~40 MP). Please resize it first.');
      URL.revokeObjectURL(url);
      return;
    }
    const hash = await sha256Hex(file);
    let base = (file.name || 'pet').replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').slice(0, 18).trim();
    if (!base || /^[0-9a-f]{8,}$/i.test(base.replace(/\s/g, '')) || /^(img|image|photo|screenshot)[\s\d]*$/i.test(base)) base = 'Your pet';
    setUploadStatus('');
    await analyzePhoto({ url, img, name: base, hash, isSample: false });
  }

  async function loadSample(key) {
    const meta = SAMPLES[key] || { name: 'Sample pet', score: null };
    const url = `assets/samples/${key}.jpg`;
    const img = new Image();
    img.decoding = 'async';
    img.src = url;
    try {
      if (img.decode) await img.decode();
      else await new Promise((res, rej) => { img.onload = res; img.onerror = rej; });
    } catch {
      setUploadStatus('Could not load that sample image. Try uploading a photo instead.');
      return;
    }
    setUploadStatus('');
    await analyzePhoto({ url, img, name: meta.name, hash: 'sample:' + key, isSample: true });
  }

  /* ------------------------------------------------------------------ */
  /* Pet card + PawPledge                                                */
  /* ------------------------------------------------------------------ */
  function hasLedger(type, hash) {
    return STATE.ledger.some((e) => e && e.type === type && e.hash === hash);
  }

  function renderCard() {
    const photoUrl = getPhotoUrl();
    const cardPhoto = $('#cardPhoto');
    if (cardPhoto && cardPhoto.getAttribute('src') !== photoUrl) cardPhoto.src = photoUrl;
    const name = currentPetName();
    const shelter = currentShelter();
    const score = Math.round(currentScore());
    const amount = pledgeAmount();
    const nameEl = $('#cardName');
    if (nameEl) nameEl.textContent = name;
    const shelterEl = $('#cardShelterLabel');
    if (shelterEl) shelterEl.textContent = `Raising for ${shelter}`;
    const scoreEl = $('#cardScore');
    if (scoreEl) scoreEl.textContent = String(score);
    const msgEl = $('#cardMessage');
    if (msgEl) msgEl.textContent = `I’m sparking ${money(amount)} for rescue pets. 🌟`;
    const rateEl = $('#cardRateLabel');
    if (rateEl) rateEl.textContent = `$${STATE.rate.toFixed(2)} / point`;
  }

  function updatePledgeUI() {
    const score = Math.round(currentScore());
    const amount = pledgeAmount();
    const math = $('#pledgeMath');
    if (math) {
      const raw = score * STATE.rate;
      math.textContent = raw > 50 ? `${Math.round(score)} pts × $${STATE.rate.toFixed(2)} · capped at $50` : `${Math.round(score)} pts × $${STATE.rate.toFixed(2)} = ${money(amount)}`;
    }
    const amountEl = $('#pledgeAmount');
    if (amountEl) amountEl.textContent = money(amount);
    const fee = $('#pledgeFeeLine');
    if (fee) fee.textContent = `Shelter receives ${money(amount * 0.9)} · ~${money(amount * 0.1)} estimated processing. PawSpark takes $0 from pledges.`;
    $$('.rate-btn').forEach((b) => {
      const active = Math.abs(Number(b.dataset.rate) - STATE.rate) < 1e-9;
      b.classList.toggle('active', active);
      b.setAttribute('aria-pressed', active ? 'true' : 'false');
    });

    const pledgeBtn = $('#pledgeBtn');
    const pledged = hasLedger('pledge', getPhotoHash());
    if (pledgeBtn) {
      pledgeBtn.disabled = pledged || amount <= 0;
      pledgeBtn.textContent = pledged ? 'Pledge recorded for this photo ✓' : 'Pay the pledge (demo) →';
    }
    const premiumBtn = $('#premiumBtn');
    const unlocked = hasLedger('premium', getPhotoHash());
    if (premiumBtn) {
      premiumBtn.disabled = unlocked;
      premiumBtn.textContent = unlocked ? 'Forever Card unlocked ✓' : 'Get the Forever Card →';
    }
    renderCard();
  }

  function initCardControls() {
    $('#petNameInput').addEventListener('input', () => { renderCard(); });
    $('#shelterInput').addEventListener('change', () => { renderCard(); });
    $$('.rate-btn').forEach((b) => b.addEventListener('click', () => {
      STATE.rate = Number(b.dataset.rate) || 0.25;
      updatePledgeUI();
    }));
    $('#makeCardBtn').addEventListener('click', () => {
      updatePledgeUI();
      scrollToEl('#card');
      toast('Pet Card ready — edit the name, choose a shelter, or start a pledge.');
    });
    $('#resetPhotoBtn').addEventListener('click', () => $('#photoInput').click());
    $('#pledgeBtn').addEventListener('click', () => openCheckout('pledge'));
    $('#premiumBtn').addEventListener('click', () => openCheckout('premium'));
    $('#downloadCardBtn').addEventListener('click', downloadCard);
    $('#copyCardBtn').addEventListener('click', copyChallengeLink);
  }

  /* ------------------------------------------------------------------ */
  /* Checkout modal                                                      */
  /* ------------------------------------------------------------------ */
  function openCheckout(type) {
    if (type === 'pledge' && pledgeAmount() <= 0) { toast('Choose a pledge rate first.'); return; }
    let title, rows, amount;
    const name = currentPetName();
    const shelter = currentShelter();
    const score = Math.round(currentScore());
    if (type === 'pledge') {
      amount = pledgeAmount();
      title = 'Pay a shelter pledge';
      rows = [
        [`PawPledge · ${score} pts × $${STATE.rate.toFixed(2)}`, money(amount)],
        [`${shelter} receives (90%)`, money(amount * 0.9)],
        ['Estimated payment processing (10%)', money(amount * 0.1)]
      ];
    } else {
      amount = 4.99;
      title = 'Get the Forever Card';
      rows = [
        ['Forever Card', '$4.99'],
        [`${shelter} receives (80%)`, '$3.99'],
        ['PawSpark platform (10%)', '$0.50'],
        ['Payment processing (10%)', '$0.50']
      ];
    }
    STATE.pendingCheckout = { type, amount, name, shelter, score, hash: getPhotoHash() };
    STATE.openedAt = performance.now();
    $('#checkoutTitle').textContent = title;
    $('#checkoutSummary').innerHTML = rows.map(([a, b]) => `<div class="row"><span>${esc(a)}</span><span>${esc(b)}</span></div>`).join('') +
      `<div class="row total"><span>Total</span><span>${money(amount)}</span></div>`;
    $('#checkoutPay').textContent = `Pay ${money(amount)} (demo) →`;
    $('#checkoutPay').disabled = false;
    $('#checkoutError').textContent = '';
    $('#checkoutForm').reset();
    $('#checkoutHoneypot').value = '';
    const modal = $('#checkoutModal');
    modal.hidden = false;
    document.body.style.overflow = 'hidden';
    setTimeout(() => $('#checkoutName').focus(), 60);
  }

  function closeCheckout() {
    $('#checkoutModal').hidden = true;
    document.body.style.overflow = '';
    STATE.pendingCheckout = null;
    $('#checkoutPay').disabled = false;
  }

  function validateEmail(email) { return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email); }

  async function handleCheckoutSubmit(e) {
    e.preventDefault();
    const p = STATE.pendingCheckout;
    const errorEl = $('#checkoutError');
    if (!p) return;
    const name = $('#checkoutName').value.trim();
    const email = $('#checkoutEmail').value.trim();
    const honey = $('#checkoutHoneypot').value;
    errorEl.textContent = '';
    if (honey) { errorEl.textContent = 'We could not verify this form. Please reload and try again.'; return; }
    if (performance.now() - STATE.openedAt < 1500) { errorEl.textContent = 'One moment — taking a short pause helps us block automated pledges.'; return; }
    if (name.length < 2) { errorEl.textContent = 'Please add a name so the shelter knows who to thank.'; return; }
    if (!validateEmail(email)) { errorEl.textContent = 'Please enter a valid email for the demo receipt.'; return; }
    if (hasLedger(p.type, p.hash)) {
      errorEl.textContent = p.type === 'pledge' ? 'This photo already has a demo pledge. Upload another photo or reset the demo ledger.' : 'This Forever Card is already unlocked for this photo.';
      return;
    }
    const recent = STATE.ledger.filter((x) => x && Date.now() - x.ts < 3600_000);
    if (recent.length >= 12) { errorEl.textContent = 'Demo safety limit: 12 payments per hour in this browser. Reset the demo ledger in Impact to continue testing.'; return; }

    const btn = $('#checkoutPay');
    btn.disabled = true;
    btn.textContent = 'Processing demo payment…';
    setTimeout(() => {
      const now = Date.now();
      const record = {
        id: 'ps_' + now.toString(36) + Math.random().toString(36).slice(2, 6),
        type: p.type,
        amount: p.amount,
        shelter: p.shelter,
        pet: p.name,
        hash: p.hash,
        ts: now,
        payer: name,
        email
      };
      STATE.ledger.unshift(record);
      store.set(LEDGER_KEY, STATE.ledger);
      closeCheckout();
      renderLedger();
      updatePledgeUI();
      toast(p.type === 'pledge'
        ? `Demo pledge of ${money(p.amount)} recorded — ${money(p.amount * 0.9)} to ${p.shelter}.`
        : `Forever Card unlocked — ${money(3.99)} to ${p.shelter}.`);
    }, 850);
  }

  /* ------------------------------------------------------------------ */
  /* Ledger + impact calculator                                          */
  /* ------------------------------------------------------------------ */
  function renderLedger() {
    const total = STATE.ledger.reduce((sum, e) => sum + (Number(e.amount) || 0), 0);
    const totalEl = $('#ledgerTotal');
    if (totalEl) totalEl.textContent = money(total);
    const list = $('#ledgerList');
    if (!list) return;
    if (!STATE.ledger.length) {
      list.innerHTML = '<li class="muted">No demo pledges yet. Try the Pet Card flow.</li>';
      return;
    }
    list.innerHTML = STATE.ledger.slice(0, 20).map((e) => {
      const kind = e.type === 'premium' ? 'Forever Card' : 'PawPledge';
      const time = new Date(e.ts).toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' });
      return `<li><span>${esc(kind)} · ${esc(e.pet || 'Pet')} → ${esc(e.shelter || 'Rescue')} <small class="muted">${esc(time)}</small></span><span>${money(Number(e.amount) || 0)}</span></li>`;
    }).join('');
  }

  function updateCalculator() {
    const slider = $('#mauSlider');
    if (!slider) return;
    const users = Number(slider.value) || 0;
    const cost = (users / 1000) * 0.10;
    // per user: 2% * 4.99 * 80% + 2% * 7 * 90% + 20 sponsor / 1000 users
    const raised = users * (0.02 * 4.99 * 0.8 + 0.02 * 7 * 0.9 + 20 / 1000);
    const ratio = raised > 0 ? (cost / raised) * 100 : 0;
    $('#mauValue').textContent = users.toLocaleString('en-US');
    $('#costValue').textContent = money(cost);
    $('#raisedValue').textContent = money(Math.round(raised));
    $('#ratioValue').textContent = ratio < 0.1 ? `${ratio.toFixed(2)}%` : `${ratio.toFixed(1)}%`;
  }

  function initImpact() {
    renderLedger();
    const slider = $('#mauSlider');
    if (slider) slider.addEventListener('input', updateCalculator);
    updateCalculator();
    $('#clearLedgerBtn').addEventListener('click', () => {
      STATE.ledger = [];
      store.del(LEDGER_KEY);
      renderLedger();
      updatePledgeUI();
      toast('Demo ledger reset.');
    });
  }

  /* ------------------------------------------------------------------ */
  /* Shelter triage                                                      */
  /* ------------------------------------------------------------------ */
  async function loadAdoptAssets() {
    if (!STATE.adoptJson) {
      const res = await fetch('assets/model/adopt_mlp_model.json');
      if (!res.ok) throw new Error('adopt model json missing');
      STATE.adoptJson = await res.json();
    }
    if (!STATE.adoptSession) {
      if (typeof ort === 'undefined') throw new Error('ONNX Runtime Web did not load.');
      ort.env.wasm.wasmPaths = new URL('assets/vendor/', document.baseURI).href;
      ort.env.wasm.numThreads = 1;
      STATE.adoptSession = await ort.InferenceSession.create('assets/model/adopt_mlp.onnx', {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all'
      });
    }
    return STATE.adoptJson;
  }

  async function loadAdoptFallback() {
    if (STATE.adoptFallback) return STATE.adoptFallback;
    const res = await fetch('assets/model/adopt_browser_model.json');
    if (!res.ok) throw new Error('fallback model missing');
    STATE.adoptFallback = await res.json();
    return STATE.adoptFallback;
  }

  function softmax(logits) {
    const m = Math.max(...logits);
    const exps = logits.map((z) => Math.exp(z - m));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((z) => z / sum);
  }

  function buildAdoptFeatures(formData, schema) {
    const f = schema.features || schema;
    const num = f.numeric;
    const cats = f.categorical;
    const categories = f.categories;
    const mean = f.num_mean;
    const scale = f.num_scale;
    const get = (name) => formData.get(name);
    const age = Math.max(0, Number(get('Age')) || 0);
    const quantity = Math.max(1, Number(get('Quantity')) || 1);
    const fee = Math.max(0, Number(get('Fee')) || 0);
    const video = Math.max(0, Number(get('VideoAmt')) || 0);
    const photos = Math.max(0, Number(get('PhotoAmt')) || 0);
    const hasName = get('has_name') ? 1 : 0;
    const typedName = ($('#petNameInput') && $('#petNameInput').value.trim()) || '';
    const nameLen = hasName ? Math.max(1, typedName.length || 5) : 0;
    const desc = String(get('Description') || '').trim();
    const descLen = desc.length;
    const descWords = desc ? desc.split(/\s+/).filter(Boolean).length : 0;
    const raw = {
      Age: age, Quantity: quantity, Fee: fee, VideoAmt: video, PhotoAmt: photos,
      has_name: hasName, name_len: nameLen, desc_len: descLen, desc_words: descWords,
      age_is_0: age === 0 ? 1 : 0, free: fee === 0 ? 1 : 0
    };
    const values = num.map((name, i) => (Number(raw[name]) - Number(mean[i])) / (Number(scale[i]) || 1));
    cats.forEach((col, ci) => {
      const value = String(get(col) ?? '');
      const list = categories[ci] || [];
      list.forEach((cat) => values.push(value === String(cat) ? 1 : 0));
    });
    return new Float32Array(values);
  }

  async function predictAdoption(formData) {
    let json = null, probs = null;
    try {
      json = await loadAdoptAssets();
      const schema = json.features ? json : { features: json.features };
      const features = buildAdoptFeatures(formData, json);
      const out = await STATE.adoptSession.run({ features: new ort.Tensor('float32', features, [1, features.length]) });
      const logits = Array.from(out.logits ? out.logits.data : Object.values(out)[0].data, Number);
      probs = softmax(logits);
    } catch (err) {
      console.warn('MLP unavailable, using logistic fallback:', err);
      const fb = await loadAdoptFallback();
      const features = buildAdoptFeatures(formData, fb);
      const logits = fb.classes.map((_, ci) => Number(fb.intercept[ci]) + fb.coef[ci].reduce((s, c, i) => s + c * features[i], 0));
      probs = softmax(logits);
      json = { cv_metrics: fb.cv_metrics };
    }
    return { probs, metrics: (json && json.cv_metrics) || null };
  }

  const ADOPT_LABELS = ['Within 7 days', '8–30 days', '31–90 days', '91–120 days', '121+ days'];
  const ADOPT_DAYS = [3.5, 19, 60.5, 105.5, 180];

  function renderTriageResult(probs) {
    const host = $('#triageResult');
    let pred = 0;
    probs.forEach((p, i) => { if (p > probs[pred]) pred = i; });
    const longRisk = probs[3] + probs[4];
    const expected = Math.round(probs.reduce((s, p, i) => s + p * ADOPT_DAYS[i], 0));
    const riskClass = longRisk >= 0.55 ? 'high' : longRisk >= 0.35 ? 'mid' : 'low';
    const badgeWord = riskClass === 'high' ? 'Spotlight now' : riskClass === 'mid' ? 'Queue next' : 'Steady placement';

    const bars = probs.map((p, i) => `
      <div class="prob-row">
        <span>${ADOPT_LABELS[i]}</span>
        <span class="bar" aria-hidden="true"><i style="width:${Math.max(1, Math.round(p * 100))}%"></i></span>
        <b>${pct(p)}</b>
      </div>`).join('');

    const actions = [];
    if (Number($('#triageForm').elements.Age.value) >= 36) actions.push('Older pets: feature a calm, eye-level portrait and a short note about their personality.');
    if (Number($('#triageForm').elements.PhotoAmt.value) < 3) actions.push('Add at least 3 bright photos — a clear face, a full-body shot, and one playful moment.');
    if (STATE.analysis) {
      const s = Math.round(STATE.analysis.score);
      if (s < 55) actions.push(`Your last studio photo scored ${s}/100 — retake it before boosting this profile.`);
      else actions.push(`Your last studio photo scored ${s}/100 — use it as the lead image.`);
    } else {
      actions.push('Run a photo through the Photo Studio to check its PawPularity cues before sharing.');
    }
    actions.push('Create a PawSpark Pet Card and share it with 3 friends; pledges give the shelter a reason to post again.');
    const nextHtml = actions.slice(0, 3).map((a) => `<li>${esc(a)}</li>`).join('');

    host.innerHTML = `
      <div class="result-body">
        <div class="triage-top">
          <div>
            <p class="risk-kicker">Estimated adoption speed</p>
            <h3 class="risk-label">${ADOPT_LABELS[pred]}</h3>
          </div>
          <div class="risk-badge ${riskClass}">
            <strong>${pct(longRisk)}</strong>
            <small>long-stay risk</small>
          </div>
        </div>
        <p class="triage-insight"><strong>${badgeWord}.</strong> Expected time to adoption <strong>~${expected} days</strong>. Long-stay risk is the combined probability of 91+ days; use it to rank who gets the next boost, not as a verdict.</p>
        <div class="prob-list">${bars}</div>
        <ul class="triage-next">${nextHtml}</ul>
        <p class="result-caveat">5-fold CV accuracy ~39% (MLP). Class 0 (within 7 days) is rarely predicted. This is a triage aid trained on 14,993 Malaysian listings, not a guarantee.</p>
      </div>`;
  }

  async function handleTriageSubmit(e) {
    if (e) e.preventDefault();
    if (STATE.triageBusy) return;
    STATE.triageBusy = true;
    const form = $('#triageForm');
    const host = $('#triageResult');
    const submitBtn = form.querySelector('button[type=submit]');
    if (submitBtn) submitBtn.disabled = true;
    host.innerHTML = '<div class="result-loading"><div class="loader" aria-hidden="true"></div><p><strong>Reading the profile…</strong><br><span>Running the browser model</span></p></div>';
    try {
      const res = await predictAdoption(new FormData(form));
      renderTriageResult(res.probs);
      if (res.metrics) {
        const acc = $('#mlpAcc'); const qwk = $('#mlpQwk');
        if (acc) acc.textContent = (res.metrics.acc * 100).toFixed(1);
        if (qwk) qwk.textContent = Number(res.metrics.qwk).toFixed(3);
      }
    } catch (err) {
      console.error(err);
      host.innerHTML = '<div class="result-empty"><span class="sparkle">✦</span><h3>Model could not load</h3><p>Check the browser console and ensure assets/model/adopt_mlp.onnx exists.</p></div>';
    } finally {
      STATE.triageBusy = false;
      if (submitBtn) submitBtn.disabled = false;
    }
  }

  function fillUrgentSample() {
    const form = $('#triageForm');
    const set = (name, value) => {
      const el = form.elements[name];
      if (!el) return;
      if (el.type === 'checkbox') el.checked = Boolean(value);
      else el.value = value;
    };
    set('Type', '1'); set('Age', '3'); set('Gender', '1'); set('Fee', '100');
    set('PhotoAmt', '1'); set('VideoAmt', '0'); set('MaturitySize', '2'); set('FurLength', '1');
    set('State', '41345'); set('Vaccinated', '1'); set('Dewormed', '1'); set('Sterilized', '1');
    set('Health', '3'); set('Quantity', '1'); set('has_name', true);
    set('Description', '');
    handleTriageSubmit();
  }

  function initTriage() {
    $('#triageForm').addEventListener('submit', handleTriageSubmit);
    $('#triageSampleBtn').addEventListener('click', fillUrgentSample);
    // Update displayed metrics from the real model JSON if it is reachable.
    fetch('assets/model/adopt_mlp_model.json').then((r) => r.ok ? r.json() : null).then((j) => {
      if (!j || !j.cv_metrics) return;
      const acc = $('#mlpAcc'); const qwk = $('#mlpQwk');
      if (acc) acc.textContent = (j.cv_metrics.acc * 100).toFixed(1);
      if (qwk) qwk.textContent = Number(j.cv_metrics.qwk).toFixed(3);
    }).catch(() => {});
  }

  /* ------------------------------------------------------------------ */
  /* Share card PNG + challenge link                                     */
  /* ------------------------------------------------------------------ */
  function roundedRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  function drawCover(ctx, img, x, y, w, h) {
    const iw = img.naturalWidth || img.width;
    const ih = img.naturalHeight || img.height;
    const scale = Math.max(w / iw, h / ih);
    const sw = w / scale, sh = h / scale;
    const sx = (iw - sw) / 2, sy = (ih - sh) / 2;
    ctx.drawImage(img, sx, sy, sw, sh, x, y, w, h);
  }

  async function downloadCard() {
    try {
      const img = new Image();
      img.src = getPhotoUrl();
      img.crossOrigin = 'anonymous';
      await (img.decode ? img.decode() : new Promise((res, rej) => { img.onload = res; img.onerror = rej; }));
      const W = 1080, H = 1350;
      const canvas = document.createElement('canvas');
      canvas.width = W; canvas.height = H;
      const ctx = canvas.getContext('2d');
      const bg = '#102a2a';
      ctx.fillStyle = bg; ctx.fillRect(0, 0, W, H);
      // warm glow
      const glow = ctx.createRadialGradient(W * 0.9, 40, 10, W * 0.9, 40, 460);
      glow.addColorStop(0, 'rgba(255,200,87,.24)'); glow.addColorStop(1, 'rgba(255,200,87,0)');
      ctx.fillStyle = glow; ctx.fillRect(0, 0, W, H);

      ctx.fillStyle = '#ffc857';
      ctx.font = '700 24px Arial, sans-serif';
      ctx.fillText('PAWSPARK PET CARD', 66, 64);
      ctx.textAlign = 'right';
      ctx.fillStyle = '#fff7ee';
      ctx.font = '700 24px Arial, sans-serif';
      ctx.fillText('✦', W - 66, 66);
      ctx.textAlign = 'left';

      // photo
      const px = 60, py = 92, pw = W - 120, ph = 760;
      ctx.save();
      roundedRect(ctx, px, py, pw, ph, 34); ctx.clip();
      drawCover(ctx, img, px, py, pw, ph);
      const grad = ctx.createLinearGradient(0, py + ph - 220, 0, py + ph);
      grad.addColorStop(0, 'rgba(16,42,42,0)'); grad.addColorStop(1, 'rgba(16,42,42,.55)');
      ctx.fillStyle = grad; ctx.fillRect(px, py + ph - 220, pw, 220);
      ctx.restore();

      // name + score
      const name = currentPetName();
      const score = Math.round(currentScore());
      const shelter = currentShelter();
      const amount = pledgeAmount();
      ctx.fillStyle = '#ffc857';
      ctx.font = '700 22px Arial, sans-serif';
      ctx.fillText(`RAISING FOR ${shelter.toUpperCase()}`, 66, 920);
      ctx.fillStyle = '#fff7ee';
      ctx.font = '700 84px Georgia, serif';
      ctx.fillText(name.slice(0, 18), 62, 1012);
      ctx.textAlign = 'right';
      ctx.fillStyle = '#ffc857';
      ctx.font = '700 92px Georgia, serif';
      ctx.fillText(String(score), W - 66, 1010);
      ctx.fillStyle = 'rgba(255,247,238,.62)';
      ctx.font = '700 19px Arial, sans-serif';
      ctx.fillText('PAWPULARITY', W - 66, 1042);
      ctx.textAlign = 'left';

      ctx.fillStyle = '#fff7ee';
      ctx.font = '400 36px Georgia, serif';
      ctx.fillText(`I’m sparking ${money(amount)} for rescue pets.`, 66, 1092);

      ctx.strokeStyle = 'rgba(255,247,238,.18)';
      ctx.beginPath(); ctx.moveTo(66, 1150); ctx.lineTo(W - 66, 1150); ctx.stroke();
      ctx.fillStyle = 'rgba(255,247,238,.66)';
      ctx.font = '600 22px Arial, sans-serif';
      ctx.fillText('One photo can be a second chance.', 66, 1204);
      ctx.textAlign = 'right';
      ctx.fillText(`$${STATE.rate.toFixed(2)} / point · PawSpark`, W - 66, 1204);
      ctx.textAlign = 'left';
      ctx.fillStyle = 'rgba(255,247,238,.42)';
      ctx.font = '500 18px Arial, sans-serif';
      ctx.fillText('Demo card · PawSpark · AI Fur Good 2027', 66, 1286);

      const blob = await new Promise((resolve, reject) => canvas.toBlob((b) => b ? resolve(b) : reject(new Error('canvas export failed')), 'image/png'));
      const a = document.createElement('a');
      const url = URL.createObjectURL(blob);
      a.href = url;
      a.download = `pawspark-${name.toLowerCase().replace(/[^a-z0-9]+/g, '-') || 'pet'}.png`;
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1500);
      toast('Card PNG downloaded.');
    } catch (err) {
      console.error(err);
      toast('Could not export the card PNG in this browser.');
    }
  }

  async function copyChallengeLink() {
    const params = new URLSearchParams({
      pet: currentPetName(),
      score: String(Math.round(currentScore())),
      shelter: currentShelter(),
      rate: String(STATE.rate)
    });
    const url = `${location.origin === 'null' ? location.href.split('?')[0] : location.origin + location.pathname}?${params.toString()}#card`;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) { await navigator.clipboard.writeText(url); toast('Challenge link copied.'); return; }
      throw new Error('clipboard unavailable');
    } catch {
      const ta = document.createElement('textarea');
      ta.value = url; ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); toast('Challenge link copied.'); } catch { toast(url); }
      ta.remove();
    }
  }

  /* ------------------------------------------------------------------ */
  /* Boot                                                                */
  /* ------------------------------------------------------------------ */
  function boot() {
    // topbar scroll state
    const topbar = $('.topbar');
    const onScroll = () => { if (topbar) topbar.classList.toggle('scrolled', window.scrollY > 10); };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();

    // photo input + drag/drop + samples
    const input = $('#photoInput');
    input.addEventListener('change', async () => {
      const f = input.files && input.files[0];
      input.value = '';
      if (f) await handleFile(f);
    });
    const dz = $('#dropzone');
    ['dragenter', 'dragover'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add('dragover'); }));
    ['dragleave', 'drop'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove('dragover'); }));
    dz.addEventListener('drop', async (e) => {
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) await handleFile(f);
    });
    $$('[data-sample]').forEach((btn) => btn.addEventListener('click', async () => {
      const key = btn.dataset.sample;
      if (btn.closest('.hero')) scrollToEl('#studio');
      await loadSample(key);
    }));

    // card + checkout + impact
    initCardControls();
    initImpact();
    initTriage();

    $('#checkoutForm').addEventListener('submit', handleCheckoutSubmit);
    $('#checkoutClose').addEventListener('click', closeCheckout);
    $('#checkoutModal').addEventListener('click', (e) => { if (e.target === $('#checkoutModal')) closeCheckout(); });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !$('#checkoutModal').hidden) closeCheckout(); });

    // Optional challenge link params
    try {
      const q = new URLSearchParams(location.search);
      const pet = q.get('pet');
      const score = Number(q.get('score'));
      const shelter = q.get('shelter');
      const rate = Number(q.get('rate'));
      if (pet && Number.isFinite(score)) {
        STATE.challenge = { pet: pet.slice(0, 18), score: Math.max(0, Math.min(100, score)) };
        const petInput = $('#petNameInput');
        if (petInput) petInput.value = STATE.challenge.pet;
        if (shelter) {
          const sel = $('#shelterInput');
          if (sel && Array.from(sel.options).some((o) => o.value === shelter)) sel.value = shelter;
        }
        if ([0.10, 0.25, 0.50].some((r) => Math.abs(r - rate) < 1e-9)) STATE.rate = rate;
        renderCard(); updatePledgeUI();
        setTimeout(() => toast(`Challenge link loaded: ${STATE.challenge.pet} scored ${Math.round(STATE.challenge.score)}.`), 700);
      }
    } catch { /* ignore malformed query */ }

    renderCard();
    updatePledgeUI();
    try { window.__pawspark = { get state() { return { score: STATE.analysis && STATE.analysis.score, flags: STATE.analysis && STATE.analysis.flags }; } }; } catch { /* noop */ }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();