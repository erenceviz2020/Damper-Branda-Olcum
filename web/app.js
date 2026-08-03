const form = document.querySelector('#upload-form');
const input = document.querySelector('#image-input');
const dropZone = document.querySelector('#drop-zone');
const fileName = document.querySelector('#file-name');
const submitButton = document.querySelector('#submit-button');
const emptyState = document.querySelector('#empty-state');
const comparison = document.querySelector('#comparison');
const beforeImage = document.querySelector('#before-image');
const detectionFigure = document.querySelector('#detection-figure');
const detectionImage = document.querySelector('#detection-image');
const afterImage = document.querySelector('#after-image');
const afterCaption = document.querySelector('#after-caption');
const afterPlaceholder = document.querySelector('#after-placeholder');
const statusBadge = document.querySelector('#status-badge');
const metrics = document.querySelector('#metrics');
const dimensions = document.querySelector('#dimensions');
const dimensionsNote = document.querySelector('#dimensions-note');
const message = document.querySelector('#message');
const planForm = document.querySelector('#plan-form');
const planButton = document.querySelector('#plan-button');
const planWarning = document.querySelector('#plan-warning');
const planResult = document.querySelector('#plan-result');
const planDiagram = document.querySelector('#plan-diagram');
const planNote = document.querySelector('#plan-note');
const planStatusBadge = document.querySelector('#plan-status-badge');
const depthBadge = document.querySelector('#depth-badge');
const bedFields = {
  length: document.querySelector('#bed-length'),
  width: document.querySelector('#bed-width'),
  depth: document.querySelector('#bed-depth'),
};
const loadFields = {
  name: document.querySelector('#load-name'),
  length: document.querySelector('#load-length'),
  width: document.querySelector('#load-width'),
  height: document.querySelector('#load-height'),
  quantity: document.querySelector('#load-quantity'),
  stackable: document.querySelector('#load-stackable'),
  unitWeight: document.querySelector('#load-unit-weight'),
};
const bulkFields = {
  material: document.querySelector('#bulk-material'),
  amount: document.querySelector('#bulk-amount'),
  unit: document.querySelector('#bulk-unit'),
  heaped: document.querySelector('#bulk-heaped'),
};
const payloadLimitField = document.querySelector('#payload-limit');
const loadTypeRadios = [...document.querySelectorAll('input[name="yuk-tipi"]')];
const loadTypeHint = document.querySelector('#load-type-hint');
const alanAyrik = document.querySelector('#alan-ayrik');
const alanDokme = document.querySelector('#alan-dokme');
const fallbackNote = document.querySelector('#fallback-note');
const uploadLimits = document.querySelector('#upload-limits');

let selectedFile = null;
let previewUrl = null;
let busy = false;
let requestGeneration = 0;
let maxUploadBytes = 12 * 1024 * 1024;
let requestTimeoutMs = 125000;

function resetResult(statusText = 'Görsel bekleniyor') {
  requestGeneration += 1;
  emptyState.classList.remove('hidden');
  comparison.classList.add('hidden');
  metrics.classList.add('hidden');
  dimensions.classList.add('hidden');
  message.className = 'message hidden';
  message.textContent = '';
  fallbackNote.classList.add('hidden');
  beforeImage.removeAttribute('src');
  detectionImage.removeAttribute('src');
  afterImage.removeAttribute('src');
  afterPlaceholder.classList.remove('hidden');
  statusBadge.textContent = statusText;
  statusBadge.className = 'status-badge idle';
}

function clearSelection(errorText = null) {
  selectedFile = null;
  input.value = '';
  fileName.textContent = 'Henüz dosya seçilmedi';
  submitButton.disabled = true;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  resetResult();
  if (errorText) showError(errorText);
}

function setSelectedFile(file) {
  if (!file || busy) return;
  if (!['image/jpeg', 'image/png'].includes(file.type)) {
    clearSelection('Yalnızca JPG veya PNG görsel seçin.');
    return;
  }
  if (file.size > maxUploadBytes) {
    clearSelection(`Görsel ${(maxUploadBytes / 1024 / 1024).toFixed(1)} MB sınırını aşıyor.`);
    return;
  }
  resetResult('İşlem için hazır');
  selectedFile = file;
  fileName.textContent = file.name;
  submitButton.disabled = false;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  beforeImage.src = previewUrl;
  // Seçilen görsel anında "Orijinal Görüntü" alanında önizlensin.
  emptyState.classList.add('hidden');
  comparison.classList.remove('hidden');
  // Görsel seçilir seçilmez örtü otomatik uygulanir; butona basmak gerekmez.
  // Buton yerinde kalir: ayni gorseli yeniden islemek icin kullanilabilir.
  autoSubmit();
}

function autoSubmit() {
  if (typeof form.requestSubmit === 'function') {
    form.requestSubmit();
    return;
  }
  // requestSubmit desteklemeyen eski tarayicilar icin yedek yol.
  form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
}

function syncDroppedFileToInput(file) {
  // Drag-and-drop files do not automatically populate <input type="file">.
  // Keep the native input in sync when the browser permits FileList assignment.
  try {
    const transfer = new DataTransfer();
    transfer.items.add(file);
    input.files = transfer.files;
  } catch {
    // selectedFile remains the source of truth for browsers that disallow it.
  }
}

input.addEventListener('change', () => setSelectedFile(input.files[0]));
['dragenter', 'dragover'].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add('dragging');
  });
});
['dragleave', 'drop'].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove('dragging');
  });
});
dropZone.addEventListener('drop', (event) => {
  const file = event.dataTransfer.files[0];
  if (!file) return;
  syncDroppedFileToInput(file);
  setSelectedFile(file);
});

function percent(value, digits = 1) {
  return Number.isFinite(value) ? `${(value * 100).toFixed(digits)}%` : '—';
}

const CONFIDENCE_LABELS = { high: 'yüksek', medium: 'orta', low: 'düşük' };

const DIMENSION_REASONS = {
  disabled: 'En/boy ölçümü config.yaml içinde kapalı.',
  no_polygon: 'Branda dörtgeni üretilemediği için ölçü hesaplanamadı.',
  invalid_polygon: 'Branda dörtgeni ölçüm için geçerli değil.',
  degenerate_polygon: 'Branda dörtgeni ölçüm için geçerli değil.',
  implausible_length: 'Ölçülen boy makul aralığın dışında kaldı; sayı üretilmedi.',
  pixels_per_meter_missing: 'Kalibrasyon pixels_per_meter olarak ayarlı ama config.yaml içinde değer girilmemiş.',
  pixels_per_meter_invalid: 'config.yaml içindeki pixels_per_meter değeri geçersiz.',
};

function centimetres(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  const text = Number.isInteger(value) ? value : value.toFixed(1);
  return `${text} cm`;
}

function showDimensions(measurement) {
  const data = (measurement || {}).dimensions;
  if (!data || data.available !== true) {
    dimensions.classList.add('hidden');
    dimensionsNote.textContent = '';
    // Ölçüm kapalıysa sessiz kal; asıl sebep varsa raporla.
    if (data && data.reason && data.reason !== 'no_polygon') {
      const note = DIMENSION_REASONS[data.reason] || `Ölçü hesaplanamadı (${data.reason}).`;
      dimensionsNote.textContent = note;
      dimensions.classList.remove('hidden');
      dimensions.classList.add('low-confidence');
      ['#dim-bed-length', '#dim-bed-width', '#dim-tarp-length', '#dim-tarp-width']
        .forEach((selector) => { document.querySelector(selector).textContent = '—'; });
    }
    return;
  }

  document.querySelector('#dim-bed-length').textContent = centimetres(data.bed.length_cm);
  document.querySelector('#dim-bed-width').textContent = centimetres(data.bed.width_cm);
  document.querySelector('#dim-tarp-length').textContent = centimetres(data.tarp.length_cm);
  document.querySelector('#dim-tarp-width').textContent = centimetres(data.tarp.width_cm);

  const parts = ['Yaklaşık ölçüm'];
  parts.push(`güven: ${CONFIDENCE_LABELS[data.confidence] || '—'}`);
  if (data.calibration === 'bed_width') {
    const reference = (data.reference || {}).bed_width_cm;
    parts.push(`genişlik ${centimetres(reference)} referans alındı, boy ölçüldü`);
  } else {
    parts.push('boy ve genişlik saha kalibrasyonundan (pixels_per_meter) ölçüldü');
  }
  if ((data.warnings || []).includes('perspective_spread_high')) {
    parts.push('araç kadrajda eğik duruyor, sapma payı yüksek');
  }
  dimensionsNote.textContent = `${parts.join(' · ')}.`;
  dimensions.classList.toggle('low-confidence', data.confidence === 'low');
  dimensions.classList.remove('hidden');
  fillBedFromMeasurement(data.bed);
}

function showError(text) {
  metrics.classList.add('hidden');
  dimensions.classList.add('hidden');
  fallbackNote.classList.add('hidden');
  detectionImage.removeAttribute('src');
  afterImage.removeAttribute('src');
  afterPlaceholder.classList.remove('hidden');
  // Seçili bir görsel varsa orijinal önizleme ekranda kalır; yoksa boş durum.
  if (previewUrl) {
    emptyState.classList.add('hidden');
    comparison.classList.remove('hidden');
  } else {
    comparison.classList.add('hidden');
    emptyState.classList.remove('hidden');
  }
  message.textContent = text;
  message.className = 'message error';
  statusBadge.textContent = 'Hata';
  statusBadge.className = 'status-badge error';
}

function showResponse(data) {
  emptyState.classList.add('hidden');
  comparison.classList.remove('hidden');
  metrics.classList.remove('hidden');
  message.classList.remove('hidden');

  const artifacts = data.artifacts || {};
  const accepted = data.status === 'accepted';
  beforeImage.src = artifacts.before || artifacts.failed_original || previewUrl || '';

  // Model algılama panosu bilinçli olarak arayüzde gizlidir; backend'in
  // ürettiği algılama artifact'ı kullanılmaz ama akış aynen çalışır.
  detectionImage.removeAttribute('src');
  detectionFigure.classList.add('hidden');

  if (accepted && artifacts.after) {
    afterImage.src = artifacts.after;
    afterPlaceholder.classList.add('hidden');
  } else {
    afterImage.removeAttribute('src');
    afterPlaceholder.classList.remove('hidden');
  }

  statusBadge.textContent = accepted ? 'Branda uygulandı' : 'İşlenemedi';
  statusBadge.className = `status-badge ${data.status || 'error'}`;
  message.className = `message ${data.status || 'error'}`;
  message.textContent = data.message
    || (accepted
      ? 'Branda damperin üzerine başarıyla uygulandı.'
      : 'Damper algılanamadı. Lütfen daha net bir görsel yükleyin.');
  fallbackNote.classList.toggle('hidden', !(accepted && data.fallback_used));

  const reportMetrics = data.metrics || {};
  document.querySelector('#metric-confidence').textContent = percent(data.confidence);
  document.querySelector('#metric-coverage').textContent = percent(reportMetrics.mask_coverage, 1);
  document.querySelector('#metric-iou').textContent = percent(reportMetrics.iou, 2);
  document.querySelector('#metric-center').textContent = percent(reportMetrics.center_offset, 2);
  const measurement = data.measurement || {};
  let areaText = '—';
  if (typeof measurement.area_m2 === 'number') {
    areaText = `${measurement.area_m2.toFixed(2)} m²`;
  } else if (typeof measurement.area_px === 'number') {
    areaText = `${Math.round(measurement.area_px).toLocaleString('tr-TR')} px²`;
  }
  document.querySelector('#metric-area').textContent = areaText;
  showDimensions(measurement);
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!selectedFile) {
    showError('Lütfen bir dosya seçin.');
    return;
  }
  busy = true;
  const activeGeneration = ++requestGeneration;
  submitButton.disabled = true;
  input.disabled = true;
  dropZone.setAttribute('aria-busy', 'true');
  submitButton.classList.add('busy');
  // Orijinal önizleme işlem boyunca ekranda kalır; yalnızca sonuç alanı
  // placeholder'a döner.
  metrics.classList.add('hidden');
  dimensions.classList.add('hidden');
  message.className = 'message hidden';
  fallbackNote.classList.add('hidden');
  detectionImage.removeAttribute('src');
  afterImage.removeAttribute('src');
  afterPlaceholder.classList.remove('hidden');
  statusBadge.textContent = 'İşleniyor';
  statusBadge.className = 'status-badge idle';
  const payload = new FormData();
  payload.append('image', selectedFile, selectedFile.name);
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), requestTimeoutMs);
  try {
    const response = await fetch('/api/infer', {
      method: 'POST',
      body: payload,
      signal: controller.signal,
    });
    const data = await response.json().catch(() => ({ message: 'Sunucudan geçersiz yanıt alındı.' }));
    if (activeGeneration !== requestGeneration) return;
    if (!response.ok) throw new Error(data.message || `HTTP ${response.status}`);
    showResponse(data);
  } catch (error) {
    if (activeGeneration !== requestGeneration) return;
    const text = error.name === 'AbortError'
      ? 'İstek zaman aşımına uğradı.'
      : (error.message || 'İşlem tamamlanamadı.');
    showError(text);
  } finally {
    window.clearTimeout(timeout);
    if (activeGeneration === requestGeneration) {
      busy = false;
      input.disabled = false;
      dropZone.removeAttribute('aria-busy');
      submitButton.disabled = selectedFile === null;
      submitButton.classList.remove('busy');
    }
  }
});

/* ---------------------------------------------------------------- yük yerleşimi
 * Hesap tek yerde, sunucuda (src/planner.py) durur. Buradaki kod yalnızca
 * alanları toplar, /api/plan'a sorar ve sonucu çizer — aynı matematiğin
 * JS kopyası tutulmaz, ikisi ayrışamaz.
 */

const PLAN_BADGES = {
  uygun: { text: 'Sığıyor', cls: '' },
  asildi: { text: 'Branda hizası aşılıyor', cls: 'asildi' },
  kapasite_yetersiz: { text: 'Yer yetmiyor', cls: 'kapasite' },
  tonaj_limiti_asildi: { text: 'Taşıma limiti aşılıyor', cls: 'kapasite' },
  sigmiyor_taban: { text: 'Tabana sığmıyor', cls: 'sigmiyor' },
  sigmiyor_yukseklik: { text: 'Yüksekliğe sığmıyor', cls: 'sigmiyor' },
};

const MALZEME_ADLARI = {
  kum: 'Kum',
  cakil: 'Çakıl',
  micir: 'Mıcır',
  cimento_dokme: 'Dökme çimento',
  toprak: 'Toprak',
};

let planTimer = null;
let planGeneration = 0;

function readNumber(element) {
  const raw = element.value.trim();
  if (raw === '') return null;
  const value = Number(raw);
  return Number.isFinite(value) && value > 0 ? value : null;
}

function collectBed() {
  const length = readNumber(bedFields.length);
  const width = readNumber(bedFields.width);
  if (length === null || width === null) return null;
  return { length_cm: length, width_cm: width, depth_cm: readNumber(bedFields.depth) };
}

function collectLoad() {
  const length = readNumber(loadFields.length);
  const width = readNumber(loadFields.width);
  const height = readNumber(loadFields.height);
  const quantity = readNumber(loadFields.quantity);
  if (length === null || width === null || height === null || quantity === null) return null;
  return {
    name: loadFields.name.value.trim() || null,
    length_cm: length,
    width_cm: width,
    height_cm: height,
    quantity: Math.round(quantity),
    stackable: loadFields.stackable.checked,
    unit_weight_kg: readNumber(loadFields.unitWeight),
  };
}

function collectBulk() {
  const amount = readNumber(bulkFields.amount);
  const material = bulkFields.material.value;
  if (amount === null || !material) return null;
  const tonUnit = bulkFields.unit.value === 'ton';
  return {
    material,
    tonnage_t: tonUnit ? amount : null,
    volume_m3: tonUnit ? null : amount,
    heaped: bulkFields.heaped.checked,
  };
}

function currentLoadType() {
  const secili = loadTypeRadios.find((r) => r.checked);
  return secili ? secili.value : 'ayrik';
}

// Yük tipi hangi hesabın çalışacağını belirler; istek gövdesi de ona göre
// değişir. Sunucu tarafında ayrım src/planner.py içinde.
function collectRequest() {
  const bed = collectBed();
  if (bed === null) return null;
  const yukTipi = currentLoadType();
  const govde = { yuk_tipi: yukTipi, bed, payload_limit_t: readNumber(payloadLimitField) };
  if (yukTipi === 'dokme') {
    if (bed.depth_cm === null) return null;
    const bulk = collectBulk();
    if (bulk === null) return null;
    return { ...govde, bulk };
  }
  const load = collectLoad();
  if (load === null) return null;
  return { ...govde, load };
}

function centimetreText(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return `${Number.isInteger(value) ? value : value.toFixed(1)} cm`;
}

function setPlanWarning(text, tone) {
  if (!text) {
    planWarning.className = 'message hidden';
    planWarning.textContent = '';
    return;
  }
  planWarning.className = `message ${tone}`;
  planWarning.textContent = text;
}

function updatePlanAvailability() {
  planButton.disabled = collectRequest() === null;
}

const LOAD_TYPE_HINTS = {
  ayrik: 'Çuvallı çimento, tuğla, briket, fayans, paletli yük — adet üzerinden hesaplanır.',
  dokme: 'Kum, çakıl, mıcır, dökme çimento — adet yok; tonaj veya m³ girilir, hesap hacim ve malzemenin doğal şev açısı üzerinden yürür.',
};

function applyLoadType() {
  const tip = currentLoadType();
  alanAyrik.classList.toggle('hidden', tip !== 'ayrik');
  alanDokme.classList.toggle('hidden', tip !== 'dokme');
  loadTypeHint.textContent = LOAD_TYPE_HINTS[tip];
  // Derinlik dökmede zorunlu: hacim hesabı ona dayanıyor.
  bedFields.depth.required = tip === 'dokme';
  planResult.classList.add('hidden');
  setPlanWarning('', '');
  schedulePlan();
}

function renderDiagram(result, yukTipi) {
  if (yukTipi === 'dokme') {
    renderBulkDiagram(result);
    return;
  }
  renderDiscreteDiagram(result);
}

// Dökme yükte kutu yok: kasa kesiti, dolum seviyesi ve tepeleme sırtı çizilir.
function renderBulkDiagram(result) {
  const width = 560;
  const height = 240;
  const marginLeft = 48;
  const marginRight = 92; // sağda ölçü etiketleri için şerit
  const marginTop = 30;
  const floorY = height - 34;
  const innerWidth = width - marginLeft - marginRight;
  const right = marginLeft + innerWidth;

  const bedLength = result.kasa.uzunluk_cm;
  const depth = result.kasa.derinlik_cm;
  const fill = Math.min(result.dolum_yuksekligi_cm, depth);
  const peak = result.tepe_yuksekligi_cm || 0;
  const angle = result.malzeme.sev_acisi_derece;

  const totalCm = Math.max(depth, result.dolum_yuksekligi_cm, fill + peak, 1);
  const vScale = (floorY - marginTop) / totalCm;
  const hScale = innerWidth / bedLength;
  const tarpY = floorY - depth * vScale;
  const fillY = floorY - fill * vScale;

  const parts = [
    `<svg viewBox="0 0 ${width} ${height}" role="img" `
    + `aria-label="Kasa yan kesiti, dolum seviyesi ve tepeleme">`,
    `<rect class="bulk-fill" x="${marginLeft}" y="${fillY.toFixed(1)}" `
    + `width="${innerWidth}" height="${(floorY - fillY).toFixed(1)}"/>`,
  ];

  if (peak > 0) {
    // Sırtın uç eğimleri malzemenin doğal şev açısıyla iner.
    const peakY = floorY - (fill + peak) * vScale;
    const run = Math.min(innerWidth / 2, (peak / Math.tan((angle * Math.PI) / 180)) * hScale);
    parts.push(
      `<path class="bulk-heap${result.asildi ? ' over' : ''}" d="M ${marginLeft} ${fillY.toFixed(1)} `
      + `L ${(marginLeft + run).toFixed(1)} ${peakY.toFixed(1)} `
      + `L ${(right - run).toFixed(1)} ${peakY.toFixed(1)} `
      + `L ${right} ${fillY.toFixed(1)} Z"/>`,
      `<text class="diagram-label${result.asildi ? ' warn' : ''}" `
      + `x="${(marginLeft + right) / 2}" y="${Math.max(12, peakY - 7).toFixed(1)}" `
      + `text-anchor="middle">tepeleme +${Math.round(peak)} cm</text>`,
    );
  }

  parts.push(
    `<path class="diagram-bed" d="M ${marginLeft} ${tarpY.toFixed(1)} L ${marginLeft} ${floorY} `
    + `L ${right} ${floorY} L ${right} ${tarpY.toFixed(1)}"/>`,
    `<line class="diagram-floor" x1="${marginLeft - 6}" y1="${floorY}" x2="${right + 6}" y2="${floorY}"/>`,
    `<line class="diagram-tarp${result.asildi ? ' breached' : ''}" x1="${marginLeft - 8}" `
    + `y1="${tarpY.toFixed(1)}" x2="${right + 6}" y2="${tarpY.toFixed(1)}"/>`,
    `<text class="diagram-label${result.asildi ? ' warn' : ''}" x="${right + 12}" `
    + `y="${(tarpY + 4).toFixed(1)}">branda ${Math.round(depth)} cm</text>`,
    `<line class="bulk-level" x1="${marginLeft - 8}" y1="${fillY.toFixed(1)}" `
    + `x2="${right + 6}" y2="${fillY.toFixed(1)}"/>`,
    `<text class="diagram-label" x="${right + 12}" y="${(fillY + 4).toFixed(1)}">`
    + `dolum ${Math.round(result.dolum_yuksekligi_cm)} cm</text>`,
    `<text class="diagram-label" x="${(marginLeft + right) / 2}" y="${height - 12}" `
    + `text-anchor="middle">kasa boyu ${Math.round(bedLength)} cm</text>`,
    '</svg>',
  );
  planDiagram.innerHTML = parts.join('');
}

function renderDiscreteDiagram(result) {
  const width = 560;
  const height = 240;
  const marginLeft = 48;
  const marginRight = 18;
  const marginTop = 28;
  const floorY = height - 34;
  const innerWidth = width - marginLeft - marginRight;

  const bedLength = result.kasa.uzunluk_cm;
  const depth = result.kasa.derinlik_cm;
  const unitLength = result.yerlesim.birim_boy_cm;
  const unitHeight = result.yuk.yukseklik_cm;
  const neededHeight = result.gereken_yukseklik_cm || unitHeight;

  // Dikey ölçek, taşma varsa taşmayı da kadraja alacak şekilde seçilir;
  // böylece branda hizasının üstünde kalan kısım gerçekten görünür.
  const totalCm = Math.max(depth || 0, neededHeight, 1);
  const vScale = (floorY - marginTop) / totalCm;
  const hScale = innerWidth / bedLength;
  const bedTopY = depth ? floorY - depth * vScale : marginTop;

  const columns = result.yerlesim.sutun;
  const maxLayers = result.yerlesim.max_kat;
  const requested = result.yuk.istenen_adet;
  // Çok yüksek istek sayılarında çizim okunmaz hale gelmesin.
  const drawnLayers = Math.min(result.gereken_kat || 0, 14);
  const boxWidth = unitLength * hScale;
  const boxHeight = unitHeight * vScale;

  const parts = [
    `<svg viewBox="0 0 ${width} ${height}" role="img" `
    + `aria-label="Kasa yan kesiti ve istif yüksekliği">`,
  ];

  const perLayer = result.yerlesim.katman_adet;
  const rows = Math.max(1, result.yerlesim.satir);
  // Ağırlık kısıtı varsa kapasitenin ötesindeki birimler yer olarak sığar ama
  // taşınamaz; bunları ayrı göstermezsek çizim "hepsi sığıyor" der.
  const weightLimited = result.kisit === 'tonaj' ? result.kapasite_adet : Infinity;
  for (let layer = 0; layer < drawnLayers; layer += 1) {
    // Yan kesitte derinlik görünmez: bir sütun, arkalı önlü `satir` adet
    // taşır. Görünen sütun sayısı bu yüzden adetten türetilir — doğrudan
    // sütun sayısı çizilirse az adet bile kasayı dolu gösterir.
    const inLayerItems = Math.min(perLayer, Math.max(0, requested - layer * perLayer));
    const visibleColumns = Math.min(columns, Math.ceil(inLayerItems / rows));
    const over = depth && layer >= maxLayers;
    const y = floorY - (layer + 1) * boxHeight;
    for (let column = 0; column < visibleColumns; column += 1) {
      const x = marginLeft + column * boxWidth;
      const firstItem = layer * perLayer + column * rows;
      const heavy = !over && firstItem >= weightLimited;
      const cls = over ? ' over' : (heavy ? ' heavy' : '');
      parts.push(
        `<rect class="diagram-box${cls}" x="${x.toFixed(1)}" `
        + `y="${y.toFixed(1)}" width="${Math.max(1, boxWidth - 1.5).toFixed(1)}" `
        + `height="${Math.max(1, boxHeight - 1.5).toFixed(1)}" rx="1.5"/>`,
      );
    }
  }
  if (weightLimited !== Infinity && requested > weightLimited) {
    parts.push(
      `<text class="diagram-label warn" x="${marginLeft + innerWidth - 4}" y="${marginTop - 8}" `
      + `text-anchor="end">taralı kısım ağırlık limitini aşıyor</text>`,
    );
  }

  // Kasa: sol duvar, taban, sağ duvar (üstü açık).
  parts.push(
    `<path class="diagram-bed" d="M ${marginLeft} ${bedTopY.toFixed(1)} `
    + `L ${marginLeft} ${floorY} L ${marginLeft + innerWidth} ${floorY} `
    + `L ${marginLeft + innerWidth} ${bedTopY.toFixed(1)}"/>`,
    `<line class="diagram-floor" x1="${marginLeft - 6}" y1="${floorY}" `
    + `x2="${marginLeft + innerWidth + 6}" y2="${floorY}"/>`,
  );

  if (depth) {
    parts.push(
      `<line class="diagram-tarp${result.asildi ? ' breached' : ''}" `
      + `x1="${marginLeft - 10}" y1="${bedTopY.toFixed(1)}" `
      + `x2="${marginLeft + innerWidth + 10}" y2="${bedTopY.toFixed(1)}"/>`,
      `<text class="diagram-label" x="4" y="${(bedTopY - 6).toFixed(1)}">branda hizası</text>`,
      `<text class="diagram-label" x="4" y="${(floorY - 6).toFixed(1)}">`
      + `${Math.round(depth)} cm</text>`,
    );
  }
  if (result.asildi && result.asim_cm > 0) {
    const overflowY = floorY - neededHeight * vScale;
    parts.push(
      `<text class="diagram-label warn" x="${marginLeft + innerWidth - 4}" `
      + `y="${Math.max(12, overflowY - 6).toFixed(1)}" text-anchor="end">`
      + `+${result.asim_cm} cm taşıyor</text>`,
    );
  }
  parts.push(
    `<text class="diagram-label" x="${marginLeft + innerWidth / 2}" y="${height - 12}" `
    + `text-anchor="middle">kasa boyu ${Math.round(bedLength)} cm</text>`,
    '</svg>',
  );
  planDiagram.innerHTML = parts.join('');
}

function hucre(id, etiket, deger) {
  document.querySelector(`#${id}-label`).textContent = etiket;
  document.querySelector(`#${id}`).textContent = deger;
}

function renderDiscretePlan(result) {
  if (result.durum === 'sigmiyor_taban') {
    setPlanWarning(
      'Bu yük kasa tabanına hiçbir yönde sığmıyor — yük ölçülerini kontrol edin.',
      'error',
    );
  } else if (result.durum === 'sigmiyor_yukseklik') {
    setPlanWarning(
      `Tek bir birim bile branda hizasını ${result.asim_cm} cm aşıyor.`,
      'error',
    );
  } else if (result.asildi) {
    setPlanWarning(
      `Branda hizası ${result.asim_cm} cm aşılıyor. `
      + `En fazla ${result.kapasite_adet} adet alınabilir; `
      + `${result.asim_baslangic_adet}. adetten itibaren hiza aşılır.`,
      'rejected',
    );
  } else if (result.durum === 'tonaj_limiti_asildi') {
    setPlanWarning(
      `Yer var ama ağırlık yetmiyor: ${result.tasima_limiti_t} ton limitle en fazla `
      + `${result.kapasite_adet} adet taşınabilir (kasaya hacmen ${result.hacim_kapasitesi_adet} adet sığıyor). `
      + `${result.fazlalik_adet} adet dışarıda kalıyor.`,
      'rejected',
    );
  } else if (result.durum === 'kapasite_yetersiz') {
    setPlanWarning(
      `Kasaya en fazla ${result.kapasite_adet} adet sığıyor, ${result.fazlalik_adet} adet dışarıda kalıyor.`
      + (result.yuk.istiflenebilir ? ' Derinlik girilirse kaç kat çıkılabileceği hesaplanır.' : ' Yük istiflenemez işaretli.'),
      'notice',
    );
  } else {
    setPlanWarning(
      `${result.sigan_adet} adet sığıyor · ${result.kalan_adet_kapasitesi} adet daha yer var.`,
      'accepted',
    );
  }

  const fits = result.durum === 'uygun';
  hucre('plan-fit', 'Sığan adet', `${result.sigan_adet} adet`);
  hucre(
    'plan-capacity',
    result.kisit === 'tonaj' ? 'Kapasite (ağırlıkla)' : 'Toplam kapasite',
    `${result.kapasite_adet} adet`,
  );
  hucre('plan-excess', 'Fazlalık', `${result.fazlalik_adet} adet`);
  hucre(
    'plan-remaining',
    'Kalan yükseklik',
    fits || result.durum === 'kapasite_yetersiz' || result.durum === 'tonaj_limiti_asildi'
      ? centimetreText(result.kalan_yukseklik_cm)
      : '—',
  );

  const notes = [];
  if (result.kapasite_adet > 0) {
    notes.push(
      `${result.yerlesim.sutun} × ${result.yerlesim.satir} dizilim`
      + ` × ${result.yerlesim.max_kat} kat`
      + (result.yerlesim.secilen_yonelim === 'cevrilmis' ? ' (yük 90° çevrildi)' : ''),
    );
    notes.push(`taban doluluğu %${Math.round(result.taban_doluluk_orani * 100)}`);
    if (result.hacim_doluluk_orani > 0) {
      notes.push(`hacim doluluğu %${Math.round(result.hacim_doluluk_orani * 100)}`);
    }
    notes.push(`istif yüksekliği ${centimetreText(result.dolu_yukseklik_cm)}`);
  }
  if (typeof result.toplam_agirlik_t === 'number') {
    notes.push(`toplam ağırlık ${result.toplam_agirlik_t} ton`);
  }
  if (result.uyarilar.includes('derinlik_bilinmiyor_tek_katman_varsayildi')) {
    notes.push('derinlik girilmediği için tek katman varsayıldı');
  }
  planNote.textContent = notes.length ? `${notes.join(' · ')}.` : '';
}

function renderBulkPlan(result) {
  const malzeme = MALZEME_ADLARI[result.malzeme.ad] || result.malzeme.ad || 'malzeme';
  if (result.asildi) {
    const sebep = result.uyarilar.includes('asim_tepeleme_yuklemeden')
      ? ' Düz doldurulursa sığıyor; aşımın sebebi tepeleme yükleme.'
      : '';
    setPlanWarning(
      `Branda hizası ${result.asim_cm} cm aşılıyor.${sebep}`,
      'rejected',
    );
  } else if (result.durum === 'tonaj_limiti_asildi') {
    setPlanWarning(
      `İstenen ${result.istenen_tonaj_t} ton, ${result.tasima_limiti_t} ton taşıma limitini aşıyor. `
      + `En fazla ${result.yuklenebilir_tonaj_t} ton yüklenebilir.`,
      'rejected',
    );
  } else {
    setPlanWarning(
      `${result.istenen_tonaj_t} ton ${malzeme.toLowerCase()} sığıyor · `
      + `branda hizasına ${centimetreText(result.kalan_yukseklik_cm)} kalıyor.`,
      'accepted',
    );
  }

  hucre('plan-fit', 'Yüklenen', `${result.istenen_tonaj_t} ton`);
  hucre(
    'plan-capacity',
    result.kisit === 'tonaj' ? 'Yüklenebilir (limit)' : 'Hizaya kadar',
    `${result.yuklenebilir_tonaj_t} ton`,
  );
  hucre('plan-excess', 'Branda aşımı', result.asildi ? `${result.asim_cm} cm` : '—');
  hucre('plan-remaining', 'Kalan yükseklik', centimetreText(result.kalan_yukseklik_cm));

  const notes = [
    `${malzeme} ${result.malzeme.yogunluk_t_m3} t/m³`,
    `${result.istenen_hacim_m3} m³ → dolum ${centimetreText(result.dolum_yuksekligi_cm)}`,
    `kasa hizaya kadar ${result.hizaya_kadar_hacim_m3} m³ / ${result.hizaya_kadar_tonaj_t} ton`,
    `doluluk %${Math.round(result.doluluk_orani * 100)}`,
  ];
  if (result.malzeme.tepeleme) {
    notes.push(
      `tepeleme sırtı +${centimetreText(result.tepe_yuksekligi_cm)} `
      + `(şev açısı ${result.malzeme.sev_acisi_derece}°)`,
    );
  }
  planNote.textContent = `${notes.join(' · ')}.`;
}

function renderPlan(result, reveal) {
  const badge = PLAN_BADGES[result.durum] || { text: result.durum, cls: '' };
  const yukTipi = result.yuk_tipi === 'dokme' ? 'dokme' : 'ayrik';

  if (yukTipi === 'dokme') renderBulkPlan(result);
  else renderDiscretePlan(result);

  if (!reveal && planResult.classList.contains('hidden')) return;

  planStatusBadge.textContent = badge.text;
  planStatusBadge.className = `plan-badge ${badge.cls}`;
  renderDiagram(result, yukTipi);
  planResult.classList.remove('hidden');
}

async function requestPlan(reveal) {
  const govde = collectRequest();
  if (govde === null) {
    setPlanWarning('', '');
    return;
  }
  const generation = ++planGeneration;
  try {
    const response = await fetch('/api/plan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(govde),
    });
    const data = await response.json().catch(() => null);
    if (generation !== planGeneration) return;
    if (!response.ok || !data || data.ok !== true) {
      setPlanWarning((data && data.message) || 'Hesap yapılamadı.', 'error');
      return;
    }
    renderPlan(data, reveal);
  } catch (error) {
    if (generation !== planGeneration) return;
    setPlanWarning('Sunucuya ulaşılamadı.', 'error');
  }
}

function schedulePlan() {
  updatePlanAvailability();
  window.clearTimeout(planTimer);
  // Yazarken her tuşta istek atmamak için kısa bir bekleme.
  planTimer = window.setTimeout(() => requestPlan(false), 300);
}

[
  ...Object.values(bedFields),
  ...Object.values(loadFields),
  ...Object.values(bulkFields),
  payloadLimitField,
].forEach((element) => {
  element.addEventListener('input', schedulePlan);
  element.addEventListener('change', schedulePlan);
});

loadTypeRadios.forEach((radio) => radio.addEventListener('change', applyLoadType));

// Malzeme listesi sunucudan gelir; yoğunluk ve şev açısı orada tanımlı,
// arayüzde ikinci bir kopyası tutulmaz.
fetch('/api/materials', { headers: { Accept: 'application/json' } })
  .then((response) => (response.ok ? response.json() : Promise.reject(new Error())))
  .then((data) => {
    const liste = Object.keys(data.malzemeler || {});
    bulkFields.material.innerHTML = liste
      .map((anahtar) => {
        const veri = data.malzemeler[anahtar];
        const ad = MALZEME_ADLARI[anahtar] || anahtar;
        return `<option value="${anahtar}">${ad} (${veri.yogunluk_t_m3} t/m³)</option>`;
      })
      .join('');
  })
  .catch(() => {
    bulkFields.material.innerHTML = '<option value="kum">Kum</option>';
  });

applyLoadType();

planForm.addEventListener('submit', (event) => {
  event.preventDefault();
  window.clearTimeout(planTimer);
  requestPlan(true);
});

function fillBedFromMeasurement(bed) {
  if (!bed) return;
  if (typeof bed.length_cm === 'number') bedFields.length.value = Math.round(bed.length_cm);
  if (typeof bed.width_cm === 'number') bedFields.width.value = Math.round(bed.width_cm);
  if (typeof bed.depth_cm === 'number') bedFields.depth.value = Math.round(bed.depth_cm);
  // Derinlik ölçülmez, tahmindir; kullanıcı bunu görüp düzeltebilsin.
  const estimated = typeof bed.depth_source === 'string' && bed.depth_source.startsWith('estimated');
  depthBadge.classList.toggle('hidden', !estimated);
  schedulePlan();
}

fetch('/api/config', { headers: { Accept: 'application/json' } })
  .then((response) => response.ok ? response.json() : Promise.reject(new Error()))
  .then((config) => {
    if (Number.isFinite(config.max_upload_bytes) && config.max_upload_bytes > 0) {
      maxUploadBytes = config.max_upload_bytes;
    }
    if (Number.isFinite(config.request_timeout_seconds) && config.request_timeout_seconds > 0) {
      requestTimeoutMs = (config.request_timeout_seconds + 5) * 1000;
    }
    uploadLimits.textContent = `JPG veya PNG · En fazla ${(maxUploadBytes / 1024 / 1024).toFixed(1)} MB`;
  })
  .catch(() => {
    uploadLimits.textContent = 'JPG veya PNG';
  });
