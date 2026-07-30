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
