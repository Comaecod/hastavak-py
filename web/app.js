// HastaVak - Frontend JavaScript
// Communicates with Python backend via window.pywebview.api

let pollingInterval = null;
let isCollecting = false;

// DOM elements
const els = {
    tabLive: document.querySelector('[data-tab="live"]'),
    tabTrain: document.querySelector('[data-tab="train"]'),
    tabContentLive: document.getElementById('tab-live'),
    tabContentTrain: document.getElementById('tab-train'),

    // Live elements
    livePlaceholder: document.getElementById('live-placeholder'),
    liveFeed: document.getElementById('live-feed'),
    gestureText: document.getElementById('gesture-text'),
    meaningText: document.getElementById('meaning-text'),
    confidenceText: document.getElementById('confidence-text'),
    btnStart: document.getElementById('btn-start'),
    btnStop: document.getElementById('btn-stop'),
    statusText: document.getElementById('status-text'),

    // Train elements
    trainPlaceholder: document.getElementById('train-placeholder'),
    trainFeed: document.getElementById('train-feed'),
    gestureName: document.getElementById('gesture-name'),
    gestureMeaning: document.getElementById('gesture-meaning'),
    btnSaveGesture: document.getElementById('btn-save-gesture'),
    btnCollectStart: document.getElementById('btn-collect-start'),
    btnCollectStop: document.getElementById('btn-collect-stop'),
    sampleCount: document.getElementById('sample-count'),
    btnTrain: document.getElementById('btn-train'),
    gesturesList: document.getElementById('gestures-list'),
};

// Tab switching
function showTab(tabName) {
    els.tabLive.classList.remove('active');
    els.tabTrain.classList.remove('active');
    els.tabContentLive.style.display = 'none';
    els.tabContentTrain.style.display = 'none';

    if (tabName === 'live') {
        els.tabLive.classList.add('active');
        els.tabContentLive.style.display = 'flex';
    } else {
        els.tabTrain.classList.add('active');
        els.tabContentTrain.style.display = 'flex';
        loadGestures();
    }
}

els.tabLive.addEventListener('click', () => showTab('live'));
els.tabTrain.addEventListener('click', () => showTab('train'));

// Set status message
function setStatus(msg) {
    els.statusText.textContent = msg;
}

// Live camera functions
async function startCamera() {
    const result = await window.pywebview.api.start_camera();
    if (result.ok) {
        els.livePlaceholder.style.display = 'none';
        els.liveFeed.style.display = 'block';
        els.btnStart.disabled = true;
        els.btnStop.disabled = false;
        setStatus('Live detection running.');
        startPolling();
    } else {
        alert(result.error || 'Failed to start camera.');
    }
}

async function stopCamera() {
    await window.pywebview.api.stop_camera();
    stopPolling();
    els.livePlaceholder.style.display = 'flex';
    els.liveFeed.style.display = 'none';
    els.btnStart.disabled = false;
    els.btnStop.disabled = true;
    els.gestureText.textContent = 'Recognized text will show up here';
    els.meaningText.textContent = '';
    els.confidenceText.textContent = '';
    setStatus('Camera stopped.');
}

els.btnStart.addEventListener('click', startCamera);
els.btnStop.addEventListener('click', stopCamera);

// Polling loop for camera frames
async function startPolling() {
    if (pollingInterval) return;
    pollingInterval = setInterval(pollFrame, 100);
}

function stopPolling() {
    if (pollingInterval) {
        clearInterval(pollingInterval);
        pollingInterval = null;
    }
}

async function pollFrame() {
    const result = await window.pywebview.api.get_frame();
    if (!result.ok) return;

    // Update image
    els.liveFeed.src = result.image;

    // Update detected text
    if (result.gesture) {
        els.gestureText.textContent = result.gesture === 'Unknown Gesture' ? 'Unknown Gesture' : result.gesture;
        els.meaningText.textContent = result.meaning || '';
        if (result.confidence !== null && result.confidence !== undefined) {
            els.confidenceText.textContent = `Confidence: ${(result.confidence * 100).toFixed(0)}%`;
        } else {
            els.confidenceText.textContent = '';
        }
    } else {
        els.gestureText.textContent = 'Recognized text will show up here';
        els.meaningText.textContent = '';
        els.confidenceText.textContent = '';
    }

    setStatus(result.status || 'Ready');
}

// Gesture management
async function loadGestures() {
    const gestures = await window.pywebview.api.get_gestures();
    els.gesturesList.innerHTML = '';
    gestures.forEach(g => {
        const div = document.createElement('div');
        div.className = 'gesture-item';
        div.innerHTML = `
            <span class="gesture-name">${escapeHtml(g.name)}</span>
            <span class="gesture-meaning">${escapeHtml(g.meaning)}</span>
            <span class="gesture-samples">${g.samples} samples</span>
        `;
        els.gesturesList.appendChild(div);
    });
}

async function saveGesture() {
    const name = els.gestureName.value.trim();
    const meaning = els.gestureMeaning.value.trim();
    if (!name) {
        alert('Please enter a gesture name.');
        return;
    }
    const result = await window.pywebview.api.add_gesture(name, meaning);
    if (result.ok) {
        els.gestureName.value = '';
        els.gestureMeaning.value = '';
        loadGestures();
        setStatus(`Gesture '${name}' saved.`);
    } else {
        alert(result.error);
    }
}

async function deleteGesture(name) {
    if (!confirm(`Delete gesture '${name}' and all its samples?`)) return;
    await window.pywebview.api.delete_gesture(name);
    loadGestures();
    setStatus(`Gesture '${name}' deleted.`);
}

els.btnSaveGesture.addEventListener('click', saveGesture);

// Collection
async function startCollection() {
    const name = els.gestureName.value.trim();
    if (!name) {
        alert('Please enter a gesture name.');
        return;
    }
    const result = await window.pywebview.api.start_collection(name);
    if (result.ok) {
        isCollecting = true;
        els.trainPlaceholder.style.display = 'none';
        els.trainFeed.style.display = 'block';
        els.btnCollectStart.disabled = true;
        els.btnCollectStop.disabled = false;
        setStatus(`Collecting samples for '${name}'...`);
        startCollectionPolling();
    } else {
        alert(result.error);
    }
}

async function stopCollection() {
    await window.pywebview.api.stop_collection();
    isCollecting = false;
    stopCollectionPolling();
    els.trainPlaceholder.style.display = 'flex';
    els.trainFeed.style.display = 'none';
    els.btnCollectStart.disabled = false;
    els.btnCollectStop.disabled = true;
    updateSampleCount();
    setStatus('Collection stopped.');
}

els.btnCollectStart.addEventListener('click', startCollection);
els.btnCollectStop.addEventListener('click', stopCollection);

let collectionInterval = null;

function startCollectionPolling() {
    if (collectionInterval) return;
    collectionInterval = setInterval(pollCollection, 100);
}

function stopCollectionPolling() {
    if (collectionInterval) {
        clearInterval(collectionInterval);
        collectionInterval = null;
    }
}

async function pollCollection() {
    if (!isCollecting) return;
    const result = await window.pywebview.api.collect_sample();
    if (result.ok) {
        updateSampleCount(result.samples);
        setStatus(result.status || 'Collecting...');
    }
}

// Training
async function trainModel() {
    const result = await window.pywebview.api.train_model();
    if (result.ok) {
        alert(result.message);
        loadGestures();
        setStatus(result.message);
    } else {
        alert(result.error || 'Training failed.');
    }
}

els.btnTrain.addEventListener('click', trainModel);

// Sample count
async function updateSampleCount(count) {
    if (count !== undefined) {
        els.sampleCount.textContent = `Samples: ${count}`;
        return;
    }
    const gestures = await window.pywebview.api.get_gestures();
    // Show count for current gesture name being collected
    const name = els.gestureName.value.trim();
    const g = gestures.find(x => x.name === name);
    els.sampleCount.textContent = `Samples: ${g ? g.samples : 0}`;
}

// Utility
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Initialize
showTab('live');

// Expose deleteGesture globally for inline use
window.deleteGesture = deleteGesture;
