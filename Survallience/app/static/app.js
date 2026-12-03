// DOM Elements
const alertList = document.getElementById('alert-list');
const clearBtn = document.getElementById('clear-btn');
const clockEl = document.getElementById('clock');
const connBadge = document.getElementById('conn-badge');
const connLabel = document.getElementById('conn-label');

const statTotal = document.getElementById('stat-total');
const statThreats = document.getElementById('stat-threats');
const statNormal = document.getElementById('stat-normal');
const statUptime = document.getElementById('stat-uptime');

const threatBadge = document.getElementById('threat-badge');
const threatLabel = document.getElementById('threat-label');
const threatPct = document.getElementById('threat-pct');
const threatBar = document.getElementById('threat-bar');
const detectionBox = document.getElementById('detection-box');
const fpsCounter = document.getElementById('fps-counter');

// State
let stats = { total: 0, threats: 0, normal: 0 };
let startTime = Date.now();
let currentThreatLevel = 0; // 0 to 100
let threatDecayTimer = null;
let detectionTimeout = null;

// Initialize WebSocket connection
const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
const wsUrl = `${protocol}//${window.location.host}/ws`;
let socket;

function connectWebSocket() {
    socket = new WebSocket(wsUrl);

    socket.onopen = () => {
        console.log('Connected to Surveillance WebSocket');
        updateConnectionStatus(true);
        addAlert({
            type: 'System',
            message: 'Real-time connection established. Awaiting feed...',
            timestamp: new Date().toLocaleTimeString()
        }, 'system');
    };

    socket.onmessage = (event) => {
        const data = JSON.parse(event.data);
        handleIncomingEvent(data);
    };

    socket.onclose = () => {
        updateConnectionStatus(false);
        addAlert({
            type: 'System',
            message: 'Connection lost. Retrying...',
            timestamp: new Date().toLocaleTimeString()
        }, 'warning');
        setTimeout(connectWebSocket, 3000);
    };
}

function updateConnectionStatus(isOnline) {
    if (isOnline) {
        connBadge.className = 'conn-badge online';
        connLabel.textContent = 'ONLINE';
    } else {
        connBadge.className = 'conn-badge offline';
        connLabel.textContent = 'OFFLINE';
    }
}

function handleIncomingEvent(data) {
    // Expected data format: { type: 'Detection', message: '...', timestamp: '...' }
    // or sometimes 'Suspicious' vs 'Normal'
    
    // We will loosely determine if it's suspicious based on text content if explicit flag is missing
    const msg = data.message.toLowerCase();
    const isSuspicious = msg.includes('fight') || msg.includes('violence') || msg.includes('suspicious');
    
    stats.total++;
    
    if (isSuspicious) {
        stats.threats++;
        triggerThreatAlert();
        addAlert(data, 'warning');
    } else {
        stats.normal++;
        addAlert(data, 'normal');
    }
    
    updateStatsUI();
}

function triggerThreatAlert() {
    playAlertSound();
    
    // Show HUD Box
    detectionBox.classList.remove('hidden');
    document.querySelector('.video-card').classList.add('video-alert');
    
    clearTimeout(detectionTimeout);
    detectionTimeout = setTimeout(() => {
        detectionBox.classList.add('hidden');
        document.querySelector('.video-card').classList.remove('video-alert');
    }, 3000);
    
    // Spike threat level
    currentThreatLevel = Math.min(100, currentThreatLevel + 40);
    updateThreatUI();
}

function addAlert(data, severity) {
    const item = document.createElement('div');
    item.className = `alert-item alert-${severity}`;
    
    const displayType = data.type ? data.type.toUpperCase() : (severity === 'warning' ? 'ALERT' : 'INFO');
    const timestamp = data.timestamp || new Date().toLocaleTimeString();

    item.innerHTML = `
        <div class="alert-row">
            <span class="alert-type">${displayType}</span>
            <span class="alert-time">${timestamp}</span>
        </div>
        <div class="alert-msg">${data.message}</div>
    `;

    alertList.insertBefore(item, alertList.firstChild);

    // Keep max 50 items
    if (alertList.children.length > 50) {
        alertList.removeChild(alertList.lastChild);
    }
}

function updateStatsUI() {
    statTotal.textContent = stats.total;
    statThreats.textContent = stats.threats;
    statNormal.textContent = stats.normal;
}

function updateThreatUI() {
    threatPct.textContent = `${Math.round(currentThreatLevel)}%`;
    threatBar.style.width = `${currentThreatLevel}%`;
    
    if (currentThreatLevel < 30) {
        threatBadge.className = 'threat-badge threat-low';
        threatLabel.textContent = 'THREAT: LOW';
    } else if (currentThreatLevel < 70) {
        threatBadge.className = 'threat-badge threat-high'; // You could add medium
        threatLabel.textContent = 'THREAT: MED';
        threatBadge.style.color = 'var(--accent-yellow)';
        threatBadge.style.borderColor = 'rgba(245, 158, 11, 0.3)';
    } else {
        threatBadge.className = 'threat-badge threat-high';
        threatLabel.textContent = 'THREAT: HIGH';
        threatBadge.style.color = ''; // reset inline
        threatBadge.style.borderColor = '';
    }
}

// Decay threat level over time
setInterval(() => {
    if (currentThreatLevel > 0) {
        currentThreatLevel = Math.max(0, currentThreatLevel - 2);
        updateThreatUI();
    }
}, 1000);

function playAlertSound() {
    try {
        const context = new (window.AudioContext || window.webkitAudioContext)();
        const oscillator = context.createOscillator();
        const gain = context.createGain();
        
        oscillator.type = 'sawtooth';
        oscillator.frequency.setValueAtTime(440, context.currentTime);
        oscillator.frequency.exponentialRampToValueAtTime(880, context.currentTime + 0.1);
        
        gain.gain.setValueAtTime(0.1, context.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.01, context.currentTime + 0.3);
        
        oscillator.connect(gain);
        gain.connect(context.destination);
        
        oscillator.start();
        oscillator.stop(context.currentTime + 0.3);
    } catch(e) {}
}

// Clear Log
clearBtn.addEventListener('click', () => {
    alertList.innerHTML = '';
});

// Clock & Uptime
setInterval(() => {
    const now = new Date();
    clockEl.textContent = now.toLocaleTimeString('en-US', { hour12: false });
    
    const diff = Math.floor((now.getTime() - startTime) / 1000);
    const mins = Math.floor(diff / 60).toString().padStart(2, '0');
    const secs = (diff % 60).toString().padStart(2, '0');
    statUptime.textContent = `${mins}:${secs}`;
}, 1000);

// Real FPS — count how many MJPEG frames actually arrive per second
let _frameCount = 0;
const videoImg = document.getElementById('video-feed');
videoImg.addEventListener('load', () => { _frameCount++; });

setInterval(() => {
    fpsCounter.textContent = `${_frameCount} FPS`;
    _frameCount = 0;
}, 1000);

// Init
connectWebSocket();
