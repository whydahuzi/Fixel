/* Fixel project page interactions */

function scrollToVideo() {
    document.getElementById('videoWrapper').scrollIntoView({ behavior: 'smooth', block: 'center' });
}

/* ---------- scroll indicator ---------- */
document.addEventListener('DOMContentLoaded', () => {
    const indicator = document.getElementById('scroll-indicator');
    function checkScroll() {
        indicator.classList.toggle('hidden', window.scrollY > 20);
    }
    window.addEventListener('scroll', checkScroll);
    checkScroll();
    indicator.addEventListener('click', scrollToVideo);

    buildViewer();
    buildGallery();

    // debug/screenshot helper: ?goto=<element-id> scrolls there on load
    const target = new URLSearchParams(location.search).get('goto');
    if (target) {
        setTimeout(() => document.getElementById(target)?.scrollIntoView(), 400);
    }
});

/* ---------- interactive 3D viewer ---------- */
const MODELS = [
    {
        id: '0002',
        label: 'Scene 0002',
        glb: 'assets/models/0002.glb',
        input: 'assets/images/inputs/0002.jpg',
        poster: 'assets/images/renders/0002_angled_se.jpg',
        orbit: '-30deg 48deg 100%'
    },
    {
        id: '0007',
        label: 'Scene 0007',
        glb: 'assets/models/0007.glb',
        input: 'assets/images/inputs/0007.jpg',
        poster: 'assets/images/renders/0007_angled_se.jpg',
        orbit: '-30deg 48deg 100%'
    },
    {
        id: 'f36740a2',
        label: '3D-FRONT f36740a2',
        glb: 'assets/models/f36740a2.glb',
        input: 'assets/images/inputs/f36740a2.jpg',
        poster: 'assets/images/renders/f36740a2_angled_se.jpg',
        orbit: '-30deg 48deg 100%'
    }
];

let currentModel = null;

function buildViewer() {
    const tabs = document.getElementById('viewerTabs');
    MODELS.forEach((m, i) => {
        const tab = document.createElement('button');
        tab.className = 'viewer-tab';
        tab.textContent = m.label;
        tab.addEventListener('click', () => selectModel(m, tab));
        tabs.appendChild(tab);

        if (i === 0) {
            showViewerPrompt(m, tab);
        }
    });

    if (new URLSearchParams(location.search).get('load3d') === '1') {
        selectModel(MODELS[0], tabs.firstChild);
    }
}

function showViewerPrompt(m, tab) {
    document.querySelectorAll('.viewer-tab').forEach(t => t.classList.remove('active'));
    if (tab) tab.classList.add('active');
    currentModel = m;
    document.getElementById('viewerInput').src = m.input;

    const main = document.getElementById('viewerMain');
    main.innerHTML = '';

    const overlay = document.createElement('div');
    overlay.className = 'viewer-load';
    overlay.style.backgroundImage = `url('${m.poster}')`;
    overlay.innerHTML = `
        <button class="viewer-load-btn">
            <svg viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>
            Click a scene above to load 3D
        </button>
        <div class="viewer-load-note">Models are loaded from assets/models/*.glb</div>`;
    overlay.addEventListener('click', () => selectModel(m, tab));
    main.appendChild(overlay);
}

function selectModel(m, tab) {
    document.querySelectorAll('.viewer-tab').forEach(t => t.classList.remove('active'));
    if (tab) tab.classList.add('active');
    currentModel = m;
    document.getElementById('viewerInput').src = m.input;
    loadModel(m, document.getElementById('viewerMain'));
}

function loadModel(m, main) {
    // file:// blocks module scripts + GLB fetch; explain instead of failing silently
    if (location.protocol === 'file:') {
        main.innerHTML = `
            <div class="viewer-load" style="cursor:default;">
                <div style="max-width:520px;text-align:center;color:#fff;font-size:15px;line-height:1.7;">
                    Browsers cannot load module scripts and GLB files reliably from <b>file://</b>.<br>
                    Start a local web server from the <b>Fixel</b> directory, for example
                    <code style="background:#333;padding:2px 8px;border-radius:4px;">python -m http.server</code>,
                    then open <b>http://localhost:8000</b>, or use the deployed GitHub Pages version.
                </div>
            </div>`;
        return;
    }
    main.innerHTML = `
        <div class="progress-bar-wrap"><div class="progress-bar" id="mvProgress"></div></div>
        <model-viewer
            src="${m.glb}"
            camera-controls
            camera-orbit="${m.orbit}"
            max-camera-orbit="auto 88deg auto"
            interaction-prompt="none"
            exposure="1.05"
            shadow-intensity="0.7"
            shadow-softness="0.9"
            tone-mapping="neutral"
            touch-action="pan-y">
        </model-viewer>`;
    const mv = main.querySelector('model-viewer');
    const bar = main.querySelector('#mvProgress');
    mv.addEventListener('progress', (e) => {
        bar.style.width = (e.detail.totalProgress * 100).toFixed(1) + '%';
        if (e.detail.totalProgress >= 1) {
            setTimeout(() => bar.parentElement?.remove(), 600);
        }
    });
    mv.addEventListener('error', () => {
        main.innerHTML = `
            <div class="viewer-load" style="cursor:default;">
                <div style="color:#fff;font-size:15px;">Model failed to load. Check the asset path or network, then refresh and try again.</div>
            </div>`;
    });
}

/* ---------- gallery ---------- */
const GALLERY = [
    { id: '0001',       set: 'floor plan', video: 'assets/videos/floor_plan/0001.mp4',       input: 'assets/images/inputs/0001.jpg' },
    { id: '0003',       set: 'floor plan', video: 'assets/videos/floor_plan/0003.mp4',       input: 'assets/images/inputs/0003.jpg' },
    { id: '0004',       set: 'floor plan', video: 'assets/videos/floor_plan/0004.mp4',       input: 'assets/images/inputs/0004.jpg' },
    { id: '0005',       set: 'floor plan', video: 'assets/videos/floor_plan/0005.mp4',       input: 'assets/images/inputs/0005.jpg' },
    { id: '0006',       set: 'floor plan', video: 'assets/videos/floor_plan/0006.mp4',       input: 'assets/images/inputs/0006.jpg' },
    { id: '0009',       set: 'floor plan', video: 'assets/videos/floor_plan/0009.mp4',       input: 'assets/images/inputs/0009.jpg' },
    { id: '20_0_13_3',  set: 'floor plan', video: 'assets/videos/floor_plan/20_0_13_3.mp4',  input: 'assets/images/inputs/20_0_13_3.jpg' },
    { id: 'floor_plan', set: 'floor plan', video: 'assets/videos/floor_plan/floor_plan.mp4', input: 'assets/images/inputs/floor_plan.jpg' },
    { id: 'f96229ee',   set: '3D-FRONT',   video: 'assets/videos/3dfront/f96229ee.mp4',      input: 'assets/images/inputs/f96229ee.jpg' },
    { id: 'fa21ce43',   set: '3D-FRONT',   video: 'assets/videos/3dfront/fa21ce43.mp4',      input: 'assets/images/inputs/fa21ce43.jpg' },
    { id: 'e802c7bd',   set: '3D-FRONT',   video: 'assets/videos/3dfront/e802c7bd.mp4',      input: 'assets/images/inputs/e802c7bd.jpg' },
    { id: 'e5f11661',   set: '3D-FRONT',   video: 'assets/videos/3dfront/e5f11661.mp4',      input: 'assets/images/inputs/e5f11661.jpg' },
];

function buildGallery() {
    const gallery = document.getElementById('gallery');
    GALLERY.forEach(item => {
        const card = document.createElement('div');
        card.className = 'gallery-card';
        card.innerHTML = `
            <div class="gallery-media">
                <img class="result-view" src="assets/images/renders/${item.id}_angled_se.jpg" alt="${item.id} result" loading="lazy">
                <video muted loop playsinline preload="none">
                    <source src="${item.video}" type="video/mp4">
                </video>
                <img class="input-thumb" src="${item.input}" alt="${item.id} input" loading="lazy">
            </div>
            <div class="gallery-caption">
                <span>Scene ${item.id}</span>
                <span class="tag">${item.set}</span>
            </div>`;
        const media = card.querySelector('.gallery-media');
        const video = card.querySelector('video');
        let hoverTimer = null;

        media.addEventListener('mouseenter', () => {
            hoverTimer = setTimeout(() => {
                video.play().then(() => media.classList.add('playing')).catch(() => {});
            }, 120);
        });
        media.addEventListener('mouseleave', () => {
            clearTimeout(hoverTimer);
            media.classList.remove('playing');
            video.pause();
        });
        // tap toggle for touch devices
        media.addEventListener('click', () => {
            if (media.classList.contains('playing')) {
                media.classList.remove('playing');
                video.pause();
            } else {
                video.play().then(() => media.classList.add('playing')).catch(() => {});
            }
        });
        gallery.appendChild(card);
    });
}


