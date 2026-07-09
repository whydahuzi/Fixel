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
        label: 'Floor Plan 0002',
        glb: 'assets/models/0002.glb',
        input: 'assets/images/inputs/0002.jpg',
        poster: 'assets/images/renders/0002_angled_se.jpg',
        orbit: '-30deg 48deg 100%'
    },
    {
        id: 'faf62fbc',
        label: '3D-FRONT faf62fbc',
        glb: 'assets/models/faf62fbc.glb',
        input: 'assets/images/inputs/faf62fbc.jpg',
        poster: 'assets/images/renders/faf62fbc_angled_se.jpg',
        orbit: '-30deg 48deg 100%'
    },
    {
        id: 'e6e919bb',
        label: '3D-FRONT e6e919bb',
        glb: 'assets/models/e6e919bb.glb',
        input: 'assets/images/inputs/e6e919bb.jpg',
        poster: 'assets/images/renders/e6e919bb_angled_se.jpg',
        orbit: '-35deg 58deg 105%'
    },
    {
        id: 'fa21ce43',
        label: '3D-FRONT fa21ce43',
        glb: 'assets/models/fa21ce43.glb',
        input: 'assets/images/inputs/fa21ce43.jpg',
        poster: 'assets/images/renders/fa21ce43_angled_se.jpg',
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
        <div class="viewer-glow"></div>
        <div class="progress-bar-wrap"><div class="progress-bar" id="mvProgress"></div></div>
        <div class="viewer-controls" aria-label="3D viewer controls">
            <button type="button" data-view="reset">Reset</button>
            <button type="button" data-view="top">Top</button>
            <button type="button" data-view="iso">Iso</button>
            <button type="button" data-view="front">Front</button>
            <button type="button" data-view="spin">Spin</button>
        </div>
        <model-viewer
            src="${m.glb}"
            camera-controls
            auto-rotate
            auto-rotate-delay="800"
            rotation-per-second="22deg"
            camera-orbit="${m.orbit}"
            min-camera-orbit="auto 0deg 8%"
            max-camera-orbit="auto 178deg 650%"
            min-field-of-view="8deg"
            max-field-of-view="95deg"
            interpolation-decay="95"
            interaction-prompt="none"
            exposure="1.12"
            shadow-intensity="0.95"
            shadow-softness="0.9"
            tone-mapping="neutral"
            touch-action="none">
        </model-viewer>`;
    const mv = main.querySelector('model-viewer');
    const bar = main.querySelector('#mvProgress');
    const controls = main.querySelector('.viewer-controls');
    bindViewerControls(mv, m, controls);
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
    { id: '0007',         set: 'floor plan', video: 'assets/videos/floor_plan/0007.mp4',         input: 'assets/images/inputs/0007.jpg' },
    { id: '0005',         set: 'floor plan', video: 'assets/videos/floor_plan/0005.mp4',         input: 'assets/images/inputs/0005.jpg' },
    { id: '0009',         set: 'floor plan', video: 'assets/videos/floor_plan/0009.mp4',         input: 'assets/images/inputs/0009.jpg' },
    { id: '20_0_13_3',    set: 'floor plan', video: 'assets/videos/floor_plan/20_0_13_3.mp4',    input: 'assets/images/inputs/20_0_13_3.jpg' },
    { id: 'floor_plan',   set: 'floor plan', video: 'assets/videos/floor_plan/floor_plan.mp4',   input: 'assets/images/inputs/floor_plan.jpg' },
    { id: 'floor_plan_2', set: 'floor plan', video: 'assets/videos/floor_plan/floor_plan_2.mp4', input: 'assets/images/inputs/floor_plan_2.jpg' },
    { id: 'floor_plan_5', set: 'floor plan', video: 'assets/videos/floor_plan/floor_plan_5.mp4', input: 'assets/images/inputs/floor_plan_5.jpg' },
    { id: 'f36740a2',     set: '3D-FRONT',   video: 'assets/videos/3dfront/f36740a2.mp4',        input: 'assets/images/inputs/f36740a2.jpg' },
    { id: 'f96229ee',     set: '3D-FRONT',   video: 'assets/videos/3dfront/f96229ee.mp4',        input: 'assets/images/inputs/f96229ee.jpg' },
    { id: 'e5f11661',     set: '3D-FRONT',   video: 'assets/videos/3dfront/e5f11661.mp4',        input: 'assets/images/inputs/e5f11661.jpg' },
    { id: 'f7bb4bf9',     set: '3D-FRONT',   video: 'assets/videos/3dfront/f7bb4bf9.mp4',        input: 'assets/images/inputs/f7bb4bf9.jpg' },
    { id: 'f32ae7af',     set: '3D-FRONT',   video: 'assets/videos/3dfront/f32ae7af.mp4',        input: 'assets/images/inputs/f32ae7af.jpg' },
    { id: 'df7f3d31',     set: '3D-FRONT',   video: 'assets/videos/3dfront/df7f3d31.mp4',        input: 'assets/images/inputs/df7f3d31.jpg' },
    { id: 'e525ddc0',     set: '3D-FRONT',   video: 'assets/videos/3dfront/e525ddc0.mp4',        input: 'assets/images/inputs/e525ddc0.jpg' },
    { id: 'e802c7bd',     set: '3D-FRONT',   video: 'assets/videos/3dfront/e802c7bd.mp4',        input: 'assets/images/inputs/e802c7bd.jpg' }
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
                <div class="input-thumb-frame" aria-label="Draggable zoomable input thumbnail">
                    <img class="input-thumb" src="${item.input}" alt="${item.id} input" loading="lazy">
                    <span class="input-thumb-resize" aria-hidden="true"></span>
                </div>
            </div>
            <div class="gallery-caption">
                <span>Scene ${item.id}</span>
                <span class="tag">${item.set}</span>
            </div>`;
        const media = card.querySelector('.gallery-media');
        const video = card.querySelector('video');
        const inputThumb = card.querySelector('.input-thumb-frame');
        let hoverTimer = null;
        makeInputThumbInteractive(inputThumb, media);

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
function makeInputThumbInteractive(thumb, media) {
    const handle = thumb.querySelector('.input-thumb-resize');
    const state = {
        x: 10,
        y: 10,
        scale: 1,
        mode: null,
        pointerId: null,
        startX: 0,
        startY: 0,
        originX: 10,
        originY: 10,
        originScale: 1
    };

    function apply() {
        thumb.style.left = `${state.x}px`;
        thumb.style.top = `${state.y}px`;
        thumb.style.transform = `scale(${state.scale.toFixed(3)})`;
    }

    function clampPosition() {
        const mediaRect = media.getBoundingClientRect();
        const thumbRect = thumb.getBoundingClientRect();
        const margin = 8;
        const minX = -thumbRect.width + margin;
        const minY = -thumbRect.height + margin;
        const maxX = mediaRect.width - margin;
        const maxY = mediaRect.height - margin;
        state.x = Math.min(maxX, Math.max(minX, state.x));
        state.y = Math.min(maxY, Math.max(minY, state.y));
    }

    function setScale(nextScale) {
        state.scale = Math.min(3.2, Math.max(0.55, nextScale));
        clampPosition();
        apply();
    }

    function startPointer(event, mode) {
        event.preventDefault();
        event.stopPropagation();
        state.mode = mode;
        state.pointerId = event.pointerId;
        state.startX = event.clientX;
        state.startY = event.clientY;
        state.originX = state.x;
        state.originY = state.y;
        state.originScale = state.scale;
        thumb.classList.toggle('dragging', mode === 'drag');
        thumb.classList.toggle('resizing', mode === 'resize');
        thumb.setPointerCapture(event.pointerId);
    }

    thumb.addEventListener('pointerdown', (event) => {
        startPointer(event, 'drag');
    });

    handle.addEventListener('pointerdown', (event) => {
        startPointer(event, 'resize');
    });

    thumb.addEventListener('pointermove', (event) => {
        if (!state.mode || event.pointerId !== state.pointerId) return;
        event.preventDefault();
        event.stopPropagation();

        if (state.mode === 'resize') {
            const dx = event.clientX - state.startX;
            const dy = event.clientY - state.startY;
            const distance = Math.max(dx, dy);
            setScale(state.originScale + distance / 140);
            return;
        }

        state.x = state.originX + event.clientX - state.startX;
        state.y = state.originY + event.clientY - state.startY;
        clampPosition();
        apply();
    });

    function endPointer(event) {
        if (event.pointerId !== state.pointerId) return;
        state.mode = null;
        state.pointerId = null;
        thumb.classList.remove('dragging', 'resizing');
    }

    thumb.addEventListener('pointerup', endPointer);
    thumb.addEventListener('pointercancel', endPointer);
    thumb.addEventListener('click', (event) => {
        event.preventDefault();
        event.stopPropagation();
    });

    thumb.addEventListener('dblclick', (event) => {
        event.preventDefault();
        event.stopPropagation();
        setScale(state.scale < 1.8 ? state.scale + 0.45 : 1);
    });

    thumb.addEventListener('wheel', (event) => {
        event.preventDefault();
        event.stopPropagation();
        setScale(state.scale + (event.deltaY < 0 ? 0.16 : -0.16));
    }, { passive: false });

    apply();
}
function bindViewerControls(mv, model, controls) {
    controls.addEventListener('click', (event) => {
        const button = event.target.closest('button[data-view]');
        if (!button) return;
        const view = button.dataset.view;
        if (view === 'spin') {
            mv.toggleAttribute('auto-rotate');
            button.classList.toggle('active', mv.hasAttribute('auto-rotate'));
            return;
        }

        mv.removeAttribute('auto-rotate');
        controls.querySelector('[data-view="spin"]')?.classList.remove('active');
        const orbit = {
            reset: model.orbit,
            top: '0deg 0deg 115%',
            iso: '-35deg 58deg 105%',
            front: '0deg 82deg 120%'
        }[view];
        if (!orbit) return;
        mv.cameraOrbit = orbit;
        mv.fieldOfView = view === 'top' ? '28deg' : '35deg';
        mv.jumpCameraToGoal();
    });
    controls.querySelector('[data-view="spin"]')?.classList.add('active');
}
