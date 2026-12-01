const COLORS = {
    H: '#e3e9f2', C: '#586b89', N: '#4865d8', O: '#df5557', F: '#63b75f',
    B: '#e5ac85', Al: '#a97aa5', Si: '#cb9774', P: '#d68d41', S: '#e8b941',
    Cl: '#5ba854', Se: '#e68e4d', Mo: '#527ac6', W: '#7e61b1', Fe: '#bc7149',
};

function elementColor(symbol) {
    if (COLORS[symbol]) return COLORS[symbol];
    let hue = 0;
    for (const character of symbol) hue = (hue * 37 + character.charCodeAt(0)) % 360;
    return `hsl(${hue} 58% 54%)`;
}

function cellCorners(cell, pbc) {
    if (!pbc.some(Boolean) || cell.some(vector => !vector.some(Boolean))) return [];
    return Array.from({ length: 8 }, (_, mask) =>
        [0, 1, 2].map(axis => cell.reduce((sum, vector, index) =>
            sum + (mask & (1 << index) ? vector[axis] : 0), 0))
    );
}

function viewBounds(points) {
    const low = [Infinity, Infinity, Infinity];
    const high = [-Infinity, -Infinity, -Infinity];
    for (const point of points) {
        for (let axis = 0; axis < 3; axis += 1) {
            low[axis] = Math.min(low[axis], point[axis]);
            high[axis] = Math.max(high[axis], point[axis]);
        }
    }
    const center = low.map((value, axis) => (value + high[axis]) / 2);
    let radius = 0;
    for (const [x, y, z] of points) {
        radius = Math.max(radius, Math.hypot(x - center[0], y - center[1], z - center[2]));
    }
    return { center, radius: Math.max(radius, 1) };
}

export function createCrystalPreview() {
    const section = document.getElementById('structure-preview');
    const content = document.getElementById('structure-content');
    const summary = document.getElementById('structure-summary');
    const status = document.getElementById('structure-status');
    const canvas = document.getElementById('structure-canvas');
    const legend = document.getElementById('structure-legend');
    const cellCheckbox = document.getElementById('structure-cell');
    const cellControl = document.getElementById('structure-cell-control');
    const context = canvas.getContext('2d');

    let request;
    let structure;
    let bounds;
    let yaw = 0;
    let pitch = 0;
    let zoom = 1;
    let drag;
    let frame;

    function redraw() {
        if (!frame) frame = requestAnimationFrame(draw);
    }

    function draw() {
        frame = null;
        if (!structure || !context) return;
        const { clientWidth: width, clientHeight: height } = canvas;
        if (!width || !height) return;
        const density = window.devicePixelRatio || 1;
        const imageWidth = Math.round(width * density);
        const imageHeight = Math.round(height * density);
        if (canvas.width !== imageWidth || canvas.height !== imageHeight) {
            canvas.width = imageWidth;
            canvas.height = imageHeight;
        }
        context.setTransform(imageWidth / width, 0, 0, imageHeight / height, 0, 0);
        context.clearRect(0, 0, width, height);

        const { center, radius } = bounds;
        const scale = zoom * Math.min(width, height) * 0.43 / radius;
        const cy = Math.cos(yaw);
        const sy = Math.sin(yaw);
        const cp = Math.cos(pitch);
        const sp = Math.sin(pitch);
        function project([x, y, z]) {
            const dx = x - center[0];
            const dy = y - center[1];
            const dz = z - center[2];
            const horizontal = dx * cy - dy * sy;
            const vertical = dx * sy + dy * cy;
            const depth = vertical * sp + dz * cp;
            const perspective = 1 / (1 - 0.22 * depth / radius);
            return {
                x: width / 2 + horizontal * scale * perspective,
                y: height / 2 - (vertical * cp - dz * sp) * scale * perspective,
                depth,
                perspective,
            };
        }

        const points = structure.positions.map(project);
        if (cellCheckbox.checked && structure.corners.length) {
            const corners = structure.corners.map(project);
            context.setLineDash([4, 4]);
            context.strokeStyle = '#768dae';
            context.lineWidth = 1;
            context.beginPath();
            for (let index = 0; index < corners.length; index += 1) {
                for (const bit of [1, 2, 4]) {
                    if (index & bit) continue;
                    const next = corners[index | bit];
                    context.moveTo(corners[index].x, corners[index].y);
                    context.lineTo(next.x, next.y);
                }
            }
            context.stroke();
            context.setLineDash([]);
        }

        context.strokeStyle = '#8294b2';
        context.lineWidth = Math.max(1, Math.min(4, scale * 0.12));
        context.lineCap = 'round';
        context.beginPath();
        for (const [from, to] of structure.bonds) {
            context.moveTo(points[from].x, points[from].y);
            context.lineTo(points[to].x, points[to].y);
        }
        context.stroke();

        const atoms = points.map((point, index) => ({ ...point, symbol: structure.symbols[index] }));
        atoms.sort((a, b) => a.depth - b.depth);
        for (const { x, y, perspective, symbol } of atoms) {
            const r = Math.min(21, Math.max(2.5, scale * (symbol === 'H' ? 0.18 : 0.30) * perspective));
            const gradient = context.createRadialGradient(x - r * 0.3, y - r * 0.32, 0, x, y, r * 1.04);
            gradient.addColorStop(0, '#ffffff');
            gradient.addColorStop(0.42, elementColor(symbol));
            gradient.addColorStop(0.86, elementColor(symbol));
            gradient.addColorStop(1, '#405371');
            context.fillStyle = gradient;
            context.beginPath();
            context.arc(x, y, r, 0, Math.PI * 2);
            context.fill();
        }
    }

    function fitView() {
        if (!structure) return;
        const points = cellCheckbox.checked ? structure.positions.concat(structure.corners) : structure.positions;
        bounds = viewBounds(points);
        redraw();
    }

    function resetView() {
        yaw = -0.32;
        pitch = 0.48;
        zoom = 1;
        fitView();
    }

    function changeZoom(factor) {
        zoom = Math.max(0.35, Math.min(6, zoom * factor));
        redraw();
    }

    new ResizeObserver(redraw).observe(canvas);
    document.getElementById('structure-zoom-out').addEventListener('click', () => changeZoom(0.8));
    document.getElementById('structure-zoom-in').addEventListener('click', () => changeZoom(1.25));
    document.getElementById('structure-reset').addEventListener('click', resetView);
    cellCheckbox.addEventListener('change', fitView);

    canvas.addEventListener('pointerdown', event => {
        if (!event.isPrimary || event.button !== 0) return;
        canvas.focus({ preventScroll: true });
        canvas.setPointerCapture(event.pointerId);
        drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
    });
    canvas.addEventListener('pointermove', event => {
        if (drag?.id !== event.pointerId) return;
        yaw += (event.clientX - drag.x) * 0.012;
        pitch += (event.clientY - drag.y) * 0.012;
        drag.x = event.clientX;
        drag.y = event.clientY;
        redraw();
    });
    canvas.addEventListener('lostpointercapture', () => { drag = null; });
    canvas.addEventListener('wheel', event => {
        event.preventDefault();
        changeZoom(event.deltaY > 0 ? 0.9 : 1.11);
    }, { passive: false });
    canvas.addEventListener('keydown', event => {
        const commands = {
            ArrowLeft: () => { yaw -= 0.14; },
            ArrowRight: () => { yaw += 0.14; },
            ArrowUp: () => { pitch -= 0.14; },
            ArrowDown: () => { pitch += 0.14; },
            '+': () => changeZoom(1.25),
            '=': () => changeZoom(1.25),
            '-': () => changeZoom(0.8),
            Home: resetView,
        };
        if (!Object.hasOwn(commands, event.key)) return;
        event.preventDefault();
        commands[event.key]();
        redraw();
    });

    return async function previewFile(file) {
        request?.abort();
        structure = null;
        summary.textContent = '';
        status.classList.remove('preview-error');
        section.classList.toggle('hidden', !file);
        content.classList.add('hidden');
        if (!file) return;
        if (!context) {
            status.textContent = '此浏览器无法显示晶体结构。';
            return;
        }
        request = new AbortController();
        const { signal } = request;
        status.textContent = '正在读取晶体结构…';
        try {
            const form = new FormData();
            form.append('file', file);
            const response = await fetch('/preview_structure', { method: 'POST', body: form, signal });
            if (!response.ok) throw new Error('预览服务暂时不可用。');
            const result = await response.json();
            if (signal.aborted) return;
            if (result.status !== 'success') throw new Error(result.message || '无法读取晶体结构。');
            structure = { ...result, corners: cellCorners(result.cell, result.pbc) };
            summary.textContent = `${result.formula} · ${result.symbols.length} 个原子`;
            legend.replaceChildren(...[...new Set(result.symbols)].map(symbol => {
                const item = document.createElement('li');
                const swatch = document.createElement('i');
                swatch.style.backgroundColor = elementColor(symbol);
                swatch.setAttribute('aria-hidden', 'true');
                item.append(swatch, symbol);
                return item;
            }));
            cellCheckbox.checked = false;
            cellControl.classList.toggle('hidden', !structure.corners.length);
            status.textContent = '';
            content.classList.remove('hidden');
            resetView();
        } catch (error) {
            if (signal.aborted) return;
            status.classList.add('preview-error');
            status.textContent = `无法预览：${error.message}`;
        }
    };
}
