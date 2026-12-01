import { createCrystalPreview } from './crystal-preview.js';

const byId = (id) => document.getElementById(id);
const setVisible = (node, visible) => node.classList.toggle('hidden', !visible);

const tabs = [byId('tab-single'), byId('tab-batch')];

function selectTab(selected) {
    for (const tab of tabs) {
        const active = tab === selected;
        tab.setAttribute('aria-selected', String(active));
        tab.tabIndex = active ? 0 : -1;
        setVisible(byId(tab.getAttribute('aria-controls')), active);
    }
}

for (const tab of tabs) {
    tab.addEventListener('click', () => selectTab(tab));
    tab.addEventListener('keydown', (event) => {
        const index = tabs.indexOf(tab);
        const next = {
            ArrowLeft: (index + tabs.length - 1) % tabs.length,
            ArrowRight: (index + 1) % tabs.length,
            Home: 0,
            End: tabs.length - 1,
        }[event.key];
        if (next === undefined) return;
        event.preventDefault();
        selectTab(tabs[next]);
        tabs[next].focus();
    });
}

const dropZone = byId('drop-zone');
const fileInput = byId('file-input');
const removeButton = byId('remove-btn');
const predictButton = byId('predict-btn');
const resultArea = byId('result-area');
const resultPlaceholder = byId('result-placeholder');
const placeholderTitle = byId('result-placeholder-title');
const successResult = byId('success-result');
const errorResult = byId('error-result');
async function configureDefectFields() {
    try {
        const response = await fetch('/model');
        if (!response.ok) return;
        const model = await response.json();
        setVisible(byId('defect-fields'), model.supports_defect_metadata);
        setVisible(byId('baseline-help'), !model.supports_defect_metadata);
    } catch {
        // The prediction request can still work if the model info request failed.
    }
}

configureDefectFields();
const previewFile = createCrystalPreview();
let selectedFile = null;
let predicting = false;

function setFile(file) {
    if (predicting) return;
    selectedFile = file;
    byId('filename').textContent = file?.name ?? '';
    setVisible(dropZone, !file);
    setVisible(byId('file-info'), Boolean(file));
    predictButton.disabled = !file;
    setVisible(resultArea, false);
    setVisible(resultPlaceholder, true);
    placeholderTitle.textContent = file ? '已就绪' : '等待预测';
    previewFile(file);
}

for (const type of ['dragenter', 'dragover', 'dragleave', 'drop']) {
    dropZone.addEventListener(type, (event) => {
        event.preventDefault();
        dropZone.classList.toggle('drag-active', type === 'dragenter' || type === 'dragover');
        if (type === 'drop' && event.dataTransfer.files.length) {
            setFile(event.dataTransfer.files[0]);
        }
    });
}

dropZone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => {
    if (fileInput.files.length) {
        setFile(fileInput.files[0]);
        predictButton.focus();
    }
});
removeButton.addEventListener('click', () => {
    fileInput.value = '';
    setFile(null);
    dropZone.focus();
});

predictButton.addEventListener('click', async () => {
    if (!selectedFile || predicting) return;

    predicting = true;
    predictButton.disabled = true;
    removeButton.disabled = true;
    byId('btn-text').textContent = '预测中…';
    placeholderTitle.textContent = '正在预测…';
    setVisible(byId('btn-spinner'), true);
    setVisible(resultArea, false);
    setVisible(resultPlaceholder, true);
    setVisible(successResult, false);
    setVisible(errorResult, false);

    const form = new FormData();
    form.append('file', selectedFile);
    const defectType = byId('defect-type').value;
    const dopant = byId('dopant').value.trim();
    if (defectType) form.append('defect_type', defectType);
    if (dopant) form.append('dopant', dopant);

    try {
        const response = await fetch('/predict', { method: 'POST', body: form });
        if (!response.ok) throw new Error('服务器暂时无法处理请求。');
        const result = await response.json();
        if (result.status !== 'success') throw new Error(result.message || '服务器未返回预测结果。');
        byId('energy-value').textContent = result.formation_energy.toFixed(4);
        byId('result-model').textContent = result.model ? `预测模型 ${result.model}` : '';
        setVisible(successResult, true);
    } catch (error) {
        byId('error-message').textContent = error.message;
        setVisible(errorResult, true);
    } finally {
        predicting = false;
        predictButton.disabled = false;
        removeButton.disabled = false;
        byId('btn-text').textContent = '开始预测';
        setVisible(byId('btn-spinner'), false);
        setVisible(resultPlaceholder, false);
        setVisible(resultArea, true);
    }
});

const batchPredictButton = byId('batch-predict-btn');
const downloadButton = byId('batch-download-btn');
const batchError = byId('batch-error-area');
const batchRows = byId('batch-tbody');
const batchPath = byId('batch-path-input');
const batchFile = byId('batch-file-input');
let batchResults = [];

function showBatchError(message) {
    batchError.textContent = message;
    setVisible(batchError, Boolean(message));
}

function updateProgress(message, current, total) {
    const percent = total ? Math.round(current / total * 100) : 0;
    byId('batch-progress-text').textContent = message;
    byId('batch-progress-pct').textContent = `${percent}%`;
    byId('batch-progress-bar').value = percent;
}

async function* readEvents(body) {
    const reader = body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    try {
        while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            const lines = (buffer + decoder.decode(value, { stream: true })).split('\n');
            buffer = lines.pop();
            for (const line of lines) {
                if (line.trim()) yield JSON.parse(line);
            }
        }
        const finalLine = buffer + decoder.decode();
        if (finalLine.trim()) yield JSON.parse(finalLine);
    } finally {
        await reader.cancel();
    }
}

function appendResult(result) {
    const row = batchRows.insertRow(0);
    for (const entry of [result.id, result.formula, result.formation_energy.toFixed(4)]) {
        row.insertCell().textContent = entry;
    }
    if (batchRows.rows.length > 100) batchRows.deleteRow(-1);
    batchResults.push(result);
}

batchFile.addEventListener('change', () => {
    if (batchFile.files.length) batchPath.value = '';
    showBatchError('');
});
batchPath.addEventListener('input', () => {
    if (batchPath.value.trim()) batchFile.value = '';
    showBatchError('');
});

batchPredictButton.addEventListener('click', async () => {
    const path = batchPath.value.trim();
    const file = batchFile.files[0];
    if (!path && !file) {
        showBatchError('请上传 PKL 文件或填写本地文件路径。');
        return;
    }

    batchPredictButton.disabled = true;
    batchPath.disabled = true;
    batchFile.disabled = true;
    byId('batch-btn-text').textContent = '预测中…';
    setVisible(byId('batch-btn-spinner'), true);
    setVisible(byId('batch-progress-area'), true);
    setVisible(byId('batch-result-area'), false);
    setVisible(downloadButton, false);
    showBatchError('');
    batchRows.replaceChildren();
    batchResults = [];
    updateProgress('正在读取数据…', 0, 0);

    const form = new FormData();
    form.append(path ? 'file_path' : 'file', path || file);
    let total = 0;
    let failed = 0;
    let firstError = '';
    let finished = false;

    try {
        const response = await fetch('/predict_batch_stream', { method: 'POST', body: form });
        if (!response.ok || !response.body) throw new Error('服务器暂时无法处理请求。');

        for await (const event of readEvents(response.body)) {
            switch (event.status) {
            case 'start':
                total = event.total;
                updateProgress(`已读取 ${total} 条结构`, 0, total);
                break;
            case 'progress':
                appendResult(event.result);
                setVisible(byId('batch-result-area'), true);
                updateProgress(`正在预测 ${event.current} / ${total}`, event.current, total);
                break;
            case 'progress_error':
                failed += 1;
                firstError ||= event.message;
                updateProgress(`正在预测 ${event.current} / ${total}`, event.current, total);
                break;
            case 'done':
                finished = true;
                break;
            case 'error':
                throw new Error(event.message);
            }
        }

        if (!finished) throw new Error('结果接收中断，请重试。');
        const summary = total ? `预测完成 · 成功 ${batchResults.length} 条 · 失败 ${failed} 条` : '数据集中没有可预测的结构。';
        updateProgress(summary, total, total);
        if (failed) showBatchError(`首条失败原因：${firstError}`);
    } catch (error) {
        byId('batch-progress-text').textContent = '批量预测未完成';
        showBatchError(error.message);
    } finally {
        setVisible(downloadButton, batchResults.length > 0);
        batchPredictButton.disabled = false;
        batchPath.disabled = false;
        batchFile.disabled = false;
        byId('batch-btn-text').textContent = '开始批量预测';
        setVisible(byId('batch-btn-spinner'), false);
    }
});

downloadButton.addEventListener('click', () => {
    const escapeCell = (value) => {
        const text = String(value);
        return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
    };
    const rows = batchResults.map((result) => [result.id, result.formula, result.formation_energy].map(escapeCell).join(','));
    const csv = ['ID,Formula,Formation_Energy', ...rows].join('\r\n');
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8;' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'batch_predictions.csv';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 0);
});
