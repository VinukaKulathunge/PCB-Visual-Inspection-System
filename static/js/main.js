const templateInput = document.getElementById('template-input');
const testInput = document.getElementById('test-input');
const runBtn = document.getElementById('run-btn');

function setupDropZone(id, inputEl, previewId) {
    const zone = document.getElementById(id);
    const preview = document.getElementById(previewId);
    
    zone.addEventListener('click', () => inputEl.click());
    
    zone.addEventListener('dragover', (e) => {
        e.preventDefault();
        zone.style.borderColor = 'var(--accent)';
    });
    
    zone.addEventListener('dragleave', () => {
        zone.style.borderColor = '#444';
    });
    
    zone.addEventListener('drop', (e) => {
        e.preventDefault();
        zone.style.borderColor = '#444';
        if (e.dataTransfer.files.length) {
            inputEl.files = e.dataTransfer.files;
            updatePreview(inputEl, preview, zone.querySelector('span'));
        }
    });
    
    inputEl.addEventListener('change', () => {
        if (inputEl.files.length) {
            updatePreview(inputEl, preview, zone.querySelector('span'));
        }
    });
}

function updatePreview(inputEl, previewEl, textEl) {
    const file = inputEl.files[0];
    const reader = new FileReader();
    reader.onload = (e) => {
        previewEl.src = e.target.result;
        previewEl.style.display = 'block';
        textEl.style.display = 'none';
        checkReady();
    };
    reader.readAsDataURL(file);
}

function checkReady() {
    if (templateInput.files.length && testInput.files.length) {
        runBtn.disabled = false;
    }
}

setupDropZone('drop-template', templateInput, 'template-preview');
setupDropZone('drop-test', testInput, 'test-preview');

runBtn.addEventListener('click', async () => {
    runBtn.disabled = true;
    
    document.getElementById('progress').style.display = 'block';
    const pbar = document.getElementById('progress-bar');
    const ptext = document.getElementById('progress-text');
    
    pbar.style.width = '20%';
    ptext.innerText = 'Uploading...';
    
    const formData = new FormData();
    formData.append('template', templateInput.files[0]);
    formData.append('test', testInput.files[0]);
    
    try {
        const response = await fetch('/inspect', {
            method: 'POST',
            body: formData
        });
        
        pbar.style.width = '80%';
        ptext.innerText = 'Processing...';
        
        const data = await response.json();
        
        if (data.error) {
            alert(data.error);
            return;
        }
        
        pbar.style.width = '100%';
        ptext.innerText = 'Done!';
        
        displayResults(data);
        
    } catch (e) {
        alert("Error: " + e.message);
    } finally {
        runBtn.disabled = false;
        setTimeout(() => {
            document.getElementById('progress').style.display = 'none';
        }, 2000);
    }
});

function displayResults(data) {
    document.getElementById('stats').style.display = 'block';
    document.getElementById('defect-count').innerText = data.defect_count;
    
    const timingStr = Object.entries(data.timing).map(([k,v]) => `${k}: ${v.toFixed(3)}s`).join('\n');
    document.getElementById('timing-info').innerText = timingStr;
    
    const list = document.getElementById('defect-list');
    list.innerHTML = '';
    data.defects.forEach(d => {
        const div = document.createElement('div');
        div.className = `defect-item ${d.polarity}`;
        div.innerHTML = `<strong>${d.type}</strong><br>${d.region} | Area: ${d.area}`;
        list.appendChild(div);
    });
    
    const imgMap = {
        'res-result': data.images.result,
        'res-overlay': data.images.overlay,
        'res-grey': data.images.grey_scale,
        'res-median': data.images.median_filtered,
        'res-gauss': data.images.gauss_filtered,
        'res-seg-wiring': data.images.seg_wiring,
        'res-seg-soldering': data.images.seg_soldering,
        'res-seg-holes': data.images.seg_holes,
        'res-pd-wiring': data.images.pd_wiring,
        'res-nd-wiring': data.images.nd_wiring,
        'res-pd-soldering': data.images.pd_soldering,
        'res-nd-soldering': data.images.nd_soldering
    };
    
    for (const [id, src] of Object.entries(imgMap)) {
        if (src) document.getElementById(id).src = src;
    }
}

document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
        
        btn.classList.add('active');
        document.getElementById(btn.dataset.tab).classList.add('active');
    });
});
