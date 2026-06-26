document.addEventListener('DOMContentLoaded', () => {
    // 1. Fetch performance metrics on load
    fetchMetrics();

    // 2. Handle form submission
    const form = document.getElementById('prediction-form');
    if (form) {
        form.addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const submitBtn = document.getElementById('submit-btn');
            const resultBox = document.getElementById('prediction-result');
            
            // Collect form values
            const payload = {
                Pregnancies: parseInt(document.getElementById('Pregnancies').value),
                Glucose: parseFloat(document.getElementById('Glucose').value),
                BloodPressure: parseFloat(document.getElementById('BloodPressure').value),
                SkinThickness: parseFloat(document.getElementById('SkinThickness').value),
                Insulin: parseFloat(document.getElementById('Insulin').value),
                BMI: parseFloat(document.getElementById('BMI').value),
                DiabetesPedigreeFunction: parseFloat(document.getElementById('DiabetesPedigreeFunction').value),
                Age: parseInt(document.getElementById('Age').value)
            };

            // Loading state
            submitBtn.textContent = 'Calculating Risk...';
            submitBtn.disabled = true;
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify(payload)
                });
                
                if (!response.ok) {
                    throw new Error('Prediction API failed. Please try again.');
                }
                
                const data = await response.json();
                renderResult(data);
                
            } catch (err) {
                console.error(err);
                resultBox.innerHTML = `
                    <div style="color: #ef4444; text-align: center;">
                        <svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" fill="none" viewBox="0 0 24 24" stroke="currentColor" style="margin-bottom: 12px;">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
                        </svg>
                        <p style="font-weight: 600;">Prediction Error</p>
                        <p style="font-size: 0.875rem; color: #94a3b8; margin-top: 4px;">${err.message}</p>
                    </div>
                `;
            } finally {
                submitBtn.textContent = 'Analyze Clinical Profile';
                submitBtn.disabled = false;
            }
        });
    }
});

async function fetchMetrics() {
    try {
        const response = await fetch('/dashboard-metrics');
        if (!response.ok) return;
        
        const data = await response.json();
        
        // Populate validation report state
        const valStatusEl = document.getElementById('validation-status');
        const rowCountEl = document.getElementById('row-count');
        
        if (valStatusEl && rowCountEl) {
            if (data.data_validation.status) {
                valStatusEl.textContent = 'PASSED';
                valStatusEl.className = 'badge badge-success';
            } else {
                valStatusEl.textContent = 'WARNING';
                valStatusEl.className = 'badge badge-danger';
            }
            rowCountEl.textContent = data.data_validation.total_rows.toLocaleString() + ' patients';
        }

        // Populate model evaluations metrics
        const accuracyEl = document.getElementById('accuracy-val');
        const precisionEl = document.getElementById('precision-val');
        const recallEl = document.getElementById('recall-val');
        const f1El = document.getElementById('f1-val');
        const rocEl = document.getElementById('auc-val');

        const metrics = data.model_performance;
        
        if (accuracyEl && metrics.accuracy !== undefined) accuracyEl.textContent = (metrics.accuracy * 100).toFixed(2) + '%';
        if (precisionEl && metrics.precision !== undefined) precisionEl.textContent = (metrics.precision * 100).toFixed(2) + '%';
        if (recallEl && metrics.recall !== undefined) recallEl.textContent = (metrics.recall * 100).toFixed(2) + '%';
        if (f1El && metrics.f1_score !== undefined) f1El.textContent = (metrics.f1_score * 100).toFixed(2) + '%';
        if (rocEl && metrics.roc_auc !== undefined) rocEl.textContent = (metrics.roc_auc * 100).toFixed(2) + '%';

    } catch (err) {
        console.error('Failed to load performance metrics', err);
    }
}

function renderResult(data) {
    const resultBox = document.getElementById('prediction-result');
    if (!resultBox) return;

    const isDiabetic = data.prediction === 1;
    const probabilityPercent = (data.probability * 100).toFixed(1);
    
    // Choose theme colors based on outcome
    const outcomeClass = isDiabetic ? 'result-diabetic' : 'result-nondiabetic';
    const barColor = isDiabetic ? '#ef4444' : '#10b981';

    resultBox.innerHTML = `
        <div style="width: 100%;">
            <p style="color: var(--text-secondary); font-size: 0.875rem; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600;">Diagnosis Recommendation</p>
            <h2 class="result-value ${outcomeClass}">${data.result}</h2>
            
            <div style="display: flex; justify-content: space-between; margin-top: 1rem; font-size: 0.95rem;">
                <span style="color: var(--text-secondary)">Diabetes Probability:</span>
                <span style="font-weight: 700; color: #fff;">${probabilityPercent}%</span>
            </div>
            
            <div class="prob-bar-container">
                <div id="prob-fill" class="prob-bar" style="background-color: ${barColor};"></div>
            </div>

            <p style="font-size: 0.875rem; color: var(--text-secondary); text-align: left; padding: 0.75rem; background: rgba(255,255,255,0.02); border-radius: 6px;">
                ${isDiabetic 
                    ? 'Clinical indicators reveal high correlation with diabetes datasets. Further blood laboratory diagnosis is strongly recommended.' 
                    : 'Features suggest normal range glucose tolerance and metabolic values. Maintain standard wellness monitoring.'}
            </p>
        </div>
    `;

    // Trigger animation frame for CSS transition width
    setTimeout(() => {
        const fill = document.getElementById('prob-fill');
        if (fill) fill.style.width = `${probabilityPercent}%`;
    }, 50);
}
