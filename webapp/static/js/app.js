/**
 * Data Science Platform - Frontend Application
 * =============================================
 * 
 * This module handles all frontend interactions and API calls
 * to the Python backend for data science operations.
 */

const DataSciApp = {
    // Application state
    state: {
        currentStep: 'upload',
        dataLoaded: false,
        dataPrepared: false,
        modelsTrained: false,
        dataInfo: null,
        trainedModels: [],
        featureNames: [],
        taskType: null,
    },

    // Available models for each task type
    models: {
        classification: [
            { id: 'logistic_regression', name: 'Logistic Regression', icon: 'fa-chart-line' },
            { id: 'random_forest', name: 'Random Forest', icon: 'fa-tree' },
            { id: 'gradient_boosting', name: 'Gradient Boosting', icon: 'fa-layer-group' },
            { id: 'xgboost', name: 'XGBoost', icon: 'fa-bolt' },
            { id: 'lightgbm', name: 'LightGBM', icon: 'fa-feather' },
            { id: 'decision_tree', name: 'Decision Tree', icon: 'fa-sitemap' },
            { id: 'knn', name: 'K-Nearest Neighbors', icon: 'fa-users' },
            { id: 'svm', name: 'Support Vector Machine', icon: 'fa-vector-square' },
            { id: 'naive_bayes', name: 'Naive Bayes', icon: 'fa-percentage' },
        ],
        regression: [
            { id: 'linear_regression', name: 'Linear Regression', icon: 'fa-chart-line' },
            { id: 'ridge', name: 'Ridge Regression', icon: 'fa-mountain' },
            { id: 'lasso', name: 'Lasso Regression', icon: 'fa-compress' },
            { id: 'random_forest', name: 'Random Forest', icon: 'fa-tree' },
            { id: 'gradient_boosting', name: 'Gradient Boosting', icon: 'fa-layer-group' },
            { id: 'xgboost', name: 'XGBoost', icon: 'fa-bolt' },
            { id: 'lightgbm', name: 'LightGBM', icon: 'fa-feather' },
            { id: 'decision_tree', name: 'Decision Tree', icon: 'fa-sitemap' },
            { id: 'knn', name: 'K-Nearest Neighbors', icon: 'fa-users' },
        ]
    },

    /**
     * Initialize the application
     */
    init() {
        this.setupEventListeners();
        this.setupFileUpload();
        this.setupNavigation();
        this.setupRangeInputs();
        this.setupVisualizationOptions();
    },

    /**
     * Setup navigation between steps
     */
    setupNavigation() {
        document.querySelectorAll('.nav-item').forEach(item => {
            item.addEventListener('click', (e) => {
                const step = item.dataset.step;
                this.navigateToStep(step);
            });
        });
    },

    /**
     * Navigate to a specific step
     */
    navigateToStep(step) {
        // Update navigation
        document.querySelectorAll('.nav-item').forEach(item => {
            item.classList.remove('active');
            if (item.dataset.step === step) {
                item.classList.add('active');
            }
        });

        // Update content
        document.querySelectorAll('.step-content').forEach(content => {
            content.classList.remove('active');
        });
        document.getElementById(`step-${step}`).classList.add('active');

        // Update page title
        const titles = {
            upload: 'Upload Your Data',
            explore: 'Explore Data',
            clean: 'Clean Data',
            features: 'Feature Engineering',
            train: 'Train Models',
            evaluate: 'Evaluate Models',
            explain: 'Model Explainability',
            predict: 'Make Predictions'
        };
        document.getElementById('page-title').textContent = titles[step] || step;

        this.state.currentStep = step;

        // Load step-specific data
        this.loadStepData(step);
    },

    /**
     * Load data specific to each step
     */
    async loadStepData(step) {
        if (step === 'explore' && this.state.dataLoaded) {
            await this.loadStatistics();
        } else if (step === 'features' && this.state.dataLoaded) {
            this.populateFeatureOptions();
        } else if (step === 'train') {
            this.populateModelSelection();
        } else if (step === 'explain' || step === 'predict') {
            this.populateModelDropdowns();
        }
    },

    /**
     * Setup file upload drag and drop
     */
    setupFileUpload() {
        const uploadZone = document.getElementById('upload-zone');
        const fileInput = document.getElementById('file-input');

        // Click to upload
        uploadZone.addEventListener('click', () => fileInput.click());

        // File input change
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                this.uploadFile(e.target.files[0]);
            }
        });

        // Drag and drop
        uploadZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadZone.classList.add('dragover');
        });

        uploadZone.addEventListener('dragleave', () => {
            uploadZone.classList.remove('dragover');
        });

        uploadZone.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadZone.classList.remove('dragover');
            if (e.dataTransfer.files.length > 0) {
                this.uploadFile(e.dataTransfer.files[0]);
            }
        });
    },

    /**
     * Upload file to server
     */
    async uploadFile(file) {
        this.showLoading('Uploading and processing file...');

        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch('/api/upload', {
                method: 'POST',
                body: formData
            });

            const result = await response.json();

            if (result.success) {
                this.state.dataLoaded = true;
                this.state.dataInfo = result.data;
                this.updateDataStatus(true, result.data.shape);
                this.displayDataPreview(result.data);
                this.markStepComplete('upload');
                this.showToast('success', result.message);
            } else {
                this.showToast('error', result.error);
            }
        } catch (error) {
            this.showToast('error', 'Upload failed: ' + error.message);
        } finally {
            this.hideLoading();
        }
    },

    /**
     * Display data preview
     */
    displayDataPreview(data) {
        const previewSection = document.getElementById('data-preview');
        const infoGrid = document.getElementById('data-info');
        const tableHead = document.querySelector('#preview-table thead');
        const tableBody = document.querySelector('#preview-table tbody');

        // Show info grid
        infoGrid.innerHTML = `
            <div class="info-item">
                <label>Rows</label>
                <span>${data.shape[0].toLocaleString()}</span>
            </div>
            <div class="info-item">
                <label>Columns</label>
                <span>${data.shape[1]}</span>
            </div>
            <div class="info-item">
                <label>Numeric</label>
                <span>${data.numeric_columns.length}</span>
            </div>
            <div class="info-item">
                <label>Categorical</label>
                <span>${data.categorical_columns.length}</span>
            </div>
            <div class="info-item">
                <label>Missing Values</label>
                <span>${Object.values(data.missing).reduce((a, b) => a + b, 0)}</span>
            </div>
        `;

        // Build table header
        tableHead.innerHTML = '<tr>' + data.columns.map(col => `<th>${col}</th>`).join('') + '</tr>';

        // Build table body
        tableBody.innerHTML = data.preview.map(row => 
            '<tr>' + data.columns.map(col => `<td>${row[col] ?? 'null'}</td>`).join('') + '</tr>'
        ).join('');

        previewSection.hidden = false;
    },

    /**
     * Update data status indicator
     */
    updateDataStatus(loaded, shape = null) {
        const status = document.getElementById('data-status');
        if (loaded) {
            status.classList.add('loaded');
            status.innerHTML = `<i class="fas fa-database"></i><span>${shape[0].toLocaleString()} rows × ${shape[1]} cols</span>`;
        } else {
            status.classList.remove('loaded');
            status.innerHTML = '<i class="fas fa-database"></i><span>No data loaded</span>';
        }
    },

    /**
     * Setup visualization type options
     */
    setupVisualizationOptions() {
        const vizType = document.getElementById('viz-type');
        vizType.addEventListener('change', () => {
            const type = vizType.value;
            const columnSelect = document.getElementById('viz-column-select');
            const xySelect = document.getElementById('viz-xy-select');

            columnSelect.hidden = !['distribution', 'boxplot', 'countplot'].includes(type);
            xySelect.hidden = type !== 'scatter';

            if (this.state.dataInfo) {
                this.populateColumnSelects();
            }
        });
    },

    /**
     * Populate column select dropdowns
     */
    populateColumnSelects() {
        const data = this.state.dataInfo;
        if (!data) return;

        const allColumns = data.columns;
        const numericColumns = data.numeric_columns;
        const categoricalColumns = data.categorical_columns;

        // Single column select
        const vizColumn = document.getElementById('viz-column');
        vizColumn.innerHTML = allColumns.map(col => `<option value="${col}">${col}</option>`).join('');

        // X/Y selects for scatter
        const vizX = document.getElementById('viz-x');
        const vizY = document.getElementById('viz-y');
        vizX.innerHTML = numericColumns.map(col => `<option value="${col}">${col}</option>`).join('');
        vizY.innerHTML = numericColumns.map(col => `<option value="${col}">${col}</option>`).join('');
    },

    /**
     * Generate visualization
     */
    async generateVisualization() {
        if (!this.state.dataLoaded) {
            this.showToast('warning', 'Please upload data first');
            return;
        }

        const vizType = document.getElementById('viz-type').value;
        const options = { plot_type: vizType };

        if (['distribution', 'boxplot', 'countplot'].includes(vizType)) {
            options.column = document.getElementById('viz-column').value;
        } else if (vizType === 'scatter') {
            options.x = document.getElementById('viz-x').value;
            options.y = document.getElementById('viz-y').value;
        }

        this.showLoading('Generating visualization...');

        try {
            const response = await fetch('/api/visualize', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(options)
            });

            const result = await response.json();

            if (result.success) {
                const vizResult = document.getElementById('viz-result');
                const vizImage = document.getElementById('viz-image');
                vizImage.src = result.plot_url + '?t=' + Date.now();
                vizResult.hidden = false;
                this.showToast('success', 'Visualization generated');
            } else {
                this.showToast('error', result.error);
            }
        } catch (error) {
            this.showToast('error', 'Failed to generate visualization');
        } finally {
            this.hideLoading();
        }
    },

    /**
     * Load statistics for explore step
     */
    async loadStatistics() {
        try {
            const response = await fetch('/api/data/statistics');
            const result = await response.json();

            if (result.success) {
                const container = document.getElementById('statistics-container');
                
                let html = '<h4>Numeric Statistics</h4><div class="table-container"><table><thead><tr><th>Statistic</th>';
                const numericStats = result.numeric_statistics;
                const columns = Object.keys(numericStats);
                
                html += columns.map(col => `<th>${col}</th>`).join('');
                html += '</tr></thead><tbody>';

                const stats = ['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max'];
                stats.forEach(stat => {
                    html += `<tr><td><strong>${stat}</strong></td>`;
                    columns.forEach(col => {
                        const val = numericStats[col][stat];
                        html += `<td>${typeof val === 'number' ? val.toFixed(2) : val}</td>`;
                    });
                    html += '</tr>';
                });

                html += '</tbody></table></div>';
                container.innerHTML = html;

                this.populateColumnSelects();
            }
        } catch (error) {
            console.error('Failed to load statistics:', error);
        }
    },

    /**
     * Clean data with selected options
     */
    async cleanData() {
        if (!this.state.dataLoaded) {
            this.showToast('warning', 'Please upload data first');
            return;
        }

        const options = {
            clean_column_names: document.getElementById('clean-names').checked,
            handle_missing: document.getElementById('handle-missing').checked,
            missing_strategy: document.getElementById('missing-strategy').value,
            handle_outliers: document.getElementById('handle-outliers').checked,
            outlier_method: document.getElementById('outlier-method').value,
            outlier_action: document.getElementById('outlier-action').value,
            remove_duplicates: document.getElementById('remove-duplicates').checked
        };

        this.showLoading('Cleaning data...');

        try {
            const response = await fetch('/api/clean', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(options)
            });

            const result = await response.json();

            if (result.success) {
                // Update state
                if (result.data_info) {
                    this.state.dataInfo = result.data_info;
                    this.displayDataPreview(result.data_info);
                } else {
                    this.state.dataInfo.shape = result.shape;
                }
                this.updateDataStatus(true, result.shape);

                // Show report
                const reportSection = document.getElementById('cleaning-report');
                const resultsDiv = document.getElementById('cleaning-results');

                let html = `
                    <div class="info-grid">
                        <div class="info-item">
                            <label>New Shape</label>
                            <span>${result.shape[0]} × ${result.shape[1]}</span>
                        </div>
                        <div class="info-item">
                            <label>Missing After</label>
                            <span>${result.missing_after}</span>
                        </div>
                    </div>
                    <h4>Operations Performed</h4>
                    <div class="table-container">
                        <table>
                            <thead><tr><th>Operation</th><th>Details</th></tr></thead>
                            <tbody>
                                ${result.report.map(r => `<tr><td>${r.operation}</td><td>${r.details}</td></tr>`).join('')}
                            </tbody>
                        </table>
                    </div>
                `;

                resultsDiv.innerHTML = html;
                reportSection.hidden = false;

                this.markStepComplete('clean');
                this.showToast('success', result.message);
            } else {
                this.showToast('error', result.error);
            }
        } catch (error) {
            this.showToast('error', 'Cleaning failed: ' + error.message);
        } finally {
            this.hideLoading();
        }
    },

    /**
     * Populate feature engineering options
     */
    populateFeatureOptions() {
        const data = this.state.dataInfo;
        if (!data) return;

        // Log transform columns (numeric only)
        const logSelect = document.getElementById('log-columns');
        logSelect.innerHTML = data.numeric_columns.map(col => 
            `<option value="${col}">${col}</option>`
        ).join('');

        // Sqrt transform columns
        const sqrtSelect = document.getElementById('sqrt-columns');
        sqrtSelect.innerHTML = data.numeric_columns.map(col => 
            `<option value="${col}">${col}</option>`
        ).join('');

        // Encode columns (categorical only)
        const encodeSelect = document.getElementById('encode-columns');
        encodeSelect.innerHTML = data.categorical_columns.map(col => 
            `<option value="${col}">${col}</option>`
        ).join('');

        // Target column (all columns)
        const targetSelect = document.getElementById('target-column');
        targetSelect.innerHTML = data.columns.map(col => 
            `<option value="${col}">${col}</option>`
        ).join('');
    },

    /**
     * Apply feature engineering
     */
    async engineerFeatures() {
        if (!this.state.dataLoaded) {
            this.showToast('warning', 'Please upload data first');
            return;
        }

        const logColumns = Array.from(document.getElementById('log-columns').selectedOptions).map(o => o.value);
        const sqrtColumns = Array.from(document.getElementById('sqrt-columns').selectedOptions).map(o => o.value);
        const encodeColumns = Array.from(document.getElementById('encode-columns').selectedOptions).map(o => o.value);

        const options = {
            log_transform: logColumns,
            sqrt_transform: sqrtColumns,
            encode_categorical: encodeColumns,
            encoding_method: document.getElementById('encoding-method').value
        };

        this.showLoading('Engineering features...');

        try {
            const response = await fetch('/api/features/engineer', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(options)
            });

            const result = await response.json();

            if (result.success) {
                if (result.data_info) {
                    this.state.dataInfo = result.data_info;
                    this.displayDataPreview(result.data_info);
                } else {
                    this.state.dataInfo.columns = result.columns;
                    this.state.dataInfo.shape = result.shape;
                }
                this.updateDataStatus(true, result.shape);
                this.showToast('success', result.message);
            } else {
                this.showToast('error', result.error);
            }
        } catch (error) {
            this.showToast('error', 'Feature engineering failed');
        } finally {
            this.hideLoading();
        }
    },

    /**
     * Prepare data for modeling
     */
    async prepareData() {
        if (!this.state.dataLoaded) {
            this.showToast('warning', 'Please upload data first');
            return;
        }

        const options = {
            target_column: document.getElementById('target-column').value,
            task_type: document.getElementById('task-type').value,
            test_size: parseFloat(document.getElementById('test-size').value),
            scale: document.getElementById('scale-features').checked
        };

        this.showLoading('Preparing data for modeling...');

        try {
            const response = await fetch('/api/prepare', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(options)
            });

            const result = await response.json();

            if (result.success) {
                this.state.dataPrepared = true;
                this.state.taskType = result.task_type;
                this.state.featureNames = result.features;

                // Show results
                const resultSection = document.getElementById('prepare-result');
                const infoDiv = document.getElementById('prepare-info');

                let html = `
                    <div class="info-grid">
                        <div class="info-item">
                            <label>Task Type</label>
                            <span>${result.task_type}</span>
                        </div>
                        <div class="info-item">
                            <label>Training Set</label>
                            <span>${result.train_shape[0]} samples</span>
                        </div>
                        <div class="info-item">
                            <label>Test Set</label>
                            <span>${result.test_shape[0]} samples</span>
                        </div>
                        <div class="info-item">
                            <label>Features</label>
                            <span>${result.features.length}</span>
                        </div>
                    </div>
                `;

                infoDiv.innerHTML = html;
                resultSection.hidden = false;

                this.markStepComplete('features');
                this.showToast('success', 'Data prepared for modeling');
            } else {
                this.showToast('error', result.error);
            }
        } catch (error) {
            this.showToast('error', 'Failed to prepare data');
        } finally {
            this.hideLoading();
        }
    },

    /**
     * Setup range input displays
     */
    setupRangeInputs() {
        const testSize = document.getElementById('test-size');
        const testSizeValue = document.getElementById('test-size-value');

        testSize.addEventListener('input', () => {
            testSizeValue.textContent = Math.round(testSize.value * 100) + '%';
        });
    },

    /**
     * Populate model selection grid
     */
    populateModelSelection() {
        const container = document.getElementById('model-selection');
        const taskType = this.state.taskType || 'classification';
        const models = this.models[taskType];

        container.innerHTML = models.map(model => `
            <div class="model-option" data-model="${model.id}">
                <label>
                    <input type="checkbox" value="${model.id}" ${['random_forest', 'xgboost', 'gradient_boosting'].includes(model.id) ? 'checked' : ''}>
                    <i class="fas ${model.icon}"></i>
                    <span>${model.name}</span>
                </label>
            </div>
        `).join('');

        // Add click handlers
        container.querySelectorAll('.model-option').forEach(option => {
            option.addEventListener('click', (e) => {
                if (e.target.tagName !== 'INPUT') {
                    const checkbox = option.querySelector('input');
                    checkbox.checked = !checkbox.checked;
                }
                option.classList.toggle('selected', option.querySelector('input').checked);
            });

            // Set initial state
            const checkbox = option.querySelector('input');
            option.classList.toggle('selected', checkbox.checked);
        });
    },

    /**
     * Train selected models
     */
    async trainModels() {
        if (!this.state.dataPrepared) {
            this.showToast('warning', 'Please prepare data first');
            return;
        }

        const selectedModels = Array.from(document.querySelectorAll('#model-selection input:checked'))
            .map(input => input.value);

        if (selectedModels.length === 0) {
            this.showToast('warning', 'Please select at least one model');
            return;
        }

        this.showLoading(`Training ${selectedModels.length} models...`);

        // Show progress section
        const progressSection = document.getElementById('training-progress');
        const statusDiv = document.getElementById('training-status');
        progressSection.hidden = false;
        statusDiv.innerHTML = selectedModels.map(m => 
            `<div class="training-item" id="train-${m}"><i class="fas fa-spinner fa-spin"></i> Training ${m}...</div>`
        ).join('');

        try {
            const response = await fetch('/api/train', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ models: selectedModels })
            });

            const result = await response.json();

            if (result.success) {
                this.state.modelsTrained = true;
                this.state.trainedModels = result.results.filter(r => r.status === 'success').map(r => r.model);

                // Show results table
                const resultsSection = document.getElementById('training-results');
                const tableBody = document.querySelector('#training-results-table tbody');

                tableBody.innerHTML = result.results.map(r => `
                    <tr>
                        <td><strong>${r.model}</strong></td>
                        <td>${r.status === 'success' ? r.cv_score.toFixed(4) : '-'}</td>
                        <td>${r.status === 'success' ? '±' + r.cv_std.toFixed(4) : '-'}</td>
                        <td>
                            ${r.status === 'success' 
                                ? '<span style="color: var(--success)"><i class="fas fa-check"></i> Success</span>'
                                : '<span style="color: var(--danger)"><i class="fas fa-times"></i> Failed</span>'}
                        </td>
                    </tr>
                `).join('');

                resultsSection.hidden = false;
                progressSection.hidden = true;

                this.markStepComplete('train');
                this.showToast('success', result.message);
            } else {
                this.showToast('error', result.error);
            }
        } catch (error) {
            this.showToast('error', 'Training failed: ' + error.message);
        } finally {
            this.hideLoading();
        }
    },

    /**
     * Evaluate all trained models
     */
    async evaluateModels() {
        if (!this.state.modelsTrained) {
            this.showToast('warning', 'Please train models first');
            return;
        }

        this.showLoading('Evaluating models...');

        try {
            const response = await fetch('/api/evaluate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ models: this.state.trainedModels })
            });

            const result = await response.json();

            if (result.success) {
                // Build comparison table
                const tableHead = document.querySelector('#evaluation-table thead');
                const tableBody = document.querySelector('#evaluation-table tbody');
                const comparison = result.comparison;

                if (comparison.length > 0) {
                    const columns = Object.keys(comparison[0]);
                    tableHead.innerHTML = '<tr>' + columns.map(col => `<th>${col}</th>`).join('') + '</tr>';
                    tableBody.innerHTML = comparison.map(row => 
                        '<tr>' + columns.map(col => {
                            const val = row[col];
                            return `<td>${typeof val === 'number' ? val.toFixed(4) : val}</td>`;
                        }).join('') + '</tr>'
                    ).join('');
                }

                document.getElementById('evaluation-results').hidden = false;
                document.getElementById('eval-viz-section').hidden = result.task_type !== 'classification';

                this.markStepComplete('evaluate');
                this.showToast('success', 'Models evaluated successfully');
            } else {
                this.showToast('error', result.error);
            }
        } catch (error) {
            this.showToast('error', 'Evaluation failed');
        } finally {
            this.hideLoading();
        }
    },

    /**
     * Plot confusion matrix
     */
    async plotConfusionMatrix() {
        this.showLoading('Generating confusion matrix...');

        try {
            const response = await fetch('/api/visualize', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ plot_type: 'confusion_matrix', model: this.state.trainedModels[0] })
            });

            const result = await response.json();

            if (result.success) {
                const container = document.getElementById('eval-viz-container');
                container.innerHTML = `<img src="${result.plot_url}?t=${Date.now()}" alt="Confusion Matrix">`;
            } else {
                this.showToast('error', result.error);
            }
        } catch (error) {
            this.showToast('error', 'Failed to generate plot');
        } finally {
            this.hideLoading();
        }
    },

    /**
     * Plot ROC curve
     */
    async plotROC() {
        this.showLoading('Generating ROC curve...');

        try {
            const response = await fetch('/api/visualize', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ plot_type: 'roc_curve', model: this.state.trainedModels[0] })
            });

            const result = await response.json();

            if (result.success) {
                const container = document.getElementById('eval-viz-container');
                container.innerHTML = `<img src="${result.plot_url}?t=${Date.now()}" alt="ROC Curve">`;
            } else {
                this.showToast('error', result.error);
            }
        } catch (error) {
            this.showToast('error', 'Failed to generate plot');
        } finally {
            this.hideLoading();
        }
    },

    /**
     * Populate model dropdowns
     */
    populateModelDropdowns() {
        const models = this.state.trainedModels;
        const html = models.map(m => `<option value="${m}">${m}</option>`).join('');

        ['explain-model', 'predict-model', 'save-model-select'].forEach(id => {
            const select = document.getElementById(id);
            if (select) select.innerHTML = html;
        });

        // Generate prediction inputs
        if (this.state.featureNames.length > 0) {
            const inputsContainer = document.getElementById('prediction-inputs');
            inputsContainer.innerHTML = this.state.featureNames.slice(0, 10).map(feature => `
                <div class="option-group">
                    <label>${feature}</label>
                    <input type="number" step="any" id="pred-${feature}" placeholder="0">
                </div>
            `).join('');
        }
    },

    /**
     * Generate SHAP explanations
     */
    async explainModel() {
        if (!this.state.modelsTrained) {
            this.showToast('warning', 'Please train models first');
            return;
        }

        const modelName = document.getElementById('explain-model').value;
        this.showLoading('Generating SHAP explanations...');

        try {
            const response = await fetch('/api/explain', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ model: modelName })
            });

            const result = await response.json();

            if (result.success) {
                // Show SHAP plot
                document.getElementById('shap-plot').src = result.plot_url + '?t=' + Date.now();

                // Show feature importance table
                const tableBody = document.querySelector('#shap-table tbody');
                tableBody.innerHTML = result.feature_importance.slice(0, 15).map((row, idx) => `
                    <tr>
                        <td>${idx + 1}</td>
                        <td>${row.feature}</td>
                        <td>${row.mean_abs_shap.toFixed(4)}</td>
                    </tr>
                `).join('');

                document.getElementById('shap-results').hidden = false;
                this.markStepComplete('explain');
                this.showToast('success', 'SHAP explanations generated');
            } else {
                this.showToast('error', result.error);
            }
        } catch (error) {
            this.showToast('error', 'Failed to generate explanations');
        } finally {
            this.hideLoading();
        }
    },

    /**
     * Make prediction
     */
    async predict() {
        if (!this.state.modelsTrained) {
            this.showToast('warning', 'Please train models first');
            return;
        }

        const modelName = document.getElementById('predict-model').value;
        
        // Gather input values
        const inputData = {};
        this.state.featureNames.forEach(feature => {
            const input = document.getElementById(`pred-${feature}`);
            if (input) {
                inputData[feature] = parseFloat(input.value) || 0;
            } else {
                inputData[feature] = 0;
            }
        });

        this.showLoading('Making prediction...');

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ model: modelName, data: inputData })
            });

            const result = await response.json();

            if (result.success) {
                const outputDiv = document.getElementById('prediction-output');
                const prediction = result.predictions[0];

                let html = `
                    <div class="prediction-result-box">
                        <h4>Prediction</h4>
                        <div class="prediction-value">${prediction}</div>
                `;

                if (result.probabilities) {
                    const probs = result.probabilities[0];
                    const maxProb = Math.max(...probs);
                    html += `<div class="prediction-prob">Confidence: ${(maxProb * 100).toFixed(1)}%</div>`;
                }

                html += '</div>';
                outputDiv.innerHTML = html;

                document.getElementById('prediction-result').hidden = false;
                this.showToast('success', 'Prediction complete');
            } else {
                this.showToast('error', result.error);
            }
        } catch (error) {
            this.showToast('error', 'Prediction failed');
        } finally {
            this.hideLoading();
        }
    },

    /**
     * Save model
     */
    async saveModel() {
        const modelName = document.getElementById('save-model-select').value;
        const saveName = document.getElementById('save-model-name').value || modelName;

        this.showLoading('Saving model...');

        try {
            const response = await fetch('/api/save_model', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ model: modelName, save_name: saveName })
            });

            const result = await response.json();

            if (result.success) {
                this.showToast('success', result.message);
            } else {
                this.showToast('error', result.error);
            }
        } catch (error) {
            this.showToast('error', 'Failed to save model');
        } finally {
            this.hideLoading();
        }
    },

    /**
     * Reset session
     */
    async resetSession() {
        if (!confirm('Are you sure you want to reset? All data and models will be cleared.')) {
            return;
        }

        try {
            await fetch('/api/reset', { method: 'POST' });

            // Reset state
            this.state = {
                currentStep: 'upload',
                dataLoaded: false,
                dataPrepared: false,
                modelsTrained: false,
                dataInfo: null,
                trainedModels: [],
                featureNames: [],
                taskType: null,
            };

            // Reset UI
            document.querySelectorAll('.nav-item').forEach(item => {
                item.classList.remove('completed');
            });

            this.updateDataStatus(false);
            document.getElementById('data-preview').hidden = true;
            this.navigateToStep('upload');
            
            this.showToast('success', 'Session reset successfully');
        } catch (error) {
            this.showToast('error', 'Failed to reset session');
        }
    },

    /**
     * Mark a step as complete
     */
    markStepComplete(step) {
        const navItem = document.querySelector(`.nav-item[data-step="${step}"]`);
        if (navItem) {
            navItem.classList.add('completed');
        }
    },

    /**
     * Show loading overlay
     */
    showLoading(message = 'Processing...') {
        document.getElementById('loading-text').textContent = message;
        document.getElementById('loading-overlay').hidden = false;
    },

    /**
     * Hide loading overlay
     */
    hideLoading() {
        document.getElementById('loading-overlay').hidden = true;
    },

    /**
     * Show toast notification
     */
    showToast(type, message) {
        const container = document.getElementById('toast-container');
        const toast = document.createElement('div');
        toast.className = `toast ${type}`;
        
        const icons = {
            success: 'fa-check-circle',
            error: 'fa-exclamation-circle',
            warning: 'fa-exclamation-triangle',
            info: 'fa-info-circle'
        };

        toast.innerHTML = `<i class="fas ${icons[type]}"></i><span>${message}</span>`;
        container.appendChild(toast);

        // Auto remove after 4 seconds
        setTimeout(() => {
            toast.style.animation = 'slideIn 0.3s ease reverse';
            setTimeout(() => toast.remove(), 300);
        }, 4000);
    },

    /**
     * Setup all event listeners
     */
    setupEventListeners() {
        // Will be called by init
    }
};

// Initialize app when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    DataSciApp.init();
});
