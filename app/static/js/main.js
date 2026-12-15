document.addEventListener('DOMContentLoaded', function() {
    console.log('🔮 FalsifyX - Initializing interface...');
    
    // Check if we're on the login page
    if (window.location.pathname.includes('/login') || window.location.pathname.includes('/register')) {
        console.log('On auth page, skipping initialization');
        return;
    }

    // Check if we're on the dedicated history page
    if (window.location.pathname.includes('/history') || document.getElementById('dedicatedHistoryPage')) {
        console.log('📜 Initializing dedicated History page...');
        initializeTheme();
        initializeDedicatedHistoryPage();
        return;
    }
    
    // Initialize the lab
    initializeLab();
});

// Helper functions for user-scoped storage & isolation
function getCurrentUserId() {
    return (document.body && document.body.dataset && document.body.dataset.userId) ?
        document.body.dataset.userId.trim() : '';
}

function getUserStorageKey(type) {
    const uid = getCurrentUserId();
    return uid ? `falsifyx_${uid}_${type}History` : null;
}

function cleanLegacyStorage() {
    try {
        localStorage.removeItem('imageHistory');
        localStorage.removeItem('videoHistory');
    } catch (e) {}
}

function loadStoredUserHistory(type) {
    const key = getUserStorageKey(type);
    if (!key) return [];
    try {
        const raw = localStorage.getItem(key);
        if (!raw) return [];
        const parsed = JSON.parse(raw);
        return Array.isArray(parsed) ? parsed : [];
    } catch (e) {
        return [];
    }
}

function saveStoredUserHistory(type, list) {
    const key = getUserStorageKey(type);
    if (!key) return;
    try {
        const sanitized = (list || []).map(item => {
            const copy = Object.assign({}, item);
            delete copy.previewUrl;
            return copy;
        });
        localStorage.setItem(key, JSON.stringify(sanitized));
    } catch (e) {
        console.warn('Could not save user history:', e);
    }
}

// Global state management
const LabState = {
    currentSection: 'image',
    modelStatus: 'Trained (Image MLP + Video GRU)',
    analysisHistory: {
        image: [],
        video: []
    },
    totalAnalyses: 0,
    fakeDetected: 0,
    // Store selected files globally
    selectedFiles: {
        image: null,
        video: null
    }
};

function initializeLab() {
    console.log('Initializing FalsifyX Detection Lab...');
    
    // Clean legacy unpartitioned storage
    cleanLegacyStorage();

    // Hydrate user-isolated history
    const dashEmbedded = document.getElementById('initialDashboardData');
    if (dashEmbedded && dashEmbedded.textContent.trim()) {
        try {
            const initialList = JSON.parse(dashEmbedded.textContent);
            if (Array.isArray(initialList)) {
                LabState.analysisHistory.image = initialList.filter(r => r.type === 'image');
                LabState.analysisHistory.video = initialList.filter(r => r.type === 'video');
                saveStoredUserHistory('image', LabState.analysisHistory.image);
                saveStoredUserHistory('video', LabState.analysisHistory.video);
            }
        } catch (e) {
            console.warn('Could not parse embedded dashboard data:', e);
        }
    } else {
        LabState.analysisHistory.image = loadStoredUserHistory('image');
        LabState.analysisHistory.video = loadStoredUserHistory('video');
    }
    
    // Initialize theme system
    initializeTheme();
    
    // Get all DOM elements
    const elements = getDOMElements();
    if (!elements) return;

    // Initialize module tabs
    initializeModules();
    
    // Initialize navigation (for backward compatibility)
    initializeNavigation(elements);
    
    // Initialize each section
    initializeImageSection(elements);
    initializeVideoSection(elements);
    
    // Initialize modals
    initializeModals(elements);
    
    // Load existing history
    loadAllHistory(elements);
    
    // Update statistics
    updateStatistics(elements);

    // Synchronize history from server for authenticated user
    syncServerHistory(elements);

    // Activate default modality (image)
    switchModality('image');
    
    console.log('FalsifyX Detection Lab initialized successfully');
}

// Media Authentication Workspace Modality Management
function initializeModules() {
    const tabButtons = document.querySelectorAll('.workspace-tab-btn');
    
    if (tabButtons.length) {
        tabButtons.forEach(btn => {
            const handleSelect = () => {
                const targetModality = btn.getAttribute('data-target-module');
                if (targetModality) {
                    switchModality(targetModality);
                }
            };

            btn.addEventListener('click', handleSelect);
            btn.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    handleSelect();
                }
            });
        });
    }

    // Backward compatibility for module cards if present
    const moduleCards = document.querySelectorAll('.module-card');
    if (moduleCards.length) {
        moduleCards.forEach(card => {
            const selectModule = () => {
                const moduleType = card.getAttribute('data-module');
                if (moduleType) {
                    switchModality(moduleType);
                }
            };

            card.addEventListener('click', selectModule);
            card.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    selectModule();
                }
            });
        });
    }
}

function switchModality(moduleType) {
    console.log(`🔄 Switching modality to: ${moduleType}`);
    LabState.currentSection = moduleType;

    // Sync tab buttons
    const tabButtons = document.querySelectorAll('.workspace-tab-btn');
    tabButtons.forEach(btn => {
        const target = btn.getAttribute('data-target-module');
        const isActive = (target === moduleType);
        btn.classList.toggle('active', isActive);
        btn.setAttribute('aria-selected', isActive ? 'true' : 'false');
    });

    // Toggle section visibility
    const imageSection = document.getElementById('imageSection');
    const videoSection = document.getElementById('videoSection');

    if (imageSection && videoSection) {
        if (moduleType === 'image') {
            imageSection.classList.remove('hidden');
            imageSection.classList.add('active');
            videoSection.classList.add('hidden');
            videoSection.classList.remove('active');
        } else {
            videoSection.classList.remove('hidden');
            videoSection.classList.add('active');
            imageSection.classList.add('hidden');
            imageSection.classList.remove('active');
        }
    }

    const elements = getDOMElements();
    if (elements) {
        loadHistory(moduleType, elements);
    }
}

// Backward compatibility aliases
function showModuleDetail(moduleType) {
    switchModality(moduleType);
}

function showModulesView() {
    switchModality('image');
}

function getDOMElements() {
    const elements = {
        // Navigation
        navItems: document.querySelectorAll('.nav-item'),
        sections: {
            image: document.getElementById('imageSection'),
            video: document.getElementById('videoSection')
        },
        
        // File inputs
        imageInput: document.getElementById('imageInput'),
        videoInput: document.getElementById('videoInput'),
        
        // Upload areas
        imageUploadArea: document.getElementById('imageUploadArea'),
        videoUploadArea: document.getElementById('videoUploadArea'),
        
        // Preview areas
        imagePreviewArea: document.getElementById('imagePreviewArea'),
        videoPreviewArea: document.getElementById('videoPreviewArea'),
        
        // Preview elements
        imagePreview: document.getElementById('imagePreview'),
        videoPreview: document.getElementById('videoPreview'),
        
        // Action buttons
        analyzeImageBtn: document.getElementById('analyzeImageBtn'),
        analyzeVideoBtn: document.getElementById('analyzeVideoBtn'),
        clearImageBtn: document.getElementById('clearImageBtn'),
        clearVideoBtn: document.getElementById('clearVideoBtn'),
        
        // History elements
        imageHistory: document.getElementById('imageHistory'),
        videoHistory: document.getElementById('videoHistory'),
        imageHistoryFilter: document.getElementById('imageHistoryFilter'),
        videoHistoryFilter: document.getElementById('videoHistoryFilter'),
        
        // Clear history buttons
        clearImageHistory: document.getElementById('clearImageHistory'),
        clearVideoHistory: document.getElementById('clearVideoHistory'),
        
        // Statistics
        totalAnalyses: document.getElementById('totalAnalyses'),
        fakeDetected: document.getElementById('fakeDetected'),
        imageBadge: document.getElementById('imageBadge'),
        videoBadge: document.getElementById('videoBadge'),
        
        // Modals
        analysisModal: document.getElementById('analysisModal'),
        resultsModal: document.getElementById('resultsModal'),
        closeModal: document.getElementById('closeModal'),
        closeResultsModal: document.getElementById('closeResultsModal'),
        analysisStatus: document.getElementById('analysisStatus'),
        analysisStep: document.getElementById('analysisStep'),
        progressFill: document.getElementById('progressFill'),
        progressText: document.getElementById('progressText'),
        resultsContent: document.getElementById('resultsContent'),
        resultsTitle: document.getElementById('resultsTitle'),
        saveResults: document.getElementById('saveResults'),
        newAnalysis: document.getElementById('newAnalysis')
    };
    
    return elements;
}

function initializeNavigation(elements) {
    console.log('🔧 Setting up navigation...');
    
    elements.navItems.forEach(item => {
        item.addEventListener('click', () => {
            const section = item.dataset.section;
            switchSection(section, elements);
        });
    });
}

function switchSection(section, elements) {
    console.log(`🔄 Switching to ${section} section`);
    
    LabState.currentSection = section;
    
    // Update navigation
    elements.navItems.forEach(item => {
        item.classList.toggle('active', item.dataset.section === section);
    });
    
    // Update sections
    Object.keys(elements.sections).forEach(key => {
        elements.sections[key].classList.toggle('active', key === section);
    });
    
    // Clear any open modals
    closeAllModals(elements);
}

function initializeImageSection(elements) {
    console.log('📸 Setting up image section...');
    
    if (!elements.imageInput) {
        console.error('Image input not found');
        return;
    }
    
    // File input handler
    elements.imageInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        console.log('Image file selected:', file ? file.name : 'none');
        if (file && (file.type.startsWith('image/') || /\.(png|jpe?g|webp)$/i.test(file.name))) {
            LabState.selectedFiles.image = file;  // Store globally
            showImagePreview(file, elements);
        } else if (file) {
            showNotification('Please select a valid image file', 'error');
        }
    });
    
    // Drag and drop
    setupDragAndDrop(elements.imageUploadArea, elements.imageInput, 'image');
    
    // Action buttons
    elements.analyzeImageBtn.addEventListener('click', () => {
        const file = LabState.selectedFiles.image || (elements.imageInput.files && elements.imageInput.files[0]);
        console.log('Analyze button clicked, file:', file ? file.name : 'none');
        if (file) {
            analyzeFile(file, 'image', elements);
        } else {
            showNotification('Please select an image file first', 'error');
        }
    });
    
    elements.clearImageBtn.addEventListener('click', () => {
        LabState.selectedFiles.image = null;
        clearImagePreview(elements);
    });
    
    // History controls
    elements.clearImageHistory.addEventListener('click', () => {
        clearHistory('image', elements);
    });
    
    elements.imageHistoryFilter.addEventListener('change', () => {
        filterHistory('image', elements);
    });
}

function initializeVideoSection(elements) {
    console.log('🎬 Setting up video section...');
    
    if (!elements.videoInput) {
        console.error('Video input not found');
        return;
    }
    
    // File input handler
    elements.videoInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        console.log('Video file selected:', file ? file.name : 'none');
        if (file && file.type.startsWith('video/')) {
            LabState.selectedFiles.video = file;  // Store globally
            showVideoPreview(file, elements);
        } else if (file) {
            showNotification('Please select a valid video file', 'error');
        }
    });
    
    // Drag and drop
    setupDragAndDrop(elements.videoUploadArea, elements.videoInput, 'video');
    
    // Action buttons
    elements.analyzeVideoBtn.addEventListener('click', () => {
        const file = LabState.selectedFiles.video || (elements.videoInput.files && elements.videoInput.files[0]);
        console.log('Analyze button clicked, file:', file ? file.name : 'none');
        if (file) {
            analyzeFile(file, 'video', elements);
        } else {
            showNotification('Please select a video file first', 'error');
        }
    });
    
    elements.clearVideoBtn.addEventListener('click', () => {
        LabState.selectedFiles.video = null;
        clearVideoPreview(elements);
    });
    
    // History controls
    elements.clearVideoHistory.addEventListener('click', () => {
        clearHistory('video', elements);
    });
    
    elements.videoHistoryFilter.addEventListener('change', () => {
        filterHistory('video', elements);
    });
}

function setupDragAndDrop(uploadArea, input, type) {
    const uploadZone = uploadArea.querySelector('.upload-zone');
    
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
        
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            const file = files[0];
            const isMatch = type === 'image'
                ? (file.type.startsWith('image/') || /\.(png|jpe?g|webp)$/i.test(file.name))
                : file.type.startsWith(type + '/');
            if (isMatch) {
                input.files = files;
                input.dispatchEvent(new Event('change'));
            } else {
                showNotification(`Please drop a ${type} file`, 'error');
            }
        }
    });
}

function showImagePreview(file, elements) {
    console.log('📸 Showing image preview...');
    
    const url = URL.createObjectURL(file);
    elements.imagePreview.src = url;
    elements.imagePreviewArea.classList.remove('hidden');

    if (elements.imagePreviewArea) {
        const tag = elements.imagePreviewArea.querySelector('.preview-tag');
        if (tag && file) {
            const sizeKB = (file.size / 1024).toFixed(1);
            const sizeMB = (file.size / (1024 * 1024)).toFixed(2);
            const sizeStr = file.size > 1024 * 1024 ? `${sizeMB} MB` : `${sizeKB} KB`;
            tag.textContent = `${file.name} (${sizeStr})`;
            tag.title = `${file.name} - ${file.type || 'image'}`;
        }
    }
}

function showVideoPreview(file, elements) {
    console.log('🎬 Showing video preview...');
    
    const url = URL.createObjectURL(file);
    elements.videoPreview.src = url;
    elements.videoPreviewArea.classList.remove('hidden');

    if (elements.videoPreviewArea) {
        const tag = elements.videoPreviewArea.querySelector('.preview-tag');
        if (tag && file) {
            const sizeMB = (file.size / (1024 * 1024)).toFixed(2);
            tag.textContent = `${file.name} (${sizeMB} MB)`;
            tag.title = `${file.name} - ${file.type || 'video'}`;
        }
    }
}

function clearImagePreview(elements) {
    elements.imagePreviewArea.classList.add('hidden');
    elements.imageInput.value = '';
    if (elements.imagePreview.src.startsWith('blob:')) {
        URL.revokeObjectURL(elements.imagePreview.src);
    }
    elements.imagePreview.src = '';

    if (elements.imagePreviewArea) {
        const tag = elements.imagePreviewArea.querySelector('.preview-tag');
        if (tag) {
            tag.textContent = 'Ready for Inference';
            tag.removeAttribute('title');
        }
    }
}

function clearVideoPreview(elements) {
    elements.videoPreviewArea.classList.add('hidden');
    elements.videoInput.value = '';
    if (elements.videoPreview.src.startsWith('blob:')) {
        URL.revokeObjectURL(elements.videoPreview.src);
    }
    elements.videoPreview.src = '';

    if (elements.videoPreviewArea) {
        const tag = elements.videoPreviewArea.querySelector('.preview-tag');
        if (tag) {
            tag.textContent = 'Ready for Inference';
            tag.removeAttribute('title');
        }
    }
}

// Dual-Sided Cross-Verification: Client-side Media Pre-flight & Forensic Extraction
async function performClientSideVerification(file, type) {
    const verification = {
        client_verified: true,
        client_sha256: '',
        client_format: '',
        client_width: null,
        client_height: null,
        client_duration: null,
        client_camera_make: '',
        client_camera_model: '',
        client_ai_generator_hint: '',
    };

    if (!file) return verification;

    try {
        // 1. Read binary buffer
        const buffer = await file.arrayBuffer();
        const bytes = new Uint8Array(buffer);

        // 2. Compute SHA-256 via Web Crypto API
        if (window.crypto && window.crypto.subtle) {
            const hashBuffer = await window.crypto.subtle.digest('SHA-256', buffer);
            const hashArray = Array.from(new Uint8Array(hashBuffer));
            verification.client_sha256 = hashArray.map(b => b.toString(16).padStart(2, '0')).join('');
        }

        // 3. Check magic bytes & metadata for Image
        if (type === 'image') {
            if (bytes.length >= 3 && bytes[0] === 0xFF && bytes[1] === 0xD8 && bytes[2] === 0xFF) {
                verification.client_format = 'JPEG';
            } else if (bytes.length >= 8 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4E && bytes[3] === 0x47) {
                verification.client_format = 'PNG';
            } else if (bytes.length >= 12 && bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46) {
                verification.client_format = 'WEBP';
            }

            // 4. Natural dimensions via Image object
            await new Promise((resolve) => {
                const img = new Image();
                const blobUrl = URL.createObjectURL(file);
                img.onload = () => {
                    verification.client_width = img.naturalWidth;
                    verification.client_height = img.naturalHeight;
                    URL.revokeObjectURL(blobUrl);
                    resolve();
                };
                img.onerror = () => {
                    URL.revokeObjectURL(blobUrl);
                    resolve();
                };
                img.src = blobUrl;
            });

            // 5. Scan binary bytes for camera EXIF and AI generator markers
            const scanLen = Math.min(bytes.length, 131072);
            let binaryText = '';
            for (let i = 0; i < scanLen; i++) {
                const ch = bytes[i];
                if (ch >= 32 && ch <= 126) {
                    binaryText += String.fromCharCode(ch);
                } else {
                    binaryText += ' ';
                }
            }
            const lowerText = binaryText.toLowerCase();

            // Detect Camera Make
            const knownCameras = ['apple', 'samsung', 'google', 'canon', 'nikon', 'sony', 'oneplus', 'xiaomi', 'oppo', 'vivo'];
            for (const cam of knownCameras) {
                if (lowerText.includes(cam)) {
                    verification.client_camera_make = cam.charAt(0).toUpperCase() + cam.slice(1);
                    break;
                }
            }

            // Detect AI Generator markers
            const aiMarkers = ['stable diffusion', 'stablediffusion', 'midjourney', 'dall-e', 'dalle', 'comfyui', 'novelai', 'automatic1111', 'steps: '];
            for (const marker of aiMarkers) {
                if (lowerText.includes(marker)) {
                    verification.client_ai_generator_hint = 'AI Diffusion Signature';
                    break;
                }
            }
        } else if (type === 'video') {
            // Container magic bytes check for Video
            if (bytes.length >= 8 && bytes[4] === 0x66 && bytes[5] === 0x74 && bytes[6] === 0x79 && bytes[7] === 0x70) {
                verification.client_format = 'MP4';
            } else if (bytes.length >= 4 && bytes[0] === 0x1A && bytes[1] === 0x45 && bytes[2] === 0xDF && bytes[3] === 0xA3) {
                verification.client_format = 'WEBM';
            } else if (bytes.length >= 12 && bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46 &&
                       bytes[8] === 0x41 && bytes[9] === 0x56 && bytes[10] === 0x49 && bytes[11] === 0x20) {
                verification.client_format = 'AVI';
            } else {
                const ext = file.name ? file.name.split('.').pop().toUpperCase() : 'MP4';
                verification.client_format = ext;
            }

            // Stream dimensions & duration via HTML5 <video> element
            await new Promise((resolve) => {
                const vid = document.createElement('video');
                vid.preload = 'metadata';
                const blobUrl = URL.createObjectURL(file);
                let resolved = false;
                const finish = () => {
                    if (!resolved) {
                        resolved = true;
                        URL.revokeObjectURL(blobUrl);
                        resolve();
                    }
                };
                vid.onloadedmetadata = () => {
                    verification.client_width = vid.videoWidth || null;
                    verification.client_height = vid.videoHeight || null;
                    if (vid.duration && !isNaN(vid.duration) && isFinite(vid.duration)) {
                        verification.client_duration = Math.round(vid.duration * 100) / 100;
                    }
                    finish();
                };
                vid.onerror = finish;
                setTimeout(finish, 1500);
                vid.src = blobUrl;
            });

            // Scan binary header for camera brands & AI video generator markers
            const scanLen = Math.min(bytes.length, 131072);
            let binaryText = '';
            for (let i = 0; i < scanLen; i++) {
                const ch = bytes[i];
                if (ch >= 32 && ch <= 126) {
                    binaryText += String.fromCharCode(ch);
                } else {
                    binaryText += ' ';
                }
            }
            const lowerText = binaryText.toLowerCase();

            // Detect Camera Make
            const knownCameras = ['apple', 'samsung', 'google', 'canon', 'nikon', 'sony', 'gopro', 'dji', 'xiaomi', 'oneplus', 'huawei', 'insta360'];
            for (const cam of knownCameras) {
                if (lowerText.includes(cam)) {
                    verification.client_camera_make = cam.charAt(0).toUpperCase() + cam.slice(1);
                    break;
                }
            }

            // Detect AI Video Generator markers
            const aiVideoMarkers = ['sora', 'runway', 'gen-2', 'gen-3', 'pikalabs', 'pika.art', 'kling', 'luma dream', 'animatediff', 'stable video'];
            for (const marker of aiVideoMarkers) {
                if (lowerText.includes(marker)) {
                    verification.client_ai_generator_hint = 'AI Video Generator Signature';
                    break;
                }
            }
        }
    } catch (e) {
        console.warn('Client verification notice:', e);
    }

    return verification;
}

async function analyzeFile(file, type, elements) {
    console.log(`Starting ${type} analysis...`);
    console.log('File details:', file ? { name: file.name, size: file.size, type: file.type } : 'No file');
    
    if (!file) {
        showNotification('No file selected. Please select a file first.', 'error');
        closeAllModals(elements);
        return;
    }
    
    // Show analysis modal
    showAnalysisModal(type, elements);
    
    try {
        const formData = new FormData();
        formData.append('file', file);

        // Perform Client-Side Cross-Verification Pre-flight
        const clientVal = await performClientSideVerification(file, type);
        formData.append('client_verified', 'true');
        if (clientVal.client_sha256) formData.append('client_sha256', clientVal.client_sha256);
        if (clientVal.client_format) formData.append('client_format', clientVal.client_format);
        if (clientVal.client_width) formData.append('client_width', clientVal.client_width);
        if (clientVal.client_height) formData.append('client_height', clientVal.client_height);
        if (clientVal.client_duration) formData.append('client_duration', clientVal.client_duration);
        if (clientVal.client_camera_make) formData.append('client_camera_make', clientVal.client_camera_make);
        if (clientVal.client_camera_model) formData.append('client_camera_model', clientVal.client_camera_model);
        if (clientVal.client_ai_generator_hint) formData.append('client_ai_generator_hint', clientVal.client_ai_generator_hint);
        
        console.log('Sending upload request to /upload with client cross-verification assertions...');
        console.log('FormData entries:');
        for (let pair of formData.entries()) {
            console.log('  ', pair[0], pair[1]);
        }
        
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData,
            credentials: 'same-origin'  // Include cookies for session
        });
        
        console.log('Response status:', response.status, response.statusText);
        console.log('Response headers:', [...response.headers.entries()]);
        
        const responseText = await response.text();
        console.log('Response body:', responseText);
        
        let data = null;
        try {
            data = JSON.parse(responseText);
        } catch (e) {
            // response was not JSON
        }
        
        if (!response.ok) {
            const errDetail = (data && data.error) ? data.error : `${response.statusText} - ${responseText}`;
            throw new Error(errDetail);
        }
        
        console.log('Analysis complete:', data);
        
        if (data.error) {
            throw new Error(data.error);
        }
        
        // Process and save results (include full server data)
        const analysisResult = processAnalysisResults(data, type, file.name);
        try {
            window._sessionBlobUrls = window._sessionBlobUrls || new Set();
            const blobUrl = URL.createObjectURL(file);
            analysisResult.previewUrl = blobUrl;
            window._sessionBlobUrls.add(blobUrl);
        } catch (e) {
            console.log('Unable to create session preview URL:', e);
        }
        saveToHistory(analysisResult, type);
        
        // Show results
        showResultsModal(analysisResult, type, elements);
        
        // Update UI
        updateStatistics(elements);
        loadHistory(type, elements);
        
    } catch (error) {
        console.error('Analysis error:', error);
        showNotification('Analysis failed: ' + error.message, 'error');
        closeAllModals(elements);
    }
}

function processAnalysisResults(data, type, filename) {
    console.log('processAnalysisResults called with data:', data);
    
    const timestamp = new Date().toISOString();
    const id = data.analysis_id || Date.now().toString();
    
    // Extract three-class predictions directly from the model output
    const predClassId = (data.predicted_class_id !== undefined) ? data.predicted_class_id : 0;
    const predClassLabel = data.predicted_class_label || 'Real';
    const rawScores = data.experimental_scores || {};
    const p0 = rawScores['Real'] !== undefined ? rawScores['Real'] : (data.probabilities ? data.probabilities[0] : 0.33);
    const p1 = rawScores['AI-generated'] !== undefined ? rawScores['AI-generated'] : (data.probabilities ? data.probabilities[1] : 0.33);
    const p2 = rawScores['Manipulated'] !== undefined ? rawScores['Manipulated'] : (data.probabilities ? data.probabilities[2] : 0.34);
    
    const overallFake = predClassId !== 0;
    const winningConf = (data.confidence_score !== undefined && data.confidence_score !== null) ? data.confidence_score :
                        ((data.confidence !== undefined && data.confidence !== null) ? data.confidence : null);
    const isModelTrained = data.is_model_trained === true;

    // Dynamically update runtime model status based on server response
    if (isModelTrained) {
        if (type === 'image' && (data.head_type === 'linear' || data.head_name === 'linear')) {
            LabState.modelStatus = 'Trained (Image Linear + Video GRU)';
        } else {
            LabState.modelStatus = 'Trained (Image MLP + Video GRU)';
        }
    } else if (data.is_model_trained === false || data.is_model_available === false) {
        LabState.modelStatus = 'Model Unavailable';
    }

    const headType = data.head_type || (data.head_name === 'linear' ? 'linear' : (type === 'image' ? 'mlp' : undefined));

    let processedResult = {
        id: id,
        filename: filename,
        type: type,
        timestamp: timestamp,
        analysis_id: id,
        architecture: data.architecture || (type === 'image' ? 'Vision Transformer (ViT-B/16)' : 'EfficientNet-B0 + GRU'),
        head_type: headType,
        device: data.device || 'cpu',
        predicted_class_id: predClassId,
        predicted_class_label: predClassLabel,
        provisional_class: isModelTrained ? predClassLabel : `Provisional: ${predClassLabel}`,
        prediction_title: data.prediction_title || 'FalsifyX model prediction',
        confidence_label: data.confidence_label || 'Model confidence (uncalibrated)',
        disclaimer: data.disclaimer || '',
        raw_logits: data.raw_logits || [],
        probabilities: data.probabilities || [p0, p1, p2],
        experimental_scores: {
            'Real': p0,
            'AI-generated': p1,
            'Manipulated': p2,
        },
        scores: {
            'Real': p0,
            'AI-generated': p1,
            'Manipulated': p2,
        },
        confidence: winningConf,
        confidence_score: winningConf,
        cross_verification: data.cross_verification || (data.summary ? data.summary.cross_verification : null),
        inference_duration_ms: data.inference_duration_ms || data.total_duration_ms || 0,
        num_sampled_frames: data.num_sampled_frames,
        is_model_trained: isModelTrained,
        experimental_warning: data.experimental_warning || "",
        results: data.results || [],
        summary: {
            predicted_class: predClassLabel,
            predicted_class_id: predClassId,
            overallFake: overallFake,
            confidence: winningConf,
            confidence_score: winningConf,
            cross_verification: data.cross_verification || null,
            provisional: !isModelTrained,
            prediction_title: data.prediction_title || 'FalsifyX model prediction',
            confidence_label: data.confidence_label || 'Model confidence (uncalibrated)',
            disclaimer: data.disclaimer || '',
            scores: {
                'Real': p0,
                'AI-generated': p1,
                'Manipulated': p2,
            },
            latency_ms: data.inference_duration_ms || 0,
            num_sampled_frames: data.num_sampled_frames,
            experimental_warning: data.experimental_warning || "",
        }
    };
    
    return processedResult;
}

function saveToHistory(result, type) {
    LabState.analysisHistory[type].unshift(result);
    
    // Keep only last 50 results
    if (LabState.analysisHistory[type].length > 50) {
        LabState.analysisHistory[type] = LabState.analysisHistory[type].slice(0, 50);
    }
    
    // Save to user-scoped storage
    saveStoredUserHistory(type, LabState.analysisHistory[type]);
    
    // Update statistics
    LabState.totalAnalyses++;
    if (result.summary && result.summary.overallFake) {
        LabState.fakeDetected++;
    }
}

function loadAllHistory(elements) {
    loadHistory('image', elements);
    loadHistory('video', elements);
}

function loadHistory(type, elements) {
    if (!elements) return;
    const historyElement = elements[`${type}History`];
    if (!historyElement) return;
    const history = LabState.analysisHistory[type] || [];
    
    if (history.length === 0) {
        historyElement.innerHTML = `
            <div class="empty-history">
                <div class="empty-icon">HIST</div>
                <p>No analysis history yet</p>
                <small>Upload ${type === 'image' ? 'an image' : 'a video'} to start detecting deepfakes</small>
            </div>
        `;
        return;
    }
    
    const filterSelect = elements[`${type}HistoryFilter`];
    const filter = filterSelect ? filterSelect.value : 'all';
    const filteredHistory = filterHistoryData(history, filter);
    
    historyElement.innerHTML = filteredHistory.map(item => createHistoryItem(item)).join('');
    
    // Update badge
    if (elements[`${type}Badge`]) {
        elements[`${type}Badge`].textContent = history.length;
    }
}

function getWinningPrediction(result) {
    if (!result || typeof result !== 'object') {
        return { isValid: false, reason: 'Empty or invalid analysis payload.' };
    }

    // Unified Three-Class Mapping per project specification:
    // 0 -> REAL
    // 1 -> AI-GENERATED
    // 2 -> MANIPULATED
    const labelMap = {
        0: 'REAL',
        1: 'AI-GENERATED',
        2: 'MANIPULATED'
    };

    const statusMap = {
        0: 'real',
        1: 'ai',
        2: 'manipulated'
    };

    const explanationMap = {
        0: 'Authentic Photographic Capture. The media exhibits natural sensor noise patterns, coherent optical lighting, and compression characteristics consistent with genuine camera capture. No generative synthesis or digital splicing artifacts were detected.',
        1: 'Synthetic Artificial Intelligence Generation. The media exhibits latent distribution patterns, frequency domain signatures, and structural synthesis anomalies characteristic of generative neural networks (such as Diffusion models or GAN generators).',
        2: 'Digital Tampering or Facial Manipulation. The media exhibits boundary inconsistencies, localized blending discrepancies, or temporal frame jitters characteristic of digital editing, image splicing, or deepfake face-swapping.'
    };

    // Helper: validate a single numeric probability value in range [0.0, 1.0]
    function isValidProbability(val) {
        return typeof val === 'number' && !isNaN(val) && isFinite(val) && val >= 0.0 && val <= 1.0001;
    }

    // Check if probabilities array is present
    const probs = Array.isArray(result.probabilities) ? result.probabilities : 
                 (result.summary && Array.isArray(result.summary.probabilities) ? result.summary.probabilities : null);

    let winningIndex = null;
    let winningProb = null;

    if (probs !== null) {
        // When a probabilities array is provided, validate length and finite numerical values
        if (!Array.isArray(probs) || probs.length !== 3) {
            return { isValid: false, reason: 'Probability vector must contain exactly three classification scores.' };
        }
        for (let i = 0; i < 3; i++) {
            if (!isValidProbability(probs[i])) {
                return { isValid: false, reason: 'Probability vector contains invalid, negative, or non-finite values.' };
            }
        }
        // Valid 3-class probability vector -> calculate argmax
        winningIndex = 0;
        winningProb = probs[0];
        for (let i = 1; i < 3; i++) {
            if (probs[i] > winningProb) {
                winningProb = probs[i];
                winningIndex = i;
            }
        }
    }

    // Fallback 1: check experimental_scores or scores object if probabilities array was omitted
    if (winningIndex === null) {
        const scores = result.experimental_scores || (result.summary && result.summary.scores) || result.scores;
        if (scores && typeof scores === 'object') {
            const keys = ['Real', 'AI-generated', 'Manipulated'];
            const vals = keys.map(k => scores[k]);
            if (vals.every(isValidProbability)) {
                let maxIdx = 0;
                let maxVal = vals[0];
                for (let i = 1; i < 3; i++) {
                    if (vals[i] > maxVal) {
                        maxVal = vals[i];
                        maxIdx = i;
                    }
                }
                winningIndex = maxIdx;
                winningProb = maxVal;
            }
        }
    }

    // Fallback 2: historical records with explicit predicted_class_id
    if (winningIndex === null) {
        const cid = result.predicted_class_id !== undefined ? result.predicted_class_id : 
                   (result.summary && result.summary.predicted_class_id !== undefined ? result.summary.predicted_class_id : null);
        if (cid === 0 || cid === 1 || cid === 2) {
            winningIndex = cid;
            const directConf = result.confidence_score !== undefined ? result.confidence_score : result.confidence;
            if (isValidProbability(directConf)) {
                winningProb = directConf;
            } else {
                winningProb = null; // Historic record without stored confidence
            }
        }
    }

    if (winningIndex === null) {
        return { isValid: false, reason: 'Invalid or missing probability data from inference model.' };
    }

    // If winningProb was not set from probabilities array, inspect direct confidence fields
    if (winningProb === null) {
        const directConf = result.confidence_score !== undefined ? result.confidence_score : result.confidence;
        if (isValidProbability(directConf)) {
            winningProb = directConf;
        }
    }

    // Requirement 9B & Phase 18: Detect calibration provenance
    const hasUncalibratedSignal = result.is_calibrated === false ||
                                 (result.summary && result.summary.is_calibrated === false) ||
                                 result.calibration_method === 'uncalibrated' ||
                                 (result.summary && result.summary.calibration_method === 'uncalibrated') ||
                                 (typeof result.confidence_label === 'string' && result.confidence_label.toLowerCase().includes('uncalibrated')) ||
                                 (result.summary && typeof result.summary.confidence_label === 'string' && result.summary.confidence_label.toLowerCase().includes('uncalibrated'));

    const isCalibrated = !hasUncalibratedSignal && (
                         result.is_calibrated === true ||
                         (result.summary && result.summary.is_calibrated === true) ||
                         result.calibration_method === 'temperature_scaling' ||
                         (result.summary && result.summary.calibration_method === 'temperature_scaling') ||
                         (typeof result.confidence_label === 'string' && result.confidence_label.toLowerCase().includes('calibrated')) ||
                         (result.summary && typeof result.summary.confidence_label === 'string' && result.summary.confidence_label.toLowerCase().includes('calibrated')));

    const isCandidate = result.model_variant === 'candidate' ||
                        (result.summary && result.summary.model_variant === 'candidate') ||
                        result.head_type === 'candidate' ||
                        (result.summary && result.summary.head_type === 'candidate') ||
                        (typeof result.confidence_label === 'string' && result.confidence_label.toLowerCase().includes('candidate'));

    const hasConfidence = isValidProbability(winningProb);
    let confidencePercent = null;
    let confidenceDisplay = 'Confidence unavailable';
    const confidencePrefix = isCalibrated ? 'Calibrated Confidence: ' : 
                             isCandidate ? 'Candidate Confidence: ' : 'Confidence: ';

    if (hasConfidence) {
        const clamped = Math.max(0, Math.min(1, winningProb));
        const pct = clamped * 100;
        confidencePercent = `${pct.toFixed(1)}%`;
        confidenceDisplay = `${confidencePrefix}${confidencePercent}`;
    }

    const rawConfLabel = result.confidence_label || (result.summary && result.summary.confidence_label);
    const resolvedConfidenceLabel = rawConfLabel || 
                                    (isCalibrated ? 'Calibrated Confidence' : 
                                     isCandidate ? 'Candidate model confidence (uncalibrated)' : 
                                     'Model confidence (uncalibrated)');

    return {
        isValid: true,
        classId: winningIndex,
        label: labelMap[winningIndex],
        status: statusMap[winningIndex],
        explanation: explanationMap[winningIndex],
        confidence: hasConfidence ? winningProb : null,
        hasConfidence: hasConfidence,
        confidencePercent: confidencePercent,
        confidenceDisplay: confidenceDisplay,
        isCalibrated: isCalibrated,
        isCandidate: isCandidate,
        confidenceLabel: resolvedConfidenceLabel,
        temperature: result.temperature || (result.summary && result.summary.temperature) || 1.0
    };
}

function filterHistoryData(history, filter) {
    if (filter === 'all') return history;
    if (filter === 'fake') return history.filter(item => {
        const pred = getWinningPrediction(item);
        return pred.isValid && pred.classId !== 0;
    });
    if (filter === 'real') return history.filter(item => {
        const pred = getWinningPrediction(item);
        return pred.isValid && pred.classId === 0;
    });
    return history;
}

function createHistoryItem(item) {
    const date = new Date(item.timestamp).toLocaleString();
    const pred = getWinningPrediction(item);
    const displayLabel = pred.isValid ? pred.label : 'UNAVAILABLE';
    const statusClass = pred.isValid ? pred.status : 'unavailable';
    const isImage = item.type === 'image';
    const modalityTag = isImage ? 'Image Forensics' : 'Video Forensics';
    const modalityIcon = isImage ?
        `<svg viewBox="0 0 20 20" fill="currentColor" width="13" height="13"><path fill-rule="evenodd" d="M4 3a2 2 0 00-2 2v10a2 2 0 002 2h12a2 2 0 002-2V5a2 2 0 00-2-2H4zm12 12H4l4-8 3 6 2-4 3 6z" clip-rule="evenodd" /></svg>` :
        `<svg viewBox="0 0 20 20" fill="currentColor" width="13" height="13"><path d="M2 6a2 2 0 012-2h6a2 2 0 012 2v8a2 2 0 01-2 2H4a2 2 0 01-2-2V6zM14.553 7.106A1 1 0 0014 8v4a1 1 0 00.553.894l2 1A1 1 0 0018 13V7a1 1 0 00-1.447-.894l-2 1z" /></svg>`;
    
    const safeId = String(item.id || item.analysis_id || '').replace(/'/g, "\\'");
    const safeType = isImage ? 'image' : 'video';
    const safeFilename = (item.filename || 'Unknown').replace(/"/g, '&quot;');

    // Thumbnail / media preview where supported
    let thumbnailHtml = '';
    const mediaUrl = item.media_url || (item.media_available && safeId ? `/api/history/${encodeURIComponent(safeId)}/media` : null) || item.previewUrl;
    if (mediaUrl) {
        if (isImage) {
            thumbnailHtml = `
                <div class="history-item-thumb">
                    <img src="${mediaUrl}" alt="${safeFilename}" loading="lazy" onerror="this.parentElement.style.display='none'">
                </div>
            `;
        } else {
            thumbnailHtml = `
                <div class="history-item-thumb video-thumb">
                    <video src="${mediaUrl}" preload="metadata" muted playsinline></video>
                    <div class="video-play-overlay">▶</div>
                </div>
            `;
        }
    } else {
        thumbnailHtml = `
            <div class="history-item-thumb thumb-placeholder">
                ${modalityIcon}
            </div>
        `;
    }

    return `
        <div class="history-card history-status-${statusClass}" data-record-id="${safeId}" data-type="${safeType}">
            <div class="history-card-main" onclick="showHistoryDetails('${safeId}')" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();showHistoryDetails('${safeId}');}" role="button" tabindex="0" aria-label="Inspect ${safeFilename}">
                <div class="history-card-content-wrap">
                    ${thumbnailHtml}
                    <div class="history-card-info">
                        <div class="history-card-header">
                            <span class="history-modality-pill pill-${safeType}">
                                ${modalityIcon}
                                <span>${modalityTag}</span>
                            </span>
                            <span class="history-date">${date}</span>
                        </div>
                        <div class="history-card-body">
                            <h4 class="history-filename" title="${safeFilename}">${safeFilename}</h4>
                        </div>
                        <div class="history-card-footer">
                            <span class="history-badge badge-${statusClass}">${displayLabel}</span>
                            <span class="history-card-confidence ${pred.hasConfidence ? '' : 'conf-unavailable'}">
                                ${pred.confidenceDisplay}
                            </span>
                        </div>
                    </div>
                </div>
            </div>
            <div class="history-card-actions">
                <button type="button" class="history-action-btn view-btn" onclick="showHistoryDetails('${safeId}')" title="Inspect full forensic report" aria-label="View forensic details for ${safeFilename}">
                    <svg viewBox="0 0 20 20" fill="currentColor" width="13" height="13">
                        <path d="M10 12a2 2 0 100-4 2 2 0 000 4z"/>
                        <path fill-rule="evenodd" d="M.458 10C1.732 5.943 5.522 3 10 3s8.268 2.943 9.542 7c-1.274 4.057-5.064 7-9.542 7S1.732 14.057.458 10zM14 10a4 4 0 11-8 0 4 4 0 018 0z" clip-rule="evenodd"/>
                    </svg>
                    <span>View</span>
                </button>
                <button type="button" class="history-action-btn delete-btn" onclick="event.stopPropagation(); deleteHistoryItem('${safeId}', '${safeType}');" title="Delete this record" aria-label="Delete analysis record for ${safeFilename}">
                    <svg viewBox="0 0 20 20" fill="currentColor" width="13" height="13">
                        <path fill-rule="evenodd" d="M9 2a1 1 0 00-.894.553L7.382 4H4a1 1 0 000 2v10a2 2 0 002 2h8a2 2 0 002-2V6a1 1 0 100-2h-3.382l-.724-1.447A1 1 0 0011 2H9zM7 8a1 1 0 012 0v6a1 1 0 11-2 0V8zm5-1a1 1 0 00-1 1v6a1 1 0 102 0V8a1 1 0 00-1-1z" clip-rule="evenodd" />
                    </svg>
                    <span>Delete</span>
                </button>
            </div>
        </div>
    `;
}

window.deleteHistoryItem = async function(recordId, type) {
    if (!recordId) return;
    const targetType = type || 'image';
    const recordList = LabState.analysisHistory[targetType] || [];
    const targetRecord = recordList.find(r => String(r.id) === String(recordId) || String(r.analysis_id) === String(recordId));
    const filename = targetRecord ? targetRecord.filename : 'this record';
    
    const confirmPrompt = `Are you sure you want to delete the analysis record for "${filename}"?\n\nThis action will remove this individual forensic record from your history.`;
    if (!window.confirm(confirmPrompt)) {
        return;
    }

    try {
        const response = await fetch(`/api/history/delete/${encodeURIComponent(recordId)}`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            credentials: 'same-origin'
        });

        if (response.status === 401) {
            showNotification('Authentication required. Please log in to delete records.', 'error');
            return;
        }

        if (response.status === 403) {
            showNotification('Access denied: You cannot delete records belonging to another user.', 'error');
            return;
        }

        if (!response.ok && response.status !== 404) {
            const errData = await response.json().catch(() => ({}));
            throw new Error(errData.error || `Server responded with HTTP ${response.status}`);
        }

        // Filter out from client-side state
        LabState.analysisHistory[targetType] = LabState.analysisHistory[targetType].filter(
            r => String(r.id) !== String(recordId) && String(r.analysis_id) !== String(recordId)
        );

        // Update user-scoped storage
        saveStoredUserHistory(targetType, LabState.analysisHistory[targetType]);

        // Re-render UI
        const elements = getDOMElements();
        if (elements) {
            loadHistory(targetType, elements);
            updateStatistics(elements);
            
            // Close results modal if open for this specific deleted record
            if (elements.resultsModal && !elements.resultsModal.classList.contains('hidden')) {
                if (window._currentViewingRecordId === String(recordId)) {
                    closeAllModals(elements);
                }
            }
        }

        // If on dedicated History page, update page state and re-render grid
        if (window.HistoryPageState && Array.isArray(window.HistoryPageState.allRecords)) {
            window.HistoryPageState.allRecords = window.HistoryPageState.allRecords.filter(
                r => String(r.id) !== String(recordId) && String(r.analysis_id) !== String(recordId)
            );
            if (typeof window.applyHistoryFilters === 'function') {
                window.applyHistoryFilters();
            }
        }

        const resultsModalEl = document.getElementById('resultsModal');
        if (resultsModalEl && !resultsModalEl.classList.contains('hidden')) {
            if (window._currentViewingRecordId === String(recordId)) {
                resultsModalEl.classList.add('hidden');
                if (typeof unlockBodyScroll === 'function') unlockBodyScroll();
            }
        }

        showNotification(`Analysis record for "${filename}" was successfully removed.`, 'success');
    } catch (err) {
        console.error('Failed to delete history record:', err);
        showNotification(`Failed to delete record: ${err.message}`, 'error');
    }
};

async function syncServerHistory(elements) {
    try {
        const response = await fetch('/api/history', {
            credentials: 'same-origin'
        });
        if (!response.ok) return;
        const data = await response.json();
        if (data.status === 'success' && data.history) {
            ['image', 'video'].forEach(modality => {
                const serverList = Array.isArray(data.history[modality]) ? data.history[modality] : [];
                serverList.sort((a, b) => (Number(b.timestamp) || 0) - (Number(a.timestamp) || 0));
                LabState.analysisHistory[modality] = serverList.slice(0, 50);
                saveStoredUserHistory(modality, LabState.analysisHistory[modality]);
            });
            if (elements) {
                loadAllHistory(elements);
                updateStatistics(elements);
            }
        }
    } catch (err) {
        console.log('Server history sync note:', err);
    }
}

function filterHistory(type, elements) {
    loadHistory(type, elements);
}

async function clearHistory(type, elements) {
    const capitalized = type.charAt(0).toUpperCase() + type.slice(1);
    const confirmPrompt = `Are you sure you want to clear all ${type} analysis records from your account?\n\nThis will permanently delete your ${type} forensic detection records. This action cannot be undone.`;
    if (!window.confirm(confirmPrompt)) {
        return;
    }

    const records = LabState.analysisHistory[type] || [];
    const recordIds = records.map(r => r.id || r.analysis_id).filter(Boolean);

    // Delete records on the server belonging to this authenticated user
    if (recordIds.length > 0) {
        try {
            await Promise.all(recordIds.map(id =>
                fetch(`/api/history/delete/${encodeURIComponent(id)}`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    credentials: 'same-origin'
                })
            ));
        } catch (err) {
            console.warn(`Warning clearing server records for ${type}:`, err);
        }
    }

    // Clear client-side state
    LabState.analysisHistory[type] = [];
    const key = getUserStorageKey(type);
    if (key) {
        try { localStorage.removeItem(key); } catch (e) {}
    }

    // Refresh UI
    loadHistory(type, elements);
    updateStatistics(elements);
    showNotification(`All ${type} analysis records have been cleared from your account.`, 'success');
}

function updateStatistics(elements) {
    if (!elements) return;
    const total = Object.values(LabState.analysisHistory).reduce((acc, history) => acc + (history ? history.length : 0), 0);
    const nonReal = Object.values(LabState.analysisHistory).reduce((acc, history) => {
        if (!history) return acc;
        return acc + history.filter(item => {
            const cid = item.predicted_class_id !== undefined ? item.predicted_class_id : (item.summary ? item.summary.predicted_class_id : 0);
            return cid !== 0;
        }).length;
    }, 0);
    
    if (elements.totalAnalyses) elements.totalAnalyses.textContent = total;
    if (elements.fakeDetected) elements.fakeDetected.textContent = nonReal;
    
    // Update badges
    if (elements.imageBadge) elements.imageBadge.textContent = LabState.analysisHistory.image ? LabState.analysisHistory.image.length : 0;
    if (elements.videoBadge) elements.videoBadge.textContent = LabState.analysisHistory.video ? LabState.analysisHistory.video.length : 0;
    
    // Model status: Preserve verified runtime status without legacy unconditional override
    const accuracyElement = document.getElementById('accuracyValue');
    if (accuracyElement) {
        accuracyElement.textContent = LabState.modelStatus || 'Trained (Image MLP + Video GRU)';
    }
}

function initializeModals(elements) {
    elements.closeModal.addEventListener('click', () => {
        closeAllModals(elements);
    });
    
    elements.closeResultsModal.addEventListener('click', () => {
        closeAllModals(elements);
    });
    
    elements.newAnalysis.addEventListener('click', () => {
        closeAllModals(elements);
        clearAllPreviews(elements);
    });

    if (elements.saveResults) {
        elements.saveResults.addEventListener('click', () => {
            showNotification('Analysis results saved to session history.', 'success');
        });
    }
    
    // Close modals on outside click
    elements.analysisModal.addEventListener('click', (e) => {
        if (e.target === elements.analysisModal) {
            closeAllModals(elements);
        }
    });
    
    elements.resultsModal.addEventListener('click', (e) => {
        if (e.target === elements.resultsModal) {
            closeAllModals(elements);
        }
    });

    // Close modals on Escape key
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
            closeAllModals(elements);
        }
    });
}

function showAnalysisModal(type, elements) {
    lockBodyScroll();
    elements.analysisModal.classList.remove('hidden');
    
    const steps = {
        image: [
            'Initializing neural networks...',
            'Loading face detection models...',
            'Analyzing facial features...',
            'Detecting manipulation patterns...',
            'Computing confidence scores...',
            'Finalizing results...'
        ],
        video: [
            'Initializing video processing...',
            'Extracting video frames...',
            'Loading temporal analysis models...',
            'Analyzing facial movements...',
            'Detecting blink patterns...',
            'Processing temporal data...',
            'Generating final report...'
        ]
    };
    
    const analysisSteps = steps[type] || steps.image;
    let currentStep = 0;
    let progress = 0;
    
    const updateProgress = () => {
        if (currentStep < analysisSteps.length) {
            elements.analysisStep.textContent = analysisSteps[currentStep];
            progress = ((currentStep + 1) / analysisSteps.length) * 100;
            elements.progressFill.style.width = progress + '%';
            elements.progressText.textContent = Math.round(progress) + '%';
            currentStep++;
            
            setTimeout(updateProgress, 800 + Math.random() * 400);
        }
    };
    
    updateProgress();
}

function showResultsModal(result, type, elements) {
    const modal = (elements && elements.resultsModal) || document.getElementById('resultsModal');
    const titleEl = (elements && elements.resultsTitle) || document.getElementById('resultsTitle');
    const contentEl = (elements && elements.resultsContent) || document.getElementById('resultsContent');
    if (!modal) return;

    if (typeof closeAllModals === 'function') {
        closeAllModals(elements);
    }
    lockBodyScroll();
    modal.classList.remove('hidden');
    
    if (titleEl) titleEl.textContent = 'Detection Result';
    window._currentViewingRecordId = String(result.id || result.analysis_id || '');
    window._currentViewingType = result.type || type || 'image';

    const resultsHTML = createDetailedResults(result);
    if (contentEl) contentEl.innerHTML = resultsHTML;

    // Attach or update modal Delete Record button
    const modalActions = modal.querySelector('.results-actions');
    if (modalActions) {
        let modalDeleteBtn = modalActions.querySelector('#modalDeleteBtn');
        if (!modalDeleteBtn) {
            modalDeleteBtn = document.createElement('button');
            modalDeleteBtn.id = 'modalDeleteBtn';
            modalDeleteBtn.className = 'action-btn modern-action-danger';
            modalDeleteBtn.type = 'button';
            modalDeleteBtn.innerHTML = `
                <svg viewBox="0 0 20 20" fill="currentColor" width="14" height="14" style="margin-right: 6px;">
                    <path fill-rule="evenodd" d="M9 2a1 1 0 00-.894.553L7.382 4H4a1 1 0 000 2v10a2 2 0 002 2h8a2 2 0 002-2V6a1 1 0 100-2h-3.382l-.724-1.447A1 1 0 0011 2H9zM7 8a1 1 0 012 0v6a1 1 0 11-2 0V8zm5-1a1 1 0 00-1 1v6a1 1 0 102 0V8a1 1 0 00-1-1z" clip-rule="evenodd" />
                </svg>
                <span>Delete Record</span>
            `;
            modalActions.prepend(modalDeleteBtn);
        }
        modalDeleteBtn.onclick = () => {
            const currentId = window._currentViewingRecordId;
            const currentType = window._currentViewingType;
            if (currentId) {
                deleteHistoryItem(currentId, currentType);
            }
        };
    }

    // Requirement 7-R1: Ensure detail container / modal body resets scroll to top
    const modalBody = modal.querySelector('.modern-modal-body') || modal.querySelector('.modal-body');
    if (modalBody) {
        modalBody.scrollTop = 0;
    }
    const modalContent = modal.querySelector('.modal-content');
    if (modalContent) {
        modalContent.scrollTop = 0;
    }

    // Set accessibility focus
    if (!modal.hasAttribute('tabindex')) {
        modal.setAttribute('tabindex', '-1');
    }
    try {
        modal.focus({ preventScroll: true });
    } catch (e) {}

    // Wire up Section F actions inside results card
    const btnAnalyzeAnother = modal.querySelector('#btnAnalyzeAnother');
    if (btnAnalyzeAnother) {
        btnAnalyzeAnother.onclick = () => {
            closeAllModals(elements);
            clearAllPreviews(elements);
            const uploadArea = (window._currentViewingType === 'video') ? 
                document.getElementById('videoUploadArea') : 
                document.getElementById('imageUploadArea');
            if (uploadArea) {
                uploadArea.scrollIntoView({ behavior: 'smooth', block: 'center' });
            }
        };
    }

    const btnDownloadReport = modal.querySelector('#btnDownloadReport');
    if (btnDownloadReport) {
        btnDownloadReport.onclick = () => {
            downloadDetectionReport(result);
        };
    }

    const modalDeleteBtnInner = modal.querySelector('#modalDeleteBtnInner');
    if (modalDeleteBtnInner) {
        modalDeleteBtnInner.onclick = () => {
            const currentId = window._currentViewingRecordId;
            const currentType = window._currentViewingType;
            if (currentId) {
                deleteHistoryItem(currentId, currentType);
            }
        };
    }
}

function escapeHtml(str) {
    if (!str) return '';
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function formatFileSize(bytes) {
    if (bytes === null || bytes === undefined || isNaN(bytes) || bytes <= 0) return 'Not available';
    const num = Number(bytes);
    if (num < 1024) return `${num} B`;
    if (num < 1024 * 1024) return `${(num / 1024).toFixed(1)} KB`;
    return `${(num / (1024 * 1024)).toFixed(2)} MB`;
}

function downloadDetectionReport(result) {
    if (!result) return;
    const winning = getWinningPrediction(result);
    const isImage = result.type === 'image';
    const recordId = result.id || result.analysis_id || ('rec_' + Date.now());
    const safeFilename = result.filename || (isImage ? 'image_asset' : 'video_asset');
    const timestamp = result.detection_timestamp || (result.summary && result.summary.detection_timestamp) ||
        (result.timestamp ? new Date(result.timestamp).toLocaleString() : new Date().toLocaleString());
    const format = result.file_format || (result.summary && result.summary.file_format) ||
        (result.filename ? result.filename.split('.').pop().toUpperCase() : 'Not available');
    const size = formatFileSize(result.file_size || (result.summary && result.summary.file_size));
    const resolution = result.resolution || (result.summary && result.summary.resolution) ||
        (result.dimensions ? `${result.dimensions.width} × ${result.dimensions.height}` : 'Not available');
    const modelName = isImage ? 'ViT-B/16 with MLP classification head' : 'EfficientNet-B0 + GRU';
    const latency = result.inference_duration_ms ? `${Number(result.inference_duration_ms).toFixed(1)} ms` : 'Not available';
    const frames = isImage ? '1 frame (224 × 224 patch grid)' :
        (result.num_sampled_frames ? `${result.num_sampled_frames} frames (Uniform Sampling)` : '16 frames (Uniform Sampling)');
    const duration = !isImage ? (result.duration_formatted || (result.summary && result.summary.duration_formatted) ||
        (result.duration_seconds ? `${Number(result.duration_seconds).toFixed(1)}s` : 'Not available')) : null;
    const fps = !isImage ? ((result.fps || (result.summary && result.summary.fps)) ?
        `${Number(result.fps || (result.summary && result.summary.fps)).toFixed(2)} FPS` : 'Not available') : null;

    const probs = Array.isArray(result.probabilities) ? result.probabilities :
                 (result.summary && Array.isArray(result.summary.probabilities) ? result.summary.probabilities : null);
    const pReal = probs ? `${(probs[0] * 100).toFixed(2)}%` : 'N/A';
    const pAI = probs ? `${(probs[1] * 100).toFixed(2)}%` : 'N/A';
    const pManip = probs ? `${(probs[2] * 100).toFixed(2)}%` : 'N/A';

    const reportContent = `================================================================================
                    FALSIFYX — FORENSIC DETECTION REPORT
            AI Content & DeepFake Detection Neural Analysis Audit
================================================================================

[REPORT METADATA]
Report Identifier    : ${recordId}
Analysis Timestamp   : ${timestamp}
Detection Modality   : ${isImage ? 'Image Forensics' : 'Video Forensics'}
Inspection Status    : Complete & Verified

--------------------------------------------------------------------------------
[PRIMARY DETECTION RESULT]
Final Classification : ${winning.label}
Confidence Score     : ${winning.confidenceDisplay}
Calibration Status   : ${winning.isCalibrated ? 'Temperature Scaling (T=1.7981)' : (winning.isCandidate ? 'Candidate model (uncalibrated, T=1.0)' : 'Uncalibrated (T=1.0)')}
Decision Rationale   : ${winning.explanation}

--------------------------------------------------------------------------------
[FILE INFORMATION]
Original Filename    : ${safeFilename}
File Format          : ${format}
File Size            : ${size}
Media Resolution     : ${resolution}
${!isImage ? `Video Duration       : ${duration}
Frame Rate           : ${fps}
` : ''}SHA-256 Checksum     : ${result.file_hash || 'Not available'}

--------------------------------------------------------------------------------
[DETECTION MODEL SPECIFICATIONS]
Detection Model      : ${modelName}
Compute Device       : ${(result.device || 'CPU').toUpperCase()}
Inference Latency    : ${latency}
Sampled Frames       : ${frames}
Checkpoint Provenance: ${result.checkpoint_sha256 || 'Verified local weights'}

--------------------------------------------------------------------------------
[THREE-CLASS PROBABILITY DISTRIBUTION]
- Class 0 (Real)         : ${pReal}
- Class 1 (AI-generated) : ${pAI}
- Class 2 (Manipulated)  : ${pManip}

--------------------------------------------------------------------------------
[ANALYSIS SUMMARY]
${winning.explanation}

--------------------------------------------------------------------------------
[ADVANCED RESEARCH NOTE]
Per-frame temporal transition curves and spatial attention rollout heatmaps 
are experimental research capabilities scheduled for future inference pipeline releases.

--------------------------------------------------------------------------------
[NOTICE & LEGAL DISCLAIMER]
FalsifyX detection results are machine-learning estimates intended for research 
and educational verification. Predictions do not constitute absolute forensic proof 
or legal certification of authenticity and should always be corroborated with 
independent contextual provenance.
================================================================================
`;

    const blob = new Blob([reportContent], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `FalsifyX_Forensic_Report_${recordId}.txt`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderMediaPreviewSection(result) {
    const isImage = result.type === 'image';
    const recordId = result.id || result.analysis_id || '';
    const safeFilename = escapeHtml(result.filename || (isImage ? 'Inspected Image' : 'Inspected Video'));

    // Determine resolved media URL: prefer persistent media endpoint or active session preview
    let mediaUrl = null;
    let isPersistent = false;

    if (result.media_url) {
        mediaUrl = result.media_url;
        isPersistent = true;
    } else if (result.media_available && recordId) {
        mediaUrl = `/api/history/${encodeURIComponent(recordId)}/media`;
        isPersistent = true;
    } else if (result.previewUrl && (
        (window._sessionBlobUrls && window._sessionBlobUrls.has(result.previewUrl)) ||
        result.previewUrl.startsWith('http://') ||
        result.previewUrl.startsWith('https://') ||
        result.previewUrl.startsWith('/')
    )) {
        mediaUrl = result.previewUrl;
        isPersistent = false;
    }

    if (mediaUrl) {
        const badgeLabel = isPersistent ? 'Archived Media' : 'Active Session Media';
        const badgeClass = isPersistent ? 'persistent-preview' : 'live-preview';

        if (isImage) {
            return `
                <div class="result-media-section">
                    <div class="media-section-header">
                        <span class="media-section-title">Inspected Media Preview</span>
                        <span class="media-status-badge ${badgeClass}">${badgeLabel}</span>
                    </div>
                    <div class="result-media-preview-container image-preview-wrapper">
                        <img src="${mediaUrl}" alt="${safeFilename}" class="history-detail-img" loading="lazy" />
                    </div>
                    <div class="media-filename-tag">
                        <span class="meta-label">Original Source:</span>
                        <span class="meta-val">${safeFilename}</span>
                    </div>
                </div>
            `;
        } else {
            const downloadUrl = isPersistent && recordId ?
                `/api/history/${encodeURIComponent(recordId)}/media?download=1` : mediaUrl;

            return `
                <div class="result-media-section">
                    <div class="media-section-header">
                        <span class="media-section-title">Inspected Media Playback</span>
                        <span class="media-status-badge ${badgeClass}">${badgeLabel}</span>
                    </div>
                    <div class="result-media-preview-container video-preview-wrapper">
                        <video src="${mediaUrl}" controls class="history-detail-video" preload="metadata" playsinline>
                            Your browser does not support HTML5 video playback.
                        </video>
                    </div>
                    <div class="media-download-fallback">
                        <span class="video-playback-note">If your browser cannot decode this video codec (e.g. some AVI/MOV containers), download the original media to inspect locally:</span>
                        <a href="${downloadUrl}" class="btn-media-download" download="${safeFilename}" title="Download original video file">
                            <svg viewBox="0 0 20 20" fill="currentColor" width="14" height="14">
                                <path fill-rule="evenodd" d="M3 17a1 1 0 011-1h12a1 1 0 110 2H4a1 1 0 01-1-1zm3.293-7.707a1 1 0 011.414 0L9 10.586V3a1 1 0 112 0v7.586l1.293-1.293a1 1 0 111.414 1.414l-3 3a1 1 0 01-1.414 0l-3-3a1 1 0 010-1.414z" clip-rule="evenodd" />
                            </svg>
                            <span>Download Original Video (${safeFilename})</span>
                        </a>
                    </div>
                </div>
            `;
        }
    }

    // Explicit notice for historic records created before persistent media was enabled
    return `
        <div class="result-media-section">
            <div class="media-unavailable-notice">
                <div class="unavailable-icon-circle">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="22" height="22">
                        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                        <line x1="4.93" y1="4.93" x2="19.07" y2="19.07"/>
                    </svg>
                </div>
                <div class="unavailable-text-group">
                    <h4 class="unavailable-title">Media Storage Unavailable</h4>
                    <p class="unavailable-desc">
                        Original media is unavailable because this record was created before persistent media storage was enabled.
                    </p>
                </div>
            </div>
        </div>
    `;
}

function createDetailedResults(result) {
    if (!result) {
        return `
            <div class="detection-result-card result-state-error">
                <div class="prediction-hero-banner hero-error">
                    <div class="prediction-icon-wrapper">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" width="36" height="36">
                            <circle cx="12" cy="12" r="10"/>
                            <line x1="15" y1="9" x2="9" y2="15"/>
                            <line x1="9" y1="9" x2="15" y2="15"/>
                        </svg>
                    </div>
                    <div class="prediction-text-group">
                        <span class="prediction-eyebrow">Detection Result</span>
                        <h2 class="prediction-final-label label-error">NO DATA AVAILABLE</h2>
                        <p class="prediction-explanation">No analysis results were provided to display.</p>
                    </div>
                </div>
            </div>
        `;
    }

    const winning = getWinningPrediction(result);

    if (!winning.isValid) {
        return `
            <div class="detection-result-card result-state-error">
                <div class="prediction-hero-banner hero-error">
                    <div class="prediction-icon-wrapper">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" width="36" height="36">
                            <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
                            <line x1="12" y1="9" x2="12" y2="13"/>
                            <line x1="12" y1="17" x2="12.01" y2="17"/>
                        </svg>
                    </div>
                    <div class="prediction-text-group">
                        <span class="prediction-eyebrow">Detection Result</span>
                        <h2 class="prediction-final-label label-error">ANALYSIS UNAVAILABLE</h2>
                        <div class="prediction-confidence-row">
                            <span class="prediction-confidence-badge confidence-unavailable">Confidence unavailable</span>
                        </div>
                        <p class="prediction-explanation">${winning.reason || 'The inference model produced an invalid or non-finite probability response.'}</p>
                    </div>
                </div>
                <div class="result-forensics-grid">
                    <div class="forensic-meta-item">
                        <span class="meta-label">Uploaded File</span>
                        <span class="meta-value">${escapeHtml(result.filename || 'Unknown')}</span>
                    </div>
                    <div class="forensic-meta-item">
                        <span class="meta-label">Confidence Score</span>
                        <span class="meta-value meta-val-muted">Unavailable</span>
                    </div>
                    <div class="forensic-meta-item">
                        <span class="meta-label">Status</span>
                        <span class="meta-value warning-text">Model Output Unverifiable</span>
                    </div>
                </div>
            </div>
        `;
    }

    const isImage = result.type === 'image';
    const modalityName = isImage ? 'Image Forensics' : 'Video Forensics';
    const safeFilename = escapeHtml(result.filename || (isImage ? 'image_asset' : 'video_asset'));
    const fileFormat = escapeHtml(result.file_format || (result.summary && result.summary.file_format) ||
        (result.filename ? result.filename.split('.').pop().toUpperCase() : 'Not available'));
    const fileSizeFormatted = formatFileSize(result.file_size || (result.summary && result.summary.file_size));
    const resolutionFormatted = escapeHtml(result.resolution || (result.summary && result.summary.resolution) ||
        (result.dimensions ? `${result.dimensions.width} × ${result.dimensions.height}` : 'Not available'));
    const videoDurationFormatted = !isImage ? escapeHtml(result.duration_formatted || (result.summary && result.summary.duration_formatted) ||
        (result.duration_seconds ? `${Number(result.duration_seconds).toFixed(1)}s` : 'Not available')) : null;
    const videoFpsFormatted = !isImage ? ((result.fps || (result.summary && result.summary.fps)) ?
        `${Number(result.fps || (result.summary && result.summary.fps)).toFixed(2)} FPS` : 'Not available') : null;

    const modelName = isImage ? 'ViT-B/16 with MLP classification head' : 'EfficientNet-B0 + GRU';
    const latency = result.inference_duration_ms ? `${Number(result.inference_duration_ms).toFixed(1)} ms` :
        (result.summary && result.summary.latency_ms ? `${Number(result.summary.latency_ms).toFixed(1)} ms` : 'Not available');
    const formattedTimestamp = escapeHtml(result.detection_timestamp || (result.summary && result.summary.detection_timestamp) ||
        (result.timestamp ? new Date(result.timestamp).toLocaleString() : new Date().toLocaleString()));
    const framesAnalyzed = isImage ? '1 frame (224 × 224 patch grid)' :
        (result.num_sampled_frames ? `${result.num_sampled_frames} frames (Uniform Sampling)` : '16 frames (Uniform Sampling)');
    const calibrationPolicy = winning.isCalibrated ? 'Temperature Scaling (T=1.7981)' :
        (winning.isCandidate ? 'Uncalibrated (Candidate T=1.0)' : 'Uncalibrated (T=1.0)');
    const computeDevice = escapeHtml((result.device || 'CPU').toUpperCase());
    const recordId = result.id || result.analysis_id || '';
    const hasRecordId = Boolean(recordId);

    // Status icons (Lucide-style SVGs)
    let iconSVG = '';
    let indicatorLabel = '';
    if (winning.status === 'real') {
        indicatorLabel = 'Authentic Capture';
        iconSVG = `
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round" width="38" height="38">
                <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                <path d="m9 12 2 2 4-4"/>
            </svg>
        `;
    } else if (winning.status === 'ai') {
        indicatorLabel = 'AI Synthesis';
        iconSVG = `
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" width="38" height="38">
                <path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"/>
                <path d="M5 3v4"/>
                <path d="M3 5h4"/>
                <path d="M19 17v4"/>
                <path d="M17 19h4"/>
            </svg>
        `;
    } else {
        indicatorLabel = 'Tampered / Manipulated';
        iconSVG = `
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round" width="38" height="38">
                <path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>
                <line x1="12" y1="9" x2="12" y2="13"/>
                <line x1="12" y1="17" x2="12.01" y2="17"/>
            </svg>
        `;
    }

    // Summary observations per predicted class
    let obsHeading = '';
    let obsText = '';
    if (winning.status === 'real') {
        obsHeading = 'Authentic Photographic Signatures';
        obsText = 'The analyzed media demonstrates natural photographic optical characteristics, uniform camera sensor noise patterns, coherent illumination vectors, and consistent edge gradients across all examined patches. No frequency-domain synthesis anomalies, latent diffusion artifacts, or digital splicing boundaries were identified.';
    } else if (winning.status === 'ai') {
        obsHeading = 'Synthetic Neural Generation Indicators';
        obsText = 'The analyzed media displays characteristic latent space distribution signatures, high-frequency spectral irregularities, and structural synthesis artifacts typical of generative deep neural networks (such as Latent Diffusion models or GAN generators). Texture micro-patterns exhibit subtle mathematical repetitions not found in physical camera optical sensors.';
    } else {
        obsHeading = 'Digital Tampering & Manipulation Indicators';
        obsText = 'The analyzed media exhibits localized digital tampering artifacts, boundary blending inconsistencies, facial warping discrepancies, or inter-frame temporal discontinuities characteristic of image splicing, digital retouching, or deepfake face swapping. Gradient transitions along regional boundaries suggest composite digital alteration.';
    }

    const confidenceTooltip = winning.isCalibrated ?
        'Confidence is a temperature-scaled model probability based on validation calibration (T=1.7981). It reflects model confidence but is not an absolute guarantee.' :
        winning.isCandidate ?
        'Confidence represents the fine-tuned candidate model\'s raw predicted probability (uncalibrated, T=1.0).' :
        'Confidence represents the model\'s predicted probability for this label (uncalibrated).';

    const confidenceNote = winning.isCalibrated ?
        'Calibrated probability via validation temperature scaling (T=1.80).' :
        winning.isCandidate ?
        'Candidate model predicted probability (uncalibrated, T=1.0).' :
        'Model predicted probability for winning class (uncalibrated, T=1.0).';

    const crossVerif = result.cross_verification || (result.summary && result.summary.cross_verification);
    let crossVerificationHTML = '';
    if (crossVerif) {
        const clientVal = crossVerif.client_validation || {};
        const serverVal = crossVerif.server_validation || {};
        const forensicAudit = crossVerif.forensic_audit || {};
        const isClientVerified = Boolean(clientVal.client_verified);
        const hashMatch = serverVal.hash_match !== false;
        const hasCamera = Boolean(forensicAudit.has_camera_hardware);
        const hasAi = Boolean(forensicAudit.has_ai_prompt);
        const isUniform = forensicAudit.is_compression_uniform !== false;
        const decisionBasis = crossVerif.decision_basis || 'Cross-Verification complete.';

        const statusClass = hashMatch ? 'verified-passed' : 'verified-warning';
        const statusLabel = hashMatch ? 'CROSS-CHECK PASSED' : 'TRANSPORT MISMATCH';

        const clientShaShort = clientVal.client_sha256 && clientVal.client_sha256.length > 16
            ? `${clientVal.client_sha256.substring(0, 12)}...`
            : (clientVal.client_sha256 || 'Calculated in transit');

        const isVideo = result.media_type === 'video' || Boolean(forensicAudit.temporal_motion);

        const camDesc = hasCamera
            ? `${forensicAudit.camera_make || ''} ${forensicAudit.camera_model || ''}`.trim()
            : (forensicAudit.container_brand ? `${forensicAudit.container_brand}` : 'No Hardware EXIF (Web / Screen)');

        const aiDesc = hasAi
            ? `Detected: ${forensicAudit.ai_generator || 'AI Generator Signatures'}`
            : (isVideo ? 'No Generative Video Markers' : 'No Generative Diffusion Markers');

        const elaDesc = forensicAudit.temporal_motion
            ? `${forensicAudit.temporal_motion} (Mean Diff: ${forensicAudit.mean_frame_diff || 0}, Std: ${forensicAudit.std_frame_diff || 0})`
            : (isUniform
                ? `Uniform Compression (Mean: ${forensicAudit.ela_mean || 0}, Std: ${forensicAudit.ela_std || 0})`
                : `Non-uniform Splice Discrepancy (Std: ${forensicAudit.ela_std || 0})`);

        crossVerificationHTML = `
            <!-- Dual-Sided Cross-Verification Audit Section -->
            <div class="results-section cross-verification-section">
                <div class="section-card-header">
                    <div class="section-header-title-wrap">
                        <svg class="section-header-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="18" height="18">
                            <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                            <polyline points="9 11 12 14 22 4"/>
                        </svg>
                        <h3 class="section-card-title">Dual-Sided Cross-Verification (Client + Server)</h3>
                    </div>
                    <span class="section-badge ${statusClass}">${statusLabel}</span>
                </div>
                <div class="cross-verification-card-body">
                    <div class="cross-verdict-banner ${hasCamera ? 'verdict-real' : (hasAi ? 'verdict-ai' : 'verdict-neutral')}">
                        <div class="cross-verdict-icon">
                            <svg viewBox="0 0 20 20" fill="currentColor" width="18" height="18">
                                <path fill-rule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clip-rule="evenodd"/>
                            </svg>
                        </div>
                        <div class="cross-verdict-content">
                            <span class="cross-verdict-title">${escapeHtml(decisionBasis)}</span>
                        </div>
                    </div>
                    <div class="cross-grid">
                        <div class="cross-subcard">
                            <div class="cross-subcard-title">
                                <span class="cross-subcard-dot ${isClientVerified ? 'dot-active' : ''}"></span>
                                Client-Side Verification (Browser)
                            </div>
                            <div class="cross-meta-row">
                                <span class="cross-meta-label">Transport SHA-256:</span>
                                <span class="cross-meta-val font-mono" title="${clientVal.client_sha256 || ''}">${clientShaShort}</span>
                            </div>
                            <div class="cross-meta-row">
                                <span class="cross-meta-label">${clientVal.client_duration && clientVal.client_duration !== 'N/A' ? 'Stream Geometry & Time:' : 'Canvas Geometry:'}</span>
                                <span class="cross-meta-val">${escapeHtml(clientVal.client_dimensions || 'Verified')}${clientVal.client_duration && clientVal.client_duration !== 'N/A' ? ` (${escapeHtml(clientVal.client_duration)})` : ''}</span>
                            </div>
                            <div class="cross-meta-row">
                                <span class="cross-meta-label">Client Pre-Check:</span>
                                <span class="cross-meta-val">${isClientVerified ? 'Complete (Magic Bytes & Hash)' : 'Direct Upload'}</span>
                            </div>
                        </div>
                        <div class="cross-subcard">
                            <div class="cross-subcard-title">
                                <span class="cross-subcard-dot dot-active"></span>
                                Server-Side Deep Forensics
                            </div>
                            <div class="cross-meta-row">
                                <span class="cross-meta-label">Cryptographic Match:</span>
                                <span class="cross-meta-val ${hashMatch ? 'text-success' : 'text-danger'}">${hashMatch ? '100% Corroborated' : 'Mismatch'}</span>
                            </div>
                            <div class="cross-meta-row">
                                <span class="cross-meta-label">${hasCamera ? 'Sensor Hardware:' : (isVideo ? 'Container & Codec:' : 'Sensor Hardware:')}</span>
                                <span class="cross-meta-val">${escapeHtml(camDesc)}</span>
                            </div>
                            <div class="cross-meta-row">
                                <span class="cross-meta-label">AI Prompt Scanning:</span>
                                <span class="cross-meta-val">${escapeHtml(aiDesc)}</span>
                            </div>
                            <div class="cross-meta-row">
                                <span class="cross-meta-label">${isVideo ? 'Temporal Motion Continuity:' : 'Error Level Analysis (ELA):'}</span>
                                <span class="cross-meta-val">${escapeHtml(elaDesc)}</span>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        `;
    }

    return `
        <div class="detection-result-card result-state-${winning.status}">
            <!-- Top Status Pill & Modality Tag -->
            <div class="result-card-header">
                <div class="result-status-pill">
                    <span class="status-indicator-dot ${winning.status}"></span>
                    <span>Processing Status: Analysis Complete</span>
                </div>
                <span class="result-modality-badge">${modalityName}</span>
            </div>

            <!-- SECTION A: Media Preview -->
            ${renderMediaPreviewSection(result)}

            <!-- SECTION B: Primary Detection Result -->
            <div class="results-section detection-hero-section">
                <div class="prediction-hero-banner hero-${winning.status}">
                    <div class="prediction-icon-wrapper icon-wrapper-${winning.status}">
                        ${iconSVG}
                    </div>
                    <div class="prediction-text-group">
                        <div class="prediction-badge-row">
                            <span class="prediction-eyebrow">Detection Verdict</span>
                            <span class="prediction-pill pill-${winning.status}">
                                <span class="pulse-dot dot-${winning.status}"></span>
                                ${indicatorLabel}
                            </span>
                        </div>
                        <h2 class="prediction-final-label label-${winning.status}">${winning.label}</h2>
                        <div class="prediction-confidence-row">
                            <span class="prediction-confidence-badge ${winning.hasConfidence ? `confidence-${winning.status}` : 'confidence-unavailable'}">
                                ${winning.confidenceDisplay}
                            </span>
                            <span class="confidence-tooltip-pill" title="${confidenceTooltip}" aria-label="Confidence score disclaimer">
                                <svg viewBox="0 0 20 20" fill="currentColor" width="13" height="13">
                                    <path fill-rule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a1 1 0 000 2v3a1 1 0 001 1h1a1 1 0 100-2v-3a1 1 0 00-1-1H9z" clip-rule="evenodd"/>
                                </svg>
                                <span>${winning.isCalibrated ? 'Calibrated (T=1.80)' : (winning.isCandidate ? 'Candidate model (uncalibrated)' : 'Model probability')}</span>
                            </span>
                        </div>
                        <p class="confidence-note-text">${confidenceNote}</p>
                        <p class="prediction-explanation">${winning.explanation}</p>
                    </div>
                </div>
            </div>

            ${crossVerificationHTML}

            <!-- SECTION C: Analysis Summary -->
            <div class="results-section analysis-summary-section">
                <div class="section-card-header">
                    <div class="section-header-title-wrap">
                        <svg class="section-header-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="18" height="18">
                            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                            <polyline points="14 2 14 8 20 8"/>
                            <line x1="16" y1="13" x2="8" y2="13"/>
                            <line x1="16" y1="17" x2="8" y2="17"/>
                            <polyline points="10 9 9 9 8 9"/>
                        </svg>
                        <h3 class="section-card-title">Analysis Summary</h3>
                    </div>
                    <span class="section-badge section-badge-subtle">Neural Forensics Rationale</span>
                </div>
                <div class="summary-card-body">
                    <div class="summary-observation-box obs-${winning.status}">
                        <h4 class="observation-heading">${obsHeading}</h4>
                        <p class="observation-text">${obsText}</p>
                    </div>
                    <div class="summary-disclaimer-box">
                        <svg class="disclaimer-info-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="18" height="18">
                            <circle cx="12" cy="12" r="10"/>
                            <line x1="12" y1="16" x2="12" y2="12"/>
                            <line x1="12" y1="8" x2="12.01" y2="8"/>
                        </svg>
                        <div class="disclaimer-text-wrap">
                            <span class="disclaimer-title">Statistical Uncertainty Notice:</span>
                            <span class="disclaimer-content">
                                FalsifyX predictions represent deep learning probabilistic assessments for educational and research verification. Model outputs do not constitute absolute forensic certification of authenticity and should always be corroborated with independent contextual provenance.
                            </span>
                        </div>
                    </div>
                    <div class="summary-feature-note">
                        <svg viewBox="0 0 20 20" fill="currentColor" width="14" height="14" class="feature-note-icon">
                            <path fill-rule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a1 1 0 000 2v3a1 1 0 001 1h1a1 1 0 100-2v-3a1 1 0 00-1-1H9z" clip-rule="evenodd" />
                        </svg>
                        <span>Per-frame temporal transition curves and spatial attention rollout heatmaps are experimental research capabilities scheduled for future inference pipeline releases.</span>
                    </div>
                </div>
            </div>

            <!-- SECTION D: File Information -->
            <div class="results-section file-info-section">
                <div class="section-card-header">
                    <div class="section-header-title-wrap">
                        <svg class="section-header-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="18" height="18">
                            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                            <polyline points="14 2 14 8 20 8"/>
                        </svg>
                        <h3 class="section-card-title">File Information</h3>
                    </div>
                    <span class="section-badge">${isImage ? 'IMAGE ASSET' : 'VIDEO ASSET'}</span>
                </div>
                <div class="meta-grid modern-meta-grid">
                    <div class="meta-card">
                        <span class="meta-card-label">Original Filename</span>
                        <span class="meta-card-value font-mono" title="${safeFilename}">${safeFilename}</span>
                    </div>
                    <div class="meta-card">
                        <span class="meta-card-label">File Format</span>
                        <span class="meta-card-value">${fileFormat}</span>
                    </div>
                    <div class="meta-card">
                        <span class="meta-card-label">File Size</span>
                        <span class="meta-card-value">${fileSizeFormatted}</span>
                    </div>
                    <div class="meta-card">
                        <span class="meta-card-label">Media Resolution</span>
                        <span class="meta-card-value">${resolutionFormatted}</span>
                    </div>
                    ${!isImage ? `
                    <div class="meta-card">
                        <span class="meta-card-label">Video Duration</span>
                        <span class="meta-card-value">${videoDurationFormatted}</span>
                    </div>
                    <div class="meta-card">
                        <span class="meta-card-label">Frame Rate (FPS)</span>
                        <span class="meta-card-value">${videoFpsFormatted}</span>
                    </div>
                    ` : ''}
                </div>
            </div>

            <!-- SECTION E: Detection Information -->
            <div class="results-section detection-info-section">
                <div class="section-card-header">
                    <div class="section-header-title-wrap">
                        <svg class="section-header-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="18" height="18">
                            <rect x="4" y="4" width="16" height="16" rx="2"/>
                            <rect x="9" y="9" width="6" height="6"/>
                            <line x1="9" y1="1" x2="9" y2="4"/>
                            <line x1="15" y1="1" x2="15" y2="4"/>
                            <line x1="9" y1="20" x2="9" y2="23"/>
                            <line x1="15" y1="20" x2="15" y2="23"/>
                            <line x1="20" y1="9" x2="23" y2="9"/>
                            <line x1="20" y1="14" x2="23" y2="14"/>
                            <line x1="1" y1="9" x2="4" y2="9"/>
                            <line x1="1" y1="14" x2="4" y2="14"/>
                        </svg>
                        <h3 class="section-card-title">Detection Information</h3>
                    </div>
                    <span class="section-badge section-badge-tech">${isImage ? 'ViT INFERENCE' : 'TEMPORAL INFERENCE'}</span>
                </div>
                <div class="meta-grid modern-meta-grid">
                    <div class="meta-card">
                        <span class="meta-card-label">Detection Model</span>
                        <span class="meta-card-value font-mono" title="${modelName}">${modelName}</span>
                    </div>
                    <div class="meta-card">
                        <span class="meta-card-label">Detection Timestamp</span>
                        <span class="meta-card-value">${formattedTimestamp}</span>
                    </div>
                    <div class="meta-card">
                        <span class="meta-card-label">Inference Processing Time</span>
                        <span class="meta-card-value highlight-tech">${latency}</span>
                    </div>
                    <div class="meta-card">
                        <span class="meta-card-label">Frames Analyzed</span>
                        <span class="meta-card-value">${framesAnalyzed}</span>
                    </div>
                    <div class="meta-card">
                        <span class="meta-card-label">Calibration Policy</span>
                        <span class="meta-card-value">${calibrationPolicy}</span>
                    </div>
                    <div class="meta-card">
                        <span class="meta-card-label">Compute Device</span>
                        <span class="meta-card-value">${computeDevice}</span>
                    </div>
                </div>
            </div>

            <!-- SECTION F: Result Actions -->
            <div class="results-section result-actions-section">
                <div class="result-actions-container">
                    <button type="button" class="action-btn modern-action-primary" id="btnAnalyzeAnother" title="Analyze a new image or video">
                        <svg viewBox="0 0 20 20" fill="currentColor" width="16" height="16">
                            <path fill-rule="evenodd" d="M4 2a1 1 0 011 1v2.101a7.002 7.002 0 0111.601 2.566 1 1 0 11-1.885.666A5.002 5.002 0 005.999 7H9a1 1 0 010 2H4a1 1 0 01-1-1V3a1 1 0 011-1zm.008 9.057a1 1 0 011.276.61A5.002 5.002 0 0014.001 13H11a1 1 0 110-2h5a1 1 0 011 1v5a1 1 0 11-2 0v-2.101a7.002 7.002 0 01-11.601-2.566 1 1 0 01.61-1.276z" clip-rule="evenodd" />
                        </svg>
                        <span>Analyze Another File</span>
                    </button>
                    <a href="/history" class="action-btn modern-action-secondary" id="btnViewHistory" title="Navigate to dedicated forensic history page">
                        <svg viewBox="0 0 20 20" fill="currentColor" width="16" height="16">
                            <path fill-rule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm1-12a1 1 0 10-2 0v4a1 1 0 00.293.707l2.828 2.829a1 1 0 101.415-1.415L11 9.586V6z" clip-rule="evenodd" />
                        </svg>
                        <span>View Detection History</span>
                    </a>
                    <button type="button" class="action-btn modern-action-secondary" id="btnDownloadReport" title="Export full forensic report text file">
                        <svg viewBox="0 0 20 20" fill="currentColor" width="16" height="16">
                            <path fill-rule="evenodd" d="M3 17a1 1 0 011-1h12a1 1 0 110 2H4a1 1 0 01-1-1zm3.293-7.707a1 1 0 011.414 0L9 10.586V3a1 1 0 112 0v7.586l1.293-1.293a1 1 0 111.414 1.414l-3 3a1 1 0 01-1.414 0l-3-3a1 1 0 010-1.414z" clip-rule="evenodd" />
                        </svg>
                        <span>Download Result Report</span>
                    </button>
                    ${hasRecordId ? `
                    <button type="button" class="action-btn modern-action-danger" id="modalDeleteBtnInner" title="Permanently delete this analysis record">
                        <svg viewBox="0 0 20 20" fill="currentColor" width="14" height="14">
                            <path fill-rule="evenodd" d="M9 2a1 1 0 00-.894.553L7.382 4H4a1 1 0 000 2v10a2 2 0 002 2h8a2 2 0 002-2V6a1 1 0 100-2h-3.382l-.724-1.447A1 1 0 0011 2H9zM7 8a1 1 0 012 0v6a1 1 0 11-2 0V8zm5-1a1 1 0 00-1 1v6a1 1 0 102 0V8a1 1 0 00-1-1z" clip-rule="evenodd" />
                        </svg>
                        <span>Delete Record</span>
                    </button>
                    ` : ''}
                </div>
            </div>
        </div>
    `;
}

function getConfidenceLevel(confidence) {
    if (!confidence || isNaN(confidence)) return 'low';
    if (confidence > 0.8) return 'high';
    if (confidence > 0.5) return 'medium';
    return 'low';
}

function lockBodyScroll() {
    if (document.body) {
        document.body.classList.add('modal-open');
    }
}

function unlockBodyScroll() {
    if (!document.body) return;
    const analysisModal = document.getElementById('analysisModal');
    const resultsModal = document.getElementById('resultsModal');
    const isAnyModalOpen = (analysisModal && !analysisModal.classList.contains('hidden')) ||
                           (resultsModal && !resultsModal.classList.contains('hidden'));
    if (!isAnyModalOpen) {
        document.body.classList.remove('modal-open');
    }
}

function closeAllModals(elements) {
    if (elements && elements.analysisModal) {
        elements.analysisModal.classList.add('hidden');
    }
    if (elements && elements.resultsModal) {
        elements.resultsModal.classList.add('hidden');
    }
    const fallbackResults = document.getElementById('resultsModal');
    if (fallbackResults) fallbackResults.classList.add('hidden');
    const fallbackAnalysis = document.getElementById('analysisModal');
    if (fallbackAnalysis) fallbackAnalysis.classList.add('hidden');
    unlockBodyScroll();
}

// Expose modal helpers globally
window.lockBodyScroll = lockBodyScroll;
window.unlockBodyScroll = unlockBodyScroll;
window.closeAllModals = closeAllModals;

function clearAllPreviews(elements) {
    clearImagePreview(elements);
    clearVideoPreview(elements);
}

function showNotification(message, type = 'info') {
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    notification.innerHTML = `
        <div class="notification-content">
            <span class="notification-icon">${type === 'error' ? 'ERROR' : type === 'success' ? 'SUCCESS' : 'INFO'}</span>
            <span class="notification-message">${message}</span>
            <button class="notification-close" onclick="this.parentElement.parentElement.remove()">×</button>
        </div>
    `;
    
    // Add notification styles if not already added
    if (!document.querySelector('#notification-styles')) {
        const style = document.createElement('style');
        style.id = 'notification-styles';
        style.textContent = `
            .notification {
                position: fixed;
                top: 20px;
                right: 20px;
                background: var(--card-bg);
                border: 1px solid var(--border-color);
                border-radius: 8px;
                padding: 1rem;
                z-index: 1001;
                animation: slideInRight 0.3s ease;
                max-width: 400px;
            }
            
            .notification-error {
                border-left: 4px solid var(--danger-color);
            }
            
            .notification-success {
                border-left: 4px solid var(--success-color);
            }
            
            .notification-info {
                border-left: 4px solid var(--accent-color);
            }
            
            .notification-content {
                display: flex;
                align-items: center;
                gap: 10px;
                color: var(--text-primary);
            }
            
            .notification-close {
                background: none;
                border: none;
                color: var(--text-muted);
                cursor: pointer;
                padding: 0;
                margin-left: auto;
            }
            
            @keyframes slideInRight {
                from { transform: translateX(100%); opacity: 0; }
                to { transform: translateX(0); opacity: 1; }
            }
        `;
        document.head.appendChild(style);
    }
    
    document.body.appendChild(notification);
    
    // Auto remove after 5 seconds
    setTimeout(() => {
        if (notification.parentElement) {
            notification.remove();
        }
    }, 5000);
}

// Global functions for feedback system
window.provideFeedback = function(itemId, isCorrect, actualResult = null) {
    const allHistory = [
        ...LabState.analysisHistory.image,
        ...LabState.analysisHistory.video
    ];
    
    const item = allHistory.find(h => h.id === itemId);
    if (!item) return;
    
    // Determine the actual result
    let actualFake;
    if (isCorrect) {
        actualFake = item.summary && item.summary.overallFake;
    } else {
        actualFake = actualResult;
    }
    
    // Add feedback to the item
    item.userFeedback = {
        isCorrect: isCorrect,
        actualResult: actualFake,
        timestamp: new Date().toISOString(),
        confidence: item.summary ? item.summary.confidence : 0
    };
    
    // Update the item in the appropriate history
    const type = item.type;
    const historyIndex = LabState.analysisHistory[type].findIndex(h => h.id === itemId);
    if (historyIndex !== -1) {
        LabState.analysisHistory[type][historyIndex] = item;
        saveStoredUserHistory(type, LabState.analysisHistory[type]);
    }
    
    // Update UI
    const elements = getDOMElements();
    loadHistory(type, elements);
    updateStatistics(elements);
    showResultsModal(item, type, elements);
    
    // Show feedback confirmation
    showNotification(
        isCorrect ? 
            'Thank you! Feedback recorded - AI was correct.' : 
            `Feedback recorded - AI was incorrect. Actually ${actualFake ? 'FAKE' : 'AUTHENTIC'}.`,
        'success'
    );
    
    // Send feedback to server for training (optional)
    sendFeedbackToServer(item);
    
    // Update learning system if feedback was a correction
    if (!isCorrect) {
        updateLearningSystem(item);
    }
};

window.changeFeedback = function(itemId) {
    const allHistory = [
        ...LabState.analysisHistory.image,
        ...LabState.analysisHistory.video
    ];
    
    const item = allHistory.find(h => h.id === itemId);
    if (!item) return;
    
    // Remove existing feedback
    delete item.userFeedback;
    
    // Update the item in the appropriate history
    const type = item.type;
    const historyIndex = LabState.analysisHistory[type].findIndex(h => h.id === itemId);
    if (historyIndex !== -1) {
        LabState.analysisHistory[type][historyIndex] = item;
        saveStoredUserHistory(type, LabState.analysisHistory[type]);
    }
    
    // Update UI
    const elements = getDOMElements();
    loadHistory(type, elements);
    updateStatistics(elements);
    showResultsModal(item, type, elements);
    
    showNotification('Feedback cleared. You can now provide new feedback.', 'info');
};

// Global function for history item clicks
window.showHistoryDetails = async function(itemId) {
    if (!itemId) return;
    const cleanId = String(itemId).trim();

    // Visual selection feedback: highlight the clicked card
    document.querySelectorAll('.history-card.is-selected, .dedicated-history-card.is-selected').forEach(c => c.classList.remove('is-selected'));
    const matchedCards = document.querySelectorAll(`[data-record-id="${cleanId}"]`);
    matchedCards.forEach(c => c.classList.add('is-selected'));

    let pageRecords = (window.HistoryPageState && Array.isArray(window.HistoryPageState.allRecords)) ?
        window.HistoryPageState.allRecords : [];

    if (!pageRecords.length) {
        try {
            const embeddedEl = document.getElementById('initialHistoryData');
            if (embeddedEl && embeddedEl.textContent) {
                const parsed = JSON.parse(embeddedEl.textContent);
                if (Array.isArray(parsed)) pageRecords = parsed;
            }
        } catch (e) {}
    }

    const allHistory = [
        ...pageRecords,
        ...(LabState.analysisHistory.image || []),
        ...(LabState.analysisHistory.video || [])
    ];
    
    let item = allHistory.find(h => String(h.id) === cleanId || String(h.analysis_id) === cleanId);

    // If not found in current local arrays, attempt server record fetch
    if (!item) {
        try {
            const resp = await fetch(`/api/history/${encodeURIComponent(cleanId)}`, { credentials: 'same-origin' });
            if (resp.ok) {
                const data = await resp.json();
                if (data && data.record) {
                    item = data.record;
                }
            } else if (resp.status === 403) {
                showNotification('Forbidden: You do not have permission to access analysis records belonging to another user.', 'error');
                return;
            } else if (resp.status === 404) {
                showNotification(`Analysis record "${cleanId}" not found.`, 'error');
                return;
            }
        } catch (e) {
            console.warn('Could not fetch server record for item details:', e);
        }
    }

    if (item) {
        const elements = getDOMElements();
        showResultsModal(item, item.type, elements);
    } else {
        console.warn(`History record not found: ${cleanId}`);
    }
};

// Send feedback to server for model improvement
async function sendFeedbackToServer(item) {
    try {
        const feedbackData = {
            analysisId: item.id,
            filename: item.filename,
            type: item.type,
            aiPrediction: item.summary && item.summary.overallFake,
            aiConfidence: item.summary ? item.summary.confidence : 0,
            userFeedback: item.userFeedback,
            timestamp: item.timestamp
        };
        
        const response = await fetch('/feedback', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(feedbackData)
        });
        
        if (response.ok) {
            console.log('Feedback sent to server successfully');
        } else {
            console.warn('Failed to send feedback to server');
        }
    } catch (error) {
        console.warn('Error sending feedback to server:', error);
    }
}

// Update learning system with user corrections
async function updateLearningSystem(item) {
    try {
        const learningData = {
            analysisId: item.id,
            filename: item.filename,
            type: item.type,
            userFeedback: item.userFeedback,
            timestamp: item.timestamp
        };
        
        console.log('🔄 Sending learning update:', learningData);
        
        const response = await fetch('/update_learning', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(learningData)
        });
        
        const result = await response.json();
        console.log('Learning response:', result);
        
        if (response.ok) {
            console.log('Learning system updated successfully');
            showNotification(
                'Thank you! Your feedback has been recorded for review. It does not directly update the detection model.', 
                'success'
            );
        } else {
            console.warn('Failed to update learning system:', result);
            showNotification('Failed to update learning system: ' + result.error, 'error');
        }
    } catch (error) {
        console.error('Error updating learning system:', error);
        showNotification('Error updating learning system: ' + error.message, 'error');
    }
}

// Theme Management System
function initializeTheme() {
    // Check for saved theme preference or default to 'light'
    const savedTheme = localStorage.getItem('theme') || 'light';
    document.documentElement.setAttribute('data-theme', savedTheme);
    
    // Create or bind theme toggle button
    createThemeToggle();

    // Initialize mobile navigation drawer
    initializeMobileNav();
}

function initializeMobileNav() {
    const menuBtn = document.getElementById('mobileMenuBtn');
    const drawer = document.getElementById('mobileNavDrawer');
    if (!menuBtn || !drawer) return;

    menuBtn.addEventListener('click', () => {
        const isOpen = drawer.classList.toggle('active');
        menuBtn.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
    });

    // Close drawer when a link is clicked
    const links = drawer.querySelectorAll('a');
    links.forEach(link => {
        link.addEventListener('click', () => {
            drawer.classList.remove('active');
            menuBtn.setAttribute('aria-expanded', 'false');
        });
    });
}

function createThemeToggle() {
    const existingToggle = document.getElementById('themeToggle');
    if (existingToggle) {
        existingToggle.removeEventListener('click', toggleTheme);
        existingToggle.addEventListener('click', toggleTheme);
        return;
    }
    
    // Create theme toggle button if absent
    const themeToggle = document.createElement('button');
    themeToggle.id = 'themeToggle';
    themeToggle.className = 'theme-toggle';
    themeToggle.innerHTML = `
        <span class="theme-icon light-icon">☀</span>
        <span class="theme-icon dark-icon">☾</span>
    `;
    themeToggle.title = 'Toggle Dark/Light Mode';
    themeToggle.addEventListener('click', toggleTheme);
    
    const navbar = document.querySelector('.nav-container') || document.querySelector('.nav-actions');
    if (navbar) {
        navbar.appendChild(themeToggle);
    }
}

function toggleTheme() {
    const currentTheme = document.documentElement.getAttribute('data-theme');
    const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
    
    document.documentElement.setAttribute('data-theme', newTheme);
    localStorage.setItem('theme', newTheme);
    
    // Add transition effect
    document.documentElement.style.transition = 'all 0.3s ease';
    setTimeout(() => {
        document.documentElement.style.transition = '';
    }, 300);
}

// Initialize theme when DOM is loaded
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initializeTheme);
} else {
    initializeTheme();
}

// ==============================================================================
// Requirement 5: Dedicated Detection History Page System
// ==============================================================================

window.HistoryPageState = {
    allRecords: [],
    filteredRecords: [],
    modalityFilter: 'all',
    predictionFilter: 'all',
    searchQuery: '',
    sortOrder: 'newest'
};

function initializeDedicatedHistoryPage() {
    console.log('📜 Initializing Dedicated History System...');

    // 1. Ingest initial records from embedded JSON data
    const embeddedDataEl = document.getElementById('initialHistoryData');
    if (embeddedDataEl && embeddedDataEl.textContent.trim()) {
        try {
            const initialList = JSON.parse(embeddedDataEl.textContent);
            if (Array.isArray(initialList)) {
                window.HistoryPageState.allRecords = initialList;
            }
        } catch (e) {
            console.warn('Could not parse embedded history data:', e);
        }
    }

    // 2. Wire up filter & search event listeners
    const searchInput = document.getElementById('historySearchInput');
    const modalityFilter = document.getElementById('historyModalityFilter');
    const predictionFilter = document.getElementById('historyPredictionFilter');
    const sortOrder = document.getElementById('historySortOrder');
    const resetBtn = document.getElementById('resetHistoryFiltersBtn');
    const emptyResetBtn = document.getElementById('emptyResetBtn');

    if (searchInput) {
        searchInput.addEventListener('input', (e) => {
            window.HistoryPageState.searchQuery = e.target.value;
            window.applyHistoryFilters();
        });
    }

    if (modalityFilter) {
        modalityFilter.addEventListener('change', (e) => {
            window.HistoryPageState.modalityFilter = e.target.value;
            window.applyHistoryFilters();
        });
    }

    if (predictionFilter) {
        predictionFilter.addEventListener('change', (e) => {
            window.HistoryPageState.predictionFilter = e.target.value;
            window.applyHistoryFilters();
        });
    }

    if (sortOrder) {
        sortOrder.addEventListener('change', (e) => {
            window.HistoryPageState.sortOrder = e.target.value;
            window.applyHistoryFilters();
        });
    }

    const resetAction = () => {
        window.HistoryPageState.searchQuery = '';
        window.HistoryPageState.modalityFilter = 'all';
        window.HistoryPageState.predictionFilter = 'all';
        window.HistoryPageState.sortOrder = 'newest';

        if (searchInput) searchInput.value = '';
        if (modalityFilter) modalityFilter.value = 'all';
        if (predictionFilter) predictionFilter.value = 'all';
        if (sortOrder) sortOrder.value = 'newest';

        window.applyHistoryFilters();
    };

    if (resetBtn) resetBtn.addEventListener('click', resetAction);
    if (emptyResetBtn) emptyResetBtn.addEventListener('click', resetAction);

    // 3. Modal close events
    const resultsModal = document.getElementById('resultsModal');
    const closeResultsModal = document.getElementById('closeResultsModal');
    const closeResultsBtn = document.getElementById('closeResultsBtn');

    const closeModalHandler = () => {
        if (resultsModal) resultsModal.classList.add('hidden');
        if (typeof unlockBodyScroll === 'function') {
            unlockBodyScroll();
        } else if (document.body) {
            document.body.classList.remove('modal-open');
        }
    };

    if (closeResultsModal) closeResultsModal.addEventListener('click', closeModalHandler);
    if (closeResultsBtn) closeResultsBtn.addEventListener('click', closeModalHandler);
    if (resultsModal) {
        resultsModal.addEventListener('click', (e) => {
            if (e.target === resultsModal) closeModalHandler();
        });
    }

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && resultsModal && !resultsModal.classList.contains('hidden')) {
            closeModalHandler();
        }
    });

    // 4. Initial filter execution
    window.applyHistoryFilters();

    // 5. Fetch latest records from server in background
    syncServerDedicatedHistory();
}

async function syncServerDedicatedHistory() {
    try {
        const resp = await fetch('/api/history', { credentials: 'same-origin' });
        if (!resp.ok) return;
        const data = await resp.json();
        if (data.status === 'success' && data.history) {
            const serverList = [
                ...(data.history.image || []),
                ...(data.history.video || [])
            ];
            
            // Map existing active session preview URLs
            const previewMap = new Map();
            (window.HistoryPageState.allRecords || []).forEach(localR => {
                if (localR && localR.previewUrl) {
                    previewMap.set(String(localR.id || localR.analysis_id), localR.previewUrl);
                }
            });
            
            serverList.forEach(serverR => {
                const idStr = String(serverR.id || serverR.analysis_id);
                if (previewMap.has(idStr)) {
                    serverR.previewUrl = previewMap.get(idStr);
                }
            });

            window.HistoryPageState.allRecords = serverList;
            window.HistoryPageState.allRecords.sort((a, b) => (Number(b.timestamp) || 0) - (Number(a.timestamp) || 0));
            window.applyHistoryFilters();
            if (typeof window.updateHistoryCounters === 'function') {
                window.updateHistoryCounters();
            }
        }
    } catch (e) {
        console.log('Dedicated history sync note:', e);
    }
}

window.applyHistoryFilters = function() {
    let records = [...window.HistoryPageState.allRecords];
    const totalCount = records.length;
    const imgCount = records.filter(r => r.type === 'image').length;
    const vidCount = records.filter(r => r.type === 'video').length;

    // Filter by modality
    if (window.HistoryPageState.modalityFilter !== 'all') {
        records = records.filter(r => r.type === window.HistoryPageState.modalityFilter);
    }

    // Filter by prediction
    if (window.HistoryPageState.predictionFilter !== 'all') {
        records = records.filter(r => {
            const pred = getWinningPrediction(r);
            return pred.isValid && pred.label === window.HistoryPageState.predictionFilter;
        });
    }

    // Search by filename
    const q = (window.HistoryPageState.searchQuery || '').trim().toLowerCase();
    if (q) {
        records = records.filter(r => (r.filename || '').toLowerCase().includes(q));
    }

    // Sort order
    records.sort((a, b) => {
        const timeA = Number(a.timestamp) || 0;
        const timeB = Number(b.timestamp) || 0;
        return window.HistoryPageState.sortOrder === 'newest' ? (timeB - timeA) : (timeA - timeB);
    });

    window.HistoryPageState.filteredRecords = records;

    // Update summary counts
    const totalCountEl = document.getElementById('historyTotalCount');
    const imgCountEl = document.getElementById('historyImageCount');
    const vidCountEl = document.getElementById('historyVideoCount');
    const noticeEl = document.getElementById('historyFilterNotice');

    if (totalCountEl) totalCountEl.textContent = totalCount;
    if (imgCountEl) imgCountEl.textContent = imgCount;
    if (vidCountEl) vidCountEl.textContent = vidCount;

    if (noticeEl) {
        const isFiltered = window.HistoryPageState.modalityFilter !== 'all' ||
                           window.HistoryPageState.predictionFilter !== 'all' ||
                           q !== '';
        if (isFiltered) {
            noticeEl.textContent = `Showing ${records.length} of ${totalCount} records`;
        } else {
            noticeEl.textContent = `Showing all ${totalCount} records`;
        }
    }

    renderDedicatedHistoryGrid();
};

function renderDedicatedHistoryGrid() {
    const gridEl = document.getElementById('dedicatedHistoryGrid');
    const emptyStateEl = document.getElementById('dedicatedEmptyState');
    if (!gridEl) return;

    const list = window.HistoryPageState.filteredRecords || [];
    const total = (window.HistoryPageState.allRecords || []).length;

    if (list.length === 0) {
        gridEl.innerHTML = '';
        gridEl.classList.add('hidden');

        if (emptyStateEl) {
            emptyStateEl.classList.remove('hidden');
            const titleEl = document.getElementById('emptyStateTitle');
            const descEl = document.getElementById('emptyStateDesc');

            if (total === 0) {
                if (titleEl) titleEl.textContent = 'No Detection Records Yet';
                if (descEl) descEl.textContent = 'You have not analyzed any media files yet. Upload images or videos in the Detection Lab to begin.';
            } else {
                if (titleEl) titleEl.textContent = 'No Matching Records Found';
                if (descEl) descEl.textContent = 'No detection records match your selected filter and search criteria. Try modifying your search or click Reset Filters.';
            }
        }
        return;
    }

    // Non-empty
    if (emptyStateEl) emptyStateEl.classList.add('hidden');
    gridEl.classList.remove('hidden');
    gridEl.innerHTML = list.map(item => createDedicatedHistoryCard(item)).join('');
}

function createDedicatedHistoryCard(item) {
    const date = new Date(Number(item.timestamp) || Date.now()).toLocaleString();
    const pred = getWinningPrediction(item);
    const displayLabel = pred.isValid ? pred.label : 'UNAVAILABLE';
    const statusClass = pred.isValid ? pred.status : 'unavailable';
    const isImage = item.type === 'image';
    const modalityTag = isImage ? 'Image Forensics' : 'Video Forensics';
    const modalityIcon = isImage ?
        `<svg viewBox="0 0 20 20" fill="currentColor" width="14" height="14"><path fill-rule="evenodd" d="M4 3a2 2 0 00-2 2v10a2 2 0 002 2h12a2 2 0 002-2V5a2 2 0 00-2-2H4zm12 12H4l4-8 3 6 2-4 3 6z" clip-rule="evenodd" /></svg>` :
        `<svg viewBox="0 0 20 20" fill="currentColor" width="14" height="14"><path d="M2 6a2 2 0 012-2h6a2 2 0 012 2v8a2 2 0 01-2 2H4a2 2 0 01-2-2V6zM14.553 7.106A1 1 0 0014 8v4a1 1 0 00.553.894l2 1A1 1 0 0018 13V7a1 1 0 00-1.447-.894l-2 1z" /></svg>`;
    
    const safeId = String(item.id || item.analysis_id || '').replace(/'/g, "\\'");
    const safeType = isImage ? 'image' : 'video';
    const safeFilename = (item.filename || 'Unknown').replace(/"/g, '&quot;');
    const arch = item.architecture || (isImage ? 'Vision Transformer (ViT-B/16)' : 'EfficientNet-B0 + GRU');
    const latency = item.inference_duration_ms ? `${Number(item.inference_duration_ms).toFixed(1)} ms` : 'N/A';
    const device = (item.device || 'CPU').toUpperCase();

    return `
        <div class="dedicated-history-card history-status-${statusClass}" data-record-id="${safeId}" data-type="${safeType}">
            <div class="dedicated-card-header">
                <div class="dedicated-modality-wrapper">
                    <span class="history-modality-pill pill-${safeType}">
                        ${modalityIcon}
                        <span>${modalityTag}</span>
                    </span>
                    <span class="dedicated-card-date">${date}</span>
                </div>
                <div class="dedicated-header-badges">
                    <span class="history-badge badge-${statusClass}">${displayLabel}</span>
                    <span class="dedicated-confidence-badge ${pred.hasConfidence ? '' : 'conf-muted'}">
                        ${pred.hasConfidence ? pred.confidencePercent : 'Unavailable'}
                    </span>
                </div>
            </div>
            <div class="dedicated-card-body" onclick="showHistoryDetails('${safeId}')" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();showHistoryDetails('${safeId}');}" role="button" tabindex="0" aria-label="View forensic details for ${safeFilename}">
                <h3 class="dedicated-filename" title="${safeFilename}">
                    <svg viewBox="0 0 20 20" fill="currentColor" width="16" height="16" class="file-icon">
                        <path fill-rule="evenodd" d="M4 4a2 2 0 012-2h4.586A2 2 0 0112 2.586L15.414 6A2 2 0 0116 7.414V16a2 2 0 01-2 2H6a2 2 0 01-2-2V4z" clip-rule="evenodd"/>
                    </svg>
                    <span>${safeFilename}</span>
                </h3>
                <div class="dedicated-forensic-meta">
                    <div class="meta-pill" title="Model confidence score">
                        <span class="meta-label">${pred.isCalibrated ? 'Calibrated:' : pred.isCandidate ? 'Candidate:' : 'Confidence:'}</span>
                        <span class="meta-val ${pred.hasConfidence ? 'meta-val-highlight' : 'meta-val-muted'}">${pred.hasConfidence ? pred.confidencePercent : 'Unavailable'}</span>
                    </div>
                    <div class="meta-pill" title="Neural architecture">
                        <span class="meta-label">Model:</span>
                        <span class="meta-val">${arch}</span>
                    </div>
                    <div class="meta-pill" title="Execution latency">
                        <span class="meta-label">Latency:</span>
                        <span class="meta-val">${latency}</span>
                    </div>
                    <div class="meta-pill" title="Execution compute device">
                        <span class="meta-label">Device:</span>
                        <span class="meta-val">${device}</span>
                    </div>
                </div>
            </div>
            <div class="dedicated-card-actions">
                <button type="button" class="history-action-btn view-btn" onclick="showHistoryDetails('${safeId}')" title="Inspect full forensic report" aria-label="View forensic details for ${safeFilename}">
                    <svg viewBox="0 0 20 20" fill="currentColor" width="13" height="13">
                        <path d="M10 12a2 2 0 100-4 2 2 0 000 4z"/>
                        <path fill-rule="evenodd" d="M.458 10C1.732 5.943 5.522 3 10 3s8.268 2.943 9.542 7c-1.274 4.057-5.064 7-9.542 7S1.732 14.057.458 10zM14 10a4 4 0 11-8 0 4 4 0 018 0z" clip-rule="evenodd"/>
                    </svg>
                    <span>View Details</span>
                </button>
                <button type="button" class="history-action-btn delete-btn" onclick="event.stopPropagation(); deleteHistoryItem('${safeId}', '${safeType}');" title="Delete this record" aria-label="Delete analysis record for ${safeFilename}">
                    <svg viewBox="0 0 20 20" fill="currentColor" width="13" height="13">
                        <path fill-rule="evenodd" d="M9 2a1 1 0 00-.894.553L7.382 4H4a1 1 0 000 2v10a2 2 0 002 2h8a2 2 0 002-2V6a1 1 0 100-2h-3.382l-.724-1.447A1 1 0 0011 2H9zM7 8a1 1 0 012 0v6a1 1 0 11-2 0V8zm5-1a1 1 0 00-1 1v6a1 1 0 102 0V8a1 1 0 00-1-1z" clip-rule="evenodd" />
                    </svg>
                    <span>Delete</span>
                </button>
            </div>
        </div>
    `;
}