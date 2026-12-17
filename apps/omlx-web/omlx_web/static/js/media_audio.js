/* Media playground, audio tabs: text-to-speech (/v1/audio/speech) and
 * text-to-music (/v1/audio/music, streamed as SSE progress + result).
 * Models come from GET /v1/models by model_type. Results stay in memory
 * for the session as object URLs.
 */
(function () {
    'use strict';

    const API_KEY_STORAGE_KEY = 'omlx_chat_api_key';
    const SPEECH_FORM_KEY = 'omlx_media_speech_form';
    const MUSIC_FORM_KEY = 'omlx_media_music_form';

    const t = (key) => (window.t ? window.t(key) : key);

    function loadJson(key) {
        try { return JSON.parse(localStorage.getItem(key) || 'null'); } catch (e) { return null; }
    }

    function saveJson(key, value) {
        try { localStorage.setItem(key, JSON.stringify(value)); } catch (e) { /* storage unavailable */ }
    }

    function b64ToBlob(b64, mime) {
        const bin = atob(b64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        return new Blob([bytes], { type: mime });
    }

    async function errorText(resp) {
        try {
            const body = await resp.json();
            return body?.error?.message || body?.detail || `HTTP ${resp.status}`;
        } catch (e) {
            return `HTTP ${resp.status}`;
        }
    }

    function download(url, name) {
        const a = document.createElement('a');
        a.href = url;
        a.download = name;
        a.click();
    }

    function apiBase(serverApiKey) {
        return {
            apiKey: '',
            apiKeyInput: '',
            models: [],
            modelsLoading: true,
            modelId: '',
            running: false,
            error: '',
            results: [],

            initKey() {
                this.apiKey = serverApiKey || localStorage.getItem(API_KEY_STORAGE_KEY) || '';
            },
            saveApiKey() {
                const key = this.apiKeyInput.trim();
                if (!key) return;
                localStorage.setItem(API_KEY_STORAGE_KEY, key);
                this.apiKey = key;
                this.loadModels();
            },
            headers() {
                return { 'Content-Type': 'application/json', Authorization: `Bearer ${this.apiKey}` };
            },
            async fetchModels(type) {
                this.modelsLoading = true;
                try {
                    const resp = await fetch('/v1/models', { headers: this.headers() });
                    if (!resp.ok) throw new Error(await errorText(resp));
                    const body = await resp.json();
                    this.models = (body.data || []).filter((m) => m.model_type === type);
                    if (!this.models.some((m) => m.id === this.modelId)) {
                        this.modelId = this.models[0]?.id || '';
                    }
                } catch (e) {
                    this.error = e.message;
                } finally {
                    this.modelsLoading = false;
                }
            },
            removeResult(item) {
                URL.revokeObjectURL(item.url);
                this.results = this.results.filter((r) => r.id !== item.id);
            },
            refreshIcons() {
                this.$nextTick(() => window.lucide && window.lucide.createIcons());
            },
        };
    }

    window.speechPlayground = function (serverApiKey) {
        return {
            ...apiBase(serverApiKey),
            text: '',
            voice: '',
            voices: [],
            speed: 1.0,
            instructions: '',
            voiceRequest: 0,
            voiceModelId: '',
            voiceCapabilities: {},
            referenceMode: false,
            referenceFile: null,
            referenceUrl: '',
            referenceText: '',
            referenceError: '',

            init() {
                this.initKey();
                const saved = loadJson(SPEECH_FORM_KEY) || {};
                const fields = ['modelId', 'text', 'voice', 'speed', 'instructions'];
                for (const field of fields) this[field] = saved[field] ?? this[field];
                this.$watch('modelId', () => { this.loadVoices(); this.persist(); });
                fields.slice(1).forEach((k) => this.$watch(k, () => this.persist()));
                if (this.apiKey) this.loadModels();
            },
            destroy() {
                this.clearReferenceFile();
            },
            persist() {
                saveJson(SPEECH_FORM_KEY, {
                    modelId: this.modelId, text: this.text, voice: this.voice,
                    speed: this.speed, instructions: this.instructions,
                });
            },
            async loadModels() {
                const previousModel = this.modelId;
                await this.fetchModels('audio_tts');
                if (this.modelId === previousModel) await this.loadVoices();
            },
            async loadVoices() {
                const model = this.modelId;
                const request = ++this.voiceRequest;
                this.voiceModelId = '';
                this.voiceCapabilities = {};
                this.voices = [];
                this.setReferenceMode(false);
                if (!model) return;
                let data = {};
                try {
                    const resp = await fetch(`/v1/audio/voices?model=${encodeURIComponent(model)}`,
                        { headers: this.headers() });
                    if (resp.ok) data = await resp.json();
                } catch (e) {
                    if (model === this.modelId && request === this.voiceRequest) this.error = e.message;
                }
                if (model !== this.modelId || request !== this.voiceRequest) return;
                this.voices = data.voices || [];
                this.voiceCapabilities = data.capabilities || {};
                this.voiceModelId = model;
                if (!this.voices.includes(this.voice)) this.voice = '';
            },
            get supportsReference() {
                return this.voiceModelId === this.modelId && this.voiceCapabilities.reference_audio === true;
            },
            get showSpeed() {
                return this.voiceModelId === this.modelId && this.voiceCapabilities.speed !== false;
            },
            get showInstructions() {
                return this.voiceModelId === this.modelId && this.voiceCapabilities.instructions !== false
                    && (!this.referenceMode || this.voiceCapabilities.reference_instructions !== false);
            },
            get referenceLimit() {
                return this.voiceCapabilities.max_reference_audio_bytes;
            },
            setReferenceMode(enabled) {
                this.referenceMode = enabled && this.supportsReference;
                if (!this.referenceMode) {
                    this.clearReferenceFile();
                    this.referenceText = '';
                }
            },
            clearReferenceFile() {
                if (this.referenceUrl) URL.revokeObjectURL(this.referenceUrl);
                this.referenceUrl = '';
                this.referenceFile = null;
                this.referenceError = '';
            },
            selectReferenceFile(event) {
                const file = event.target.files[0];
                event.target.value = '';
                if (!file || !this.referenceMode || !this.supportsReference) return;
                this.clearReferenceFile();
                if (!file.size || !/\.wav$/i.test(file.name)) {
                    this.referenceError = t('media.speech.reference.invalid');
                    return;
                }
                if (file.size > this.referenceLimit) {
                    this.referenceError = t('media.speech.reference.too_large');
                    return;
                }
                this.referenceFile = file;
                this.referenceUrl = URL.createObjectURL(file);
            },
            get canSubmit() {
                return !this.running && !!this.modelId && this.voiceModelId === this.modelId && !!this.text.trim()
                    && (!this.referenceMode || (this.supportsReference && !!this.referenceFile && !!this.referenceText.trim()));
            },
            async submit() {
                if (!this.canSubmit) return;
                this.running = true;
                this.error = '';
                const started = performance.now();
                const payload = { model: this.modelId, input: this.text, response_format: 'wav' };
                if (!this.referenceMode && this.voice) payload.voice = this.voice;
                if (this.showSpeed) payload.speed = Number(this.speed) || 1.0;
                if (this.showInstructions && this.instructions.trim()) payload.instructions = this.instructions.trim();
                try {
                    if (this.referenceMode) {
                        const file = this.referenceFile;
                        const request = this.voiceRequest;
                        payload.ref_text = this.referenceText.trim();
                        payload.ref_audio = await new Promise((resolve, reject) => {
                            const reader = new FileReader();
                            reader.onload = () => resolve(reader.result.split(',', 2)[1]);
                            reader.onerror = () => reject(new Error(t('media.speech.reference.read_error')));
                            reader.readAsDataURL(file);
                        });
                        if (this.modelId !== payload.model || this.voiceRequest !== request || this.referenceFile !== file) return;
                    }
                    const resp = await fetch('/v1/audio/speech', {
                        method: 'POST',
                        headers: this.headers(),
                        body: JSON.stringify(payload),
                    });
                    if (!resp.ok) throw new Error(await errorText(resp));
                    const blob = await resp.blob();
                    this.results.unshift({
                        id: crypto.randomUUID(), url: URL.createObjectURL(blob),
                        model: payload.model, voice: payload.voice, text: payload.input,
                        seconds: (performance.now() - started) / 1000,
                    });
                    this.refreshIcons();
                } catch (e) {
                    this.error = e.message;
                } finally {
                    this.running = false;
                }
            },
            downloadResult(item) {
                download(item.url, `speech-${item.id.slice(0, 8)}.wav`);
            },
        };
    };

    window.musicPlayground = function (serverApiKey) {
        return {
            ...apiBase(serverApiKey),
            style: '',
            lyrics: '',
            score: '',
            cot: '',
            seed: '',
            maxSeconds: '',
            odeSteps: '',
            cfgScale: '',
            showAdvanced: false,
            stage: '',
            done: 0,
            total: 0,
            elapsed: 0,
            current: null,
            _abort: null,
            _timer: null,

            init() {
                this.initKey();
                Object.assign(this, loadJson(MUSIC_FORM_KEY) || {});
                ['modelId', 'style', 'lyrics', 'cot', 'seed', 'maxSeconds', 'odeSteps', 'cfgScale']
                    .forEach((k) => this.$watch(k, () => this.persist()));
                if (this.apiKey) this.loadModels();
            },
            persist() {
                saveJson(MUSIC_FORM_KEY, {
                    modelId: this.modelId, style: this.style, lyrics: this.lyrics, cot: this.cot,
                    seed: this.seed, maxSeconds: this.maxSeconds, odeSteps: this.odeSteps,
                    cfgScale: this.cfgScale,
                });
            },
            loadModels() {
                return this.fetchModels('audio_music');
            },
            get musicModel() {
                return this.models.find((model) => model.id === this.modelId)?.music;
            },
            get isAce() {
                return this.musicModel?.adapter === 'ace_music';
            },
            get cotChoices() {
                return this.musicModel?.cot_choices || ['full', 'melody', 'off'];
            },
            get selectedCot() {
                return this.cotChoices.includes(this.cot) ? this.cot : this.musicModel?.defaults.cot || 'full';
            },
            get canSubmit() {
                return !this.running && this.modelId && this.style.trim();
            },
            get progressPct() {
                const order = { score: 0, song: 1, latents: 2, decode: this.isAce ? 2 : 3 };
                if (!(this.stage in order)) return 2;
                const frac = this.total ? this.done / this.total : 0;
                return Math.min(100, (order[this.stage] + frac) * (this.isAce ? 100 / 3 : 25));
            },
            get progressText() {
                if (!this.stage) return t('media.music.stage.loading');
                const label = this.isAce && this.stage === 'score'
                    ? t('media.music.cot') : t(`media.music.stage.${this.stage}`);
                if (this.stage === 'song') return `${label} ${(this.done / 25).toFixed(1)} s`;
                if (this.total) return `${label} ${this.done}/${this.total}`;
                return label;
            },
            body() {
                const num = (v) => (v === '' || v == null ? undefined : Number(v));
                return {
                    model: this.modelId, style: this.style, lyrics: this.lyrics,
                    score: this.selectedCot === 'off' ? '' : this.score,
                    cot: this.selectedCot, seed: num(this.seed), max_seconds: num(this.maxSeconds),
                    ode_steps: num(this.odeSteps), cfg_scale: num(this.cfgScale), stream: true,
                };
            },
            async submit() {
                if (!this.canSubmit) return;
                this.running = true;
                this.error = '';
                this.stage = '';
                this.done = this.total = 0;
                const started = performance.now();
                this._timer = setInterval(() => { this.elapsed = (performance.now() - started) / 1000; }, 200);
                this._abort = new AbortController();
                const request = this.body();
                try {
                    const resp = await fetch('/v1/audio/music', {
                        method: 'POST', headers: this.headers(),
                        body: JSON.stringify(request), signal: this._abort.signal,
                    });
                    if (!resp.ok) throw new Error(await errorText(resp));
                    const result = await this.readEvents(resp);
                    const url = URL.createObjectURL(b64ToBlob(result.audio, 'audio/wav'));
                    const item = {
                        id: crypto.randomUUID(), url, model: result.model, style: request.style,
                        lyrics: request.lyrics, cot: request.cot, seed: result.seed, score: result.score,
                        seconds: result.seconds, elapsed: (performance.now() - started) / 1000,
                    };
                    this.results.unshift(item);
                    this.current = item;
                    this.refreshIcons();
                } catch (e) {
                    if (e.name !== 'AbortError') this.error = e.message;
                } finally {
                    clearInterval(this._timer);
                    this.running = false;
                    this._abort = null;
                }
            },
            async readEvents(resp) {
                const reader = resp.body.getReader();
                const decoder = new TextDecoder();
                let buf = '';
                for (;;) {
                    const { value, done } = await reader.read();
                    if (done) throw new Error(t('media.music.error_stream'));
                    buf += decoder.decode(value, { stream: true });
                    let sep;
                    while ((sep = buf.indexOf('\n\n')) >= 0) {
                        const chunk = buf.slice(0, sep);
                        buf = buf.slice(sep + 2);
                        const event = (chunk.match(/^event: (.*)$/m) || [])[1];
                        const data = JSON.parse((chunk.match(/^data: (.*)$/m) || [])[1] || '{}');
                        if (event === 'progress') {
                            this.stage = data.stage;
                            this.done = data.done;
                            this.total = data.total;
                        } else if (event === 'result') {
                            return data;
                        } else if (event === 'error') {
                            throw new Error(data.detail);
                        }
                    }
                }
            },
            async cancel() {
                if (this._abort) this._abort.abort();
                await fetch('/v1/audio/music/cancel', {
                    method: 'POST', headers: this.headers(), body: JSON.stringify({ model: this.modelId }),
                });
            },
            useScore(item) {
                this.style = item.style;
                this.lyrics = item.lyrics;
                this.score = item.score;
                this.seed = item.seed;
                if (this.selectedCot === 'off') this.cot = 'full';
                this.showAdvanced = true;
            },
            downloadResult(item) {
                download(item.url, `music-${item.seed}.wav`);
            },
            downloadScore(item) {
                const url = URL.createObjectURL(new Blob([item.score], { type: 'text/plain' }));
                download(url, `music-${item.seed}.abc`);
                URL.revokeObjectURL(url);
            },
            dice() {
                this.seed = Math.floor(Math.random() * 2147483647);
            },
        };
    };
})();
