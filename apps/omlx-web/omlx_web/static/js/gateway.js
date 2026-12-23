/* Models > Gateway: remote providers and the gateway models they serve. */
const GATEWAY_PRESETS = [
    { key: 'openai', name: 'OpenAI', api_format: 'openai', base_url: 'https://api.openai.com/v1' },
    { key: 'anthropic', name: 'Anthropic', api_format: 'anthropic', base_url: 'https://api.anthropic.com' },
    { key: 'gemini', name: 'Google Gemini', api_format: 'gemini', base_url: 'https://generativelanguage.googleapis.com' },
    { key: 'openrouter', name: 'OpenRouter', api_format: 'openai', base_url: 'https://openrouter.ai/api/v1' },
    { key: 'deepseek', name: 'DeepSeek', api_format: 'openai', base_url: 'https://api.deepseek.com/v1' },
    { key: 'omlx', name: 'oMLX', api_format: 'omlx', base_url: 'http://127.0.0.1:8000' },
    { key: 'custom', name: '', api_format: 'openai', base_url: '' },
];

const GATEWAY_MODEL_TYPES = [
    'llm', 'vlm', 'embedding', 'reranker', 'audio_stt', 'audio_tts',
    'audio_sts', 'image', 'audio_music', 'decision',
];

function gatewayManager() {
    return {
        gwProviders: [],
        gwModels: [],
        gwAllowedTypes: {},
        gwLoading: false,
        gwError: '',
        gwSaving: false,
        providerForm: null,
        modelForm: null,
        upstreamChoices: [],
        upstreamLoading: false,
        upstreamError: '',
        providerTests: {},
        gwDeleteConfirm: null,
        presets: GATEWAY_PRESETS,

        init() {
            this.$watch('modelsTab', tab => {
                if (tab === 'gateway') this.gwLoad();
            });
            if (this.modelsTab === 'gateway') this.gwLoad();
        },

        async gwRequest(method, path, body) {
            const init = { method, headers: {} };
            if (body !== undefined) {
                init.headers['Content-Type'] = 'application/json';
                init.body = JSON.stringify(body);
            }
            const response = await fetch('/admin/api/gateway' + path, init);
            if (response.status === 401) {
                window.location.href = '/admin';
                return null;
            }
            const data = await response.json().catch(() => ({}));
            if (!response.ok) {
                throw new Error(this.formatApiError(data.detail) || window.t('gateway.error.request_failed'));
            }
            return data;
        },

        gwApply(data) {
            if (!data) return;
            this.gwProviders = data.providers;
            this.gwModels = data.models;
            this.gwAllowedTypes = data.allowed_model_types;
        },

        async gwLoad() {
            this.gwLoading = true;
            try {
                this.gwApply(await this.gwRequest('GET', ''));
                this.gwError = '';
            } catch (error) {
                this.gwError = error.message;
            } finally {
                this.gwLoading = false;
            }
        },

        // Runs a change and refreshes the model lists that include gateway models.
        async gwMutate(method, path, body) {
            this.gwSaving = true;
            try {
                this.gwApply(await this.gwRequest(method, path, body));
                await this.loadModels();
                return true;
            } catch (error) {
                alert(error.message);
                return false;
            } finally {
                this.gwSaving = false;
            }
        },

        gwModelsOf(providerId) {
            return this.gwModels.filter(m => m.provider_id === providerId);
        },

        gwProvider(providerId) {
            return this.gwProviders.find(p => p.id === providerId);
        },

        // ---- providers ----------------------------------------------------

        openProviderForm(provider = null) {
            this.providerForm = provider ? {
                mode: 'edit',
                id: provider.id,
                name: provider.name,
                api_format: provider.api_format,
                base_url: provider.base_url,
                api_key: '',
                api_key_set: provider.api_key_set,
                api_key_hint: provider.api_key_hint,
                clear_api_key: false,
                headers_text: Object.keys(provider.headers).length ? JSON.stringify(provider.headers, null, 2) : '',
                enabled: provider.enabled,
            } : {
                mode: 'create', preset: 'openai', id: '', name: '', api_format: 'openai',
                base_url: '', api_key: '', api_key_set: false, api_key_hint: '',
                clear_api_key: false, headers_text: '', enabled: true,
            };
            if (!provider) this.applyPreset('openai');
        },

        applyPreset(key) {
            const preset = GATEWAY_PRESETS.find(p => p.key === key);
            const form = this.providerForm;
            form.preset = key;
            form.api_format = preset.api_format;
            form.base_url = preset.base_url;
            form.name = preset.name;
            form.id = key === 'custom' ? '' : this.gwUniqueProviderId(key);
        },

        gwUniqueProviderId(base) {
            let id = base;
            for (let n = 2; this.gwProviders.some(p => p.id === id); n++) id = `${base}-${n}`;
            return id;
        },

        async saveProvider() {
            const form = this.providerForm;
            let headers = {};
            if (form.headers_text.trim()) {
                try {
                    headers = JSON.parse(form.headers_text);
                } catch (error) {
                    alert(window.t('gateway.error.headers_json'));
                    return;
                }
            }
            const body = {
                name: form.name.trim(),
                api_format: form.api_format,
                base_url: form.base_url.trim(),
                api_key: form.api_key,
                headers,
                enabled: form.enabled,
            };
            const ok = form.mode === 'create'
                ? await this.gwMutate('POST', '/providers', { id: form.id.trim(), ...body })
                : await this.gwMutate('PUT', `/providers/${encodeURIComponent(form.id)}`,
                    { ...body, clear_api_key: form.clear_api_key });
            if (ok) this.providerForm = null;
        },

        async toggleProvider(provider) {
            await this.gwMutate('PUT', `/providers/${encodeURIComponent(provider.id)}`, {
                name: provider.name,
                api_format: provider.api_format,
                base_url: provider.base_url,
                headers: provider.headers,
                enabled: !provider.enabled,
            });
        },

        async deleteProvider(providerId) {
            this.gwDeleteConfirm = null;
            await this.gwMutate('DELETE', `/providers/${encodeURIComponent(providerId)}`);
        },

        async testProvider(providerId) {
            this.providerTests = { ...this.providerTests, [providerId]: { running: true } };
            let result;
            try {
                const data = await this.gwRequest('GET', `/providers/${encodeURIComponent(providerId)}/upstream-models`);
                result = {
                    ok: true,
                    message: window.t('gateway.provider.test_ok').replace('{count}', data ? data.models.length : 0),
                };
            } catch (error) {
                result = { ok: false, message: error.message };
            }
            this.providerTests = { ...this.providerTests, [providerId]: result };
        },

        // ---- models -------------------------------------------------------

        openModelForm(providerId, model = null) {
            const provider = this.gwProvider(providerId);
            this.upstreamChoices = [];
            this.upstreamError = '';
            this.modelForm = model ? {
                mode: 'edit',
                original_id: model.id,
                ...model,
                max_output_tokens: model.max_output_tokens ?? '',
                forced_params_text: Object.keys(model.forced_params).length ? JSON.stringify(model.forced_params, null, 2) : '',
                id_edited: true,
            } : {
                mode: 'create', original_id: null, id: '', provider_id: providerId,
                upstream_model: '', model_type: this.gwTypesFor(provider)[0],
                llm_api: 'chat_completions', enabled: true, max_output_tokens: '',
                forced_params_text: '', id_edited: false,
            };
        },

        gwTypesFor(provider) {
            const allowed = this.gwAllowedTypes[provider.api_format] || [];
            return GATEWAY_MODEL_TYPES.filter(type => allowed.includes(type));
        },

        onUpstreamInput() {
            const form = this.modelForm;
            if (!form.id_edited) form.id = form.upstream_model ? `${form.provider_id}/${form.upstream_model}` : '';
        },

        async fetchUpstreamModels() {
            this.upstreamLoading = true;
            this.upstreamError = '';
            try {
                const data = await this.gwRequest(
                    'GET', `/providers/${encodeURIComponent(this.modelForm.provider_id)}/upstream-models`);
                this.upstreamChoices = data ? data.models : [];
            } catch (error) {
                this.upstreamError = error.message;
            } finally {
                this.upstreamLoading = false;
            }
        },

        pickUpstream(id) {
            this.modelForm.upstream_model = id;
            this.onUpstreamInput();
        },

        async saveModel() {
            const form = this.modelForm;
            let forced = {};
            if (form.forced_params_text.trim()) {
                try {
                    forced = JSON.parse(form.forced_params_text);
                } catch (error) {
                    alert(window.t('gateway.error.forced_params_json'));
                    return;
                }
            }
            const body = {
                id: form.id.trim(),
                provider_id: form.provider_id,
                upstream_model: form.upstream_model.trim(),
                model_type: form.model_type,
                llm_api: form.llm_api,
                enabled: form.enabled,
                max_output_tokens: form.max_output_tokens === '' ? null : Number(form.max_output_tokens),
                forced_params: forced,
            };
            const ok = form.mode === 'create'
                ? await this.gwMutate('POST', '/models', body)
                : await this.gwMutate('PUT', `/models/${encodeURIComponent(form.original_id)}`, body);
            if (ok) this.modelForm = null;
        },

        async toggleModel(model) {
            await this.gwMutate('PUT', `/models/${encodeURIComponent(model.id)}`, { ...model, enabled: !model.enabled });
        },

        async deleteModel(modelId) {
            this.gwDeleteConfirm = null;
            await this.gwMutate('DELETE', `/models/${encodeURIComponent(modelId)}`);
        },

        gwSettingsFor(modelId) {
            return this.models.find(m => m.id === modelId);
        },
    };
}
