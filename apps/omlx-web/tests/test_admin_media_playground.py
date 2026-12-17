# SPDX-License-Identifier: Apache-2.0
"""Media playground page (image, speech, music): route, template, entry points, i18n."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from jinja2 import Environment, FileSystemLoader

ROOT = Path(__file__).parents[1]
WEB = ROOT / "omlx_web"
I18N = WEB / "i18n"
TEMPLATE = (WEB / "templates/media.html").read_text(encoding="utf-8")
SPEECH = (WEB / "templates/media/_speech.html").read_text(encoding="utf-8")
MUSIC = (WEB / "templates/media/_music.html").read_text(encoding="utf-8")
SCRIPT = (WEB / "static/js/images.js").read_text(encoding="utf-8")
AUDIO_SCRIPT = (WEB / "static/js/media_audio.js").read_text(encoding="utf-8")

_KEY_RE = re.compile(r"""\bt\(\s*[`']((?:images|media|navbar|chat|modal|login)\.[a-z0-9_.]+)[`']""")
_MUSIC_STAGES = ("loading", "loaded", "score", "song", "latents", "decode")


def _used_keys() -> set[str]:
    sources = (TEMPLATE, SPEECH, MUSIC, SCRIPT, AUDIO_SCRIPT)
    return set().union(*(_KEY_RE.findall(s) for s in sources))


def test_every_used_key_exists_in_every_locale():
    keys = _used_keys() | {"navbar.tab.media", "chat.media_playground"}
    keys |= {f"media.music.stage.{s}" for s in _MUSIC_STAGES}
    model_settings = (WEB / "templates/dashboard/_modal_model_settings.html").read_text(
        encoding="utf-8"
    )
    keys.update(
        key for key in _KEY_RE.findall(model_settings)
        if key.startswith(("modal.model_settings.image_", "modal.model_settings.music_"))
        or key in {"modal.model_settings.model_type_image", "modal.model_settings.model_type_audio_music"}
    )
    assert len(keys) > 100
    for path in sorted(I18N.glob("*.json")):
        locale = json.loads(path.read_text(encoding="utf-8"))
        missing = sorted(k for k in keys if k not in locale)
        assert not missing, f"{path.name} lacks {missing}"


def test_translated_not_copied_in_cjk_locales():
    en = json.loads((I18N / "en.json").read_text(encoding="utf-8"))
    for lang in ("zh-TW", "zh", "ja", "ko"):
        locale = json.loads((I18N / f"{lang}.json").read_text(encoding="utf-8"))
        same = [
            k for k in (
                "images.mode.edit", "images.gallery", "images.background_removal.empty",
                "media.tab.music", "media.music.lyrics",
            )
            if locale[k] == en[k]
        ]
        assert not same, f"{lang} untranslated: {same}"


def test_template_renders():
    env = Environment(loader=FileSystemLoader(str(WEB / "templates")))
    env.globals.update(
        t=lambda k: k,
        static=lambda p: f"/admin/static/{p}",
        version="test",
        custom_theme=lambda: {},
        current_lang="en",
        locale_json="{}",
    )
    html = env.get_template("media.html").render(api_key="sk-test")
    # single-quoted attribute: tojson's double quotes must not end it
    for component in ("imagePlayground", "speechPlayground", "musicPlayground"):
        assert f"""x-data='{component}("sk-test")'""" in html
    assert "/admin/static/js/images.js" in html
    assert "/admin/static/js/media_audio.js" in html
    for tab in ("image", "speech", "music"):
        assert f"tab === '{tab}'" in html
    # both API endpoints and the progress feed are wired in the script
    for needle in ("/v1/images/models", "/v1/images/generations", "/v1/images/edits", "/admin/api/activity"):
        assert needle in SCRIPT


def test_controls_follow_capabilities():
    # edit mode, mask tools, strength and step cache only show when the model has them
    assert 'x-show="canEdit && !editOnly"' in TEMPLATE
    assert 'x-show="editing"' in TEMPLATE
    assert 'x-show="caps.mask"' in TEMPLATE
    assert 'x-show="caps.strength"' in TEMPLATE
    assert "includes('step_cache')" in TEMPLATE
    assert 'x-show="caps.negative_prompt"' in TEMPLATE


def test_edit_uses_multipart_and_generation_json():
    assert "fd.append('image[]'" in SCRIPT
    assert "fd.append('mask'" in SCRIPT
    assert "'Content-Type': 'application/json'" in SCRIPT
    assert "AbortController" in SCRIPT  # cancel aborts the request -> server cancels


def test_background_removal_payload_and_gallery():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for media behavior tests")
    script = r"""
const assert = require('node:assert/strict');
const {resolveObjectURL} = require('node:buffer');
const {randomUUID} = require('node:crypto');
const fs = require('node:fs');
const vm = require('node:vm');
const pngs = [
    'iVBORw0KGgoAAAANSUhEUgAAAAIAAAADCAYAAAC56t6BAAAAFUlEQVR4nGNk0IhqYGBgYGACESgMABhEAQh1HMZhAAAAAElFTkSuQmCC',
    'iVBORw0KGgoAAAANSUhEUgAAAAUAAAAHCAYAAADAp4fuAAAAFUlEQVR4nGNk0IhqYEADTOgCdBUEAJVgARBuDZclAAAAAElFTkSuQmCC',
];
const models = [
    {id: 'local-cutouts', capabilities: {
        generate: false, edit: true, max_references: 1, mask: false, strength: false, background_removal: true,
    }, defaults: null},
    {id: 'diffusion', capabilities: {generate: true, edit: true, max_references: 2}},
];
const requests = [], intervals = [], saved = [], downloads = [];
const storage = new Map();
const locale = JSON.parse(fs.readFileSync('omlx_web/i18n/en.json', 'utf8'));
let outputs = pngs.map(b64_json => ({b64_json}));
const context = {
    window: {t: key => locale[key]},
    localStorage: {getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value)},
    document: {createElement: () => ({click() { downloads.push(this.download); }})},
    fetch: async (path, options) => {
        if (path === '/v1/images/models') return {ok: true, json: async () => ({data: models})};
        requests.push({path, ...options});
        return {ok: true, json: async () => ({created: 1, output_format: 'png', data: outputs})};
    },
    setInterval: (_callback, ms) => intervals.push(ms), clearInterval: () => {},
    performance, FormData, Blob, atob, AbortController, URL, crypto: {randomUUID},
    Image: class {
        set src(url) {
            resolveObjectURL(url).arrayBuffer().then(bytes => {
                const png = Buffer.from(bytes);
                this.naturalWidth = png.readUInt32BE(16);
                this.naturalHeight = png.readUInt32BE(20);
                this.onload();
            });
        }
    },
    indexedDB: {open() {
        const request = {result: {transaction() {
            const tx = {objectStore: () => ({put(item) {
                saved.push(item);
                queueMicrotask(() => tx.oncomplete());
            }})};
            return tx;
        }}};
        queueMicrotask(() => request.onsuccess());
        return request;
    }},
};
(async () => {
    vm.runInNewContext(fs.readFileSync('omlx_web/static/js/images.js', 'utf8'), context);
    const state = context.window.imagePlayground();
    state.$nextTick = () => {};
    await state.loadModels();
    assert.equal(state.canSubmit, false);
    Object.assign(state, {n: 3, outputFormat: 'jpeg', seed: '99'});
    const input = new Blob([Buffer.from(pngs[0], 'base64')], {type: 'image/png'});
    input.name = 'photo.png';
    await state.addFiles([input, input]);
    assert.equal(state.references.length, 1);

    const parts = body => Array.from(body, ([key, value]) => [key, typeof value === 'string' ? value : value.name]);
    await state.submit();
    assert.deepEqual([requests[0].method, requests[0].path], ['POST', '/v1/images/edits']);
    assert.deepEqual(parts(requests[0].body), [
        ['model', 'local-cutouts'], ['output_format', 'png'], ['image', 'photo.png'],
    ]);
    assert.deepEqual(saved.map(i => [i.mode, i.width, i.height, i.blob.type]), [
        ['edit', 2, 3, 'image/png'], ['edit', 5, 7, 'image/png'],
    ]);
    assert.equal(state.current, saved[0]);
    await state.useAsReference(saved[1]);
    assert.equal(state.references[0].name, 'photo.png');
    assert.equal(state.references.length, 1);
    saved.forEach(item => state.download(item));
    assert.deepEqual(downloads, saved.map(item => `omlx-local-cutouts-${item.id}.png`));

    for (const invalid of ['0', '1.5']) {
        state.backgroundLimit = invalid;
        assert.equal(state.canSubmit, false);
    }
    state.backgroundLimit = '7';
    state.saveForm();
    const restored = context.window.imagePlayground();
    restored.restoreForm();
    assert.deepEqual([restored.backgroundLimit, restored.n, restored.mode], ['7', 3, 'generate']);
    outputs = [];
    await state.submit();
    assert.deepEqual(parts(requests[1].body), [
        ['model', 'local-cutouts'], ['output_format', 'png'], ['n', '7'], ['image', 'photo.png'],
    ]);
    assert.equal(state.error, locale['images.background_removal.empty']);
    assert.equal(state.current, saved[0]);
    assert.equal(state.items.length, 2);
    assert.deepEqual(intervals, []);

    state.reuse(saved[0]);
    assert.equal(state.backgroundLimit, '');
    state.modelId = 'diffusion';
    state.onModelChange();
    state.prompt = 'Draw a sun';
    await state.submit();
    assert.deepEqual([requests[2].method, requests[2].path], ['POST', '/v1/images/generations']);
    assert.deepEqual(JSON.parse(requests[2].body), {
        model: 'diffusion', prompt: 'Draw a sun', n: 3, output_format: 'jpeg',
        response_format: 'b64_json', size: '1024x1024', seed: 99,
    });
    assert.deepEqual(intervals, [100, 700]);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    result = subprocess.run([node, "-e", script], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_audio_tabs_call_their_endpoints():
    for needle in ("/v1/audio/speech", "/v1/audio/voices", "/v1/audio/music", "/v1/audio/music/cancel"):
        assert needle in AUDIO_SCRIPT
    assert "model_type === type" in AUDIO_SCRIPT
    assert "fetchModels('audio_tts')" in AUDIO_SCRIPT
    assert "fetchModels('audio_music')" in AUDIO_SCRIPT


def test_entry_points_link_to_playground():
    navbar = (WEB / "templates/dashboard/_navbar.html").read_text(encoding="utf-8")
    chat = (WEB / "templates/chat.html").read_text(encoding="utf-8")
    assert navbar.count('href="/admin/media"') == 2  # desktop + mobile
    assert 'href="/admin/media"' in chat
    assert "/admin/images" not in navbar + chat


def test_routes_registered():
    from omlx_web.routes import router

    paths = {getattr(r, "path", None) for r in router.routes}
    assert any(p and p.endswith("/media") for p in paths)
    assert any(p and p.endswith("/images") for p in paths)  # redirects to the image tab


def test_image_backdrop_never_filters_the_image():
    # A CSS filter on the checker container also applies to the <img> inside
    # and dims the shown result (dark mode once used brightness(0.35)).
    style = TEMPLATE.split("<style>", 1)[1].split("</style>", 1)[0]
    rules = re.findall(r"([^{}]*\.img-checker[^{}]*)\{([^}]*)\}", style)
    assert rules
    for selector, body in rules:
        assert "filter" not in body, f"{selector.strip()} uses a filter"
