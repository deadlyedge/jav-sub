// Node verification of settings.js formatting, dynamic mode labels, and UI contract.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const targetPath = process.argv[2] || path.join(__dirname, '../../../src/web/static/js/settings.js');
const source = fs.readFileSync(targetPath, 'utf8');

assert.ok(source.includes('export function formatGlossaryForTextarea'), 'missing formatGlossaryForTextarea');
assert.ok(source.includes('export function syncSubtitleModeLabels'), 'missing syncSubtitleModeLabels');
assert.ok(source.includes('/api/proxy/test'), 'missing proxy test endpoint');
assert.ok(source.includes('/api/settings'), 'missing settings save endpoint');
assert.ok(source.includes('CN_MIRROR_ENABLED'), 'missing CN_MIRROR_ENABLED setting binding');
assert.ok(source.includes('asr-degraded-mode'), 'missing ASR degraded mode select wiring');
assert.ok(source.includes('ASR_DEGRADED_MODE'), 'missing ASR_DEGRADED_MODE payload key');
assert.ok(!source.includes('ASR_DEGRADED_WARN_SECONDS'), 'threshold knobs must stay out of the UI payload');
assert.ok(!source.includes('ASR_DEGRADED_HARD_SECONDS'), 'threshold knobs must stay out of the UI payload');
assert.ok(!source.includes('config/config.json'), 'toast should not leak internal config path');
assert.ok(!source.includes('alert('), 'settings.js must not call blocking alert()');
assert.ok(
  source.includes('proxyFieldsDirty && !proxyResult.textContent'),
  'unsaved proxy hint must not overwrite active proxy test error feedback'
);

// Verify glossary single-line vs multi-line formatting rules via dynamic import.
(async () => {
  const { pathToFileURL } = require('node:url');
  global.document = {
    getElementById: (id) => {
      if (id === 'r-mode') {
        const opts = {
          zh: { textContent: '简体中文' },
          bilingual: { textContent: '双语' },
        };
        return {
          querySelector: (sel) => (sel.includes('"zh"') ? opts.zh : opts.bilingual),
          _opts: opts,
        };
      }
      return null;
    },
    addEventListener: () => {},
  };
  const mod = await import(pathToFileURL(path.resolve(targetPath)).href);
  assert.equal(
    mod.formatGlossaryForTextarea('ちんぽ-肉棒, チンポ-肉棒'),
    'ちんぽ-肉棒\nチンポ-肉棒'
  );
  assert.equal(
    mod.formatGlossaryForTextarea('hello-你好, 世界\nfoo-bar'),
    'hello-你好, 世界\nfoo-bar'
  );
  assert.equal(mod.resolveStylePreset(''), 'default');
  assert.equal(mod.resolveStylePreset('  \n  '), 'default');
  assert.equal(mod.resolveStylePreset(mod.SPICY_STYLE_PROMPT), 'spicy');
  assert.equal(mod.resolveStylePreset('  台湾日常口语\n语气亲昵  '), 'custom');
  assert.equal(mod.isChineseTargetLang('简体中文'), true);
  assert.equal(mod.isChineseTargetLang('繁體中文'), true);
  assert.equal(mod.isChineseTargetLang('English'), false);
  assert.deepEqual(mod.inspectGlossaryText(''), { count: 0, invalidLines: [] });
  assert.deepEqual(mod.inspectGlossaryText('# 注释\n先輩/せんぱい-前辈\n田中:Tanaka'), { count: 3, invalidLines: [] });
  assert.deepEqual(mod.inspectGlossaryText('まんこ 小穴\n先輩-前辈\nちんこ-'), { count: 1, invalidLines: [1, 3] });
  assert.deepEqual(mod.inspectGlossaryText('\n\n先輩-前辈\n无效行'), { count: 1, invalidLines: [4] });
  assert.deepEqual(mod.inspectGlossaryText('ちんぽ-肉棒, チンポ-肉棒'), { count: 2, invalidLines: [] });
  assert.deepEqual(mod.inspectGlossaryText('Wi-Fi = 无线网\nWi-Fi6 = 无线网6'), { count: 2, invalidLines: [] });
  assert.deepEqual(mod.buildDegradedSettingsPayload(' strict '), { ASR_DEGRADED_MODE: 'strict' });
  assert.deepEqual(mod.buildDegradedSettingsPayload('off'), { ASR_DEGRADED_MODE: 'off' });
  assert.deepEqual(mod.buildDegradedSettingsPayload('warn'), { ASR_DEGRADED_MODE: 'warn' });
  assert.deepEqual(mod.buildDegradedSettingsPayload('bogus'), { ASR_DEGRADED_MODE: 'warn' });
  assert.deepEqual(mod.buildDegradedSettingsPayload(''), { ASR_DEGRADED_MODE: 'warn' });
  assert.equal(mod.loadDegradedMode({ asr_degraded_mode: 'strict' }), 'strict');
  assert.equal(mod.loadDegradedMode({ asr_degraded_mode: 'off' }), 'off');
  assert.equal(mod.loadDegradedMode({ asr_degraded_mode: 'bogus' }), 'warn');
  assert.equal(mod.loadDegradedMode({}), 'warn');
  assert.equal(mod.loadDegradedMode(null), 'warn');
  console.log('ok - settings.js contract verified');
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
