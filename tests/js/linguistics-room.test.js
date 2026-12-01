const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const Daily = require('../../webui/static/linguistics/daily-core.js');
const Sound = require('../../webui/static/linguistics/sound-core.js');
const Bapa = require('../../webui/static/linguistics/bapa-core.js');
const Puzzle = require('../../webui/static/linguistics/puzzle-core.js');
const Sentence = require('../../webui/static/linguistics/sentence-core.js');
const content = JSON.parse(fs.readFileSync(path.join(__dirname, '../../webui/static/linguistics/content.json'), 'utf8'));

test('today selection uses local calendar dates, changes daily, and wraps only at list end', () => {
  const days = Array.from({ length: content.items.length + 1 }, (_, day) => Daily.pickForDate(content.items, '2026-01-' + String(day + 1).padStart(2, '0')));
  assert.notStrictEqual(days[0].id, days[1].id);
  assert.strictEqual(days[content.items.length].id, days[0].id);
  assert.strictEqual(Daily.pickForDate([], '2026-01-01'), null);
  assert.strictEqual(Daily.localDateKey(new Date(2026, 10, 30, 23, 59)), '2026-11-30');
});

test('each published content row has a traceable source', () => {
  assert.ok(content.items.length >= 21);
  const rows = content.items.concat(content.puzzles, content.histories, content.ambiguities);
  rows.forEach((row) => {
    assert.ok(Array.isArray(row.sources) && row.sources.length, row.id || row.word || row.language);
    row.sources.forEach((source) => {
      assert.ok(source.title && /^https:\/\//.test(source.url), row.id || row.word || row.language);
    });
  });
});

test('each morphology target has exactly one solution among every slot combination', () => {
  assert.strictEqual(content.puzzles.length, 4);
  assert.deepStrictEqual(new Set(content.puzzles.map((puzzle) => puzzle.language)).size, 4);
  content.puzzles.forEach((puzzle) => {
    const allChoices = Puzzle.combinations(puzzle.slots);
    assert.ok(allChoices.length > 1, puzzle.id);
    puzzle.targets.forEach((target) => {
      const found = Puzzle.solutions(puzzle, target);
      assert.strictEqual(found.length, 1, puzzle.id + ': ' + target.prompt);
      assert.deepStrictEqual(found[0], target.answer);
    });
  });
});

test('word histories have three to five sourced steps', () => {
  assert.ok(content.histories.length >= 6);
  content.histories.forEach((history) => {
    assert.ok(history.steps.length >= 3 && history.steps.length <= 5, history.word);
  });
});

test('two-reading examples cover attachment, lexical, scope, and garden paths', () => {
  assert.ok(content.ambiguities.length >= 8);
  const categories = new Set(content.ambiguities.map((sentence) => sentence.category.toLowerCase()));
  ['attachment', 'lexical', 'scope', 'garden path'].forEach((category) => assert.ok(categories.has(category), category));
  content.ambiguities.forEach((sentence) => assert.ok(Sentence.hasTwoReadings(sentence), sentence.id));
});

test('vowel mapping is logarithmic and nearest labels find the reference vowel', () => {
  const xy = Sound.toPoint(240, 2400, 500, 300);
  const formants = Sound.fromPoint(xy[0], xy[1], 500, 300);
  assert.ok(Math.abs(formants[0] - 240) < 1e-8);
  assert.ok(Math.abs(formants[1] - 2400) < 1e-8);
  assert.strictEqual(Sound.nearest(240, 2400).ipa, 'i');
  assert.deepStrictEqual(Sound.interpolate([240, 2400], [850, 1610], 0), [240, 2400]);
});

test('b/p logistic fit recovers a known boundary from an even response set', () => {
  const data = Array.from({ length: 8 }, (_, i) => [20, Math.round(20 * Bapa.logistic(i * 10, 30, 0.3))]);
  const fit = Bapa.fit(data);
  assert.ok(Math.abs(fit.boundary - 30) <= 5);
  assert.ok(Bapa.scoreGuess([240, 2400], [240, 2400]) === 100);
});
