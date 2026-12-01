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
  assert.strictEqual(new Set(Array.from({ length: 21 }, (_, day) => Daily.pickForDate(content.items, new Date(2026, 0, day + 1)).id)).size, 21);
  assert.strictEqual(days[content.items.length].id, days[0].id);
  assert.strictEqual(Daily.pickForDate([], '2026-01-01'), null);
  assert.strictEqual(Daily.localDateKey(new Date(2026, 10, 30, 23, 59)), '2026-11-30');
});

test('the first 21 daily items have distinct titles and rotate activity kinds', () => {
  const first = content.items.slice(0, 21);
  assert.strictEqual(new Set(content.items.map((item) => item.prompt)).size, content.items.length, 'each daily card gets its own second line');
  assert.ok(content.items.every((item) => item.prompt !== item.title), 'a second line never repeats the title');
  assert.strictEqual(new Set(first.map((item) => item.title)).size, 21);
  first.forEach((item, index) => {
    if (index) assert.notStrictEqual(item.kind, first[index - 1].kind, item.id);
  });
});

test('each published content row has a traceable source', () => {
  assert.ok(content.items.length >= 21);
  const rows = content.items.concat(content.puzzles, content.histories, content.ambiguities);
  rows.forEach((row) => {
    assert.ok(Array.isArray(row.sources) && row.sources.length, row.id || row.word || row.language);
    row.sources.forEach((source) => {
      assert.ok(source.title && /^https:\/\//.test(source.url), row.id || row.word || row.language);
      assert.ok(source.evidence, row.id || row.word || row.language);
    });
  });
});

test('every daily setting points to a real target in its toy', () => {
  const puzzles = new Map(content.puzzles.map((puzzle) => [puzzle.id, puzzle]));
  const histories = new Set(content.histories.map((history) => history.id));
  const sentences = new Set(content.ambiguities.map((sentence) => sentence.id));
  const words = new Set(['bite', 'meet', 'meat', 'mate', 'out', 'boot', 'boat']);
  content.items.forEach((item) => {
    const setting = item.setting || {};
    if (item.toy === 'morphology-puzzle') {
      const target = puzzles.get(setting.puzzle)?.targets[setting.target];
      assert.ok(target, item.id);
      assert.notStrictEqual(item.prompt, target.prompt, item.id + ': card subline should add a clue, not repeat the target');
      assert.notStrictEqual(item.prompt, item.title, item.id + ': card subline should differ from its title');
    }
    if (item.toy === 'word-history') assert.ok(histories.has(setting.history), item.id);
    if (item.toy === 'two-readings') assert.ok(sentences.has(setting.sentence), item.id);
    if (item.toy === 'vowel-shift') assert.ok(words.has(setting.word), item.id);
    if (item.toy === 'vowel-field') assert.ok(Number.isFinite(setting.f1) && Number.isFinite(setting.f2), item.id);
  });
});

test('each morphology target has exactly one solution among every slot combination', () => {
  assert.ok(content.puzzles.length >= 3);
  assert.deepStrictEqual(new Set(content.puzzles.map((puzzle) => puzzle.language)).size, content.puzzles.length);
  content.puzzles.forEach((puzzle) => {
    assert.ok(puzzle.rows.length >= 7 && puzzle.rows.length <= 10, puzzle.id + ': 7–10 data rows');
    assert.ok(puzzle.targets.length >= 3 && puzzle.targets.length <= 5, puzzle.id + ': 3–5 targets');
    assert.ok(puzzle.slots.length >= 3, puzzle.id + ': use three visible pieces');
    const allChoices = Puzzle.combinations(puzzle.slots);
    assert.ok(allChoices.length > 1, puzzle.id);
    puzzle.slots.forEach((slot) => {
      const forms = slot.options.map((option) => option.form);
      assert.strictEqual(new Set(forms).size, forms.length, puzzle.id + ': duplicate option in ' + slot.label);
    });
    puzzle.targets.forEach((target) => {
      const found = Puzzle.solutions(puzzle, target);
      assert.strictEqual(found.length, 1, puzzle.id + ': ' + target.prompt);
      assert.deepStrictEqual(Puzzle.featuresFor(puzzle, found[0]), target.features);
      assert.ok(target.answer, puzzle.id + ': target must have a checked answer');
      const normalize = (word) => String(word).replace(/[-\s]/g, '').toLocaleLowerCase();
      assert.strictEqual(Puzzle.buildWord(puzzle, found[0], target), target.answer, puzzle.id + ': built answer');
      const attestedPieces = new Set(puzzle.rows.flatMap((row) => row.pieces.map(String)));
      found[0].forEach((piece) => assert.ok(attestedPieces.has(String(piece)), puzzle.id + ': target piece not shown in a data row: ' + piece));
      assert.ok(!String(puzzle.explanation || '').toLocaleLowerCase().includes(String(target.answer).toLocaleLowerCase()), puzzle.id + ': explanation contains target answer');
      assert.ok(!puzzle.rows.some((row) => normalize(row.word) === normalize(target.answer)), puzzle.id + ': target answer already appears in data rows');
      assert.ok(Array.isArray(target.sources) && target.sources.length, puzzle.id + ': target source');
      target.sources.forEach((source) => assert.ok(source.title && /^https:\/\//.test(source.url) && source.evidence, puzzle.id + ': target source page'));
    });
    puzzle.rows.forEach((row) => {
      assert.ok(Array.isArray(row.sources) && row.sources.length, puzzle.id + ': row source');
      row.sources.forEach((source) => assert.ok(source.title && /^https:\/\//.test(source.url) && source.evidence, puzzle.id + ': row source page'));
      assert.deepStrictEqual(Puzzle.featuresFor(puzzle, row.pieces), row.features, puzzle.id + ': row features must follow its pieces');
      if (puzzle.id === 'swahili-love') assert.strictEqual(row.label, 'Built from these prefixes', puzzle.id + ': rows must be labelled as prefix-built');
    });
  });
});

test('the b/p experiment appears once in the daily list', () => {
  assert.strictEqual(content.items.filter((item) => item.toy === 'bp-lab').length, 1);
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
  ['attachment', 'lexical', 'scope', 'garden path', 'structural'].forEach((category) => assert.ok(categories.has(category), category));
  content.ambiguities.forEach((sentence) => assert.ok(Sentence.hasTwoReadings(sentence), sentence.id));
  assert.deepStrictEqual(Sentence.parseBrackets('[I saw [the man]]'), [{ children: ['I', 'saw', { children: ['the', 'man'] }] }]);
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
