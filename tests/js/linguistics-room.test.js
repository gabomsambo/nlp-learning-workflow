const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const Daily = require('../../webui/static/linguistics/daily-core.js');
const Sound = require('../../webui/static/linguistics/sound-core.js');
const Bapa = require('../../webui/static/linguistics/bapa-core.js');
const Puzzle = require('../../webui/static/linguistics/puzzle-core.js');
const Sentence = require('../../webui/static/linguistics/sentence-core.js');
const Curriculum = require('../../webui/static/linguistics/curriculum-core.js');
const FieldNotes = require('../../webui/static/linguistics/field-notes-core.js');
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

test('the twelve area cards use the agreed order and have one sourced reading', () => {
  assert.deepStrictEqual(content.areas.map((area) => area.id), [
    'morphology', 'phonetics', 'phonology', 'historical', 'syntax', 'semantics',
    'pragmatics', 'typology', 'sociolinguistics', 'psycholinguistics',
    'writing-systems', 'computational'
  ]);
  content.areas.forEach((area) => {
    assert.ok(area.title && area.question && area.hand, area.id);
    assert.ok(Array.isArray(area.toys) && area.toys.length <= 3, area.id);
    area.toys.forEach((item) => assert.ok(item.label && item.href, area.id));
    assert.ok(area.chapter && area.chapter.title && /^https?:/.test(area.chapter.url), area.id);
    assert.ok(Array.isArray(area.papers) && area.papers.length >= 1 && area.papers.length <= 2, area.id);
    assert.ok(['open', 'link only'].includes(area.license), area.id);
    area.papers.forEach((item) => {
      assert.ok(item.title && /^https?:/.test(item.url) && item.evidence && item.location, area.id);
      assert.ok(['checked', 'not checked'].includes(item.status), area.id + ': evidence status');
      if (item.status === 'not checked') assert.strictEqual(item.evidence, 'not checked', area.id + ': unverified paper has no summary');
      if (item.license === 'open') assert.ok(item.licenseText, area.id + ': open tag must name the observed licence');
      assert.ok(['easy', 'moderate', 'hard'].includes(item.difficulty), area.id);
    });
  });
  const chapterUrls = content.areas.map((area) => area.chapter.url);
  assert.strictEqual(new Set(chapterUrls).size, chapterUrls.length, 'each area has a distinct chapter URL');
});

test('field notes are monthly human-checked cards with provenance', () => {
  const areaIds = new Set(content.areas.map((area) => area.id));
  assert.ok(Array.isArray(content.field_notes) && content.field_notes.length >= 1, 'field_notes is a list of months');
  const seenUrls = new Set();
  content.field_notes.forEach((month) => {
    assert.match(month.month, /^\d{4}-\d{2}$/, 'month is YYYY-MM');
    assert.match(month.checked, /^\d{4}-\d{2}-\d{2}$/, 'month has a checked date');
    assert.ok(!Number.isNaN(Date.parse(`${month.checked}T00:00:00Z`)), 'month checked date is real');
    assert.ok(Array.isArray(month.items) && month.items.length >= 1 && month.items.length <= 5, `${month.month}: at most five cards`);
    month.items.forEach((item) => {
      const label = `${month.month}: ${item.title || item.paper}`;
      ['title', 'area', 'question', 'hand', 'paper', 'authors', 'url', 'doi', 'license', 'checked'].forEach((key) => {
        assert.ok(key in item, `${label}: missing ${key}`);
      });
      ['title', 'question', 'hand', 'paper', 'authors', 'license'].forEach((key) => {
        assert.ok(typeof item[key] === 'string' && item[key].trim(), `${label}: empty ${key}`);
      });
      assert.ok(areaIds.has(item.area), `${label}: unknown area ${item.area}`);
      assert.ok(/^https:\/\//.test(item.url), `${label}: url must be https`);
      if (/aclanthology\.org$/.test(new URL(item.url).hostname)) {
        assert.match(item.url, /^https:\/\/aclanthology\.org\//, `${label}: ACL Anthology url`);
      }
      assert.match(item.checked, /^\d{4}-\d{2}-\d{2}$/, `${label}: checked date`);
      assert.ok(!Number.isNaN(Date.parse(`${item.checked}T00:00:00Z`)), `${label}: checked date is real`);
      if (item.doi) assert.match(item.doi, /^10\./, `${label}: DOI identifier`);
      assert.ok(!seenUrls.has(item.url), `${label}: duplicate url`);
      seenUrls.add(item.url);
    });
  });
});

test('field note helpers shorten authors, name the venue, and keep tried state safe', () => {
  assert.strictEqual(FieldNotes.shortAuthors('Jennifer Hu'), 'Jennifer Hu');
  assert.strictEqual(FieldNotes.shortAuthors('Jennifer Hu, Ethan Gotlieb Wilcox'), 'Jennifer Hu et al.');
  assert.strictEqual(FieldNotes.shortAuthors(''), '');
  assert.strictEqual(FieldNotes.venueFromUrl('https://aclanthology.org/2026.tacl-1.7/'), 'TACL 2026');
  assert.strictEqual(FieldNotes.venueFromUrl('https://aclanthology.org/2026.acl-long.689/'), 'ACL 2026');
  assert.strictEqual(FieldNotes.venueFromUrl('https://aclanthology.org/2025.emnlp-main.1484/'), 'EMNLP 2025');
  assert.strictEqual(FieldNotes.venueFromUrl('https://aclanthology.org/2025.findings-emnlp.909/'), 'Findings of EMNLP 2025');
  assert.strictEqual(FieldNotes.venueFromUrl('https://aclanthology.org/2025.sigmorphon-main.1/'), 'SIGMORPHON 2025');
  assert.strictEqual(FieldNotes.venueFromUrl('https://example.org/paper'), 'example.org');
  assert.strictEqual(FieldNotes.monthLabel('2026-12'), 'December 2026');
  assert.notStrictEqual(FieldNotes.triedKey('2026-12', 0), FieldNotes.triedKey('2026-12', 1));
  assert.notStrictEqual(FieldNotes.triedKey('2026-12', 0), FieldNotes.triedKey('2026-11', 0));
  const values = new Map();
  const storage = { getItem: (key) => values.get(key) || null, setItem: (key, value) => values.set(key, value), removeItem: (key) => values.delete(key) };
  const key = FieldNotes.triedKey('2026-12', 2);
  assert.strictEqual(FieldNotes.readTried(storage, key), false);
  assert.strictEqual(FieldNotes.writeTried(storage, key, true), true);
  assert.strictEqual(FieldNotes.readTried(storage, key), true);
  assert.strictEqual(FieldNotes.writeTried(storage, key, false), true);
  assert.strictEqual(FieldNotes.readTried(storage, key), false);
  assert.strictEqual(FieldNotes.writeTried({ setItem() { throw new Error('blocked'); } }, key, true), false);
  assert.strictEqual(FieldNotes.readTried({ getItem() { throw new Error('blocked'); } }, key), false);
});

test('the twelve-week path follows the area order and can be skipped freely', () => {
  assert.strictEqual(content.path.length, 12);
  assert.deepStrictEqual(content.path.map((week) => week.area), content.areas.map((area) => area.id));
  const areas = new Map(content.areas.map((area) => [area.id, area]));
  content.path.forEach((week, index) => {
    assert.strictEqual(week.week, index + 1);
    assert.ok(week.theme || (week.themeIdea && week.themeIdea.length), 'week ' + week.week + ': theme or sourced theme idea');
    assert.ok(week.activity || week.read || week.hear || week.grammar || week.history, 'week ' + week.week + ': sourced activity');
    const areaToyHrefs = new Set(areas.get(week.area).toys.map((toy) => toy.href));
    [week.activity, week.hear, week.grammar, week.history, week.read].filter(Boolean).forEach((item) => {
      assert.ok(item.label && item.href, 'week ' + week.week);
      if (item.href.startsWith('#toy-')) assert.ok(areaToyHrefs.has(item.href), 'week ' + week.week + ': path activity must use a toy listed in its area');
    });
    (week.themeIdea || []).forEach((idea) => assert.ok(idea.label && /^https:\/\//.test(idea.href), 'week ' + week.week + ': theme idea source'));
  });
});

test('week memory accepts a saved week, rejects bad values, and tolerates blocked storage', () => {
  const values = new Map();
  const storage = { getItem: (key) => values.get(key) || null, setItem: (key, value) => values.set(key, value) };
  assert.strictEqual(Curriculum.readWeek(storage, 12), 1);
  assert.strictEqual(Curriculum.writeWeek(storage, 8, 12), true);
  assert.strictEqual(Curriculum.readWeek(storage, 12), 8);
  values.set(Curriculum.KEY, '99');
  assert.strictEqual(Curriculum.readWeek(storage, 12), 1);
  assert.strictEqual(Curriculum.writeWeek({ setItem() { throw new Error('blocked'); } }, 4, 12), false);
  assert.strictEqual(Curriculum.readWeek({ getItem() { throw new Error('blocked'); } }, 12), 1);
});

test('every theme idea renders as a link', async () => {
  class Element {
    constructor(tagName = 'div') {
      this.tagName = tagName;
      this.children = [];
      this.dataset = {};
      this.attributes = {};
      this.listeners = {};
      this.hidden = false;
    }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children = children; }
    setAttribute(name, value) { this.attributes[name] = String(value); }
    addEventListener(name, callback) { this.listeners[name] = callback; }
    querySelectorAll(selector) {
      return selector === 'button[data-week]'
        ? this.children.filter((child) => child.tagName === 'button' && child.dataset.week)
        : [];
    }
    get textContent() {
      return this.children.map((child) => typeof child === 'string' ? child : child.textContent).join('');
    }
    set textContent(value) { this.children = [String(value)]; }
  }

  const areas = new Element();
  const path = new Element();
  const pathParts = new Map([
    ['[data-path-status]', new Element()],
    ['[data-path-title]', new Element()],
    ['[data-path-theme]', new Element()],
    ['[data-path-activities]', new Element()],
    ['[data-path-weeks]', new Element()]
  ]);
  path.querySelector = (selector) => pathParts.get(selector);
  const previousWindow = global.window;
  const previousDocument = global.document;
  const values = new Map();
  global.window = {
    LinguisticsCurriculumCore: Curriculum,
    localStorage: {
      getItem: (key) => values.get(key) || null,
      setItem: (key, value) => values.set(key, value)
    },
    setTimeout: () => 0
  };
  global.document = {
    createElement: (tagName) => new Element(tagName),
    querySelector: (selector) => selector === '[data-ling-areas]' ? areas : selector === '[data-ling-path]' ? path : null
  };
  try {
    const { mountCurriculum } = await import('../../webui/static/linguistics/curriculum.js');
    mountCurriculum(content);
    const weekNav = pathParts.get('[data-path-weeks]');
    const theme = pathParts.get('[data-path-theme]');
    content.path.filter((week) => week.themeIdea?.length).forEach((week) => {
      weekNav.children.find((button) => button.dataset.week === String(week.week)).listeners.click();
      assert.strictEqual(theme.children[0], 'Theme idea: ');
      assert.deepStrictEqual(
        theme.children.filter((child) => child.tagName === 'a').map((link) => [link.textContent, link.href]),
        week.themeIdea.map((idea) => [idea.label.replace(/^Theme idea: /, ''), idea.href]),
        'week ' + week.week
      );
    });
  } finally {
    if (previousWindow === undefined) delete global.window;
    else global.window = previousWindow;
    if (previousDocument === undefined) delete global.document;
    else global.document = previousDocument;
  }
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
    assert.ok(puzzle.slots.length >= (puzzle.id === 'latin-aqua' ? 2 : 3), puzzle.id + ': show the paradigm pieces');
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

test('Latin two-noun forms are built from the opened paradigms and row-attested endings', () => {
  const puzzle = content.puzzles.find((item) => item.id === 'latin-aqua');
  const aquaUrl = 'https://latindictionary.wikidot.com/noun:aqua';
  const puellaUrl = 'https://latindictionary.wikidot.com/noun:puella';
  assert.ok(puzzle);
  assert.match(puzzle.title, /aqua \(water\).*puella \(girl\)/i);
  assert.match(puzzle.explanation, /aqua \(water\).*puella \(girl\)/i);
  puzzle.targets.forEach((target) => assert.match(target.prompt, /^puella \(girl\): /i));
  assert.deepStrictEqual(new Set(puzzle.sources.map((source) => source.url)), new Set([aquaUrl, puellaUrl]));
  assert.deepStrictEqual(puzzle.slots.map((slot) => slot.options.map((option) => option.form)), [
    ['aqu', 'puell'], ['a', 'ae', 'am', 'arum', 'is', 'as']
  ]);
  const endings = new Set(puzzle.rows.map((row) => row.pieces[1]));
  ['a', 'ae', 'am', 'arum', 'is', 'as'].forEach((ending) => assert.ok(endings.has(ending), ending));
  const puellaRows = puzzle.rows.filter((row) => row.pieces[0] === 'puell');
  assert.ok(puellaRows.length > 0);
  puellaRows.forEach((row) => row.sources.forEach((source) => assert.strictEqual(source.url, puellaUrl)));
  puzzle.targets.forEach((target) => target.sources.forEach((source) => assert.strictEqual(source.url, puellaUrl)));
  assert.doesNotMatch(fs.readFileSync(path.join(__dirname, '../../webui/static/linguistics/puzzle-core.js'), 'utf8'), /latin-aqua|aquarum/);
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
