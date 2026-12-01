(function (root) {
  'use strict';
  function combinations(slots) {
    return (slots || []).reduce(function (rows, slot) {
      var values = (slot && slot.options || []).map(form);
      return rows.flatMap(function (row) { return values.map(function (value) { return row.concat([value]); }); });
    }, [[]]);
  }
  function form(option) { return option && typeof option === 'object' ? String(option.form || '') : String(option == null ? '' : option); }
  function optionFor(slot, value) { return (slot && slot.options || []).find(function (option) { return form(option) === form(value); }); }
  function featuresFor(puzzle, choice) {
    var features = {};
    (puzzle.slots || []).forEach(function (slot, index) {
      var option = optionFor(slot, choice[index]);
      Object.keys(option && option.features || {}).forEach(function (key) { features[key] = option.features[key]; });
    });
    return features;
  }
  function sameFeatures(left, right) {
    var a = left || {}, b = right || {}, ak = Object.keys(a).sort(), bk = Object.keys(b).sort();
    return ak.length === bk.length && ak.every(function (key, index) { return key === bk[index] && String(a[key]) === String(b[key]); });
  }
  function buildWord(puzzle, choice, target) {
    var tokens = (puzzle.slots || []).map(function (slot, i) { return form(choice[i]); });
    if (puzzle.id === 'latin-aqua') {
      if (tokens.some(function (token) { return !token; })) return '';
      var features = featuresFor(puzzle, choice);
      var endings = {
        'nom:sg': 'a', 'gen:sg': 'ae', 'dat:sg': 'ae', 'acc:sg': 'am', 'abl:sg': 'a',
        'nom:pl': 'ae', 'gen:pl': 'arum', 'dat:pl': 'is', 'acc:pl': 'as', 'abl:pl': 'is',
        'voc:sg': 'a', 'voc:pl': 'ae'
      };
      var ending = endings[String(features.case) + ':' + String(features.number)];
      return ending ? 'aqu' + ending : '';
    }
    if (puzzle.id === 'turkish-plural' && tokens[0] && tokens[1]) {
      var plural = tokens[1] === '∅' ? '' : tokens[1].slice(1);
      var word = tokens[0] + plural;
      if (tokens[2] === 'its ending') {
        var ending = { e: 'i', i: 'i', ö: 'ü', ü: 'ü', a: 'ı', ı: 'ı', o: 'u', u: 'u' };
        var lastVowel = (plural || tokens[0]).toLocaleLowerCase().match(/[eioöüaıu]/g);
        var vowel = lastVowel && ending[lastVowel[lastVowel.length - 1]];
        var endsInVowel = /[eioöüaıu]$/i.test(plural || tokens[0]);
        word += vowel ? (endsInVowel ? 's' : '') + vowel : '';
      }
      return word;
    }
    if (puzzle.template) return puzzle.template.replace(/\{root\}/g, String(target && target.root || puzzle.root || '')).replace(/\{slot(\d+)\}/g, function (_, index) { var token = tokens[Number(index)] || ''; return token === '∅' ? '' : token; });
    return (puzzle.prefix || '') + tokens.map(function (token) { return token === '∅' ? '' : token; }).join('') + (puzzle.root || '');
  }
  function matches(puzzle, target, choice) {
    if (!puzzle || !target || !target.features) return false;
    return (puzzle.slots || []).length === (choice || []).length && sameFeatures(featuresFor(puzzle, choice), target.features);
  }
  function solutions(puzzle, target) { return combinations(puzzle.slots).filter(function (combo) { return matches(puzzle, target, combo); }); }
  function check(puzzle, target, choice) { return matches(puzzle, target, choice); }
  var api = { combinations: combinations, buildWord: buildWord, featuresFor: featuresFor, sameFeatures: sameFeatures, matches: matches, solutions: solutions, check: check };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.LinguisticsPuzzleCore = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
