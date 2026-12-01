(function (root) {
  'use strict';
  function combinations(slots) {
    return (slots || []).reduce(function (rows, slot) {
      var values = (slot && slot.options || []).map(String);
      return rows.flatMap(function (row) { return values.map(function (value) { return row.concat([value]); }); });
    }, [[]]);
  }
  function buildWord(puzzle, choice) {
    var tokens = (puzzle.slots || []).map(function (slot, i) { return String(choice[i] == null ? '' : choice[i]); });
    if (puzzle.template) return puzzle.template.replace(/\{slot(\d+)\}/g, function (_, index) { return tokens[Number(index)] || ''; });
    return (puzzle.prefix || '') + tokens.join('') + (puzzle.root || '');
  }
  function matches(puzzle, target, choice) {
    if (!puzzle || !target || !Array.isArray(target.answer)) return false;
    return target.answer.length === (puzzle.slots || []).length && target.answer.every(function (answer, i) { return String(answer) === String(choice[i]); });
  }
  function solutions(puzzle, target) { return combinations(puzzle.slots).filter(function (combo) { return matches(puzzle, target, combo); }); }
  function check(puzzle, target, choice) { return matches(puzzle, target, choice); }
  var api = { combinations: combinations, buildWord: buildWord, matches: matches, solutions: solutions, check: check };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.LinguisticsPuzzleCore = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
