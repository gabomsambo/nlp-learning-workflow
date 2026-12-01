(function (root) {
  'use strict';
  var KEY = 'nlp:linguistics:week';
  function readWeek(storage, count) {
    try {
      var value = Number(storage.getItem(KEY));
      if (Number.isInteger(value) && value >= 1 && value <= count) return value;
    } catch (error) {}
    return 1;
  }
  function writeWeek(storage, week, count) {
    var value = Math.max(1, Math.min(count, Number(week) || 1));
    try {
      storage.setItem(KEY, String(value));
      return true;
    } catch (error) {
      return false;
    }
  }
  var api = { KEY: KEY, readWeek: readWeek, writeWeek: writeWeek };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.LinguisticsCurriculumCore = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
