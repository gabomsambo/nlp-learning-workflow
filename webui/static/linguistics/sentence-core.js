(function (root) {
  'use strict';
  function readings(sentence) {
    return (sentence && Array.isArray(sentence.readings) ? sentence.readings : []).map(function (reading, index) {
      return { id: reading.id || String(index), label: reading.label || 'Reading ' + (index + 1), structure: reading.structure || '', meaning: reading.meaning || '' };
    });
  }
  function hasTwoReadings(sentence) { return readings(sentence).length === 2; }
  var api = { readings: readings, hasTwoReadings: hasTwoReadings };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.LinguisticsSentenceCore = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
