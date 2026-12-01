(function (root) {
  'use strict';
  function readings(sentence) {
    return (sentence && Array.isArray(sentence.readings) ? sentence.readings : []).map(function (reading, index) {
      return { id: reading.id || String(index), label: reading.label || 'Reading ' + (index + 1), structure: reading.structure || '', meaning: reading.meaning || '' };
    });
  }
  function parseBrackets(source) {
    var root = { children: [] }, stack = [root];
    String(source || '').match(/\[|\]|[^\s\[\]]+/g)?.forEach(function (token) {
      if (token === '[') {
        var group = { children: [] };
        stack[stack.length - 1].children.push(group);
        stack.push(group);
      } else if (token === ']') {
        if (stack.length > 1) stack.pop();
      } else {
        stack[stack.length - 1].children.push(token);
      }
    });
    return root.children;
  }
  function hasTwoReadings(sentence) { return readings(sentence).length === 2; }
  var api = { readings: readings, hasTwoReadings: hasTwoReadings, parseBrackets: parseBrackets };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.LinguisticsSentenceCore = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
