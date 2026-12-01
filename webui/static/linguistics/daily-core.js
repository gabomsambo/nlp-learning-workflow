(function (root) {
  'use strict';
  function localDateKey(date) {
    var d = date instanceof Date ? date : new Date(date);
    return [d.getFullYear(), String(d.getMonth() + 1).padStart(2, '0'), String(d.getDate()).padStart(2, '0')].join('-');
  }
  function dayNumber(date) {
    var key = typeof date === 'string' ? date : localDateKey(date || new Date());
    var parts = key.split('-').map(Number);
    return Math.floor(Date.UTC(parts[0], parts[1] - 1, parts[2]) / 86400000);
  }
  function pickForDate(items, date, offset) {
    if (!Array.isArray(items) || !items.length) return null;
    var start = ((dayNumber(date) % items.length) + items.length) % items.length;
    var at = ((start + (Number(offset) || 0)) % items.length + items.length) % items.length;
    return items[at];
  }
  var api = { localDateKey: localDateKey, dayNumber: dayNumber, pickForDate: pickForDate };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.LinguisticsDailyCore = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
