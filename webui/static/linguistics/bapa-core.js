(function (root) {
  'use strict';
  function logistic(x, boundary, slope) { return 1 / (1 + Math.exp(-slope * (x - boundary))); }
  function fit(responses) {
    var best = null;
    for (var boundary = -10; boundary <= 80; boundary += 1) {
      for (var slope = 0.03; slope < 1; slope *= 1.15) {
        var ll = 0;
        (responses || []).forEach(function (row, i) {
          var n = Number(row[0]) || 0, yes = Number(row[1]) || 0;
          var p = Math.max(0.02, Math.min(0.98, logistic(i * 10, boundary, slope)));
          ll += yes * Math.log(p) + (n - yes) * Math.log(1 - p);
        });
        if (!best || ll > best.logLikelihood + 1e-9) best = { boundary: boundary, slope: slope, logLikelihood: ll };
      }
    }
    return best;
  }
  function scoreGuess(point, target) {
    var d = Math.hypot(Math.log(point[0] / target[0]) * 1.2, Math.log(point[1] / target[1]));
    return Math.round(100 * Math.exp(-d * 2.2));
  }
  function makeTrials(repeats, levels, random) {
    var list = [];
    for (var r = 0; r < repeats; r += 1) for (var i = 0; i < levels; i += 1) list.push(i);
    for (var j = list.length - 1; j > 0; j -= 1) {
      var k = Math.floor((random || Math.random)() * (j + 1));
      var tmp = list[j]; list[j] = list[k]; list[k] = tmp;
    }
    return list;
  }
  var api = { logistic: logistic, fit: fit, scoreGuess: scoreGuess, makeTrials: makeTrials };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.LinguisticsBapaCore = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
