(function (root) {
  'use strict';
  var VOWELS = [
    { ipa: 'i', f1: 240, f2: 2400, rounded: false, hint: 'as in see' },
    { ipa: 'y', f1: 235, f2: 2100, rounded: true, hint: 'French tu' },
    { ipa: 'e', f1: 390, f2: 2300, rounded: false, hint: 'French thé' },
    { ipa: 'ø', f1: 370, f2: 1900, rounded: true, hint: 'French peu' },
    { ipa: 'ɛ', f1: 610, f2: 1900, rounded: false, hint: 'close to bed' },
    { ipa: 'œ', f1: 585, f2: 1710, rounded: true, hint: 'French peur' },
    { ipa: 'a', f1: 850, f2: 1610, rounded: false, hint: 'Spanish casa' },
    { ipa: 'ɶ', f1: 820, f2: 1530, rounded: true, hint: 'a rare rounded vowel' },
    { ipa: 'ɑ', f1: 750, f2: 940, rounded: false, hint: 'close to father' },
    { ipa: 'ɒ', f1: 700, f2: 760, rounded: true, hint: 'British lot' },
    { ipa: 'ʌ', f1: 600, f2: 1170, rounded: false, hint: 'close to cup' },
    { ipa: 'ɔ', f1: 500, f2: 700, rounded: true, hint: 'close to thought' },
    { ipa: 'ɤ', f1: 460, f2: 1310, rounded: false, hint: 'o with unrounded lips' },
    { ipa: 'o', f1: 360, f2: 640, rounded: true, hint: 'Spanish no' },
    { ipa: 'ɯ', f1: 300, f2: 1390, rounded: false, hint: 'u with spread lips' },
    { ipa: 'u', f1: 250, f2: 595, rounded: true, hint: 'close to moon' }
  ];
  var LIMITS = { f1Min: 215, f1Max: 930, f2Min: 540, f2Max: 2650 };
  function clamp(n, low, high) { return Math.max(low, Math.min(high, n)); }
  function fromPoint(x, y, width, height) {
    var f1 = Math.exp(Math.log(LIMITS.f1Min) + clamp((y - 34) / (height - 68), 0, 1) * (Math.log(LIMITS.f1Max) - Math.log(LIMITS.f1Min)));
    var f2 = Math.exp(Math.log(LIMITS.f2Max) - clamp((x - 26) / (width - 52), 0, 1) * (Math.log(LIMITS.f2Max) - Math.log(LIMITS.f2Min)));
    return [f1, f2];
  }
  function toPoint(f1, f2, width, height) {
    return [26 + (Math.log(LIMITS.f2Max) - Math.log(f2)) / (Math.log(LIMITS.f2Max) - Math.log(LIMITS.f2Min)) * (width - 52), 34 + (Math.log(f1) - Math.log(LIMITS.f1Min)) / (Math.log(LIMITS.f1Max) - Math.log(LIMITS.f1Min)) * (height - 68)];
  }
  function distance(a, b) { return Math.hypot(Math.log(a[0] / b[0]) * 1.2, Math.log(a[1] / b[1])); }
  function nearest(f1, f2, vowels) {
    return (vowels || VOWELS).reduce(function (best, vowel) { return distance([f1, f2], [vowel.f1, vowel.f2]) < distance([f1, f2], [best.f1, best.f2]) ? vowel : best; }, (vowels || VOWELS)[0]);
  }
  function interpolate(a, b, t) { return [a[0] * Math.pow(b[0] / a[0], t), a[1] * Math.pow(b[1] / a[1], t)]; }
  var api = { VOWELS: VOWELS, LIMITS: LIMITS, clamp: clamp, fromPoint: fromPoint, toPoint: toPoint, distance: distance, nearest: nearest, interpolate: interpolate };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.LinguisticsSoundCore = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
