(function (root) {
  'use strict';
  var TRIED_PREFIX = 'nlp:linguistics:field-notes:tried:';
  var MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
  var VENUES = {
    acl: 'ACL', naacl: 'NAACL', eacl: 'EACL', emnlp: 'EMNLP', tacl: 'TACL',
    conll: 'CoNLL', sigmorphon: 'SIGMORPHON', sigtyp: 'SIGTYP', lrec: 'LREC',
    mrl: 'MRL', loreslm: 'LoResLM', coling: 'COLING'
  };

  function triedKey(month, index) {
    return TRIED_PREFIX + String(month) + ':' + String(index);
  }

  function readTried(storage, key) {
    try {
      return storage.getItem(key) === '1';
    } catch (error) {
      return false;
    }
  }

  function writeTried(storage, key, value) {
    try {
      if (value) storage.setItem(key, '1');
      else storage.removeItem(key);
      return true;
    } catch (error) {
      return false;
    }
  }

  function monthLabel(month) {
    var match = /^(\d{4})-(\d{2})$/.exec(String(month));
    if (!match) return String(month);
    var index = Number(match[2]) - 1;
    return (MONTHS[index] || match[2]) + ' ' + match[1];
  }

  function authorList(authors) {
    return String(authors || '').split(',').map(function (name) {
      return name.trim();
    }).filter(Boolean);
  }

  function shortAuthors(authors) {
    var list = authorList(authors);
    if (!list.length) return '';
    if (list.length === 1) return list[0];
    return list[0] + ' et al.';
  }

  function venueFromUrl(url) {
    var parsed;
    try {
      parsed = new URL(String(url));
    } catch (error) {
      return '';
    }
    var host = parsed.hostname.replace(/^www\./, '');
    if (host !== 'aclanthology.org') return host;
    var segment = parsed.pathname.replace(/^\/+|\/+$/g, '').split('/')[0];
    var match = /^(\d{4})\.([a-z]+)(?:-([a-z0-9]+))?\./.exec(segment);
    if (!match) return 'ACL Anthology';
    var year = match[1];
    var venue = match[2];
    if (venue === 'findings' && match[3] && VENUES[match[3]]) {
      return 'Findings of ' + VENUES[match[3]] + ' ' + year;
    }
    return (VENUES[venue] || venue.toUpperCase()) + ' ' + year;
  }

  var api = {
    TRIED_PREFIX: TRIED_PREFIX,
    triedKey: triedKey,
    readTried: readTried,
    writeTried: writeTried,
    monthLabel: monthLabel,
    authorList: authorList,
    shortAuthors: shortAuthors,
    venueFromUrl: venueFromUrl
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.LinguisticsFieldNotesCore = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
