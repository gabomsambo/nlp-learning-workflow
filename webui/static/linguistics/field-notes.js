const core = window.LinguisticsFieldNotesCore;

function safeGet(key) {
  try {
    return window.localStorage.getItem(key);
  } catch (error) {
    return null;
  }
}

function safeSet(key, value) {
  try {
    window.localStorage.setItem(key, value);
    return true;
  } catch (error) {
    return false;
  }
}

function safeRemove(key) {
  try {
    window.localStorage.removeItem(key);
    return true;
  } catch (error) {
    return false;
  }
}

function externalLink(href, label, className) {
  const link = document.createElement('a');
  link.href = href;
  link.textContent = label;
  link.target = '_blank';
  link.rel = 'noreferrer';
  if (className) link.className = className;
  return link;
}

function sourceLine(item) {
  const line = document.createElement('p');
  line.className = 'ling-field-source';
  line.append(externalLink(item.url, item.paper, 'ling-field-paper'));

  const authors = core.authorList(item.authors);
  if (authors.length) {
    line.append(' · ');
    if (authors.length === 1) {
      line.append(authors[0]);
    } else {
      const details = document.createElement('details');
      details.className = 'ling-field-authors';
      const summary = document.createElement('summary');
      summary.textContent = core.shortAuthors(item.authors);
      const full = document.createElement('span');
      full.textContent = authors.join(', ');
      details.append(summary, full);
      line.append(details);
    }
  }

  const venue = core.venueFromUrl(item.url);
  if (venue) {
    line.append(' · ', venue);
  }
  if (item.doi) {
    line.append(' · ', externalLink(`https://doi.org/${item.doi}`, 'DOI'));
  }
  if (item.license) {
    line.append(' · ', item.license);
  }
  if (item.checked) {
    line.append(' · checked ', item.checked);
  }
  return line;
}

function card(item, index, month, areaTitles) {
  const article = document.createElement('article');
  article.className = 'ling-field-card';
  article.dataset.fieldCard = String(index);
  article.setAttribute('aria-label', item.title || item.question);

  const top = document.createElement('div');
  top.className = 'ling-field-top';
  const areaLink = document.createElement('a');
  areaLink.className = 'ling-field-area';
  areaLink.href = `#area-${item.area}`;
  areaLink.textContent = areaTitles.get(item.area) || item.area;
  top.append(areaLink);
  if (item.checked) {
    const checked = document.createElement('span');
    checked.className = 'ling-field-checked';
    checked.textContent = `checked ${item.checked}`;
    top.append(checked);
  }

  const question = document.createElement('h3');
  question.className = 'ling-field-question';
  question.textContent = item.question;

  const noted = document.createElement('p');
  noted.className = 'ling-field-title';
  noted.textContent = item.title;

  const hand = document.createElement('p');
  hand.className = 'ling-field-hand';
  const handLabel = document.createElement('span');
  handLabel.className = 'ling-field-label';
  handLabel.textContent = 'Five minutes: ';
  hand.append(handLabel, item.hand);

  const key = core.triedKey(month, index);
  const tried = document.createElement('button');
  tried.type = 'button';
  tried.className = 'ling-field-tried';
  const setTried = (value) => {
    tried.setAttribute('aria-pressed', String(value));
    tried.textContent = value ? 'Tried it ✓' : 'Tried it';
  };
  setTried(safeGet(key) === '1');
  tried.addEventListener('click', () => {
    const next = tried.getAttribute('aria-pressed') !== 'true';
    if (next) safeSet(key, '1');
    else safeRemove(key);
    setTried(next);
  });

  article.append(top, question, noted, hand, sourceLine(item), tried);
  return article;
}

function pastMonths(months, areaTitles) {
  const host = document.createElement('details');
  host.className = 'ling-field-past';
  const summary = document.createElement('summary');
  summary.textContent = 'Past months';
  host.append(summary);
  months.forEach((month) => {
    const section = document.createElement('section');
    section.className = 'ling-field-past-month';
    const heading = document.createElement('h3');
    heading.textContent = core.monthLabel(month.month);
    section.append(heading);
    const list = document.createElement('ul');
    (month.items || []).forEach((item) => {
      const li = document.createElement('li');
      li.append(externalLink(item.url, item.paper, 'ling-field-paper'));
      const meta = document.createElement('span');
      meta.className = 'ling-field-past-meta';
      const area = areaTitles.get(item.area) || item.area;
      meta.textContent = ` · ${area} · ${item.checked || month.checked || ''}`;
      li.append(meta);
      list.append(li);
    });
    section.append(list);
    host.append(section);
  });
  return host;
}

function mountFieldNotes(data) {
  const host = document.querySelector('[data-field-notes]');
  if (!host) return;
  const pastHost = document.querySelector('[data-field-notes-past]');
  const monthEl = document.querySelector('[data-field-month]');
  const areaTitles = new Map((data.areas || []).map((area) => [area.id, area.title]));
  const months = (data.field_notes || []).slice()
    .sort((a, b) => String(b.month).localeCompare(String(a.month)));
  host.replaceChildren();
  if (pastHost) pastHost.replaceChildren();
  if (!months.length) {
    const empty = document.createElement('p');
    empty.className = 'ling-note';
    empty.textContent = 'No field notes yet.';
    host.append(empty);
    return;
  }
  const newest = months[0];
  if (monthEl) monthEl.textContent = core.monthLabel(newest.month);
  (newest.items || []).forEach((item, index) => {
    host.append(card(item, index, newest.month, areaTitles));
  });
  if (pastHost && months.length > 1) {
    pastHost.append(pastMonths(months.slice(1), areaTitles));
  }
}

export { mountFieldNotes };
