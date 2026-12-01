const core = window.LinguisticsCurriculumCore;

function linkFor(item, label) {
  const link = document.createElement('a');
  const href = item.href || item.url;
  link.href = href;
  link.textContent = label || item.label || item.title;
  if (/^https?:/.test(href)) {
    link.target = '_blank';
    link.rel = 'noreferrer';
  }
  return link;
}

function preparePuzzleLink(link, item) {
  if (!item.puzzle) return;
  link.addEventListener('click', () => {
    window.setTimeout(() => {
      const select = document.querySelector('[data-puzzle]');
      if (select && Array.from(select.options).some((option) => option.value === item.puzzle)) {
        select.value = item.puzzle;
        select.dispatchEvent(new Event('change'));
      }
    }, 0);
  });
}

function renderAreas(host, areas) {
  host.replaceChildren();
  areas.forEach((area, index) => {
    const article = document.createElement('article');
    article.className = 'ling-area card';
    article.id = `area-${area.id}`;
    const top = document.createElement('div');
    top.className = 'ling-area-top';
    const number = document.createElement('span');
    number.className = 'ling-area-number';
    number.textContent = String(index + 1).padStart(2, '0');
    const license = document.createElement('span');
    license.className = 'ling-license';
    license.textContent = area.license;
    top.append(number, license);
    const heading = document.createElement('h3');
    heading.textContent = area.title;
    const question = document.createElement('p');
    question.className = 'ling-area-question';
    question.textContent = area.question;
    const hand = document.createElement('p');
    hand.className = 'ling-area-hand';
    hand.textContent = area.hand;
    article.append(top, heading, question, hand);

    const toyList = document.createElement('ul');
    toyList.className = 'ling-area-links';
    toyList.setAttribute('aria-label', `${area.title} activities`);
    area.toys.slice(0, 3).forEach((item) => {
      const li = document.createElement('li');
      const link = linkFor(item);
      preparePuzzleLink(link, item);
      li.append(link);
      toyList.append(li);
    });
    article.append(toyList);

    const chapter = document.createElement('p');
    chapter.className = 'ling-area-resource';
    chapter.append(`${area.chapter.kind || 'Free chapter'}: `, linkFor(area.chapter));
    article.append(chapter);

    const paperList = document.createElement('ul');
    paperList.className = 'ling-area-papers';
    paperList.setAttribute('aria-label', `${area.title} papers`);
    area.papers.slice(0, 2).forEach((paper) => {
      const li = document.createElement('li');
      li.append(linkFor(paper));
      const difficulty = document.createElement('span');
      difficulty.className = `ling-difficulty is-${paper.difficulty}`;
      difficulty.textContent = paper.difficulty;
      li.append(' ', difficulty);
      const license = document.createElement('span');
      license.className = 'ling-paper-license';
      license.textContent = `${paper.status === 'not checked' ? 'not checked · ' : ''}${paper.license}${paper.licenseText ? ` · ${paper.licenseText}` : ''}`;
      li.append(' ', license);
      paperList.append(li);
    });
    article.append(paperList);
    host.append(article);
  });
}

function renderPath(host, weeks) {
  const status = host.querySelector('[data-path-status]');
  const title = host.querySelector('[data-path-title]');
  const theme = host.querySelector('[data-path-theme]');
  const activities = host.querySelector('[data-path-activities]');
  const weekNav = host.querySelector('[data-path-weeks]');
  let storage = null;
  try { storage = window.localStorage; } catch (error) {}
  const storedWeek = core.readWeek(storage, weeks.length);
  let selected = storedWeek;

  function setWeek(week) {
    selected = Math.max(1, Math.min(weeks.length, week));
    const item = weeks[selected - 1];
    core.writeWeek(storage, selected, weeks.length);
    title.textContent = `Week ${selected} · ${item.areaTitle}`;
    theme.replaceChildren();
    theme.hidden = !item.theme && !(item.themeIdea || []).length;
    if (item.theme) theme.textContent = `Theme language: ${item.theme}`;
    else if (item.themeIdea && item.themeIdea.length) {
      theme.append('Theme idea: ');
      item.themeIdea.forEach((idea, index) => {
        if (index) theme.append(' · ');
        theme.append(linkFor(idea, idea.label.replace(/^Theme idea: /, '')));
      });
    }
    status.textContent = `Where to start today: week ${selected} of ${weeks.length}. Skip to any week.`;
    activities.replaceChildren();
    [['Hear it', item.hear], ['Crack its grammar', item.grammar], ["Meet a word’s history", item.history], ['Try it', item.activity], ['Read a page', item.read]].forEach(([label, activity]) => {
      if (!activity) return;
      const li = document.createElement('li');
      const strong = document.createElement('strong');
      strong.textContent = `${label}: `;
      li.append(strong);
      const anchor = linkFor(activity);
      preparePuzzleLink(anchor, activity);
      if (activity.href === '#toy-history' && activity.item) {
        anchor.addEventListener('click', () => {
          window.setTimeout(() => {
            const select = document.querySelector('[data-history]');
            if (select && Array.from(select.options).some((option) => option.value === activity.item)) {
              select.value = activity.item;
              select.dispatchEvent(new Event('change'));
            }
          }, 0);
        });
      }
      li.append(anchor);
      if (activity.detail || activity.hint) {
        const note = document.createElement('span');
        note.className = 'ling-path-note';
        note.textContent = ` — ${activity.detail || activity.hint}`;
        li.append(note);
      }
      activities.append(li);
    });
    weekNav.querySelectorAll('button[data-week]').forEach((button) => {
      const active = Number(button.dataset.week) === selected;
      button.setAttribute('aria-pressed', String(active));
    });
  }

  weekNav.replaceChildren();
  weeks.forEach((week) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'ling-week-button';
    button.dataset.week = String(week.week);
    button.setAttribute('aria-label', `Skip to week ${week.week}: ${week.areaTitle}`);
    button.textContent = String(week.week).padStart(2, '0');
    button.addEventListener('click', () => setWeek(week.week));
    weekNav.append(button);
  });
  setWeek(selected);
}

function mountCurriculum(data) {
  const areas = document.querySelector('[data-ling-areas]');
  const path = document.querySelector('[data-ling-path]');
  if (!areas || !path) return;
  renderAreas(areas, data.areas);
  const titles = new Map(data.areas.map((area) => [area.id, area.title]));
  renderPath(path, data.path.map((week) => ({ ...week, areaTitle: titles.get(week.area) || week.area })));
}

export { mountCurriculum };
