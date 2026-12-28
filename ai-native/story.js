// Numbered photo keys and view selectors add detail without hiding content when scripts are off.
function labelParts() {
  const spots = document.querySelector('.spots');
  const keys = spots.querySelectorAll('button');
  const parts = document.querySelectorAll('[data-part]');
  function select(name) {
    for (const key of keys) key.setAttribute('aria-pressed', String(key.dataset.spot === name));
    for (const part of parts) part.hidden = part.dataset.part !== name;
  }
  for (const key of keys) key.addEventListener('click', () => select(key.dataset.spot));
  select(keys[0].dataset.spot);
  spots.hidden = false;
}

function enableViews(group) {
  const list = group.querySelector('.choices');
  const keys = [...list.querySelectorAll('button')];
  const views = [...group.querySelectorAll('[data-view]')];
  if (keys.length !== views.length || !keys.length) return;
  function select(active, focus) {
    keys.forEach((key, i) => {
      key.tabIndex = active === i ? 0 : -1;
      key.setAttribute('aria-selected', String(active === i));
      views[i].hidden = active !== i;
    });
    if (focus) keys[active].focus();
  }
  list.setAttribute('role', 'tablist');
  keys.forEach((key, i) => {
    key.setAttribute('role', 'tab');
    key.setAttribute('aria-controls', views[i].id);
    views[i].setAttribute('role', 'tabpanel');
    views[i].setAttribute('aria-labelledby', key.id);
    views[i].tabIndex = 0;
    key.addEventListener('click', () => select(i, false));
    key.addEventListener('keydown', event => {
      const neighbor = { ArrowLeft: (i + keys.length - 1) % keys.length, ArrowRight: (i + 1) % keys.length,
        Home: 0, End: keys.length - 1 }[event.key];
      if (neighbor === undefined) return;
      event.preventDefault();
      select(neighbor, true);
    });
  });
  function followHash() {
    const index = views.findIndex(view => '#' + view.id === location.hash);
    if (index < 0) return;
    select(index, false);
    group.scrollIntoView({ block: 'start' });
  }
  list.hidden = false;
  select(0, false);
  followHash();
  window.addEventListener('hashchange', followHash);
}

labelParts();
document.querySelectorAll('[data-views]').forEach(enableViews);

function enableStages({ stage_profile: trace, compiler }) {
  if (!trace || trace.rows.length !== compiler.generation_stages) return;
  const root = document.querySelector('#stage-explorer');
  const select = root.querySelector('select');
  const bars = root.querySelector('.plot');
  const label = root.querySelector('#stage-max');
  const values = root.querySelectorAll('.stage-values dd');
  const description = root.querySelector('#launch-description');
  const buttons = root.querySelectorAll('.metric button');
  const [back, next] = root.querySelectorAll('.stepper button');
  const jumps = root.querySelectorAll('[data-launch]');
  const rows = trace.rows;
  const counts = ['architectural cycles', 'vectors read', 'vectors written'];
  const format = number => number.toLocaleString('en-US');
  const roles = {
    vector: 'Vector, lookup or reduction work on the way to the next matrix or state update.',
    matvec: 'Read matrix tiles and accumulate a projection in the transformer block.',
    dotrows: 'Multiply the query by cached key rows to obtain attention scores.',
    dotcols: 'Use the attention weights to combine cached values stored by column.',
    update: 'Write the current position into the persistent key or value cache.',
    rank: 'Carry score and index information between chunks of vocabulary rows.',
    contract: 'Project the final hidden vector onto a chunk of vocabulary rows.',
    index: 'Resolve the first maximum and send the selected ID to the sequencer.',
  };

  rows.forEach(([role], i) => {
    select.add(new Option(role + i, String(i)));
    const bar = document.createElement('span');
    bar.append(document.createElement('i'));
    if (role === 'contract' || role === 'rank') bar.className = 'projection-bar';
    bars.append(bar);
  });
  function plot(column) {
    const maximum = Math.max(...rows.map(row => row[column]));
    rows.forEach((row, i) => {
      const bar = bars.children[i];
      bar.firstChild.style.height = 100 * row[column] / maximum + '%';
      bar.firstChild.classList.toggle('positive', row[column] > 0);
      bar.title = row[0] + i + ' · ' + format(row[column]) + ' ' + counts[column - 1];
    });
    buttons.forEach((button, i) => button.setAttribute('aria-pressed', String(i + 1 === column)));
    label.textContent = 'Peak · ' + format(maximum) + ' ' + counts[column - 1];
    bars.setAttribute('aria-label', rows.length + ' launches in execution order. ' + label.textContent);
  }
  function inspect(index) {
    const row = rows[index];
    if (!row) return;
    if (select.selectedIndex !== index) select.selectedIndex = index;
    back.disabled = index === 0;
    next.disabled = index === rows.length - 1;
    bars.querySelector('.chosen')?.classList.remove('chosen');
    bars.children[index].classList.add('chosen');
    values.forEach((value, i) => { value.textContent = format(row[i + 1]); });
    jumps.forEach(button => button.setAttribute('aria-pressed', String(Number(button.dataset.launch) === index)));
    const placement = index < compiler.prefix_stages ? 'Prefill and decode' : 'Decode only';
    description.textContent = placement + ' · ' + roles[row[0]];
  }
  buttons.forEach((button, i) => button.addEventListener('click', () => plot(i + 1)));
  jumps.forEach(button => button.addEventListener('click', () => inspect(Number(button.dataset.launch))));
  back.addEventListener('click', () => inspect(select.selectedIndex - 1));
  next.addEventListener('click', () => inspect(select.selectedIndex + 1));
  select.addEventListener('change', () => inspect(select.selectedIndex));
  bars.addEventListener('click', event => {
    const bar = event.target.closest('span');
    if (bar) inspect(Array.prototype.indexOf.call(bars.children, bar));
  });
  plot(1);
  inspect(131);
  root.hidden = false;
}

// The page includes the complete answer for readers without JavaScript.
// Play only on request. The display interval is independent of the FPGA clock.
function enableReplay({ prompt, output_ids: ids, pieces }) {
  const panel = document.querySelector('#replay');
  const controls = panel.querySelector('.transport');
  const button = controls.querySelector('button');
  const slider = controls.querySelector('input');
  const counter = controls.querySelector('output');
  const sequence = panel.querySelector('#ids');
  const continuation = panel.querySelector('#continuation');
  const path = button.querySelector('path');
  const play = path.getAttribute('d');
  let timer;

  function stop() {
    clearInterval(timer);
    timer = undefined;
    panel.classList.remove('playing');
    path.setAttribute('d', play);
    button.querySelector('span').textContent = slider.valueAsNumber === ids.length ? 'Replay' : 'Play';
  }

  function show(count) {
    slider.value = count;
    continuation.textContent = pieces.slice(0, count).join('');
    sequence.textContent = count ? ids.slice(0, count).join(' ') : '—';
    counter.value = `${count} / ${ids.length}`;
    const description = count ? `Token ${count} of ${ids.length}, ID ${ids[count - 1]}, ${pieces[count - 1]}` : 'Prompt only';
    slider.setAttribute('aria-valuetext', description);
    if (count === ids.length) stop();
  }

  button.addEventListener('click', () => {
    if (timer !== undefined) return stop();
    if (slider.valueAsNumber === ids.length) show(0);
    panel.classList.add('playing');
    path.setAttribute('d', 'M3 1h4v14H3ZM10 1h4v14h-4Z');
    button.querySelector('span').textContent = 'Pause';
    timer = setInterval(() => show(slider.valueAsNumber + 1), 550);
  });
  slider.addEventListener('input', () => {
    stop();
    show(slider.valueAsNumber);
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) stop();
  });

  panel.querySelector('#prompt').textContent = prompt;
  slider.max = ids.length;
  show(ids.length);
  controls.hidden = false;
  // Keep the slider in place when the text wraps across several lines.
  for (const line of panel.querySelectorAll('.output, .token-ids')) {
    line.dataset.full = line.textContent;
  }
}

async function start() {
  const response = await fetch('run.json');
  if (!response.ok) return;
  const record = await response.json();
  enableReplay(record.example);
  enableStages(record);
}

start().catch(() => {
  // A reader opening a local copy can still read the recorded output.
});

// The links still open the original vector drawings without this viewer.
function setupFigureViewer() {
  const dialog = document.querySelector('#figure-viewer');
  if (!dialog || !dialog.showModal) return;
  const image = dialog.querySelector('img');
  const pane = dialog.querySelector('.pan');
  const download = dialog.querySelector('a');
  const size = dialog.querySelector('[data-size]');
  const close = dialog.querySelector('[data-close]');
  function fit(constrain) {
    dialog.classList.toggle('fitted', constrain);
    size.textContent = constrain ? 'Zoom in' : 'Fit diagram';
    pane.scrollTo(0, 0);
  }
  size.addEventListener('click', () => fit(!dialog.classList.contains('fitted')));
  close.addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
  for (const link of document.querySelectorAll('a[href*="images/tang138k-"][href$=".svg"]')) {
    link.setAttribute('aria-haspopup', 'dialog');
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) return;
      event.preventDefault();
      image.src = link.href;
      image.alt = link.closest('[data-view], figure')?.querySelector('img')?.alt || link.textContent;
      download.href = link.href;
      download.download = link.pathname.split('/').pop();
      fit(true);
      dialog.showModal();
      close.focus();
    });
  }
}
setupFigureViewer();

// Keep the standalone vector artwork as the source of the placement view.
// Its SVG :target rules isolate one hierarchy while preserving the row labels.
function showPlacement() {
  const group = document.querySelector('#map-placement');
  if (!group) return;
  const select = group.querySelector('select');
  const image = group.querySelector('img');
  const base = image.src;
  const readout = group.querySelector('#owner-info');
  function update() {
    const option = select.selectedOptions[0];
    const fragment = option.value ? '#' + option.value : '';
    image.src = base + fragment;
    for (const link of group.querySelectorAll('a[aria-haspopup="dialog"]')) link.hash = fragment;
    readout.textContent = option.dataset.info || 'Choose an owner to locate its blocks across the eleven rows.';
    image.alt = 'Gowin physical placement · ' + option.textContent + '. ' + readout.textContent;
  }
  select.addEventListener('change', update);
  group.querySelector('.owner').hidden = false;
  update();
  inspectSites(group, select, image, base).catch(() => {
    // The standalone graphic, CSV and owner filters still work without this enhancement.
  });
}
showPlacement();

// The drawing holds one rectangle and one accessible title per hard block.
// Read its native coordinates without importing the SVG as page markup.
async function inspectSites(group, owner, image, base) {
  const response = await fetch(base);
  if (!response.ok) return;
  const doc = new DOMParser().parseFromString(await response.text(), 'image/svg+xml');
  const box = doc.documentElement.viewBox.baseVal;
  const sites = new Map();
  for (const element of doc.querySelectorAll('g[data-site]')) {
    const rect = element.querySelector('rect');
    const percent = (key, size) => Number(rect.getAttribute(key)) * 100 / size;
    const label = element.querySelector('title').textContent.split(' • ');
    const instance = label.pop();
    sites.set(element.dataset.site, {
      owner: element.getAttribute('class'), label: label.join(' · '), instance,
      x: percent('x', box.width), y: percent('y', box.height),
      width: percent('width', box.width), height: percent('height', box.height),
    });
  }
  if (!sites.size) return;
  const details = group.querySelector('.lookup');
  const select = details.querySelector('select');
  const output = details.querySelector('output');
  const pin = document.createElement('span');
  pin.className = 'site-pin';
  pin.setAttribute('aria-hidden', 'true');
  image.after(pin);

  function show() {
    pin.hidden = !details.open;
    if (pin.hidden) return;
    const site = sites.get(select.value);
    const code = document.createElement('code');
    code.textContent = site.instance;
    output.replaceChildren(site.label, code);
    pin.style.left = (site.x + site.width / 2) + '%';
    pin.style.top = (site.y + site.height / 2) + '%';
  }
  function list() {
    select.replaceChildren();
    for (const [key, site] of sites) {
      if (!owner.value || site.owner === owner.value) select.add(new Option(key, key));
    }
    show();
  }
  function locate(key) {
    const site = sites.get(key);
    if (owner.value && owner.value !== site.owner) {
      owner.value = site.owner;
      owner.dispatchEvent(new Event('change'));
    }
    select.value = key;
    show();
  }
  image.addEventListener('click', event => {
    if (!details.open || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    const bounds = image.getBoundingClientRect();
    const x = (event.clientX - bounds.left) * 100 / bounds.width;
    const y = (event.clientY - bounds.top) * 100 / bounds.height;
    for (const [key, site] of sites) {
      if (x < site.x || x > site.x + site.width || y < site.y || y > site.y + site.height) continue;
      event.preventDefault();
      event.stopPropagation();
      locate(key);
      return;
    }
  });
  for (const button of details.querySelectorAll('[data-locate]')) {
    button.addEventListener('click', () => locate(button.dataset.locate));
  }
  details.addEventListener('toggle', show);
  select.addEventListener('change', show);
  owner.addEventListener('change', list);
  details.hidden = false;
  list();
}
