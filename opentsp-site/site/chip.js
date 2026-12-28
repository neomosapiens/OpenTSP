// The chip at the top of the page: a recorded run of the simulator (run.json, made by record.mjs), played slowly.
// A value is [cycle, stream, position, moves]: from that cycle on it moves one stream register a cycle, streams 0 to 31 to the
// east and 32 to 63 to the west, and it is gone after that many moves. Positions count from the west edge.

const SPEED = 18; // cycles a second
const FIRST = 1078; // a busy place in the run
const HEAD = 26; // the names of the units
const RAIL = 22; // the line between the two directions, where the units act

const root = document.querySelector('.chip');
const find = selector => root.querySelector(selector);

function start(run) {
  const canvas = find('canvas');
  const c = canvas.getContext('2d');
  const stages = find('.stages');
  const end = i => run.stages[i + 1]?.[0] ?? run.last + 1;
  const acting = Map.groupBy ? Map.groupBy(run.acts, a => a[0]) : run.acts.reduce((m, a) => m.set(a[0], [...(m.get(a[0]) ?? []), a]), new Map());
  let time = FIRST;
  let playing = !matchMedia('(prefers-reduced-motion: reduce)').matches;
  let seen = true;
  let frame = 0;
  let before = 0;
  let width = 0;
  let height = 0;

  const fills = run.stages.map(([from, name], i) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.title = name;
    button.ariaLabel = `Go to ${name}`;
    button.style.flexGrow = end(i) - from;
    button.innerHTML = '<span><i></i></span>';
    button.onclick = () => {
      time = from;
      draw();
    };
    stages.append(button);
    return button.querySelector('i');
  });

  function size() {
    const box = canvas.getBoundingClientRect();
    const dots = Math.min(devicePixelRatio || 1, 3);
    [width, height] = [box.width, box.height];
    canvas.width = Math.round(width * dots);
    canvas.height = Math.round(height * dots);
    c.setTransform(dots, 0, 0, dots, 0, 0);
  }

  function draw() {
    const cycle = Math.floor(time);
    const step = width / run.registers;
    const row = (height - HEAD - RAIL) / 64;
    c.clearRect(0, 0, width, height);
    c.font = "500 13px 'Host Grotesk', sans-serif";
    c.textAlign = 'center';
    for (const [name, from, to] of run.units) {
      const x = (from + 0.5) * step;
      const w = (to - from) * step - 3;
      c.fillStyle = '#141d33';
      c.beginPath();
      c.roundRect(x, HEAD, w, height - HEAD, 5);
      c.fill();
      c.fillStyle = '#a9b6cf';
      c.fillText(c.measureText(name).width < w + 2 ? name : name[0], x + w / 2, 14);
    }
    const busy = new Set(acting.get(cycle)?.map(a => a[1]));
    for (let i = 0; i < run.registers; i++) {
      c.fillStyle = busy.has(i) ? '#fff' : '#2b3854';
      c.beginPath();
      c.arc((i + 0.5) * step - 1.5, HEAD + 32 * row + RAIL / 2, busy.has(i) ? 3 : 1.5, 0, 7);
      c.fill();
    }
    for (const [from, stream, position, moves] of run.values) {
      if (from > cycle) break;
      const age = cycle - from;
      if (age > moves) continue;
      const west = stream > 31;
      c.fillStyle = west ? '#dfe7fb' : '#5f8bff';
      c.fillRect((west ? position - age : position + age) * step, HEAD + stream * row + (west ? RAIL : 0) + row * 0.14, step - 3, row * 0.72);
    }
    const stage = run.stages.findLastIndex(s => s[0] <= cycle);
    find('.stage').textContent = run.stages[stage][1];
    find('.cycle').textContent = `cycle ${cycle.toLocaleString('en-US')}`;
    fills.forEach((fill, i) => {
      const from = run.stages[i][0];
      fill.style.width = `${Math.max(0, Math.min(1, (cycle + 1 - from) / (end(i) - from))) * 100}%`;
    });
    find('.play path').setAttribute('d', playing ? 'M4 2.5v11M12 2.5v11' : 'M4 2.5 13 8 4 13.5z');
    find('.play').ariaLabel = playing ? 'Pause' : 'Play';
  }

  function tick(now) {
    if (!playing || !seen) return (frame = 0);
    const cycle = Math.floor(time);
    time += (Math.min(now - before, 100) / 1000) * SPEED;
    before = now;
    if (time >= run.last + 1) time = 0;
    if (Math.floor(time) !== cycle) draw();
    frame = requestAnimationFrame(tick);
  }

  function go() {
    if (!playing || !seen || frame) return;
    before = performance.now();
    frame = requestAnimationFrame(tick);
  }

  find('.play').onclick = () => {
    playing = !playing;
    draw();
    go();
  };
  new ResizeObserver(() => {
    size();
    draw();
  }).observe(canvas);
  new IntersectionObserver(([entry]) => {
    seen = entry.isIntersecting;
    go();
  }).observe(canvas);
  document.fonts.ready.then(draw);
  size();
  draw();
  find('.controls').hidden = false;
  go();
}

fetch(new URL('run.json', import.meta.url))
  .then(answer => (answer.ok ? answer.json() : Promise.reject(new Error(`run.json: ${answer.status}`))))
  .then(start)
  .catch(error => {
    find('.stage').textContent = 'The recorded run could not be loaded';
    console.error(error);
  });
