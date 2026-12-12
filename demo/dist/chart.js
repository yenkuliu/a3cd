const namespace = 'http://www.w3.org/2000/svg';
let chartCount = 0;
const lastRender = new WeakMap();

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function svgElement(tag, attributes, text) {
  const node = document.createElementNS(namespace, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, String(value));
  if (text !== undefined) node.textContent = text;
  return node;
}

function metric(title, value, kind) {
  const group = element('div', 'performance-metric ' + kind);
  group.append(element('dt', '', title), element('dd', '', value));
  return group;
}

function curves(year, compare, zh, formatReturn, publicationDate) {
  const width = 360, height = 110;
  const left = 38, right = width - 4, top = 21, bottom = height - 20;
  const {dates, baseline, scenario} = year;
  const marked = compare ? dates.indexOf(publicationDate) : -1;
  const series = compare ? baseline.concat(scenario) : baseline;
  const low = Math.min(0, ...series), high = Math.max(0, ...series);
  const span = (high - low) || 0.01;
  const lowerLimit = low - span * 0.08, upperLimit = high + span * 0.08;
  const x = i => left + (right - left) * i / Math.max(1, dates.length - 1);
  const y = v => bottom - (bottom - top) * (v - lowerLimit) / (upperLimit - lowerLimit);
  const pathData = values => values.map((v, i) =>
    (i === 0 ? 'M' : 'L') + x(i).toFixed(2) + ',' + y(v).toFixed(2)).join(' ');

  const id = 'portfolio-curve-' + ++chartCount;
  const svg = svgElement('svg', {viewBox: '0 0 ' + width + ' ' + height,
    class: 'performance-curve', role: 'img', 'aria-labelledby': id + '-title ' + id + '-description'});
  svg.append(svgElement('title', {id: id + '-title'}, zh ? '2026 年累積淨報酬走勢' : '2026 cumulative net return'),
    svgElement('desc', {id: id + '-description'}, dates[0] + ' – ' + dates.at(-1) +
      (zh ? '，原始策略 ' : ', original strategy ') + formatReturn(baseline.at(-1)) +
      (compare ? (zh ? '，換稿後 ' : ', with replacement ') + formatReturn(scenario.at(-1)) : '') +
      (marked >= 0 ? (zh ? '，替換新聞日期 ' : ', replacement published ') + publicationDate : '')));

  // Anchor the scale at zero, with a small number of round percentage ticks.
  const roughStep = span / 3;
  const magnitude = 10 ** Math.floor(Math.log10(roughStep));
  const step = [1, 2, 5, 10].map(n => n * magnitude).find(n => n >= roughStep);
  const tickDecimals = Math.max(0, -Math.floor(Math.log10(step * 100)));
  for (let tick = Math.ceil(lowerLimit / step); tick <= Math.floor(upperLimit / step); tick++) {
    const value = tick * step, height = y(value);
    svg.append(svgElement('line', {x1: left, x2: right, y1: height, y2: height,
      class: tick === 0 ? 'performance-zero' : 'performance-grid'}),
      svgElement('text', {x: left - 6, y: height + 3.5, 'text-anchor': 'end'},
        (100 * value).toFixed(tickDecimals) + '%'));
  }

  const shortDate = date => date.slice(5).replace('-', '/');
  if (marked >= 0) {
    const markerX = x(marked);
    const onRight = marked > (dates.length - 1) / 2;
    svg.append(svgElement('line', {x1: markerX, x2: markerX, y1: top - 5, y2: bottom,
      class: 'publication-marker'}),
      svgElement('text', {x: markerX + (onRight ? -3 : 3), y: top - 8,
        'text-anchor': onRight ? 'end' : 'start', class: 'publication-label'},
        (zh ? '換稿 ' : 'Filed ') + shortDate(publicationDate)));
  }
  // Keep the original visible through gaps in the replacement line even when they coincide.
  svg.append(svgElement('path', {d: pathData(baseline), class: 'curve-original', fill: 'none'}));
  if (compare) svg.append(svgElement('path', {d: pathData(scenario), class: 'curve-replacement', fill: 'none'}));
  for (const i of [0, Math.floor((dates.length - 1) / 2), dates.length - 1]) {
    svg.append(svgElement('text', {x: x(i), y: height - 2, 'text-anchor':
      i === 0 ? 'start' : i === dates.length - 1 ? 'end' : 'middle'}, shortDate(dates[i])));
  }
  return svg;
}

/** Both arrays start at zero and express cumulative return after execution costs. */
export function drawPerformance(container, performance, hasScenario, lang, publicationDate = null) {
  const previous = lastRender.get(container);
  if (previous?.performance === performance && previous.hasScenario === hasScenario &&
      previous.lang === lang && previous.publicationDate === publicationDate) return;
  const zh = lang === 'zh', locale = zh ? 'zh-TW' : 'en-US';
  const {year, full} = performance;
  const percents = new Intl.NumberFormat(locale, {style: 'percent', minimumFractionDigits: 2,
    maximumFractionDigits: 2, signDisplay: 'exceptZero'});
  const formatReturn = value => percents.format(value);
  const name = zh ? '2026 累積淨報酬' : '2026 cumulative net return';
  const caption = element('figcaption', 'performance-title');
  const endDate = year.dates.at(-1);
  const cutoff = zh ? '截至 ' + endDate.slice(5).replace('-', '/') :
    'Through ' + new Intl.DateTimeFormat('en-US', {month: 'short', day: 'numeric', timeZone: 'UTC'}).format(new Date(endDate + 'T00:00Z'));
  const end = element('time', '', cutoff);
  end.dateTime = endDate;
  caption.append(element('span', '', name), end);
  const metrics = element('dl', 'performance-metrics');
  metrics.append(metric(zh ? '原始策略' : 'Original', formatReturn(year.baseline.at(-1)), 'original'));
  if (hasScenario) {
    const difference = (year.scenario.at(-1) - year.baseline.at(-1)) * 100;
    const points = new Intl.NumberFormat(locale, {minimumFractionDigits: 2, maximumFractionDigits: 2,
      signDisplay: 'exceptZero'});
    const deltaText = Math.abs(difference) > 1e-10 && Math.abs(difference) < .005
      ? (difference < 0 ? '−' : '+') + '<0.01' : points.format(difference);
    metrics.append(metric(zh ? '換稿後' : 'Replacement', formatReturn(year.scenario.at(-1)), 'replacement'),
      metric(zh ? '差額（百分點）' : 'Change (pp)', deltaText, 'difference'));
  }

  const reference = element('div', 'performance-reference');
  const period = full.dates[0].slice(0, 4) + '–' + full.dates.at(-1).slice(2, 4);
  const label = element('span', '', zh ? period + ' 全期淨報酬' : period + ' net return');
  const returns = element('span', 'reference-returns');
  returns.append(element('span', '', formatReturn(full.baseline.at(-1))));
  if (hasScenario) {
    const arrow = element('span', 'reference-arrow', ' → ');
    returns.append(arrow, element('strong', '', formatReturn(full.scenario.at(-1))));
  }
  reference.append(label, returns);
  reference.title = full.dates[0] + ' – ' + full.dates.at(-1);
  container.setAttribute('aria-label', name);
  container.replaceChildren(caption, metrics, curves(year, hasScenario, zh, formatReturn, publicationDate), reference);
  lastRender.set(container, {performance, hasScenario, lang, publicationDate});
}
