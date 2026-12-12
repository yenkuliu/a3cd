// The archive supplies the historical reference. The replacement has its own news inputs.
const here = path => new URL(path, import.meta.url);
const axes = ['impulse','stress','evidence'];
const mode = 'replace-day-v1';
const methodSha256 = '24904f88524a569b79d881a683e692ed7518fe934bcbfde969db8af41f38a417';
const local = () => typeof location !== 'undefined' && location.protocol === 'http:' &&
  ['127.0.0.1','localhost'].includes(location.hostname);
const word = '[\\p{L}\\p{N}_]';
const boundary = `(?:(?<!${word})(?=${word})|(?<=${word})(?!${word}))`;
const pattern = (source, flags='u') => new RegExp(
  source.replaceAll('\\b', boundary).replaceAll('\\d','\\p{Nd}'), flags);

function prepare(archive) {
  return {
    clause: pattern(archive.clause), negation: pattern(archive.negation), boost: pattern(archive.boost),
    rules: archive.rules.map(([channel,sign,strength,sources]) =>
      ({channel,sign,strength,expressions:sources.map(s => pattern(s,'gu'))})),
  };
}

function fullLex(channels, extrema) {
  return Object.fromEntries(channels.map((k,i) => ['lex_'+k,extrema[i][1]-extrema[i][0]]));
}

async function articleDigest(title, excerpt) {
  // Matches the archived Python canonical JSON (sorted keys, UTF-8, before masking years).
  const bytes = new TextEncoder().encode(JSON.stringify([{excerpt, title}]));
  const sum = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(sum, value => value.toString(16).padStart(2,'0')).join('');
}

function validReply(result, inputSha256) {
  return typeof inputSha256 === 'string' && result?.mode === mode && result.articleCount === 1 &&
    result.methodSha256 === methodSha256 && result.inputSha256 === inputSha256 &&
    axes.every((axis,i) => (i === 0 ? [-1,-.5,0,.5,1] : [0,.5,1]).includes(result.roles?.[axis]));
}

export function createNews(archive, cases = [], {liveAvailable = false} = {}) {
  const compiled = prepare(archive);
  const templates = cases.map(({id,label,labelEn,date,title,excerpt,demonstration}) =>
    ({id,label,labelEn,date,title,excerpt,demonstration}));
  function lexical(date, title, excerpt) {
    if (typeof date !== 'string' || !date.startsWith('2026-') || !Object.hasOwn(archive.days,date))
      throw new Error('請選擇 2026 年可回放的交易日。');
    const row = archive.days[date];
    const text = (title+'. '+excerpt).toLowerCase().replaceAll('’',"'").replaceAll("n't"," not");
    const extrema = archive.channels.map(() => [0, 0]);
    const hits = [];
    for (const fragment of text.split(compiled.clause)) {
      for (const rule of compiled.rules) {
        const axis = archive.channels.indexOf(rule.channel);
        const side = Number(rule.sign > 0);
        for (const expression of rule.expressions) {
          for (const hit of fragment.matchAll(expression)) {
            if (compiled.negation.test(fragment.slice(0,hit.index))) continue;
            const strength = compiled.boost.test(hit[0]) ? 1 : rule.strength;
            extrema[axis][side] = Math.max(extrema[axis][side],strength);
            if (!hits.some(h => h.channel === rule.channel && h.phrase === hit[0] && h.sign === rule.sign && h.strength === strength))
              hits.push({channel:rule.channel,phrase:hit[0],sign:rule.sign,strength});
          }
        }
      }
    }
    return {hits,lex:fullLex(archive.channels,extrema),baselineLex:fullLex(archive.channels,row[1]),
      baselineRoles:Object.fromEntries(axes.map((k,i) => [k,row[i+2]])), baseCount:row[0],count:1};
  }
  async function score(date, article, {live = true, onSemanticSource, onLexical} = {}) {
    const title = article.title.trim(), excerpt = (article.excerpt ?? '').trim();
    if (!title || [...title].length > 240 || [...excerpt].length > 1200)
      throw new Error('請輸入標題（最多 240 字）與選填的摘要（最多 1,200 字）。');
    const scored = lexical(date,title,excerpt);
    onLexical?.(scored);
    const entry = cases.find(v => v.title === title && v.excerpt === excerpt);
    const liveRequest = live && liveAvailable && local();
    const canVerify = Boolean(globalThis.crypto?.subtle);
    const inputSha256 = canVerify && (entry || liveRequest) ? await articleDigest(title, excerpt) : null;
    let result = entry?.result, source = 'masked', issue = null;
    if (result && validReply(result, inputSha256)) {
      onSemanticSource?.('cached');
      source = 'cached';
    } else if (liveRequest && canVerify) {
      onSemanticSource?.('live');
      try {
        const reply = await fetch('/api/score',{method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify({mode,date,title,excerpt}), signal:AbortSignal.timeout(155000)});
        const candidate = await reply.json();
        if (!reply.ok || !validReply(candidate, inputSha256)) throw new Error(candidate?.error || 'Ollama 暫時無法評分。');
        result = candidate;
        source = 'live';
      } catch (error) { issue = error.message || 'Ollama 暫時無法評分。'; }
    }
    if (source === 'masked') onSemanticSource?.('masked');
    const roles = source === 'masked' ? {impulse:0,stress:0,evidence:0} : result.roles;
    return {...scored,roles,source,issue,overrides:{
      ...scored.lex,event_age:0,event_present:1,event_count:Math.log1p(scored.count),...roles,
    }};
  }
  return {templates,liveAvailable,score,lexical};
}

export async function loadNews() {
  async function data(path) {
    const response = await fetch(here(path));
    if (!response.ok) throw new Error('無法讀取新聞資料。');
    return response.json();
  }
  const capability = local() ? fetch('/api/capabilities',{signal:AbortSignal.timeout(4000)})
    .then(r=>r.ok ? r.json() : null)
    .then(v=>v?.roleScorer === true && v.mode === mode && v.methodSha256 === methodSha256).catch(()=>false) : false;
  const [archive,templates,liveAvailable] = await Promise.all([
    data('./assets/news.json'),data('./assets/scenarios.json'),capability,
  ]);
  return createNews(archive,templates,{liveAvailable});
}
