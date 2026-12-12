// Baseline integrity and single-article replacement through the public browser APIs.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile} from 'node:fs/promises';
import {createNews} from '../dist/news.js';
import {createModel} from '../dist/model.js';

const asset = async path => JSON.parse(await readFile(new URL('../dist/'+path, import.meta.url), 'utf8'));
const archive = await asset('assets/news.json');
const cases = process.argv[2] ? JSON.parse(await readFile(process.argv[2], 'utf8')) : await asset('assets/scenarios.json');
const methodSha = '24904f88524a569b79d881a683e692ed7518fe934bcbfde969db8af41f38a417';
const configPath = new URL('../scorer/method.json', import.meta.url);
const config = JSON.parse(await readFile(configPath, 'utf8'));
const news = createNews(archive, cases);
const model = createModel(await asset('model-data.json'));
const zeroLex = {lex_growth:0, lex_inflation:0, lex_policy:0, lex_uncertainty:0};
const zeroRoles = {impulse:0, stress:0, evidence:0};

assert.deepEqual(Object.keys(archive.days).sort(), model.dates);
assert.equal(model.dates.length, 226);
assert.equal(model.dates[0], '2026-01-02');
assert.equal(model.dates.at(-1), '2026-11-24');
assert.ok(model.dates.every(date => date.startsWith('2026-')));
assert.ok(cases.every(entry => model.dates.includes(entry.date)));
// A recorded single-story score can be reused across available dates only.
for (const date of ['2024-05-06', '2025-12-31', '2026-01-01', '2026-01-03', '2026-11-25', '2027-01-04']) {
  await assert.rejects(news.score(date, cases[0]));
}

for (const date of model.dates) {
  const day = model.day(date);
  const quiet = await news.score(date, {title:'Daily briefing', excerpt:''});
  assert.deepEqual(quiet.baselineLex, day.lex);
  assert.deepEqual(quiet.baselineRoles, day.roles);
  assert.equal(quiet.baseCount, day.newsCount);
  assert.equal(quiet.count, 1);
  assert.equal(quiet.source, 'masked');
  assert.deepEqual(quiet.lex, zeroLex);
  assert.deepEqual(quiet.roles, zeroRoles);
  assert.deepEqual(quiet.overrides, {...zeroLex, ...zeroRoles, event_count:Math.log1p(1), event_age:0, event_present:1});
}

// These expected lexicon values also come from the reference lexicon scorer on each story alone.
const expectedLex = {
  credit:{...zeroLex, lex_uncertainty:1},
  prices:{...zeroLex, lex_inflation:-1},
  calendar:zeroLex,
};
const expectedTargets = {credit:[1,1], prices:[0.5,1], calendar:[1,1]};
assert.equal(new Set(cases.map(entry=>entry.id)).size, cases.length);
assert.equal(new Set(cases.map(entry=>entry.title)).size, cases.length);
for (const id of Object.keys(expectedTargets)) assert(cases.some(entry=>entry.id===id));
for (const entry of cases) {
  const {id, date, title, excerpt, result} = entry;
  const story = {title,excerpt};
  const digest = createHash('sha256').update(JSON.stringify([{excerpt,title}]), 'utf8').digest('hex');
  assert.equal(result.mode, 'replace-day-v1');
  assert.equal(result.methodSha256, methodSha);
  assert.equal(result.model, config.model);
  assert.deepEqual(Object.keys(result.labels).sort(), Object.keys(config.labels).sort());
  const mappedRoles = Object.fromEntries(Object.entries(result.labels).map(([key, label]) => {
    assert(Object.hasOwn(config.labels[key], label), id);
    return [key, config.labels[key][label]];
  }));
  assert.deepEqual(result.roles, mappedRoles, id);
  assert.equal(result.articleCount, 1);
  assert.equal(result.inputSha256, digest);
  const scored = await news.score(date,story);
  assert.equal(scored.source, 'cached');
  assert.deepEqual(scored.roles, result.roles);
  if (expectedLex[id]) assert.deepEqual(scored.lex, expectedLex[id]);
  assert.equal(scored.count, 1);
  const otherDate = model.dates.find(d=>d!==date);
  const moved = await news.score(otherDate,story);
  assert.equal(moved.source,'cached');
  assert.deepEqual(moved.lex,scored.lex);
  assert.deepEqual(moved.roles,scored.roles);
  assert.deepEqual(moved.baselineLex, model.day(otherDate).lex);
  const edited = await news.score(date,{...story,excerpt:excerpt+' A new detail.'});
  assert.equal(edited.source,'masked');
  assert.deepEqual(edited.roles,zeroRoles);

  // Reject both archived append-mode scores and valid-looking scores for the wrong input.
  for (const altered of [{...result,mode:'append'}, {...result,inputSha256:'f'.repeat(64)}]) {
    const stale = createNews(archive,[{...entry,result:altered}]);
    assert.equal((await stale.score(date,story)).source,'masked');
  }
  const baseline = model.run(date);
  const replacement = model.run(date,scored.overrides);
  if (expectedTargets[id]) assert.deepEqual([baseline.target, replacement.target], expectedTargets[id]);
  if (!expectedTargets[id] || entry.demonstration) {
    assert(entry.label && entry.labelEn && entry.demonstration, id);
    const historical = model.run(date, {...scored.overrides, ...scored.baselineRoles});
    const masked = model.run(date, {...scored.overrides, ...zeroRoles});
    assert.deepEqual(entry.demonstration, {before:baseline.target, after:replacement.target,
      historicalRolesControl:historical.target, maskedControl:masked.target}, id);
    assert.equal(historical.target, baseline.target, id);
    assert.equal(masked.target, baseline.target, id);
    assert.notEqual(replacement.target, baseline.target, id);
  }
  assert.equal(replacement.trade.entryDate, baseline.trade.entryDate);
  assert.equal(replacement.trade.exitDate, baseline.trade.exitDate);
  console.log(JSON.stringify({id,date,countBefore:scored.baseCount,countAfter:scored.count,
    roles:scored.roles,baselineRoles:scored.baselineRoles,
    targetBefore:baseline.target,targetAfter:replacement.target,sideBefore:baseline.trade.side,
    sideAfter:replacement.trade.side,returnBefore:baseline.trade.netReturn,
    returnAfter:replacement.trade.netReturn,feeAfter:replacement.trade.fee,
    votesBefore:baseline.votes,votesAfter:replacement.votes}));
}
const date = model.dates[0];
const negated = news.lexical(date,'No banking crisis. Prices did not rise.','');
assert.equal(negated.hits.length,0);
assert.deepEqual(negated.lex,zeroLex);
const matched = news.lexical(date,'Consumer prices fell sharply.','The bank cut interest rates.');
assert.ok(matched.hits.some(h=>h.channel==='inflation' && h.sign===-1 && h.strength===1));
assert.ok(matched.hits.some(h=>h.channel==='policy' && h.sign===-1));
await assert.rejects(news.score(date,{title:' ',excerpt:''}));
console.log(`Checked ${model.dates.length} dates and ${cases.length} presets, including semantic controls on all labeled examples.`);
