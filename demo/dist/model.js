import {createPerformanceReplay} from './performance.js';

// Single-day interventions use the archived prior and the router's already-settled
// history. The next opening prices are consulted only after selecting a target.
const roleNames = ['impulse', 'stress', 'evidence'];
const lexNames = ['lex_growth', 'lex_inflation', 'lex_policy', 'lex_uncertainty'];
const newsNames = new Set([...lexNames, 'event_count', 'event_present', 'event_age', ...roleNames]);
const positions = [0, .5, 1];
const replayYear = '2026-';

function linear(input, rows, biases) {
  return rows.map((weights, i) => {
    let result = biases[i];
    for (let j = 0; j < input.length; j++) result += input[j] * weights[j];
    return result;
  });
}

function softmax(logits) {
  const peak = Math.max(...logits);
  const weights = logits.map(logit => Math.exp(logit - peak));
  const total = weights.reduce((a, b) => a + b, 0);
  return weights.map(w => w / total);
}

function baseLogits(policy, x, prior) {
  const hidden = linear([...x, prior], policy.input, policy.bias).map(Math.tanh);
  return linear(hidden, policy.output, policy.outBias);
}

function seedVotes(policy, x, prior) {
  if (!policy.layers) return softmax(baseLogits(policy, x, prior));
  const [mw, mb, nw, nb, gw, gb, pw, head, bias] = policy.layers;
  const market = linear(x.slice(0, policy.cut), mw, mb);
  const news = linear(x.slice(policy.cut), nw, nb).map(Math.tanh);
  const gate = 1 / (1 + Math.exp(-linear(market.map(Math.tanh), gw, gb)[0]));
  const hidden = market.map((m, i) => Math.tanh(m + gate * news[i] + prior * pw[i]));
  let logits = linear(hidden, head, bias);
  if (policy.anchor) {
    const anchor = baseLogits(policy.anchor, x, prior);
    logits = logits.map((value, i) => anchor[i] + policy.scale * Math.tanh(value));
  }
  return softmax(logits);
}

function transaction(row, target, feeRate, pretrade=row.pretrade) {
  // All amounts are fractions of equity immediately before the fill.
  const direction = Math.sign(target - pretrade);
  const afterFee = (1 + direction * feeRate * pretrade) / (1 + direction * feeRate * target);
  const turnover = Math.abs(afterFee * target - pretrade);
  const riskyReturn = row.exitOpen / row.entryOpen - 1;
  const netReturn = afterFee * (1 + target * riskyReturn) - 1;
  return {side: direction === 0 ? 'hold' : direction > 0 ? 'buy' : 'sell',
    pretrade, target, afterFee, turnover, fee: feeRate * turnover,
    netReturn, riskyReturn, entryOpen: row.entryOpen, exitOpen: row.exitOpen,
    entryDate: row.entryDate, exitDate: row.exitDate};
}

function voteWinner(votes) {
  return positions[votes.indexOf(Math.max(...votes))];
}

export function createModel(data) {
  if (data.architecture !== 'dynamic-expert-routing' || data.version !== 1) throw new Error('Unrecognized model archive.');
  const rows = new Map(data.days.filter(row => row.date.startsWith(replayYear)).map(row => [row.date, row]));
  const opens = data.opens.filter(quote => quote.date.startsWith(replayYear));
  function requireDay(date) {
    const row = rows.get(date);
    if (!row) throw new RangeError('Select a decision date in the archived replay.');
    return row;
  }
  function day(date) {
    const row = requireDay(date);
    const fields = Object.fromEntries(data.features.map((name, i) => [name, row.raw[i]]));
    const roles = Object.fromEntries(roleNames.map((name, i) => [name, row.roles[i]]));
    const lex = Object.fromEntries(lexNames.map(name => [name, fields[name]]));
    return {date, entryDate: row.entryDate, exitDate: row.exitDate, entryOpen: row.entryOpen,
      exitOpen: row.exitOpen, decisionClose: row.decisionClose, newsCount: row.newsCount,
      prior: row.prior, pretrade: row.pretrade, event_count: fields.event_count,
      event_age: fields.event_age, event_present: fields.event_present, lex, roles,
      market: {return1d: Math.expm1(fields.market_ret_1), vol20: fields.market_vol_20}};
  }
  function predictExperts(row, prior, overrides) {
    for (const [name, value] of Object.entries(overrides)) {
      if (!newsNames.has(name) || !Number.isFinite(value)) throw new TypeError('Invalid scenario feature: ' + name);
    }
    const features = data.features.map((name, i) => overrides[name] ?? row.raw[i]);
    const [impulse, stress, evidence] = roleNames.map((name, i) => overrides[name] ?? row.roles[i]);
    if (Math.abs(impulse) > 1 || stress < 0 || stress > 1 || evidence < 0 || evidence > 1)
      throw new RangeError('News role outside its trained range.');
    return data.methods.map(name => {
      let original = [0, 0, 1];
      if (name !== 'buy_hold') {
        const scaler = data.scalers[name];
        const x = features.map((v, i) => Math.max(-5, Math.min(5, (v - scaler.centers[i]) / scaler.scales[i])));
        x.push(impulse * evidence, stress * evidence, evidence);
        const seedResults = data.models[name].map(policy => seedVotes(policy, x, prior));
        original = positions.map((_, k) => seedResults.reduce((sum, v) => sum + v[k], 0) / seedResults.length);
      }
      return original;
    });
  }
  function describeExperts(rawVotes, weights) {
    return rawVotes.map((votes, j) => ({
      name: data.methods[j], weight: weights[j], votes, target: voteWinner(votes),
    }));
  }
  function combineExperts(rawExperts) {
    const experts = rawExperts.map((expert, j) => {
      // The incumbent keeps its distribution. Other experts are sharpened only
      // after averaging the three archived seeds.
      const routedVotes = j === 0 ? expert.votes : softmax(expert.votes.map(p => p > 0 ? data.votePower * Math.log(p) : -Infinity));
      return {...expert, routedVotes};
    });
    const contributions = experts.map(expert => expert.routedVotes.map(vote => expert.weight * vote));
    const votes = positions.map((_, i) => contributions.reduce((sum, share) => sum + share[i], 0));
    return {experts, contributions, votes};
  }
  function expertStep(date, overrides = {}) {
    const row = requireDay(date);
    const experts = describeExperts(predictExperts(row, row.prior, overrides), row.weights);
    return {date, prior: row.prior, experts};
  }
  function voteStep({date, prior, experts}) {
    return {date, prior, ...combineExperts(experts)};
  }
  function decisionStep({date, prior, experts, votes}) {
    const target = voteWinner(votes);
    return {date, votes, target, experts, prior, trade: transaction(requireDay(date), target, data.fee)};
  }
  function run(date, overrides = {}) {
    return decisionStep(voteStep(expertStep(date, overrides)));
  }
  function route(rawVotes, weights) {
    const {votes} = combineExperts(describeExperts(rawVotes, weights));
    return {votes, target: voteWinner(votes)};
  }
  function opensAsOf(date, count = 30) {
    if (!rows.has(date) || !Number.isInteger(count) || count < 1)
      throw new RangeError('Invalid historical opening-price window.');
    return opens.filter(quote => quote.date <= date).slice(-count).map(quote => ({...quote}));
  }
  const performance = createPerformanceReplay(data, Array.from(rows.values()), predictExperts, route, transaction);
  return {dates: Array.from(rows.keys()), day, run, expertStep, voteStep, decisionStep, opensAsOf, performance};
}

let pendingModel;
export function loadModel() {
  if (!pendingModel) {
    pendingModel = fetch(new URL('./model-data.json', import.meta.url)).then(response => {
      if (!response.ok) throw new Error('The archived model could not be loaded.');
      return response.json();
    }).then(createModel).catch(error => {
      pendingModel = undefined;
      throw error;
    });
  }
  return pendingModel;
}
