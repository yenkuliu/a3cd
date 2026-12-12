// Counterfactual account replay with frozen experts. Each prior-position row is
// a separate expert comparison; the router reads only payoffs already settled.
const positions = [0, 0.5, 1];

function driftedWeight(prior, marketReturn) {
  return prior * (1 + marketReturn) / (1 + prior * marketReturn);
}

function expertAdvantages(voteTable, row, fee, downside, transaction) {
  return voteTable.map((expertVotes, priorIndex) => {
    const openingWeight = driftedWeight(positions[priorIndex], row.previousReturn);
    const utilities = expertVotes.map(votes => {
      const target = positions[votes.indexOf(Math.max(...votes))];
      const {afterFee} = transaction(row, target, fee, openingWeight);
      const logReturn = Math.log(afterFee) + Math.log1p(target * row.marketReturn);
      return logReturn + downside * Math.min(0, logReturn);
    });
    return utilities.slice(1).map(utility => utility - utilities[0]);
  });
}

function settledWeights(payoffs, stop, priorIndex, params, expertCount) {
  const start = Math.max(0, stop - params.window);
  const count = stop - start;
  const sums = Array(expertCount).fill(0);
  const squares = Array(expertCount).fill(0);
  if (count < params.minimum) return [1, ...sums];
  for (let index = start; index < stop; index++) {
    const row = payoffs[index][priorIndex];
    row.forEach((value, j) => {
      sums[j] += value;
      squares[j] += value * value;
    });
  }
  const scores = sums.map((sum, j) => {
    const mean = sum / count;
    const variance = Math.max(0, squares[j] / count - mean * mean);
    return Math.max(0, mean - params.caution * Math.sqrt(variance / count));
  });
  const peak = Math.max(...scores);
  const share = params.cap * peak / (peak + params.edge_bps * 0.0001);
  const total = Math.max(1e-20, scores.reduce((sum, value) => sum + value, 0));
  return [1 - share, ...scores.map(score => share * score / total)];
}

function period(dates, wealth, start) {
  const opening = wealth[start];
  return {dates: dates.slice(start), returns: wealth.slice(start).map(value => value / opening - 1)};
}

export function createPerformanceReplay(data, rows, predictExperts, route, transaction) {
  const tape = data.performance;
  const baselineYear = period(tape.dates, tape.wealth, tape.yearStart);
  const baselineFull = period(tape.dates, tape.wealth, 0);
  function result(wealth, targets, votes, changedDecisions) {
    const year = period(tape.dates, wealth, tape.yearStart);
    const full = period(tape.dates, wealth, 0);
    return {year: {dates: year.dates, baseline: baselineYear.returns, scenario: year.returns},
      full: {dates: full.dates, baseline: baselineFull.returns, scenario: full.returns},
      targets, votes, changedDecisions};
  }
  const historical = result(tape.wealth, tape.targets, tape.votes, 0);
  return function replay(date, overrides = {}) {
    if (date === undefined) return historical;
    const first = rows.findIndex(row => row.date === date);
    if (first < 0) throw new RangeError('Select an available 2026 decision date.');
    const edited = rows[first];
    const newVotes = positions.map(prior => predictExperts(edited, prior, overrides));
    const payoffs = tape.payoffs.slice();
    const payoffIndex = first + tape.historyOffset;
    if (payoffIndex < payoffs.length) {
      payoffs[payoffIndex] = expertAdvantages(newVotes, edited, data.fee, tape.params.downside, transaction);
    }
    const wealth = tape.wealth.slice();
    const targets = tape.targets.slice();
    const votes = tape.votes.slice();
    let changedDecisions = 0;
    let nextDecision = null;
    const followup = {sessions: rows.length - first - 1, changed: 0, first: null};
    let wealthRatio = 1;
    let prior = edited.prior;
    for (let i = first; i < rows.length; i++) {
      const row = rows[i];
      const fullDay = tape.firstEditable + i;
      const yearDay = fullDay - tape.yearStart;
      const priorIndex = prior * 2;
      const weights = settledWeights(payoffs, row.settledStop, priorIndex, tape.params, data.methods.length - 1);
      const raw = i === first ? newVotes[priorIndex] : row.rawVotes[priorIndex];
      const prediction = route(raw, weights);
      const target = prediction.target;
      if (i === first + 1) nextDecision = {date: row.date, target};
      const historicalTarget = tape.targets[yearDay];
      if (target !== historicalTarget) {
        changedDecisions++;
        if (i > first) {
          followup.changed++;
          followup.first ??= {date: row.date, before: historicalTarget, after: target};
        }
      }
      if (target !== tape.targets[yearDay] || prior !== row.prior) {
        const openingWeight = driftedWeight(prior, row.previousReturn);
        const trade = transaction(row, target, data.fee, openingWeight);
        const originalGross = tape.wealth[fullDay + 1] / tape.wealth[fullDay];
        wealthRatio *= (1 + trade.netReturn) / originalGross;
      }
      // When portfolios choose the same rebalance from the same prior, they have
      // identical percentage growth. Carry any accumulated wealth difference.
      wealth[fullDay + 1] = tape.wealth[fullDay + 1] * wealthRatio;
      votes[yearDay] = prediction.votes;
      targets[yearDay] = target;
      prior = target;
    }
    return {...result(wealth, targets, votes, changedDecisions), followup, nextDecision};
  };
}
