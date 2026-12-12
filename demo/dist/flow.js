import {createSchematic} from './schematic.js';

// Display the selected story’s inference values as they become available.
const steps = ['news', 'experts', 'vote', 'decision'];
const targets = [0, .5, 1];
const labels = {
  running: ['運算中','Running'], playing: ['動畫播放中','Playing'], paused: ['已暫停','Paused'],
  withoutOllama: ['語意輸入歸零','Semantic inputs masked'],
  news: ['新聞輸入', 'News inputs'], experts: ['專家策略', 'Expert policies'],
  vote: ['加權投票', 'Weighted vote'], decision: ['持股決策', 'Allocation'],
  newsTitle: ['新聞如何變成數值？', 'How does the story become data?'],
  expertsTitle: ['每位專家怎麼投票？', 'How does each expert vote?'],
  voteTitle: ['哪個持股選項得票最高？', 'Which allocation leads?'],
  decisionTitle: ['下個開盤怎麼交易？', 'What trades at the next open?'],
  newsHint: ['詞典辨識關鍵詞，Ollama 評讀短期影響、系統性壓力與證據強度。', 'The dictionary identifies keywords. Ollama scores market impact, systemic stress and evidence strength.'],
  expertsHint: ['選一位專家，查看它分給三種持股選項的機率。', 'Choose an expert to see its probabilities for the three allocations.'],
  voteHint: ['A3CD 直接使用各選項的機率，其餘專家先拉開高低票的差距，再按當日權重合計票數。', 'A3CD uses its policy probabilities directly. The other experts sharpen their votes before the weighted sum.'],
  decisionHint: ['票重最高的持股比例成為目標，下一個交易日開盤調倉。', 'The highest vote share sets the target for the next session’s open.'],
  waiting: ['送出新聞後可查看實際數值。','Submit a story to see the values.'],
  pending: ['等待這一步的運算結果。','Waiting for this step’s results.'],
  reading: ['等待新聞評分。','Waiting for the news scores.'], nextSemantic: ['下一步顯示 Ollama 評讀。','Ollama scores appear in the next step.'],
  value: ['數值','Value'], score: ['分數','Score'], probability: ['機率','Probability'],
  dict: ['詞典訊號', 'Dictionary signals'],
  dictTitle: ['詞典辨識','Dictionary signals'], llmTitle: ['語言模型評讀','Language model signals'],
  axis: ['面向','Signal'], hits: ['命中詞句','Matched phrases'], noHits: ['沒有命中詞典規則。','No dictionary matches.'],
  modelInputs: ['送入專家的數值','Inputs to the experts'],
  inputOrder: ['短期影響 × 證據、壓力 × 證據、證據','Impulse × evidence, stress × evidence, evidence'],
  lex_growth: ['經濟成長','Growth'], lex_inflation: ['通膨壓力','Inflation'],
  lex_policy: ['政策立場','Policy'], lex_uncertainty: ['不確定性','Uncertainty'],
  impulse: ['對大盤的短期影響','Market impulse'], stress: ['系統性壓力','Systemic stress'],
  evidence: ['證據強度','Evidence strength'], masked: ['Ollama 未評分，語意輸入設為 0。','Ollama did not score this story; semantic inputs are set to zero.'],
  cached: ['Ollama 範本評分','Recorded Ollama score'], live: ['Ollama 即時評分','Live Ollama score'],
  weight: ['當日權重','Daily weight'], expert: ['選擇專家', 'Choose an expert'],
  allocation: ['股票持股', 'Stock allocation'], tradeDetail: ['成交項目','Execution detail'],
  adjusted: ['加權後貢獻', 'Weighted contribution'],
  leaders: ['最高票', 'Highest vote'], voteShare: ['加權總票重', 'Combined vote share'],
  target: ['目標持股', 'Target allocation'], pretrade: ['成交前持股', 'Allocation before trading'], order: ['開盤成交方向','Order at the open'],
  net: ['區間淨報酬','Net interval return'], fill: ['成交開盤','Entry open'], mark: ['估值開盤','Exit open'],
  nextDecision: ['下一個決策日的目標持股', 'Next decision day’s target'],
  buy: ['買入','Buy'], sell: ['賣出','Sell'], hold: ['無須交易','No trade'],
  hybrid_a3cd: ['A3CD 基礎策略','A3CD base policy'], full: ['MetaTrader · Full','MetaTrader · Full'],
  joint_soft: ['MetaTrader · Joint soft','MetaTrader · Joint soft'], real_only: ['MetaTrader · Real only','MetaTrader · Real only'],
  hybrid_ppo: ['Hybrid PPO','Hybrid PPO'], buy_hold: ['買入持有','Buy & hold'],
};

const escape = value => String(value).replace(/[&<>"']/g, char => ({
  '&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;',
})[char]);
const fmt = (n, precision = 2) => Number.isFinite(n) ? n.toFixed(precision) : '—';
const percent = (n, precision = 0) => Number.isFinite(n) ? fmt(100*n, precision)+'%' : '—';
const operating = stage => steps.includes(stage);
function precisionFor(votes) {
  const [top, next] = [...votes].sort((a,b)=>b-a);
  const gap = 100*(top-next);
  return gap > 0 ? Math.max(2, Math.min(6, Math.ceil(-Math.log10(gap)))) : 2;
}
function encoded(roles) {
  return roles ? [roles.impulse*roles.evidence, roles.stress*roles.evidence, roles.evidence].map(v=>fmt(v)).join(' · ') : '—';
}
function header(topic, value) {
  return '<thead><tr><th scope="col">'+topic+'</th><th scope="col">'+value+'</th></tr></thead>';
}
function signalTable(t, keys, scores) {
  const rows = keys.map(key=>'<tr><th scope="row">'+t(key)+'</th><td>'+fmt(scores?.[key])+'</td></tr>').join('');
  return '<table class="flow-table">'+header(t('axis'),t('score'))+'<tbody>'+rows+'</tbody></table>';
}
function newsView(t, news, focus, lexicalFrame) {
  const roles=lexicalFrame ? null : news?.roles;
  const source=lexicalFrame ? null : news?.source;
  const lexical=signalTable(t,['lex_growth','lex_inflation','lex_policy','lex_uncertainty'],news?.lex);
  let matches='';
  if(news){
    matches=news.hits.length ? '<div class="hits"><small>'+t('hits')+'</small>'+
      news.hits.map(hit=>'<span title="'+escape(t('lex_'+hit.channel))+'">'+escape(hit.phrase)+'</span>').join('')+'</div>'
      : '<p class="flow-source">'+t('noHits')+'</p>';
  }
  const semantic=signalTable(t,['impulse','stress','evidence'],source==='masked'?null:roles);
  const inputs='<div class="news-inputs"><h6>'+t('modelInputs')+'</h6><p>'+t('inputOrder')+'</p><strong>'+
    encoded(roles)+'</strong></div>';
  const sourceLabel=lexicalFrame?'nextSemantic':source || (news?'reading':'waiting');
  function card(part,title,contents){
    return '<section class="flow-news-card" data-news-detail="'+part+'" data-focus="'+(focus===part)+'"><h5>'+
      t(title)+'</h5>'+contents+'</section>';
  }
  return '<div class="flow-tables flow-news">'+card('lexical','dictTitle',lexical+matches)+
    card('semantic','llmTitle',semantic+'<p class="flow-source">'+t(sourceLabel)+'</p>'+inputs)+'</div>';
}
function distribution(t, columnLabel, votes, highlightWinner=false) {
  const dp=precisionFor(votes);
  const rows=targets.map((target,i)=>{
    const value=votes[i], winner=highlightWinner && value===Math.max(...votes);
    return '<tr><th scope="row">'+percent(target)+'</th><td'+(winner?' class="flow-winner"':'')+'>'+
      (winner?'<span class="flow-sr">'+t('leaders')+' </span>':'')+
      '<span class="flow-probability">'+percent(value,dp)+'</span>'+
      '<span class="flow-track" aria-hidden="true"><i style="width:'+percent(value,4)+'"></i></span></td></tr>';
  }).join('');
  return '<table class="flow-table flow-dist">'+header(t('allocation'),columnLabel)+'<tbody>'+rows+'</tbody></table>';
}
function expertPicker(t, experts, selected) {
  return '<select data-flow-expert aria-label="'+t('expert')+'">'+experts.map(expert=>
    '<option value="'+escape(expert.name)+'"'+(expert===selected?' selected':'')+'>'+escape(t(expert.name))+'</option>'
  ).join('')+'</select>';
}
function expertsView(t, result, expertName) {
  if (!result?.experts) return '';
  const experts=result.experts;
  const expert=experts.find(e=>e.name===expertName) ?? experts[0];
  return '<div class="flow-expert-head"><label>'+t('expert')+' '+expertPicker(t,experts,expert)+'</label>'+
    '<span>'+t('weight')+' <strong>'+percent(expert.weight,1)+'</strong></span></div>'+
    distribution(t,t('probability'),expert.votes);
}
function votesView(t, result, expertName) {
  if (!result?.votes) return '';
  const experts=result.experts;
  const expert=experts.find(e=>e.name===expertName) ?? experts[0];
  const contribution=result.contributions[experts.indexOf(expert)];
  return '<div class="flow-tables"><div><h5>'+t('voteShare')+'</h5>'+
    distribution(t,t('voteShare'),result.votes,true)+'</div><div>'+
    '<label class="flow-contributor">'+t('expert')+' '+expertPicker(t,experts,expert)+'</label>'+
    distribution(t,t('adjusted'),contribution)+'</div></div>';
}
function decisionView(t, trace) {
  const result=trace?.after;
  if (!result?.trade) return '';
  const trade=result.trade;
  const rows=[
    [t('pretrade'),percent(trade.pretrade,1)],
    [t('target'),percent(result.target)],
    [t('order'),t(trade.side)],
    [t('net'),(trade.netReturn>=0?'+':'')+percent(trade.netReturn,3)],
  ];
  const table='<table class="flow-table">'+header(t('tradeDetail'),t('value'))+'<tbody>'+rows.map(([label,value])=>
    '<tr><th scope="row">'+label+'</th><td>'+value+'</td></tr>').join('')+'</tbody></table>';
  const next=trace.nextDecision;
  const nextLine=next?'<p class="flow-source">'+t('nextDecision')+' · '+escape(next.date)+' · <strong>'+percent(next.target)+'</strong></p>':'';
  return '<div class="flow-fill-dates"><span>'+t('fill')+' <b>'+escape(trade.entryDate)+'</b></span><span>'+t('mark')+' <b>'+escape(trade.exitDate)+'</b></span></div>'+table+nextLine;
}
let sequence=0;
export function createFlow(root) {
  const uid='model-flow-'+(++sequence);
  const diagramHost=document.createElement('div');
  const panel=document.createElement('div');
  panel.className='flow-panel'; panel.id=uid+'-panel'; panel.setAttribute('role','tabpanel');
  panel.tabIndex=0;
  const progress=document.createElement('p');
  progress.className='flow-status'; progress.setAttribute('role','status');
  root.classList.add('model-flow');
  root.replaceChildren(diagramHost,progress,panel);
  let state={}, expertName, previousView='';
  const diagram=createSchematic(diagramHost,(step,expert,part)=>{
    if(expert) expertName=expert;
    if(state.onSelect) state.onSelect(step,part);
    else update({...state,selected:step,newsPart:part});
  });
  panel.addEventListener('change',event=>{
    if (!event.target.matches('[data-flow-expert]')) return;
    expertName=event.target.value;
    update(state);
    panel.querySelector('[data-flow-expert]')?.focus({preventScroll:true});
  });
  function update(options={}) {
    state=options;
    const {stage='idle',trace,lang='zh',selected,phase,playing=false,paused=false}=state;
    const en=lang==='en', t=key=>labels[key]?.[en?1:0] ?? key;
    const current=operating(stage)?stage:null;
    const active=steps.includes(selected)?selected:current??(stage==='done'?'decision':'news');
    const followingNews=current==='news' || ((playing||paused) && active==='news');
    const focus=followingNews ? (phase==='match'?'lexical':'semantic') : active==='news'?state.newsPart:null;
    diagram.update({lang,active,stage,phase,trace,playing,paused,expertName,newsFocus:focus,panelId:panel.id});
    const highlighted=current ?? active;
    let operation=t(highlighted);
    if(highlighted==='news'){
      if(phase==='match') operation=t('dict');
      if(phase==='cached'||phase==='live'||phase==='masked') operation=t(phase==='masked'?'withoutOllama':phase);
    }
    const status=current?t('running'):playing?t('playing'):paused?t('paused'):'';
    const message=status ? status+' · '+operation : '';
    if(progress.textContent!==message)progress.textContent=message;
    progress.hidden=!status;
    panel.setAttribute('aria-labelledby',panel.id+'-'+active);
    let body='';
    if(active==='news') body=newsView(t,trace?.news,focus,(playing||paused) && focus==='lexical');
    if(active==='experts') body=expertsView(t,trace?.after,expertName);
    if(active==='vote') body=votesView(t,trace?.after,expertName);
    if(active==='decision') body=decisionView(t,trace);
    const empty=operating(stage)?'pending':'waiting';
    const html='<h4>'+t(active+'Title')+'</h4><p class="flow-hint">'+t(active+'Hint')+'</p>'+
      (body||'<p class="flow-empty">'+t(empty)+'</p>');
    if (html!==previousView) {panel.innerHTML=html;previousView=html;}
  }
  update();
  return {update};
}
