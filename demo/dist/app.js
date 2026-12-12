import {loadModel} from './model.js';
import {loadNews} from './news.js';
import {drawPerformance} from './chart.js';
import {createFlow} from './flow.js';

const $ = id => document.getElementById(id);
const words = {
  skip:['跳至編輯台','Skip to editor'], desk:['編輯台','News desk'], trace:['模型解析','Model trace'],
  architectureLink:['模型架構圖','Policy architecture'],
  architectureTitle:['A3CD 動態專家策略','A3CD · Dynamic expert routing'],
  architecturePdf:['完整架構 PDF','Full architecture PDF'],
  replaySteps:['播放架構動畫','Play diagram'], pauseSteps:['暫停動畫','Pause animation'], resumeSteps:['繼續播放','Resume animation'],
  simulator:['2026 新聞決策模擬器','2026 NEWS & POLICY SIMULATOR'],
  templates:['虛構新聞範本','Fictional samples'], custom:['自訂新聞','Write your own'], date:['發布日期','Publication date'], clock:['美東中午前','Before noon ET'],
  headline:['新聞標題','Headline'], excerpt:['新聞摘要','Summary'], phTitle:['輸入你想發布的新聞標題','Write your headline'], phBody:['新增細節或比較數據（選填）','Add details or a comparison (optional)'],
  inputNote:['詞典支援英文','English dictionary'],
  run:['替換並模擬','Simulate replacement'], decision:['持股決策','Allocation decision'], loading:['正在載入歷史模型…','Loading the archived model…'],
  top:['回到頂端','Back to top'], prev:['上一個交易日','Previous trading day'], next:['下一個交易日','Next trading day'],
  credit:['銀行流動性危機','Bank funding freeze'], prices:['通膨降溫','Inflation cools'], calendar:['企業例行公告','Shareholder meeting'],
  original:['當日原始新聞','Original day’s news'], replacement:['只用這篇','Your story only'],
  experts:['專家投票與權重','Expert votes and weights'],
  waitingVotes:['等候本次專家投票','Awaiting expert votes'],
  method:['策略','Policy'], wt:['當日權重','Weight'], topAllocation:['首選持股','Preferred allocation'],
  basePolicy:['A3CD 基礎策略','A3CD incumbent'], buyhold:['買入持有','Buy & hold'],
  entry:['下個開盤成交','Fill at next open'], ret:['區間淨報酬','Net interval return'],
  buy:['買入','Buy'], sell:['賣出','Sell'], hold:['無須交易','No trade'], submitNeeded:['替換當天所有新聞，比較持股。','Replace the day’s news to compare allocations.'],
  missingTitle:['請先輸入新聞標題。','Enter a headline first.'], badDate:['請選擇 2026 年可重播的交易日。','Choose an available 2026 trading day.'],
  failed:['無法載入資料，請重新整理網頁。','Could not load the archive. Reload this page.'], runFailed:['無法完成這次模擬。請再試一次。','Could not finish this simulation. Please try again.'],
  liveError:['這篇未取得 Ollama 評分，已用詞典完成模擬。','Ollama unavailable. Replayed with dictionary signals only.'],
  phase_match:['比對新聞詞典','Matching news terms'], phase_cached:['讀取單篇評分','Loading this story’s score'],
  phase_live:['Ollama 正在評讀這篇新聞','Ollama is reading your story'], phase_masked:['套用詞典訊號','Using dictionary signals'],
  phase_experts:['計算各專家的三種持股票重','Evaluating the expert policies'],
  phase_vote:['合併專家票重','Combining expert votes'],
  phase_decide:['選擇持股與重播成交','Choosing an allocation and replaying trades'], done:['模擬完成','Simulation complete'], langlabel:['Switch to English','切換為繁體中文'],
  casePicker:['選擇新聞範本','Choose a news sample'],
  basicSamples:['基本範本','Basic samples'],
};
let lang = 'zh', model = null, newsroom = null, last = null, request = 0, pending = false, selected = '', stateMessage = '', hasError = false;
let templates = [];
let menuLanguage = '', menuTemplates = null;
let originalPerformance = null, chartSeries = null, chartLanguage = '';
const t = key => words[key]?.[lang === 'zh' ? 0 : 1] ?? key;
const esc = v => String(v).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num = (v, decimals=2) => Number(v).toLocaleString(lang === 'zh'?'zh-TW':'en-US',{minimumFractionDigits:decimals,maximumFractionDigits:decimals});
const signed = (v, decimals=2) => (v > 0 ? '+' : '')+num(v,decimals);
const percent = (v,d=0) => num(100*v,d)+'%';
const flow = createFlow($('flow'));
const flowSteps = ['news','experts','vote','decision'];
let trace = {}, flowStage = 'idle', viewedStep = null, viewedNewsPart = null, replayTimer = null, replayFrame = -1;
const replayStepsInDiagram = [
  {step:'news',phase:'match'}, {step:'news',phase:'semantic'},
  {step:'experts',phase:'experts'}, {step:'vote',phase:'vote'}, {step:'decision',phase:'decide'},
];
const expertNames = {hybrid_a3cd:'basePolicy',buy_hold:'buyhold',hybrid_ppo:'Hybrid PPO',full:'MetaTrader · Full',joint_soft:'MetaTrader · Joint soft',real_only:'MetaTrader · Real only'};
function status(key='', error=false) {
  stateMessage = key; hasError = error;
  $('status').textContent = key === 'badDate' && model
    ? t(key)+' ('+model.dates[0]+' – '+model.dates.at(-1)+')'
    : (key ? t(key) : '');
  $('status').classList.toggle('error',error);
}
function selectedDay() { return model && model.dates.includes($('date').value) ? $('date').value : null; }
function navButtons(){
  const d=$('date').value;
  $('prev').disabled=!model || !model.dates.some(x=>x<d);
  $('next').disabled=!model || !model.dates.some(x=>x>d);
}
function renderChart(){
  const series = last?.performance ?? originalPerformance;
  if (!series || (series === chartSeries && lang === chartLanguage)) return;
  drawPerformance($('performance'), series, Boolean(last), lang, last?.date ?? null);
  chartSeries = series;
  chartLanguage = lang;
}
function sampleLabel(article) {
  if (lang === 'zh') return article.label;
  return article.labelEn ?? (words[article.id] ? t(article.id) : article.title);
}
function renderTemplates(){
  const menu = $('ollama-cases');
  if (menuLanguage !== lang || menuTemplates !== templates) {
    $('case-library').hidden = templates.length === 0;
    const option = new Option(t('casePicker'), '');
    option.disabled = true;
    menu.replaceChildren(option);
    menu.setAttribute('aria-label', t('casePicker'));
    const groups = new Map();
    const basic = document.createElement('optgroup');
    basic.label = t('basicSamples');
    for (const sample of templates) {
      let group = basic;
      if (sample.demonstration) {
        const {before, after} = sample.demonstration;
        const transition = percent(before)+' → '+percent(after);
        if (!groups.has(transition)) {
          const section = document.createElement('optgroup');
          section.label = transition;
          groups.set(transition, section);
          menu.append(section);
        }
        group = groups.get(transition);
      }
      group.append(new Option(sampleLabel(sample)+' · '+sample.date.slice(5).replace('-','/'),sample.id));
    }
    if (basic.children.length) menu.append(basic);
    menuLanguage = lang;
    menuTemplates = templates;
  }
  menu.value = selected;
  $('custom-story').disabled = !newsroom;
  $('custom-story').setAttribute('aria-pressed', String(!selected));
}
function renderDecision(result){
  const {before,after,news}=result;
  function target(v, label, emphasize, count){
    return '<div class="target"><small>'+t(label)+(count == null ? '' : (lang==='zh'?' · '+count+' 篇':' · '+count+(count===1?' story':' stories')))+'</small><strong class="'+(emphasize?'after':'')+'">'+num(v*100,0)+'<i>%</i></strong></div>';
  }
  $('decision-body').innerHTML='<div class="targets">'+target(before.target,'original',false,news.baseCount)+target(after.target,'replacement',true)+'</div>'+
    '<dl class="decision-fill"><div><dt>'+t('entry')+'</dt><dd>'+t(after.trade.side)+'</dd></div>'+
    '<div><dt>'+t('ret')+'</dt><dd>'+signed(after.trade.netReturn*100,3)+'%</dd></div></dl>';
}
function renderTrace(){
  const {after}=trace;
  const date=trace.date || selectedDay();
  $('trace-caption').textContent = date || '';
  $('trace-caption').hidden = !date;
  let expertTable='<p class="trade-note">'+t('waitingVotes')+'</p>';
  if(after?.experts){
    const rows=after.experts.map(e=>{
      const name=expertNames[e.name]??e.name;
      return '<tr><td>'+esc(words[name]?t(name):name)+'</td><td>'+percent(e.weight,1)+'</td><td>'+percent(e.target)+'</td></tr>';
    }).join('');
    expertTable='<div class="expert-wrap"><table class="sigtable"><thead><tr>'+
      ['method','wt','topAllocation'].map(k=>'<th scope="col">'+t(k)+'</th>').join('')+'</tr></thead><tbody>'+rows+'</tbody></table></div>';
  }
  $('expert-overview').innerHTML='<h3>'+t('experts')+'</h3>'+expertTable;
}
const stageIndex = {match: 0, cached: 0, live: 0, masked: 0, experts: 1, vote: 2, decide: 3};
let phase = 'match', startedAt = 0, clockHandle = null;

function elapsedTime(){
  const seconds = Math.floor((performance.now() - startedAt) / 1000);
  return Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0');
}
function updateElapsed(){
  if (!pending) return;
  const elapsed = elapsedTime();
  $('elapsed').textContent = elapsed;
  $('button-time').textContent = elapsed;
}
function renderProcess(){
  $('progress').hidden = !pending;
  $('decision-body').hidden = pending;
  $('run').disabled = pending;
  $('run').classList.toggle('is-working', pending);
  $('run-label').textContent = pending ? t('phase_'+phase) : t('run');
  $('button-time').hidden = !pending;
  const confirmation = !pending && last && !last.news.issue ? t('done') : '';
  $('completion').classList.toggle('complete', Boolean(confirmation));
  if ($('completion').textContent !== confirmation) $('completion').textContent = confirmation;
  if (!pending){
    $('step-title').textContent = '';
    return;
  }
  const index = stageIndex[phase];
  $('step-count').textContent = lang==='zh' ? '步驟 '+(index+1)+' / 4' : 'Step '+(index+1)+' of 4';
  $('step-title').textContent = t('phase_'+phase);
  Array.from($('progress').querySelectorAll('.process-rail i')).forEach((segment, i)=>{
    segment.className = i < index ? 'finished' : i === index ? 'current' : '';
  });
  updateElapsed();
}
function endProgress(){
  pending = false;
  clearInterval(clockHandle);
  clockHandle = null;
}
function nextPaint(){
  // Let even a cached simulation paint its submission feedback.
  return new Promise(resolve=>{
    const fallback = setTimeout(resolve, 80);
    requestAnimationFrame(()=>setTimeout(()=>{ clearTimeout(fallback); resolve(); }, 0));
  });
}
function renderFlow(){
  const frame=replayStepsInDiagram[replayFrame];
  const playing=replayTimer!==null, paused=Boolean(frame) && !playing;
  const diagramPhase=frame?.phase==='semantic' ? trace.news?.source : frame?.phase ?? phase;
  flow.update({lang,stage:flowStage,selected:viewedStep,newsPart:viewedNewsPart,phase:diagramPhase,
    playing,paused,trace,onSelect:inspectStep});
  const replay=$('flow-replay');
  replay.disabled = flowStage!=='done';
  replay.textContent = t(playing?'pauseSteps':paused?'resumeSteps':'replaySteps');
}
function stopPlayback(){
  clearInterval(replayTimer);
  replayTimer=null;
  replayFrame=-1;
}
function inspectStep(step,part=null){
  stopPlayback();
  viewedNewsPart=part;
  viewedStep=step;
  renderFlow();
}
function replaySteps(){
  if (flowStage!=='done') return;
  if (replayTimer!==null) {
    clearInterval(replayTimer);
    replayTimer=null;
  } else {
    viewedNewsPart=null;
    if (replayFrame<0) replayFrame=0;
    viewedStep=replayStepsInDiagram[replayFrame].step;
    replayTimer=setInterval(()=>{
      if (replayFrame+1<replayStepsInDiagram.length) {
        viewedStep=replayStepsInDiagram[++replayFrame].step;
      } else {
        stopPlayback();
      }
      renderFlow();
    },1800);
  }
  renderFlow();
}
function resetTrace(){
  stopPlayback();
  flowStage='idle';
  viewedStep=null;
  viewedNewsPart=null;
  trace={};
}
function renderAnalysis(){
  renderFlow();
  renderTrace();
}
function renderResults(){
  renderProcess();
  renderAnalysis();
  if (pending) return;
  if (last){
    renderDecision(last);
  } else {
    $('decision-body').innerHTML='<p class="placeholder">'+t(model?'submitNeeded':'loading')+'</p>';
  }
}
function refresh(){
  document.documentElement.lang=lang==='zh'?'zh-Hant':'en';
  document.querySelectorAll('[data-t]').forEach(e=>e.textContent=t(e.dataset.t));
  document.querySelectorAll('[data-p]').forEach(e=>e.placeholder=t(e.dataset.p));
  $('language').textContent=lang==='zh'?'EN':'繁中'; $('language').lang=lang==='zh'?'en':'zh-Hant'; $('language').setAttribute('aria-label',t('langlabel'));
  $('prev').setAttribute('aria-label',t('prev'));$('next').setAttribute('aria-label',t('next'));
  renderTemplates();renderChart();renderResults();status(stateMessage,hasError);navButtons();
}
function invalidate(){
  request++;
  endProgress();
  resetTrace();
  last=null;selected='';
  renderTemplates();renderResults();renderChart();navButtons();
  const bad=!selectedDay();$('date').setAttribute('aria-invalid',String(bad));$('headline').removeAttribute('aria-invalid');status(bad?'badDate':'',bad);
}
function advance(direction){
  const d=$('date').value,dates=model.dates;
  const next=direction>0?dates.find(x=>x>d):dates.findLast(x=>x<d);
  if(next){$('date').value=next;invalidate();}
}
async function simulate(){
  if(!model||!newsroom)return;
  const date=selectedDay(),title=$('headline').value.trim(),excerpt=$('excerpt').value.trim();
  if(!date){$('date').setAttribute('aria-invalid','true');status('badDate',true);$('date').focus();return;}
  if(!title){$('headline').setAttribute('aria-invalid','true');status('missingTitle',true);$('headline').focus();return;}
  const id=++request;
  selected=templates.find(s=>s.date===date&&s.title===title&&s.excerpt===excerpt)?.id??'';
  endProgress();
  resetTrace();
  trace={date};
  flowStage='news';
  last=null;
  pending=true;
  phase='match';
  startedAt=performance.now();
  status('');
  refresh();
  clockHandle=setInterval(updateElapsed,500);
  function setPhase(next){
    if(id!==request)return;
    phase=next;
    flowStage=flowSteps[stageIndex[next]];
    renderProcess();
    renderAnalysis();
  }
  async function showComputedStep(){
    renderAnalysis();
    await nextPaint();
    return id===request;
  }
  try{
    await nextPaint();
    if(id!==request)return;
    const news=await newsroom.score(date,{title,excerpt},{
      onLexical:partial=>{
        if(id!==request)return;
        trace.news=partial;
        renderAnalysis();
      },
      onSemanticSource:setPhase,
    });
    if(id!==request)return;
    trace.news=news;
    if(!await showComputedStep())return;
    setPhase('experts');
    await nextPaint();
    if(id!==request)return;
    trace.after=model.expertStep(date,news.overrides);
    if(!await showComputedStep())return;
    setPhase('vote');
    await nextPaint();
    if(id!==request)return;
    trace.after=model.voteStep(trace.after);
    if(!await showComputedStep())return;
    setPhase('decide');
    await nextPaint();
    if(id!==request)return;
    trace.after={...trace.after,...model.decisionStep(trace.after)};
    if(!await showComputedStep())return;
    const replay=model.performance(date,news.overrides);
    trace.nextDecision=replay.nextDecision;
    last={...trace,before:model.run(date),performance:replay};
    flowStage='done';
    status(news.issue?'liveError':'',Boolean(news.issue));
  }catch(error){
    if(id===request){resetTrace();status('runFailed',true);console.error(error);}
  }finally{
    if(id===request){
      endProgress();refresh();
      if(last){
        const result=$('decision-body');
        result.classList.remove('just-completed');
        void result.offsetWidth;
        result.classList.add('just-completed');
      }
    }
  }
}
function loadSample(article){
  $('date').value=article.date;$('headline').value=article.title;$('excerpt').value=article.excerpt;
  $('date').removeAttribute('aria-invalid');$('headline').removeAttribute('aria-invalid');selected=article.id;simulate();
}
$('language').addEventListener('click',()=>{lang=lang==='zh'?'en':'zh';refresh();});
$('flow-replay').addEventListener('click',replaySteps);
$('ollama-cases').addEventListener('change',event=>{
  const article=templates.find(sample=>sample.id===event.target.value);
  if(article)loadSample(article);
});
$('custom-story').addEventListener('click',()=>{
  if(selected){$('headline').value='';$('excerpt').value='';invalidate();}
  $('headline').focus();
});
$('form').addEventListener('submit',e=>{e.preventDefault();simulate();});
['date','headline','excerpt'].forEach(id=>$(id).addEventListener('input',invalidate));
$('prev').addEventListener('click',()=>advance(-1));$('next').addEventListener('click',()=>advance(1));
try{
  [model,newsroom]=await Promise.all([loadModel(),loadNews()]);
  originalPerformance=model.performance();
  templates=newsroom.templates.filter(article=>model.dates.includes(article.date));
  $('date').min=model.dates[0];$('date').max=model.dates.at(-1);$('date').value=model.dates[0];
  $('fields').disabled=false;
  refresh();
  if(templates.length)loadSample(templates[0]);
}catch(error){
  status('failed',true);$('decision-body').textContent=t('failed');console.error(error);
}
