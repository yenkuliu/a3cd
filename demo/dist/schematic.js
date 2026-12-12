// A view of the dynamic expert policy's inference trace. Geometry and formatting never select an action.
const steps = ['news', 'experts', 'vote', 'decision'];
const policies = ['hybrid_a3cd', 'full', 'joint_soft', 'real_only', 'hybrid_ppo', 'buy_hold'];
const actions = ['0%', '50%', '100%'];
const words = {
  diagram: ['A3CD 動態專家運算架構', 'A3CD dynamic expert architecture'],
  news: ['新聞與市場輸入','News & market inputs'], experts: ['專家策略','Expert policies'],
  vote: ['動態加權投票','Dynamic voting'], decision: ['持股決策','Allocation'],
  article: ['新聞','News'], lexical: ['詞典','Dictionary'], semantic: ['Ollama','Ollama'],
  coverage: ['新聞覆蓋','Coverage'], market: ['行情與總經','Market & macro'],
  lexicalDefault: ['4 個分數','4 scores'], semanticDefault: ['3 個語意輸入','3 role inputs'],
  coverageDefault: ['篇數・時效・有無','Count · age · present'], marketDefault: ['18 個特徵','18 features'],
  prior: ['前次持股','Prior target'], weights: ['當日權重','Daily weights'], history: ['已結算交易','Settled trades'],
  sharpen: ['機率銳化','Sharpen'], mix: ['加權總和','Weighted sum'], votes: ['加權票重','Vote shares'],
  max: ['取最高票','Arg max'], target: ['目標持股','Target allocation'], fill: ['下個開盤','Next open'],
  hybrid_a3cd:['A3CD 基礎策略','Base A3CD'], full:['MetaTrader · Full','MetaTrader · Full'],
  joint_soft:['MetaTrader · Joint soft','MetaTrader · Joint soft'],real_only:['MetaTrader · Real only','MetaTrader · Real only'],
  hybrid_ppo:['Hybrid PPO','Hybrid PPO'],buy_hold:['買入持有','Buy & hold'],
};
const esc = value => String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
const rect=(x,y,w,h,cls,r=4,extra='')=>'<rect class="'+cls+'" x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" '+extra+'/>';
const line=(d,cls='sc-glyph')=>'<path class="'+cls+'" d="'+d+'"/>';
const txt=(x,y,s,cls='sc-label',anchor='start',extra='')=>'<text class="'+cls+'" x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" '+extra+'>'+esc(s)+'</text>';
const dot=(x,y,r=2.3)=>'<circle class="sc-junction" cx="'+x+'" cy="'+y+'" r="'+r+'"/>';
const fmt=n=>Number.isFinite(n)?String(n):'—';
const allocation=n=>Number.isFinite(n)?(n*100)+'%':'—';
let sequence = 0;

function buildDiagram(narrow,lang,id,panelId) {
  const en=lang==='en', t=key=>words[key][en?1:0];
  const parts=Object.fromEntries(steps.map(k=>[k,[]])), links=[];
  const bounds=narrow
    ? [[3,3,334,171],[3,187,334,216],[3,417,334,177],[3,609,334,128]]
    : [[3,5,242,296],[265,5,247,296],[533,5,318,296],[873,5,203,296]];
  function wire(step,points,branch='',arrow=true) {
    const [first,...rest]=points;
    const d='M'+first.join(' ')+rest.map(([x,y])=>'L'+x+' '+y).join('');
    let tip='';
    if(arrow){
      const [x,y]=points.at(-1), [px,py]=points.at(-2);
      const dx=Math.sign(x-px),dy=Math.sign(y-py);
      const bx=x-5*dx, by=y-5*dy;
      tip=line('M'+x+' '+y+'L'+(bx+2.5*dy)+' '+(by-2.5*dx)+'L'+(bx-2.5*dy)+' '+(by+2.5*dx)+'Z','sc-arrow');
    }
    links.push('<g class="sc-link" data-step="'+step+'" data-branch="'+branch+'" pointer-events="none">'+line(d,'sc-wire')+line(d,'sc-travel')+tip+'</g>');
  }
  function input(key,x,y,w,h){
    parts.news.push('<g class="sc-part" data-part="'+key+'">'+rect(x,y,w,h,key==='market'?'sc-fixed':'sc-node')+
      txt(x+8,y+h*.43,t(key))+
      txt(x+8,y+h*.8,t(key+'Default'),'sc-small','start','data-metric="'+key+'"')+'</g>');
  }
  function paper(x,y) {
    parts.news.push(line('M'+(x+4)+' '+(y-4)+'v-2h19l6 6v21','sc-glyph')+
      line('M'+x+' '+y+'h19l6 6v23H'+x+'Z M'+(x+18)+' '+y+'v7h7 M'+(x+5)+' '+(y+12)+'h15 M'+(x+5)+' '+(y+17)+'h15 M'+(x+5)+' '+(y+22)+'h9','sc-glyph')+
      txt(x+12,y+44,t('article'),'sc-small','middle'));
  }
  function expert(key,x,cy,w){
    const bx=x+w-(narrow?24:33);
    const name=narrow && ['full','joint_soft','real_only'].includes(key)?t(key).replace('MetaTrader','MT'):t(key);
    const label=key==='buy_hold'?name+' · [0,0,1]':name;
    const mini=[0,1,2].map((_,i)=>rect(bx+i*7,cy-7,4.3,14,'sc-rail',1)+
      rect(bx+i*7,cy+7,4.3,0,'sc-bar',.8,'data-expert-bar="'+key+':'+i+'" data-base="'+(cy+7)+'"')).join('');
    parts.experts.push('<g class="sc-policy" data-expert="'+key+'"><title data-policy-title="'+key+'">'+esc(t(key))+'</title>'+
      rect(x,cy-12.5,w,25,key==='buy_hold'?'sc-fixed':'sc-node')+txt(x+7,cy+4,label,'sc-label')+mini+'</g>');
  }
  function box(owner,key,x,y,w,h,cls='sc-node'){
    parts[owner].push(rect(x,y,w,h,cls)+txt(x+w/2,y+h/2+4,t(key),'sc-label','middle'));
  }
  function sigma(cx,cy){
    parts.vote.push('<circle class="sc-node" cx="'+cx+'" cy="'+cy+'" r="14"/>'+
      txt(cx,cy+5,'Σ','sc-heading','middle')+'<title>'+esc(t('mix'))+'</title>');
  }
  function voteBars(x,y,w,gap) {
    const h=gap*3+22, barW=w-82;
    parts.vote.push(rect(x,y,w,h,'sc-node')+txt(x+w/2,y+16,t('votes'),'sc-small','middle'));
    actions.forEach((s,i)=>{
      const cy=y+31+i*gap;
      parts.vote.push(txt(x+5,cy,s,'sc-small')+rect(x+43,cy-6,barW,4,'sc-bar-bg',2)+
        rect(x+43,cy-6,0,4,'sc-bar',2,'data-aggregate="'+i+'" data-width="'+barW+'"')+
        txt(x+w-5,cy,'—','sc-number','end','data-share="'+i+'"'));
    });
  }
  function targetBox(x,y,w,h){
    parts.decision.push(rect(x,y,w,h,'sc-output',7)+txt(x+w/2,y+h*.38,t('target'),'sc-small','middle')+
      txt(x+w/2,y+h*.77,'—','sc-target','middle','data-metric="target"'));
  }
  if (!narrow) {
    paper(24,97);
    input('lexical',86,45,113,40); input('semantic',86,97,113,40);
    input('coverage',86,149,113,40); input('market',24,209,175,40);
    wire('news',[[50,113],[66,113]],'article',false);
    for(const [key,cy] of [['lexical',65],['semantic',117],['coverage',169]]){
      wire('news',[[66,113],[66,cy],[86,cy]],key);
      wire('news',[[199,cy],[219,cy],[219,139]],key,false);
    }
    wire('experts',[[199,229],[219,229],[219,139]],'market',false);
    parts.news.push(dot(66,113),dot(219,139));
    const ey=[63,100,136,172,208,269];
    wire('experts',[[219,139],[282,139]],'state',false);
    wire('experts',[[282,63],[282,208]],'state',false);
    policies.forEach((key,i)=>{
      expert(key,297,ey[i],195);
      if(i<5) wire('experts',[[282,ey[i]],[297,ey[i]]],'state');
      if(i>0 && i<5)wire('vote',[[492,ey[i]],[521,ey[i]]],'other',false);
    });
    parts.experts.push(dot(282,139),txt(306,241,t('prior')+' · —','sc-small','start','data-metric="prior"'));
    wire('experts',[[300,237],[282,237],[282,208]],'prior');
    wire('vote',[[492,63],[690,63],[690,125]],'base');
    wire('vote',[[521,100],[521,208]],'other',false);
    wire('vote',[[521,139],[551,139]],'other');
    box('vote','sharpen',551,122,92,34);
    wire('vote',[[643,139],[676,139]],'other');
    wire('vote',[[492,269],[526,269],[526,191],[681,191],[681,150]],'fixed');
    sigma(690,139);
    box('vote','history',547,244,102,34,'sc-fixed');
    box('vote','weights',675,244,99,34,'sc-fixed');
    wire('vote',[[649,261],[675,261]],'history');
    wire('vote',[[724,244],[724,200],[700,200],[700,150]],'history');
    wire('vote',[[704,139],[731,139]],'total');
    voteBars(731,86,112,29);
    box('decision','max',895,106,159,40);
    wire('decision',[[843,139],[862,139],[862,126],[895,126]],'argmax');
    wire('decision',[[974,146],[974,171]],'argmax');
    targetBox(895,171,159,53);
    wire('decision',[[974,224],[974,245]],'fill');
    parts.decision.push(txt(974,260,t('fill'),'sc-small','middle'),txt(974,278,'—','sc-number','middle','data-metric="entry"'));
  } else {
    paper(16,70);
    input('lexical',69,34,109,33); input('semantic',69,75,109,33);
    input('coverage',69,116,109,33); input('market',216,36,108,36);
    wire('news',[[42,86],[53,86]],'article',false);
    for(const [key,cy] of [['lexical',50],['semantic',91],['coverage',132]]){
      wire('news',[[53,86],[53,cy],[69,cy]],key);
      wire('news',[[178,cy],[195,cy],[195,102]],key,false);
    }
    wire('experts',[[216,55],[195,55],[195,102]],'market',false);
    parts.news.push(dot(53,86),dot(195,102));
    wire('experts',[[195,102],[251,102],[251,157],[8,157],[8,221],[15,221],[15,335]],'state',false);
    const ey=[228,255,282,309,336,381];
    policies.forEach((key,i)=>{
      expert(key,32,ey[i],169);
      if(i<5)wire('experts',[[15,ey[i]],[32,ey[i]]],'state');
      if(i>0)wire('vote',[[201,ey[i]],[219,ey[i]]],i===5?'fixed':'other',false);
    });
    parts.experts.push(txt(37,360,t('prior')+' · —','sc-small','start','data-metric="prior"'));
    wire('experts',[[31,356],[15,356],[15,335]],'prior');
    wire('vote',[[201,228],[310,228],[310,477],[286,477]],'base');
    // All nonincumbent outputs enter sharpening. The one-hot fixed policy is invariant.
    wire('vote',[[219,255],[219,461]],'other');
    box('vote','sharpen',145,461,92,32);
    wire('vote',[[237,477],[258,477]],'other');
    sigma(272,477);
    box('vote','history',14,529,108,32,'sc-fixed');
    box('vote','weights',14,457,108,32,'sc-fixed');
    wire('vote',[[68,529],[68,489]],'history');
    wire('vote',[[122,473],[134,473],[134,506],[269,506],[269,491]],'history');
    wire('vote',[[283,486],[297,486],[297,526]],'total');
    voteBars(155,526,163,15);
    wire('decision',[[318,556],[330,556],[330,600],[9,600],[9,660],[53,660]],'argmax');
    box('decision','max',53,643,78,34);
    wire('decision',[[131,660],[148,660]],'argmax');
    targetBox(148,636,173,50);
    wire('decision',[[236,686],[236,699]],'fill');
    parts.decision.push(txt(236,713,t('fill'),'sc-small','middle'),txt(236,728,'—','sc-number','middle','data-metric="entry"'));
  }
  const regions=steps.map((key,i)=>{
    const [x,y,w,h]=bounds[i];
    return '<g class="sc-region" id="'+id+'-'+key+'" role="tab" aria-label="'+esc(t(key))+'" '+
      (panelId?'aria-controls="'+esc(panelId)+'" ':'')+'tabindex="-1" data-step="'+key+'" data-flow-step="'+key+'">'+
      rect(x,y,w,h,'sc-region-bg',8)+txt(x+13,y+21,t(key),'sc-heading')+parts[key].join('')+'</g>';
  });
  const size=narrow?'0 0 340 740':'0 0 1080 306';
  return '<svg xmlns="http://www.w3.org/2000/svg" class="sc-diagram" viewBox="'+size+'" data-layout="'+(narrow?'narrow':'wide')+
    '" role="tablist" aria-label="'+esc(t('diagram'))+'" aria-orientation="'+(narrow?'vertical':'horizontal')+'">'+regions.join('')+links.join('')+'</svg>';
}

export function createSchematic(root,onSelect){
  const media=window.matchMedia('(max-width: 850px)');
  const fallbackId='schematic-'+(++sequence);
  let options={}, geometry='', nodes=[], wires=[], attributes={};
  root.classList.add('model-schematic');
  function update(next=options){
    options=next;
    const {lang='zh',active='news',stage='idle',phase='',trace={},playing=false,paused=false,panelId='',expertName}=options;
    const en=lang==='en', narrow=media.matches, id=panelId || fallbackId;
    const t=key=>words[key][en?1:0];
    const key=[lang,narrow,panelId].join('/');
    if(geometry!==key){
      const oldFocus=root.contains(document.activeElement)?document.activeElement.closest('[data-flow-step]')?.dataset.flowStep:null;
      root.innerHTML=buildDiagram(narrow,lang,id,panelId);
      nodes=[...root.querySelectorAll('.sc-region')]; wires=[...root.querySelectorAll('.sc-link')];
      attributes=Object.fromEntries(['metric','expert-bar','share','aggregate','policy-title','expert','part'].map(k=>[k,[...root.querySelectorAll('[data-'+k+']')]]));
      geometry=key;
      if(oldFocus)root.querySelector('[data-flow-step="'+oldFocus+'"]')?.focus({preventScroll:true});
    }
    const running=steps.includes(stage)?stage:playing?active:null;
    const lit=stage==='idle'?null:active;
    const selectedStage=steps.includes(active)?active:'news';
    for(const region of nodes){
      const step=region.dataset.flowStep;
      region.setAttribute('aria-selected',String(step===selectedStage));
      region.setAttribute('tabindex',step===selectedStage?'0':'-1');
      if(step===running)region.setAttribute('aria-current','step');else region.removeAttribute('aria-current');
      region.dataset.active=String(step===lit); region.dataset.running=String(step===running);
    }
    const focus=options.newsFocus;
    for(const wire of wires){
      const {step,branch:path}=wire.dataset;
      const targeted=!focus || step!=='news' || path==='article'||path===focus||(focus==='lexical' && path==='coverage');
      wire.dataset.active=String(step===lit && targeted);
      wire.dataset.running=String(step===running && targeted && !(phase==='masked' && path==='semantic'));
    }
    for(const part of attributes.part)part.dataset.focus=String(part.dataset.part===focus);
    const progressIndex=(playing||paused)?steps.indexOf(active):3;
    const news=trace?.news, policy=trace?.after;
    const expertVotes=progressIndex>=1?policy?.experts:null;
    const shares=progressIndex>=2?policy?.votes:null;
    const targetReady=progressIndex>=3 && Number.isFinite(policy?.target);
    for(const item of attributes.expert){
      item.dataset.selected=String(active==='experts' && item.dataset.expert===expertName);
    }
    const vals={...Object.fromEntries(['lexical','semantic','coverage','market'].map(k=>[k,t(k+'Default')])),
      prior:t('prior')+' · '+allocation(progressIndex>=1?policy?.prior:null),
      target:targetReady?allocation(policy.target):'—',
      entry:targetReady?policy.trade?.entryDate??'—':'—'};
    if(news?.lex){
      const scores=Object.values(news.lex);
      const count=scores.filter(value=>value!==0).length;
      vals.lexical=en?count+'/'+scores.length+' nonzero':count+'／'+scores.length+' 項非零';
    }
    if(news?.roles && !(focus==='lexical' && (playing||paused))){
      vals.semantic=news.source==='masked'?(en?'Masked · 0':'遮蔽 · 0'):
        (en?'Evidence ':'證據 ')+fmt(news.roles.evidence);
    }
    if(Number.isFinite(news?.count))vals.coverage=news.count+(en?(news.count===1?' story':' stories'):' 篇');
    for(const item of attributes.metric)item.textContent=vals[item.dataset.metric];
    for(const item of attributes['policy-title']){
      const name=item.dataset.policyTitle, votes=expertVotes?.find(e=>e.name===name)?.votes;
      item.textContent=t(name)+(votes?' · '+votes.map((p,i)=>actions[i]+' = '+(p*100).toFixed(2)+'%').join(', '):'');
    }
    for(const bar of attributes['expert-bar']){
      const [name,k]=bar.dataset.expertBar.split(':');
      const v=expertVotes?.find(e=>e.name===name)?.votes[k];
      const h=Number.isFinite(v)?v*14:0;
      bar.setAttribute('y',Number(bar.dataset.base)-h);bar.setAttribute('height',h);
    }
    const best=shares?.indexOf(Math.max(...shares));
    const ranked=shares?[...shares].sort((a,b)=>b-a):[];
    const margin=(ranked[0]-ranked[1])*100;
    const decimals=margin>0?Math.max(1,Math.min(4,Math.ceil(-Math.log10(margin)))):1;
    for(const value of attributes.share){
      const i=Number(value.dataset.share);
      value.textContent=shares?(shares[i]*100).toFixed(decimals)+'%':'—';
      value.dataset.winner=String(best===i);
    }
    for(const bar of attributes.aggregate){
      const i=Number(bar.dataset.aggregate);
      bar.setAttribute('width',(shares?.[i]??0)*Number(bar.dataset.width));
      bar.dataset.winner=String(best===i);
    }
  }
  root.addEventListener('click',event=>{
    const region=event.target.closest('[data-flow-step]');
    if(region){
      const part=event.target.closest('[data-part]')?.dataset.part;
      onSelect(region.dataset.flowStep,event.target.closest('[data-expert]')?.dataset.expert,
        part==='lexical'||part==='semantic'?part:null);
    }
  });
  root.addEventListener('keydown',event=>{
    const region=event.target.closest('[data-flow-step]');
    if(!region)return;
    const i=steps.indexOf(region.dataset.flowStep);
    const moves={ArrowLeft:(i+3)%4,ArrowUp:(i+3)%4,ArrowRight:(i+1)%4,ArrowDown:(i+1)%4,Home:0,End:3};
    if(Object.hasOwn(moves,event.key)){
      event.preventDefault(); const dest=moves[event.key]; nodes[dest].focus();onSelect(steps[dest]);
    } else if(event.key===' '||event.key==='Enter'){
      event.preventDefault();onSelect(steps[i]);
    }
  });
  media.addEventListener('change',()=>update());
  update();
  return {update};
}
