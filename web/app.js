const $=id=>document.getElementById(id);
const copy={
 preview:['INDEPENDENT OPEN-SOURCE RESEARCH PREVIEW','独立开源研究预览'],
 subtitle:['Ask your own questions. Compare only the answers you provide. English · 中文 · Local inference.','自由定义问题，只在你提供的答案之间比较。English · 中文 · 本地推理。'],
 attribution:["Inspired by TypeSafe’s Jev. An independent open-source alternative project, not affiliated with or endorsed by TypeSafe. This is not Jev’s code or weights.",'受 TypeSafe 的 Jev 启发的独立开源替代项目，与 TypeSafe 无关联，未经其背书；不包含 Jev 的代码或权重。'],
 api:['API documentation ↗','API 文档 ↗'],context:['01　Context','01　输入资料'],questions:['02　Questions','02　定义问题'],decisions:['03　Decisions','03　模型判断'],add:['＋ Add question','＋ 添加问题'],export:['Export JSON ↓','导出 JSON ↓'],zhExample:['Chinese example','中文示例'],enExample:['English example','英文示例'],metrics:['Model and bilingual evaluation','模型信息与双语评测'],footer:['OPEN JEV · LOCAL INFERENCE · RESEARCH PREVIEW','OPEN JEV · 本地推理 · 研究预览'],independent:['Independent project · No TypeSafe affiliation','独立项目 · 与 TypeSafe 无关联'],
 modelNote:['Current default: frozen Qwen3-4B-Instruct-2507 (MLX 8-bit / PyTorch). No project-specific training. Supports Base, shared-prefix KV + 2-pass debiasing + dynamic calibration, and entropy-gated System 2 short thinking.','当前默认：冻结的 Qwen3-4B-Instruct-2507（MLX 8 位 / PyTorch）。未在本项目训练；支持单轮基线、共享前缀 KV + 双轮去偏 + 动态校准，以及熵门控 System 2 短思考。'],
 modeLabel:['Inference mode','推理模式'],
 modeBaseHint:['Base: single-pass uncalibrated baseline over your candidates.','Base：单轮未校准基线，直接在候选答案间归一化。'],
 modeKvHint:['KV + Debias + DynCal: shared-prefix KV reuse, 2-pass permutation debiasing, and dynamic temperature calibration.','KV + Debias + DynCal：共享前缀 KV 复用 + 双轮排列去偏 + 动态温度校准。'],
 modeAdaptHint:['Adaptive + DynCal: adds entropy-gated System 2 short thinking on uncertain items before dynamic calibration.','Adaptive + DynCal：在共享前缀 KV、双轮去偏与动态校准基础上，对高不确定题目叠加熵门控 System 2 短思考。'],
 limit:['2–8 options per question · Full input ≤ 4096 tokens/question · Up to 16 questions in this UI','每题 2–8 个候选 · 每题完整输入最多 4096 tokens · 网页最多 16 题'],
 run:['Run decisions →','运行判断 →'],running:['Computing…','模型计算中…'],empty:['Enter context and questions, then run. No preset predictions are displayed.','填写资料和问题后运行；这里不展示预设预测。'],changed:['Inputs changed. Run again to see matching results.','输入已更改，请重新运行以查看匹配的结果。'],failed:['The request did not complete. Check the input or model status.','计算未完成，请检查输入或模型状态。'],
 qPlaceholder:['Describe your question','用自然语言描述问题'],qLabel:['Question','问题'],type:['Question type','问题类型'],remove:['Remove','移除'],option:['Candidate','候选'],description:['Candidate answer description','候选答案说明'],addOption:['＋ Add answer','＋ 候选答案'],removeOption:['Remove answer','移除候选'],binary:['The first candidate is the positive option; its probability is also returned separately.','第一个候选为正例；另外返回它在候选集合内的概率。'],
 probability:['Relative probabilities over your supplied candidates only. No extra option is added. These scores have not been calibrated to empirical accuracy.','仅在你提供的候选集合内归一化，不增加其他选项。当前分数尚未对实际准确率进行校准。'],
 probabilityCalibrated:['Relative probabilities over your supplied candidates only. Dynamically temperature-calibrated while preserving candidate ranking.','仅在你提供的候选集合内归一化，经动态温度校准且保持候选排序不变。'],
 connected:['Frozen instruction baseline','冻结通用指令对照'],connecting:['Connecting…','正在连接…'],unavailable:['Model unavailable','模型未加载'],legacy:['Legacy shared-state experiment: known generalization failures.','旧版共享资料实验模型：存在已知泛化失败。'],quality:['Research preview: broad generalization acceptance is pending.','研究预览：尚未完成广泛泛化验收。'],
 dev:['Fixed development challenge','固定开发挑战'],reading:['Belebele reading subset','Belebele 阅读子集'],families:['source families','资料族'],devNote:['Development diagnostics, not an independent acceptance test. Language views share source families.','开发诊断，不是独立验收测试。不同语言视图共享资料族。'],readingNote:['32 public passages with four language views. Not used for project training or tuning; foundation-model pretraining overlap is unknown. Not the full benchmark.','32 篇公开资料的四种语言视图。未用于本项目训练或调参；是否进入底座预训练未知，不代表完整基准。'],
 group:['Group','分组'],n:['Judgments','判断数'],accuracy:['Accuracy','准确率'],noReport:['No evaluation report matched to the active model. Historical results are documented in README.','没有与当前模型匹配的评测报告；历史结果见 README。'],weights:['source revision','源权重版本'],questionCount:['questions','个问题']
};
const MODES=['base','kv-debias+dyncal','adaptive-think+dyncal'];
const MODE_META={
 'base':{label:'Base',hint:'modeBaseHint'},
 'kv-debias+dyncal':{label:'KV + Debias + DynCal',hint:'modeKvHint'},
 'adaptive-think+dyncal':{label:'Adaptive + DynCal',hint:'modeAdaptHint'}
};
const urlMode=new URLSearchParams(location.search).get('mode');
let lang='en',mode=MODES.includes(urlMode)?urlMode:'base',questions=[],last=null,lastPayload=null,running=false,inputVersion=0,statusData=null,evidence={},resultState='empty';
const t=k=>copy[k]?.[lang==='zh'?1:0]??k;
function el(tag,props={},text){const x=document.createElement(tag);Object.assign(x,props);if(text!==undefined)x.textContent=text;return x;}
function invalidateResults(){inputVersion++;last=null;lastPayload=null;resultState='changed';renderResults();}
$('state').addEventListener('input',invalidateResults);
$('questions').addEventListener('input',invalidateResults);
$('questions').addEventListener('change',invalidateResults);
function renderQuestions(){
 $('questions').replaceChildren();
 questions.forEach((q,index)=>{
  const box=el('div',{className:'question'}),top=el('div',{className:'q-top'});
  const input=el('input',{value:q.question,placeholder:t('qPlaceholder'),ariaLabel:t('qLabel')});input.oninput=()=>q.question=input.value;top.append(input);
  const select=el('select',{ariaLabel:t('type')});['choice','binary'].forEach(type=>select.append(el('option',{value:type,selected:q.type===type},type)));
  select.onchange=()=>{q.type=select.value;if(q.type==='binary')q.options=q.options.slice(0,2);invalidateResults();renderQuestions()};top.append(select);
  const remove=el('button',{className:'quiet remove',ariaLabel:t('remove')},t('remove'));remove.onclick=()=>{questions.splice(index,1);invalidateResults();renderQuestions()};top.append(remove);box.append(top);
  q.options.forEach((o,i)=>{const row=el('div',{className:'option'});row.append(el('label',{},String(i+1).padStart(2,'0')));const d=el('input',{className:'desc',value:o.description,ariaLabel:`${t('option')} ${i+1}`,placeholder:t('description')});d.oninput=()=>o.description=d.value;row.append(d);
   if(q.options.length>2){const b=el('button',{className:'quiet',ariaLabel:t('removeOption')},'×');b.onclick=()=>{q.options.splice(i,1);invalidateResults();renderQuestions()};row.append(b)}box.append(row)});
  if(q.options.length<8&&q.type!=='binary'){const b=el('button',{className:'quiet add-option'},t('addOption'));b.onclick=()=>{q.options.push({id:crypto.randomUUID(),description:''});invalidateResults();renderQuestions()};box.append(b)}
  if(q.type==='binary')box.append(el('p',{className:'note'},t('binary')));$('questions').append(box);
 });$('add').disabled=questions.length>=16;
}
function example(language){const zh=language==='zh';$('state').value=zh?'仓库记录：包裹 A17 已于周二到达上海，预计周四送达杭州。收件人希望放在前台，不要打电话。':'Warehouse record: Parcel A17 arrived in Shanghai on Tuesday and is expected in Hangzhou on Thursday. The recipient requests delivery to reception and asks not to be called.';
 questions=[{id:'arrival',type:'choice',question:zh?'包裹预计什么时候送达？':'When is the parcel expected to arrive?',options:(zh?['周二','周四']:['Tuesday','Thursday']).map((description,i)=>({id:String(i),description}))},{id:'contact',type:'binary',question:zh?'收件人是否要求电话联系？':'Does the recipient request a phone call?',options:[{id:'yes',description:zh?'是':'Yes'},{id:'no',description:zh?'否':'No'}]}];invalidateResults();renderQuestions();}
function isModeSupported(m){if(!statusData)return true;return Array.isArray(statusData.supported_modes)?statusData.supported_modes.includes(m):m==='base';}
function renderModes(){
 const group=$('modeGroup');if(!group)return;
 group.querySelectorAll('[data-mode]').forEach(btn=>{
  const m=btn.dataset.mode,supported=isModeSupported(m),active=m===mode;
  btn.disabled=!supported;
  btn.classList.toggle('active',active);
  btn.setAttribute('aria-checked',String(active));
 });
 $('modeHint').textContent=t(MODE_META[mode]?.hint||'modeBaseHint');
}
function setMode(nextMode,invalidate=true){
 if(!MODES.includes(nextMode))return;
 if(statusData&&!isModeSupported(nextMode))return;
 mode=nextMode;
 renderModes();
 if(invalidate)invalidateResults();
}
function renderResults(){
 $('export').disabled=!last;$('results').replaceChildren();$('timing').textContent='';
 if(!last){$('results').append(el('p',{className:'note'},t(resultState)));return;}
 last.results.forEach((r,i)=>{
  const q=lastPayload.questions[i],box=el('div',{className:'result'}),activeMode=r.mode||last.mode||mode;
  box.append(el('h3',{},q.question));
  const meta=el('div',{className:'result-meta'});
  meta.append(el('span',{className:'meta-pill'},MODE_META[activeMode]?.label||activeMode));
  if(typeof r.temperature==='number')meta.append(el('span',{className:'meta-pill'},`T=${r.temperature.toFixed(2)}`));
  if(typeof r.perm_tv_distance==='number')meta.append(el('span',{className:'meta-pill'},`TV=${r.perm_tv_distance.toFixed(3)}`));
  if(r.escalated)meta.append(el('span',{className:'meta-pill system2'},`System 2 · ${r.thinking_tokens??0} tok`));
  box.append(meta);
  q.options.forEach(o=>{const p=r.probabilities[o.id],row=el('div',{className:'prob-row '+(o.id===r.choice?'winner':'')}),label=el('div',{className:'prob-label'});label.append(el('span',{},o.description),el('strong',{},`${(p*100).toFixed(1)}%`));const bar=el('div',{className:'bar'}),fill=el('div',{className:'fill'});fill.style.width=`${p*100}%`;bar.append(fill);row.append(label,bar);box.append(row)});
  box.append(el('p',{className:'note'},t(activeMode==='base'?'probability':'probabilityCalibrated')));
  $('results').append(box);
 });
 const timingMode=last.mode||mode;
 $('timing').textContent=`${timingMode} · ${last.elapsed_ms.toFixed(0)} ms · ${last.device.toUpperCase()}${last.implementation==='mlx-int8-v1'?' · 8-bit':''} · ${last.results.length} ${t('questionCount')} · ${t('weights')} ${(last.checkpoint_sha256||last.model_revision||'unknown').slice(0,8)}`;
}
function renderStatus(){const s=statusData;if(s&&!isModeSupported(mode))mode='base';renderModes();$('status').textContent=s?(s.ready?`● ${s.engine||s.device} · ${t('quality')}`:t('unavailable')):t('connecting');$('activeModel').textContent=s?.ready?(s.status==='instruction_baseline'?`${s.model_repo} · ${s.engine||s.device} · ${t('connected')}`:t('legacy')):t(s?'unavailable':'connecting');$('run').disabled=running||!s?.ready;$('run').textContent=t(running?'running':'run');}
function renderReport(){
 $('report').replaceChildren(el('p',{className:'note'},t('quality')));
 let matched=false;
 for(const [key,label] of [['generalization','dev'],['reading','reading']]){const r=evidence[key];if(!r?.n)continue;matched=true;
  const panel=el('div');panel.append(el('h3',{},`${t(label)}: ${r.correct}/${r.n} (${(100*r.correct/r.n).toFixed(1)}%)`),el('p',{className:'note'},`${r.family_count} ${t('families')}. ${t(key==='reading'?'readingNote':'devNote')}`));
  const table=el('table'),head=el('tr');['group','n','accuracy'].forEach(k=>head.append(el('th',{},t(k))));table.append(head);Object.entries(r.groups||{}).forEach(([name,v])=>{const row=el('tr');[name,v.n,`${(100*v.accuracy).toFixed(1)}%`].forEach(x=>row.append(el('td',{},String(x))));table.append(row)});panel.append(table);$('report').append(panel);
 }if(!matched)$('report').append(el('p',{className:'note'},t('noReport')));
}
function setLanguage(language){lang=language;document.documentElement.lang=lang==='zh'?'zh-CN':'en';document.title=lang==='zh'?'Open JEV · 本地概率决策':'Open JEV · Local probability decisions';document.querySelectorAll('[data-i18n]').forEach(x=>x.textContent=t(x.dataset.i18n));$('headline').replaceChildren(document.createTextNode(lang==='zh'?'你的资料。':'Your context.'),el('br'),el('span',{},lang==='zh'?'你的选项。':'Your choices.'));$('language').textContent=lang==='en'?'中文':'English';$('language').ariaLabel=lang==='en'?'Switch to Chinese':'切换至英文';$('readme').href=lang==='zh'?'/static/docs/README.zh-CN.html':'/static/docs/README.html';$('readme').textContent=lang==='zh'?'中文 README ↗':'README ↗';$('modelNote').textContent=t('modelNote');$('inputLimit').textContent=t('limit');$('state').placeholder=lang==='zh'?'粘贴需要判断的资料…':'Paste the context to evaluate…';renderModes();renderQuestions();renderResults();renderStatus();renderReport();}
$('modeGroup').querySelectorAll('[data-mode]').forEach(btn=>{btn.onclick=()=>{if(!btn.disabled&&btn.dataset.mode!==mode)setMode(btn.dataset.mode,true);};});
$('language').onclick=()=>setLanguage(lang==='en'?'zh':'en');
$('zhExample').onclick=()=>example('zh');$('enExample').onclick=()=>example('en');
$('add').onclick=()=>{if(questions.length>=16)return;questions.push({id:crypto.randomUUID(),type:'choice',question:'',options:[{id:'a',description:''},{id:'b',description:''}]});invalidateResults();renderQuestions()};
$('run').onclick=async()=>{if(running)return;running=true;last=null;lastPayload=null;resultState='running';$('error').textContent='';renderStatus();renderResults();const version=inputVersion,payload=structuredClone({state:$('state').value,mode,questions:questions.map(q=>({...q,...(q.type==='binary'?{positive_id:q.options[0].id}:{})}))});
 try{const response=await fetch('/decide',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}),body=await response.json();if(version!==inputVersion)return;if(!response.ok)throw Error(typeof body.detail==='string'?body.detail:JSON.stringify(body.detail));last=body;lastPayload=payload;renderResults();}catch(e){if(version===inputVersion){$('error').textContent=e.message;resultState='failed';renderResults();}}finally{running=false;renderStatus();}};
$('export').onclick=()=>{if(!last)return;const url=URL.createObjectURL(new Blob([JSON.stringify(last,null,2)],{type:'application/json'})),a=el('a',{href:url,download:'openjev-decisions.json'});a.click();URL.revokeObjectURL(url)};
async function init(){example('en');resultState='empty';setLanguage('en');try{const response=await fetch('/status');if(!response.ok)throw Error(`HTTP ${response.status}`);statusData=await response.json();renderStatus();if(!statusData.ready){$('error').textContent=statusData.error||t('unavailable');return;}await Promise.all(['generalization','reading'].map(async key=>{try{const r=await fetch('/'+key);if(r.ok)evidence[key]=await r.json();}catch{ /* Historical README evidence remains available when an endpoint fails. */ }}));renderReport();}catch(e){$('status').textContent=t('unavailable');$('error').textContent=e.message;}}
init();
