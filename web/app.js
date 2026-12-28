"use strict";
const $=id=>document.getElementById(id), fmt=(n,d=3)=>Number(n).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}), num=n=>Number(n);
let R; const numeric=["month","day_of_week","change_1","change_5","gap_ma7","gap_ma30","vol7","vol30"];
const metricKeys=["MAE","RMSE","MSE","MedAE","MAPE","sMAPE","R2","MASE","Bias","Return MAE","Return RMSE"];
const metricLabels={"MAE":"MAE (LKR)","RMSE":"RMSE (LKR)","MSE":"MSE (LKR²)","MedAE":"Median AE (LKR)","MAPE":"MAPE (%)","sMAPE":"sMAPE (%)","R2":"R²","MASE":"MASE","Bias":"Bias (LKR)","Return MAE":"Return MAE (pp)","Return RMSE":"Return RMSE (pp)"};
const models=["Extra Trees","Linear Regression","Persistence"];
function table(el,headers,rows){el.innerHTML='<thead><tr>'+headers.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody>'}
function kpis(el,items){el.innerHTML=items.map(([k,v,n])=>'<div class="kpi"><span>'+k+'</span><strong>'+v+'</strong><small>'+n+'</small></div>').join('')}
function bars(el,items,digits=5){let max=Math.max(...items.map(a=>Math.abs(a[1])),1e-12);el.innerHTML=items.map(([label,v])=>'<div class="bar-row"><span>'+label+'</span><div class="bar-track"><div class="bar-fill '+(v<0?'neg':'')+'" style="width:'+Math.max(0,100*Math.abs(v)/max)+'%"></div></div><span class="bar-value">'+fmt(v,digits)+'</span></div>').join('')}
function fillselect(el,values){el.innerHTML=values.map(c=>'<option>'+c+'</option>').join('');el.value='USD'}
function score(split,model){return R.scores.find(x=>x.split===split&&x.model===model)}
function draw(canvas,series,keys,colors,resid=false){
 const rect=canvas.getBoundingClientRect(),w=Math.max(rect.width,280),h=rect.height||250,ratio=devicePixelRatio||1;
 canvas.width=w*ratio;canvas.height=h*ratio;const ctx=canvas.getContext('2d');ctx.scale(ratio,ratio);
 const pad={l:65,r:14,t:13,b:34},pw=w-pad.l-pad.r,ph=h-pad.t-pad.b;
 let all=series.flatMap(x=>keys.map(k=>resid?x[k]-x.actual:x[k])),min=Math.min(...all),max=Math.max(...all);if(resid){let peak=Math.max(Math.abs(min),Math.abs(max),.00001);min=-peak;max=peak}if(max===min){min-=.001;max+=.001}const extra=(max-min)*.07;min-=extra;max+=extra;
 const X=i=>pad.l+i*pw/Math.max(series.length-1,1),Y=v=>pad.t+(max-v)*ph/(max-min);
 ctx.font='12px system-ui';ctx.strokeStyle='#dce5ea';ctx.fillStyle='#607689';ctx.textAlign='right';ctx.textBaseline='middle';
 for(let i=0;i<=4;i++){let value=min+(max-min)*i/4,y=Y(value);ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(w-pad.r,y);ctx.stroke();ctx.fillText(fmt(value,Math.abs(value)<10?3:1),pad.l-7,y)}
 ctx.textAlign='center';ctx.textBaseline='top';
 for(let i=0;i<=3;i++){let j=Math.round((series.length-1)*i/3);ctx.fillText(series[j].date.slice(0,7),X(j),h-24)}
 if(resid){ctx.strokeStyle='#8b9baa';ctx.setLineDash([4,4]);ctx.beginPath();ctx.moveTo(pad.l,Y(0));ctx.lineTo(w-pad.r,Y(0));ctx.stroke();ctx.setLineDash([])}
 keys.forEach((key,k)=>{ctx.strokeStyle=colors[k];ctx.lineWidth=k===0?1.8:1.2;ctx.beginPath();series.forEach((v,i)=>{const y=Y(resid?v[key]-v.actual:v[key]);i?ctx.lineTo(X(i),y):ctx.moveTo(X(i),y)});ctx.stroke()});
}
function graphs(){const s=R.series[$('chart-cur').value];draw($('trend'),s,['actual','extra','linear','persistence'],['#1d3455','#0b947b','#d18c3b','#8794a6']);draw($('residual'),s,['extra'],['#0b947b'],true)}
function loadExample(){const e=R.examples[$('currency').value];$('date').value=e.date;$('rate_lkr').value=e.rate_lkr;for(const k of numeric.filter(k=>!['month','day_of_week'].includes(k)))$(k).value=e[k]}
function collect(){
 let date=new Date($('date').value+'T00:00:00Z'),data={currency:$('currency').value,rate_lkr:num($('rate_lkr').value),month:date.getUTCMonth()+1,day_of_week:(date.getUTCDay()+6)%7};
 for(const k of numeric.filter(k=>!['month','day_of_week'].includes(k)))data[k]=num($(k).value);
 if(!Object.entries(data).filter(([k])=>k!=='currency').every(([,v])=>Number.isFinite(v))||data.rate_lkr<=0||data.day_of_week>4||data.vol7<0||data.vol30<0)throw Error('Use positive rate, nonnegative volatility, and a weekday observation date.');
 if(Object.entries(data).some(([k,v])=>!['currency','rate_lkr'].includes(k)&&Math.abs(v)>1000))throw Error('Historical feature values must be within ±1000%.');
 return data;
}
async function submit(e){if(e)e.preventDefault();$('error').textContent='';
 try{const data=collect();let out;
 const res=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});out=await res.json();if(!res.ok)throw Error(out.error||'Prediction failed.');
 $('pred-unit').textContent='LKR per 1 '+data.currency;$('prediction').textContent=fmt(out.extra,4);$('pred-change').textContent=(out.return>=0?'+':'')+fmt(out.return,5)+'% estimated change from current rate';
 $('pred-linear').textContent=fmt(out.linear,4);$('pred-naive').textContent=fmt(out.persistence,4);
 bars($('local'),out.effects.sort((a,b)=>Math.abs(b.delta)-Math.abs(a.delta)).map(x=>[R.feature_names[x.feature],x.delta]),6);
 }catch(err){$('error').textContent=err.message;$('prediction').textContent='—';$('pred-change').textContent='';$('pred-linear').textContent='—';$('pred-naive').textContent='—';$('local').innerHTML=''}}
async function init(){
 try{R=await fetch('/results.json').then(r=>{if(!r.ok)throw Error('Results unavailable');return r.json()});const info=R.dataset;
 const check=await fetch('/api/status').then(r=>r.json());if(!check.pickle_loaded)throw Error('The trained pickle is not loaded.');
 kpis($('summary'),[['ML-ready rows',info.clean_rows.toLocaleString(),'One CSV dataset'],['Currencies',info.currencies.length,'AUD · CAD · EUR · GBP · INR · JPY · SGD · USD'],['Historical period','10 years','2016–2025'],['Forecast horizon','1 step','Next source observation']]);
 $('currencies').innerHTML=info.currencies.map(x=>'<span>'+x+'</span>').join('');
 $('quality').innerHTML='<table><tbody>'+[['Input rows',info.input_rows],['Missing rows removed',info.missing_rows_removed],['Duplicates removed',info.duplicates_removed],['Invalid rows removed',info.invalid_rows_removed],['Target consistency checks',info.target_cross_checks],['Final rows',info.clean_rows]].map(r=>'<tr><td>'+r[0]+'</td><td>'+r[1].toLocaleString()+'</td></tr>').join('')+'</tbody></table>';
 $('split').innerHTML='<div class="progress">'+Object.values(R.splits).map(s=>'<span style="flex:'+s.rows+'"></span>').join('')+'</div><table><tbody>'+Object.entries(R.splits).map(([k,s])=>'<tr><td>'+k+'</td><td>'+s.rows.toLocaleString()+'<br><span class="tiny">'+s.from+' – '+s.to+'</span></td></tr>').join('')+'</tbody></table>';
 const t=document.createElement('table');$('tuning').append(t);table(t,['Max depth','Min samples/leaf','Validation return MAE (pp)','Selected'],R.tuning.map(x=>[x.max_depth??'Unlimited',x.min_samples_leaf,fmt(x.validation_return_mae,6),x.max_depth===R.selected.max_depth&&x.min_samples_leaf===R.selected.min_samples_leaf?'Yes':'—']));
 const extra=score('Test','Extra Trees'),lin=score('Test','Linear Regression'),naive=score('Test','Persistence');
 kpis($('eval-kpis'),[['Extra Trees MAE',fmt(extra.MAE,4),'LKR per unit'],['Extra Trees RMSE',fmt(extra.RMSE,4),'LKR per unit'],['Extra Trees MAPE',fmt(extra.MAPE,4)+'%','Relative error'],['vs linear MAE',fmt(100*(lin.MAE-extra.MAE)/lin.MAE,2)+'%','Lower MAE']]);
 table($('metric-table'),['Metric',...models],metricKeys.map(k=>[metricLabels[k],...models.map(m=>fmt(score('Test',m)[k],k==='R2'?6:5))]));
 $('interpretation').textContent='Extra Trees slightly improves MAE and RMSE over Linear Regression. Persistence has a slightly lower MAE ('+fmt(naive.MAE,5)+' vs '+fmt(extra.MAE,5)+') and a slightly higher RMSE. There is no convincing improvement over the no-change benchmark. Pooled R² is high partly because currency levels vary greatly.';
 table($('percurrency'),['Currency','Extra Trees MAE','Linear MAE','Persistence MAE','Extra Trees MAPE (%)'],info.currencies.map(c=>{const find=m=>R.per_currency.find(r=>r.currency===c&&r.model===m);return [c,...models.map(m=>fmt(find(m).MAE,5)),fmt(find('Extra Trees').MAPE,4)]}));
 table($('validation'),['Model','MAE','RMSE','MAPE (%)','Return MAE (pp)'],models.map(m=>{const r=score('Validation',m);return [m,...['MAE','RMSE','MAPE','Return MAE'].map(k=>fmt(r[k],5))]}));
 const defs={'MAE':'Mean absolute prediction error; easy to interpret in LKR.','MSE':'Mean squared error; penalizes large mistakes.','RMSE':'Square root of MSE, expressed in LKR.','Median AE':'Median absolute error; robust to unusual errors.','MAPE':'Mean absolute percentage error relative to actual rate.','sMAPE':'Symmetric percentage error using the mean absolute actual and predicted rate.','R²':'Fraction of variance explained; high pooled R² can reflect very different currency scales.','MASE':'MAE scaled by the currency-specific training persistence MAE; compare alongside same-test persistence.','Bias':'Mean signed prediction error: positive means overestimation.','Return MAE / RMSE':'Errors of forecast percentage change in percentage points (pp).'};
 $('definitions').innerHTML=Object.entries(defs).map(([k,v])=>'<p><strong>'+k+':</strong> '+v+'</p>').join('');
 bars($('importance'),R.importance.map(x=>[x.label,x.importance]),6);
 $('xai-note').textContent=R.importance[0].label+' ranks first, but the increases in return MAE are very small. This suggests weak incremental predictive information, not a strong causal relationship.';
 fillselect($('chart-cur'),info.currencies);fillselect($('currency'),info.currencies);
 $('inputs').innerHTML=numeric.filter(k=>!['month','day_of_week'].includes(k)).map(k=>'<label>'+R.feature_names[k]+'<input id="'+k+'" type="number" step="any" required '+(k.startsWith('vol')?'min="0"':'')+'></label>').join('');
 $('chart-cur').addEventListener('change',graphs);window.addEventListener('resize',graphs);$('currency').addEventListener('change',()=>{loadExample();submit()});$('form').addEventListener('submit',submit);
 loadExample();graphs();submit();
 const obs=new IntersectionObserver(es=>{for(const e of es)if(e.isIntersecting){document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.getAttribute('href')==='#'+e.target.id));}},{rootMargin:'-15% 0px -70% 0px'});document.querySelectorAll('main section').forEach(s=>obs.observe(s));
 }catch(e){console.error(e);$('load-error').hidden=false;$('load-error').textContent='Unable to load model or results: '+e.message;$('error').textContent=e.message}
}
init();
