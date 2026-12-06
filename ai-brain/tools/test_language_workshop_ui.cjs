// DOM-level behavior test without a browser engine. This is NOT a visual E2E test.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const code = fs.readFileSync(path.join(__dirname, '..', 'web', 'language-workshop.js'), 'utf8');
function element() {
  return { children: [], textContent: '', disabled: false, listeners: {},
    append(...xs) { this.children.push(...xs); },
    replaceChildren() { this.children = []; },
    addEventListener(type, fn) { this.listeners[type] = fn; } };
}
function setup({confirm = true, status = {status:'idle', model_installed:false, promotion_eligible:false}, failPost = false} = {}) {
  const ids = Object.fromEntries(['languageForgeAcceptanceStatus','languageForgeAcceptanceStages',
    'btnLanguageWorkshopStart','languageWorkshopStatus','languageWorkshopResults'].map(x => [x,element()]));
  const calls = [];
  let intervals = 0;
  const context = {
    document: {getElementById: id => ids[id], createElement: () => element()},
    window: {confirm: () => confirm},
    fetch: async (url, opts={}) => {
      calls.push({url, opts});
      if (url.endsWith('/language-acceptance')) return {ok:true, json:async () => ({
        contract: {stages:[{id:'P0',name:'목표',description_ko:'목표 잠금',required:['task_definition']}]},
        assessment:{may_install_weights:false}})};
      if (url.endsWith('/start')) return failPost ? {ok:false,status:409,json:async()=>({error:'experiment already running'})} :
        {ok:true,json:async()=>({status:'running'})};
      return {ok:true,json:async()=>status};
    },
    setInterval: () => ++intervals, clearInterval: () => {intervals--;},
    console,
  };
  vm.runInNewContext(code, context, {filename:'language-workshop.js'});
  return {ids,calls,refresh:()=>vm.runInNewContext('refreshLanguageWorkshop()',context),
    click:()=>ids.btnLanguageWorkshopStart.listeners.click(), intervals:()=>intervals};
}
const tick = () => new Promise(resolve => setImmediate(resolve));
(async () => {
  const success=setup({status:{status:'complete',model_installed:false,promotion_eligible:false,development_results:[
    {state_weight:0.3,stop_state_encoder:false,dev_joint:17,dev_total:24,
     probe_joint:0,probe_total:6,policy_decision:'baseline_only'}]}});
  await tick();
  assert.match(success.ids.languageForgeAcceptanceStatus.textContent,/승격 보류/);
  assert.equal(success.ids.languageForgeAcceptanceStages.children.length,1);
  assert.match(success.ids.languageWorkshopResults.children[0].textContent,/17\/24/);
  assert.match(success.ids.languageWorkshopResults.children[0].textContent,/독립평가 아님/);
  await success.click();
  const post=success.calls.find(x=>x.url.endsWith('/start'));
  assert.equal(post.opts.method,'POST');
  assert.deepEqual(JSON.parse(post.opts.body),{confirm_development_only:true});
  const declined=setup({confirm:false}); await tick(); await declined.click();
  assert.equal(declined.calls.some(x=>x.url.endsWith('/start')),false);
  const failed=setup({failPost:true}); await tick(); await failed.click();
  assert.match(failed.ids.languageWorkshopStatus.textContent,/experiment already running/);
  assert.equal(failed.ids.btnLanguageWorkshopStart.disabled,false); // idle confirmed by GET
  const rejectedRunning=setup({failPost:true,status:{status:'running',model_installed:false,promotion_eligible:false}});
  await tick(); await rejectedRunning.click();
  assert.equal(rejectedRunning.ids.btnLanguageWorkshopStart.disabled,true);
  const falseComplete=setup({status:{status:'complete',model_installed:false,promotion_eligible:false}});
  await tick();
  assert.equal(falseComplete.ids.btnLanguageWorkshopStart.disabled,true);
  assert.equal(falseComplete.ids.languageWorkshopResults.children.length,0);
  const running=setup({status:{status:'running',model_installed:false,promotion_eligible:false,progress:[
    {state_weight:0.3,stop_state_encoder:false,updates:10}]}});
  await tick(); assert.equal(running.ids.btnLanguageWorkshopStart.disabled,true);
  assert.match(running.ids.languageWorkshopStatus.textContent,/10\/80/);
  assert.equal(running.intervals(),1);
  const unexpected=setup({status:{status:'complete',model_installed:true,promotion_eligible:false}});
  await tick();
  assert.equal(unexpected.ids.btnLanguageWorkshopStart.disabled,true);
  assert.match(unexpected.ids.languageWorkshopStatus.textContent,/승격 보류/);
  assert.equal(unexpected.ids.languageWorkshopResults.children.length,0);
  const broken=setup({status:{status:'failed',model_installed:false,promotion_eligible:false,
    receipt_status:'invalid_artifact_or_provenance'}});
  await tick();
  assert.match(broken.ids.languageWorkshopStatus.textContent,/invalid_artifact_or_provenance/);
  assert.equal(broken.ids.languageWorkshopResults.children.length,0);
  console.log('language workshop simulated DOM: 8 scenarios PASS');
})().catch(err=>{console.error(err);process.exitCode=1;});
