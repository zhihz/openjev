// Requires Playwright and Chrome; run against the real local model server.
const {chromium}=require('playwright');
const fs=require('fs');
(async()=>{
 const browser=await chromium.launch({headless:true,channel:'chrome'});
 const page=await browser.newPage({viewport:{width:1440,height:1000},deviceScaleFactor:1});
 const results={};
 try{
  await page.goto('http://127.0.0.1:8766/');
  await page.waitForFunction(()=>!document.getElementById('run').disabled);
  const demoMode=process.env.DEMO_MODE||'kv-debias+dyncal';
  const modeBtn=page.locator(`[data-mode="${demoMode}"]`);
  if(await modeBtn.isEnabled())await modeBtn.click();
  for(const lang of ['en','zh']){
   if(lang==='zh'){await page.locator('#language').click();await page.locator('#zhExample').click();}
   const responsePromise=page.waitForResponse(r=>r.url().endsWith('/decide')&&r.request().method()==='POST');
   await page.locator('#run').click();
   const response=await responsePromise;if(!response.ok())throw Error('Inference failed: '+response.status());
   const body=await response.json();
   await page.waitForFunction(()=>!document.getElementById('export').disabled);
   await page.screenshot({path:`docs/images/demo-${lang}.png`,fullPage:true});
   results[lang]={request:response.request().postDataJSON(),response:body,screenshot:`docs/images/demo-${lang}.png`};
  }
  fs.writeFileSync('reports/readme-demo-captures.json',JSON.stringify({note:'Real local demonstration requests; not additional benchmark samples.',results},null,2));
  console.log('Captured English and Chinese inputs and real results');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1)});
