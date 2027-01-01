const {chromium}=require("playwright")
const fs=require("node:fs/promises"), assert=require("node:assert/strict")
async function run(){
 await fs.mkdir("browser-results",{recursive:true})
 const browser=await chromium.launch({channel:"chrome",headless:true})
 const p=await browser.newPage()
 const errs=[]
 p.on('pageerror',e=>errs.push(e.message))
 p.on('response',r=>{if(r.status()>=400) errs.push(r.url())})
 p.setDefaultTimeout(12000)
 const click=id=>p.click("#"+id)
 const down=async id=>{
  const [f]=await Promise.all([p.waitForEvent('download'),click(id)])
  return fs.readFile(await f.path(),"utf8")
 }
 const single=process.argv[2]
 try {
  await p.goto(process.env.PREVENTION_URL||"http://127.0.0.1:8762/")
  for(let i=1;i<=12;i++){
   const code='P'+String(i).padStart(2,'0')
   if(single&&code!==single)continue
   if(i===2){
    await p.locator('h1').filter({hasText:'Testing a prevention response'}).waitFor()
    for(const width of [320,390,820,1330]){
     await p.setViewportSize({width,height:980})
     assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
    }
    await p.getByText('Check your prediction').click()
    assert.equal(await down('notebook'),await fs.readFile('notebooks/P02.ipynb','utf8'))
    await p.screenshot({path:'browser-results/P02-1330.png'})
    await p.getByText("P03 →",{exact:true}).click()
    console.log(code,"passed")
    continue
   }
   await p.locator('#caption').filter({hasText:'Read the markers'}).waitFor()
   assert((await p.title()).startsWith(code))
   assert.equal(await p.locator('.unit-index a').count(),single?0:11)
   if(i!==1)await p.waitForFunction(()=>parseFloat(document.querySelector(".irs-handle").style.left)>0)
   const restored=await p.innerText("#current")
   for(const width of [1330,820,390,320,1330]){
    await p.setViewportSize({width,height:980})
    assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth&&!document.querySelector('.shiny-output-error')),code+" width "+width)
    if([1330,390].includes(width)) await p.screenshot({path:'browser-results/'+code+'-'+width+'.png'})
   }
   if(!single){
    await p.setViewportSize({width:390,height:720})
    await p.locator("summary").click()
    await p.locator(".unit-index").getByText(/P12 ·/).scrollIntoViewIfNeeded()
    assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
    await p.locator("summary").click()
    await p.setViewportSize({width:1330,height:980})
   }
   await p.evaluate(()=>document.addEventListener('shown.bs.modal',e=>e.target.setAttribute('data-ready','yes'),{once:true}))
   await click('notes')
   await p.locator('.modal[data-ready=yes]').filter({hasText:"Independent human review"}).waitFor()
   await p.getByText('Back to the experiment').click()
   await p.locator('.modal-backdrop').waitFor({state:'detached'})
   assert.equal(await down('notebook'),await fs.readFile('notebooks/'+code+'.ipynb','utf8'))
   const seen=new Set()
   for(const answer of ['bca','','dbc','abc','bca','bdb','cad','abc','bda','cad','bca','bcd'][i-1]){
    const before=await p.innerText("#current")
    await click("more")
    await p.waitForFunction(old=>document.querySelector("#current").innerText!==old,before)
    const rows=(await down("ledger_csv")).trim().split(/\r?\n/)
    assert(rows.length>=202&&rows[1].startsWith(code))
    if(i>=9){
      await p.locator('.figure-panel').screenshot({path:'browser-results/'+code+'-'+rows[1].split(',')[1]+'.png'})
    }
    seen.add(rows[1].split(',')[1])
    await p.check('#answer input[value="'+answer+'"]')
    await click("check")
    await p.locator('.success').waitFor()
    await click("compare")
    await p.locator('#compare').waitFor({state:'hidden'})
   }
   assert.equal(seen.size,3)
   await click("reset")
   await p.waitForFunction(old=>document.querySelector("#current").innerText===old,restored)
   console.log(code,"passed")
   if(!single&&i<12) await p.getByText("P"+String(i+1).padStart(2,"0")+" →").click()
  }
  if(!single){
   await p.getByText("← P11").click()
   await p.locator('summary').click()
   await p.locator('.unit-index a[href="../p01/"]').click()
   await p.locator('h1').filter({hasText:"Constant prevention"}).waitFor()
  }
  assert.deepEqual(errs,[])
 }catch(e){console.error((await p.innerText("body")).slice(0,1200),errs);throw e}
 finally{await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1})
